"""Tokenisation shared by training and inference, plus a Predictor wrapper."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .preprocess import head_tail_ids


def add_special_tokens(tokenizer, ids: list[int]) -> list[int]:
    """[CLS] ids [SEP] — works on transformers 4.x and 5.x tokenizers."""
    fn = getattr(type(tokenizer), "build_inputs_with_special_tokens", None)
    if fn is not None:
        return tokenizer.build_inputs_with_special_tokens(ids)
    pre = [tokenizer.cls_token_id] if tokenizer.cls_token_id is not None else []
    post = [tokenizer.sep_token_id] if tokenizer.sep_token_id is not None else []
    return pre + list(ids) + post


def n_special_tokens(tokenizer) -> int:
    return len(add_special_tokens(tokenizer, []))


def encode(tokenizer, text: str, max_length: int, head_tokens: int) -> dict:
    """Tokenise with head+tail truncation. Same function for train and serve,
    so the model never sees a different view of a document at inference time."""
    ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    ids = head_tail_ids(ids, max_length - n_special_tokens(tokenizer), head_tokens)
    ids = add_special_tokens(tokenizer, ids)
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}


@dataclass
class Prediction:
    label: str
    probs: dict[str, float]
    n_tokens: int


class Predictor:
    def __init__(self, model_dir: str, max_length: int = 4096, head_tokens: int = 1024,
                 device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        id2label = self.model.config.id2label
        self.labels = [id2label[i] for i in range(len(id2label))]
        self.max_length = min(max_length, self.model.config.max_position_embeddings)
        self.head_tokens = head_tokens

    def encode(self, text: str) -> dict[str, torch.Tensor]:
        enc = encode(self.tokenizer, text, self.max_length, self.head_tokens)
        return {k: torch.tensor([v], device=self.device) for k, v in enc.items()}

    @torch.no_grad()
    def predict_proba_batch(self, texts: list[str]) -> torch.Tensor:
        encs = [encode(self.tokenizer, t, self.max_length, self.head_tokens) for t in texts]
        batch = self.tokenizer.pad(encs, return_tensors="pt").to(self.device)
        return torch.softmax(self.model(**batch).logits.float(), dim=-1).cpu()

    def predict(self, text: str) -> Prediction:
        p = self.predict_proba_batch([text])[0]
        enc = self.encode(text)
        return Prediction(
            label=self.labels[int(p.argmax())],
            probs={l: float(v) for l, v in zip(self.labels, p)},
            n_tokens=int(enc["input_ids"].shape[1]),
        )
