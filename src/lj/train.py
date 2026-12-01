"""Fine-tune ModernBERT for 3-class judgment prediction.

    python -m lj.train --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)

from . import load_config
from .data import build_examples, split
from .model import encode

log = logging.getLogger("lj.train")


class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, examples, tokenizer, max_length, head_tokens):
        self.items = [{**encode(tokenizer, e["text"], max_length, head_tokens), "labels": e["label"]}
                      for e in examples]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class WeightedTrainer(Trainer):
    """Cross-entropy with inverse-frequency class weights (the paper's 'class-balanced training')."""

    def __init__(self, *a, class_weights: torch.Tensor | None = None, **kw):
        super().__init__(*a, **kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        w = self.class_weights.to(outputs.logits.device) if self.class_weights is not None else None
        loss = nn.functional.cross_entropy(outputs.logits.float(), labels, weight=w)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0)}


def baselines(train, test, n_classes):
    """Numbers ModernBERT has to beat. A paper without these can't be interpreted."""
    y_tr = [e["label"] for e in train]
    y_te = [e["label"] for e in test]
    majority = np.bincount(y_tr, minlength=n_classes).argmax()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)
    try:
        X_tr = vec.fit_transform([e["text"] for e in train])
    except ValueError:  # tiny corpora: relax min_df
        vec.set_params(min_df=1)
        X_tr = vec.fit_transform([e["text"] for e in train])
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    p = lr.predict(vec.transform([e["text"] for e in test]))
    return {
        "majority_class": {"accuracy": accuracy_score(y_te, [majority] * len(y_te)),
                           "macro_f1": f1_score(y_te, [majority] * len(y_te), average="macro", zero_division=0)},
        "tfidf_logreg": {"accuracy": accuracy_score(y_te, p),
                         "macro_f1": f1_score(y_te, p, average="macro", zero_division=0)},
    }


def save_confusion_png(cm, names, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Test confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", help="override model.name (e.g. a local path)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    mcfg, dcfg, tcfg, names = cfg["model"], cfg["data"], cfg["train"], cfg["labels"]["names"]
    model_name = args.model or mcfg["name"]
    set_seed(dcfg["seed"])
    out = Path(tcfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    examples = build_examples(cfg)
    train, val, test = split(examples, dcfg["test_size"], dcfg["val_size"], dcfg["seed"],
                             grouped=bool(dcfg.get("group_field")))
    log.info("split sizes: train=%d val=%d test=%d", len(train), len(val), len(test))
    with open(out / "splits.json", "w") as f:
        json.dump({k: [e["id"] for e in v] for k, v in
                   {"train": train, "val": val, "test": test}.items()}, f)

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(names),
        id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)},
        attn_implementation=mcfg.get("attn_implementation", "sdpa"),
        # "cls" (ModernBERT default) or "mean". Use "mean" for sentence-embedding
        # checkpoints such as nomic-ai/modernbert-embed-base, which were trained with it.
        **({"classifier_pooling": mcfg["classifier_pooling"]} if mcfg.get("classifier_pooling") else {}),
    )
    max_len = min(mcfg["max_length"], model.config.max_position_embeddings)
    ds = {k: EncodedDataset(v, tok, max_len, mcfg["head_tokens"]) for k, v in
          {"train": train, "val": val, "test": test}.items()}

    weights = None
    if tcfg.get("class_weighted_loss", True):
        counts = np.bincount([e["label"] for e in train], minlength=len(names)).astype(float)
        weights = torch.tensor(counts.sum() / (len(names) * np.maximum(counts, 1)), dtype=torch.float)
        log.info("class weights: %s", dict(zip(names, weights.tolist())))

    # Mixed precision: bf16 where the GPU supports it (Ampere+); otherwise fp16 on
    # older GPUs such as Colab's T4, which is ~2x faster than fp32 and halves memory.
    # Set mixed_precision: false to train in fp32 (e.g. if fp16 gives NaN losses).
    mixed = bool(tcfg.get("mixed_precision", tcfg.get("bf16", True))) and torch.cuda.is_available()
    use_bf16 = mixed and torch.cuda.is_bf16_supported()
    use_fp16 = mixed and not use_bf16
    # transformers 5 folded warmup_ratio into warmup_steps (a float < 1 is a ratio)
    warmup = ({"warmup_ratio": tcfg["warmup_ratio"]}
              if "warmup_ratio" in TrainingArguments.__dataclass_fields__
              else {"warmup_steps": float(tcfg["warmup_ratio"])})
    targs = TrainingArguments(
        **warmup,
        output_dir=str(out / "checkpoints"),
        num_train_epochs=tcfg["epochs"],
        learning_rate=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"],
        per_device_train_batch_size=tcfg["batch_size"],
        per_device_eval_batch_size=tcfg["batch_size"],
        gradient_accumulation_steps=tcfg["grad_accum"],
        gradient_checkpointing=bool(tcfg.get("gradient_checkpointing")),
        bf16=use_bf16,
        fp16=use_fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=20,
        report_to="none",
        seed=dcfg["seed"],
    )
    trainer = WeightedTrainer(
        model=model, args=targs, train_dataset=ds["train"], eval_dataset=ds["val"],
        processing_class=tok, data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics, class_weights=weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=tcfg.get("early_stopping_patience", 2))],
    )
    trainer.train()

    pred = trainer.predict(ds["test"])
    y_true, y_pred = pred.label_ids, pred.predictions.argmax(-1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    report = {
        "model": model_name,
        "test": {**compute_metrics((pred.predictions, y_true)),
                 "per_class": classification_report(y_true, y_pred, labels=list(range(len(names))),
                                                    target_names=names, output_dict=True, zero_division=0),
                 "confusion_matrix": cm.tolist()},
        "baselines": baselines(train, test, len(names)),
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    save_confusion_png(cm, names, out / "confusion_matrix.png")

    final = out / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    log.info("test: acc=%.3f macro-F1=%.3f | tfidf baseline macro-F1=%.3f | saved to %s",
             report["test"]["accuracy"], report["test"]["macro_f1"],
             report["baselines"]["tfidf_logreg"]["macro_f1"], final)
    return report


if __name__ == "__main__":
    main()
