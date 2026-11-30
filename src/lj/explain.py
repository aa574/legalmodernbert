"""Explanations for a ModernBERT judgment classifier.

* Integrated Gradients (Captum) on the token-embedding layer -> word-level
  attributions over the exact input the model saw (after head+tail truncation).
* SHAP (Partition explainer) with sentences as features -> which sentences push
  the prediction toward or away from the predicted class. Sentence granularity
  is deliberate: word-level SHAP on multi-thousand-token documents needs tens of
  thousands of model calls to be stable; sentences are what a reader checks.
* A templated narrative built only from those two outputs.

These attributions describe what the *model* relied on. They are not legal
reasons and should not be presented as such.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from .model import Predictor, add_special_tokens, n_special_tokens
from .preprocess import head_tail_ids

_SENT_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|\n|$)")


@dataclass
class Segment:
    text: str
    score: float
    start: int | None = None   # char offsets into the input text (None for the gap marker)
    end: int | None = None


@dataclass
class Explanation:
    label: str
    probs: dict[str, float]
    ig_words: list[Segment] = field(default_factory=list)
    ig_convergence_delta: float | None = None
    shap_sentences: list[Segment] = field(default_factory=list)
    shap_base_value: float | None = None
    narrative: str = ""
    truncated_tokens: int = 0

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- IG ---------

def _kept_offsets(pred: Predictor, text: str):
    """Token ids + char offsets for exactly the tokens encode() keeps."""
    tok = pred.tokenizer
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    budget = pred.max_length - n_special_tokens(tok)
    positions = head_tail_ids(list(range(len(ids))), budget, pred.head_tokens)
    return [ids[p] for p in positions], [offs[p] for p in positions], len(ids) - len(positions)


def integrated_gradients(pred: Predictor, text: str, target: int, n_steps: int = 32):
    from captum.attr import LayerIntegratedGradients

    tok, model = pred.tokenizer, pred.model
    ids, offs, dropped = _kept_offsets(pred, text)
    full = add_special_tokens(tok, ids)
    n_prefix = 0                                         # number of leading special tokens
    while n_prefix < len(full) and full[n_prefix] in tok.all_special_ids:
        n_prefix += 1
    input_ids = torch.tensor([full], device=pred.device)
    attn = torch.ones_like(input_ids)
    special = torch.tensor([[t in tok.all_special_ids for t in full]], device=pred.device)
    baseline = torch.where(special, input_ids, torch.full_like(input_ids, tok.pad_token_id))

    def fwd(inp, mask):
        return torch.softmax(model(input_ids=inp, attention_mask=mask).logits.float(), -1)

    lig = LayerIntegratedGradients(fwd, model.get_input_embeddings())
    attr, delta = lig.attribute(inputs=input_ids, baselines=baseline, additional_forward_args=(attn,),
                                target=target, n_steps=n_steps, internal_batch_size=4,
                                return_convergence_delta=True)
    tok_scores = attr.sum(-1).squeeze(0).detach().float().cpu().numpy()
    tok_scores = tok_scores[n_prefix:n_prefix + len(ids)]
    return _merge_words(text, offs, tok_scores, gap_at=pred.head_tokens if dropped else None,
                        dropped=dropped), float(delta.abs().item()), dropped


def _merge_words(text, offs, scores, gap_at=None, dropped=0) -> list[Segment]:
    """Sum sub-word attributions into whitespace-delimited words."""
    words: list[Segment] = []
    for i, ((s, e), sc) in enumerate(zip(offs, scores)):
        if gap_at is not None and i == gap_at:
            words.append(Segment(text=f" [… {dropped} tokens not seen by the model …] ", score=0.0))
        piece_start = s
        joins = (words and words[-1].end is not None and s == words[-1].end
                 and not text[s:e][:1].isspace() and not (gap_at is not None and i == gap_at))
        if joins:
            w = words[-1]
            w.end, w.score, w.text = e, w.score + float(sc), text[w.start:e]
        else:
            # strip leading whitespace that byte-level BPE folds into the token
            while piece_start < e and text[piece_start].isspace():
                piece_start += 1
            words.append(Segment(text=text[piece_start:e], score=float(sc), start=piece_start, end=e))
    return [w for w in words if w.text.strip()]


# ---------------------------------------------------------------- SHAP -------

def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans = [(m.start(), m.end()) for m in _SENT_RE.finditer(text) if m.group().strip()]
    return spans or [(0, len(text))]


def shap_sentences(pred: Predictor, text: str, target: int, max_evals: int = 300):
    """KernelSHAP where each feature is 'sentence present / removed'.

    Base value = P(target | all sentences removed); the SHAP values sum to
    P(target | full text) - base value.
    """
    import shap

    spans = sentence_spans(text)
    sents = [text[s:e] for s, e in spans]

    def g(masks: np.ndarray) -> np.ndarray:
        texts = [" ".join(s for s, keep in zip(sents, row) if keep > 0.5) or " " for row in masks]
        out = [pred.predict_proba_batch(texts[i:i + 8])[:, target].numpy()
               for i in range(0, len(texts), 8)]
        return np.concatenate(out)

    n = len(sents)
    explainer = shap.KernelExplainer(g, np.zeros((1, n)))
    vals = explainer.shap_values(np.ones((1, n)), nsamples=max(max_evals, 2 * n + 2), silent=True)
    vals = np.asarray(vals, dtype=float).reshape(-1)
    segs = [Segment(text=text[s:e].strip(), score=float(v), start=s, end=e)
            for (s, e), v in zip(spans, vals)]
    return segs, float(np.asarray(explainer.expected_value).ravel()[0])


# ---------------------------------------------------------------- narrative --

def narrative(label: str, probs: dict, words: list[Segment], sents: list[Segment],
              top_k: int, dropped: int) -> str:
    conf = probs[label]
    alt = sorted(((v, k) for k, v in probs.items() if k != label), reverse=True)[0]
    lines = [f"The model predicts **{label}** with probability {conf:.0%} "
             f"(next most likely: {alt[1]} at {alt[0]:.0%})."]
    if conf < 0.6:
        lines.append("Confidence is low; treat this as uninformative and review the case manually.")
    content = _dedupe([w for w in words if w.start is not None and _norm(w.text) not in _STOP
                       and len(_norm(w.text)) > 1])
    pos = [_norm(w.text) for w in sorted(content, key=lambda w: -w.score)[:top_k] if w.score > 0]
    neg = [_norm(w.text) for w in sorted(content, key=lambda w: w.score)[:top_k // 2] if w.score < 0]
    if pos:
        lines.append("Words that most increased this prediction (Integrated Gradients): "
                     + ", ".join(f"“{p}”" for p in pos) + ".")
    if neg:
        lines.append("Words that pushed against it: " + ", ".join(f"“{n}”" for n in neg) + ".")
    sents = [s for s in sents if len(s.text.split()) >= 4]   # skip headers like "Evidence:"
    if sents:
        best = max(sents, key=lambda s: s.score)
        worst = min(sents, key=lambda s: s.score)
        if best.score > 0.01:
            lines.append(f"The sentence that most supports {label} (SHAP): “{_clip(best.text)}”")
        if worst.score < -0.01:
            lines.append(f"The sentence that most argues against it: “{_clip(worst.text)}”")
    if dropped:
        lines.append(f"Note: {dropped} tokens from the middle of the document exceeded the "
                     "context window and were not seen by the model.")
    lines.append("These highlights show what the model relied on statistically; they are not "
                 "legal reasons and do not establish that the model reasoned correctly.")
    return " ".join(lines)


_STOP = set("""a an and are as at be been by for from had has have he her his i in is it its of on or
she that the their they this to was were which with who would will not no there these those than then
also into upon under such may shall said""".split())


def _norm(w: str) -> str:
    return w.strip(" .,;:!?\"'()[]{}“”‘’").lower()


def _dedupe(words: list[Segment]) -> list[Segment]:
    """Sum repeated words so 'accused' appearing 5 times is listed once."""
    agg: dict[str, Segment] = {}
    for w in words:
        k = _norm(w.text)
        agg[k] = Segment(text=k, score=agg[k].score + w.score) if k in agg else Segment(text=k, score=w.score)
    return list(agg.values())


def _clip(s: str, n: int = 220) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " …"


# ---------------------------------------------------------------- entry ------

def explain(pred: Predictor, text: str, ig_steps: int = 32, shap_max_evals: int = 300,
            top_k: int = 12, use_shap: bool = True, use_ig: bool = True) -> Explanation:
    p = pred.predict(text)
    target = pred.labels.index(p.label)
    exp = Explanation(label=p.label, probs=p.probs)
    if use_ig:
        exp.ig_words, exp.ig_convergence_delta, exp.truncated_tokens = integrated_gradients(
            pred, text, target, ig_steps)
    if use_shap:
        exp.shap_sentences, exp.shap_base_value = shap_sentences(pred, text, target, shap_max_evals)
    exp.narrative = narrative(p.label, p.probs, exp.ig_words, exp.shap_sentences, top_k,
                              exp.truncated_tokens)
    return exp
