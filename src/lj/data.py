"""Load cases, map labels, and split train/val/test without leakage."""
from __future__ import annotations

import csv
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .preprocess import assemble_input, map_label

log = logging.getLogger(__name__)


def read_records(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(ln) for ln in f if ln.strip()]
    if path.suffix == ".csv":
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"unsupported data file: {path} (use .jsonl or .csv)")


def build_examples(cfg: dict) -> list[dict]:
    """Return [{id, text, label, group}] with unmappable/empty rows dropped."""
    dcfg, lcfg = cfg["data"], cfg["labels"]
    out, unmapped, unsplit = [], Counter(), 0
    for i, rec in enumerate(read_records(dcfg["path"])):
        # Importers mark decisions whose headings didn't separate the court's analysis
        # from the record; their "facts" would carry the reasoning into the input.
        if dcfg.get("require_section_split", True) and str(rec.get("split_ok", True)).lower() in ("false", "0"):
            unsplit += 1
            continue
        label = map_label(rec.get("label", rec.get("outcome")), lcfg["map"], lcfg["names"])
        if label is None:
            unmapped[str(rec.get("label", rec.get("outcome")))] += 1
            continue
        text = assemble_input(rec, dcfg["input_sections"], dcfg.get("scrub_outcome_phrases", True),
                              dcfg.get("scrub_court_views", True))
        if len(text) < 50:
            continue
        group = rec.get(dcfg["group_field"]) if dcfg.get("group_field") else None
        out.append({"id": rec.get("id", str(i)), "text": text, "label": label,
                    "group": group if group is not None else rec.get("id", str(i))})
    if unsplit:
        log.warning("dropped %d rows whose sections didn't split (split_ok=false)", unsplit)
    if unmapped:
        log.warning("dropped %d rows with unmapped outcomes: %s",
                    sum(unmapped.values()), dict(unmapped.most_common(10)))
    counts = Counter(e["label"] for e in out)
    log.info("class counts: %s", {lcfg["names"][k]: v for k, v in sorted(counts.items())})
    return out


def split(examples: list[dict], test_size: float, val_size: float, seed: int, grouped: bool):
    """Stratified split when rows are independent; grouped split when they aren't."""
    idx = np.arange(len(examples))
    y = np.array([e["label"] for e in examples])
    if grouped:
        g = np.array([str(e["group"]) for e in examples])
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        trval, test = next(gss.split(idx, y, g))
        gss = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
        tr, val = next(gss.split(trval, y[trval], g[trval]))
        tr, val = trval[tr], trval[val]
    else:
        trval, test = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
        tr, val = train_test_split(trval, test_size=val_size / (1 - test_size),
                                   stratify=y[trval], random_state=seed)
    pick = lambda ids: [examples[i] for i in ids]  # noqa: E731
    return pick(tr), pick(val), pick(test)
