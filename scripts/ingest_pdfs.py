"""Turn a folder of judgment PDFs into sectioned JSONL for training.

    python scripts/ingest_pdfs.py judgments/ data/cases.jsonl --labels labels.csv
    python scripts/ingest_pdfs.py judgments/ data/cases.jsonl --infer-outcome   # then review!

Sections are found from headings (Facts, Background, Evidence, Analysis,
Disposition, ...). Headings vary a lot between courts, so check a sample of the
output and extend HEADINGS for your corpus. Text under reasoning/disposition
headings goes into the "reasoning" / "disposition" fields, which the trainer
excludes from the model input by default.

labels.csv needs columns: file,outcome   (file = PDF name without folder)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pdfplumber

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from lj.preprocess import clean_text, find_verdicts  # noqa: E402

HEADINGS = {
    "facts": ["facts", "background", "overview", "factual background", "the facts", "circumstances"],
    "evidence": ["evidence", "the evidence", "evidence at trial", "expert evidence", "exhibits"],
    "witness_statements": ["testimony", "witnesses", "witness evidence", "the witnesses"],
    "plaintiff_arguments": ["position of the crown", "crown's position", "appellant's position",
                            "applicant's position", "plaintiff's position", "submissions of the appellant",
                            "positions of the parties", "arguments"],
    "defendant_arguments": ["position of the defence", "defence position", "respondent's position",
                            "defendant's position", "submissions of the respondent"],
    "reasoning": ["analysis", "discussion", "issues", "reasons", "reasons for judgment", "law and analysis",
                  "standard of review"],
    "disposition": ["disposition", "conclusion", "order", "judgment", "result", "decision", "costs"],
}
_HEAD_LOOKUP = {h: sec for sec, hs in HEADINGS.items() for h in hs}
_HEAD_RE = re.compile(r"^\s*(?:[IVXLC]+\.|\d+(?:\.\d+)*\.?|[A-H]\.|\([a-h]\))?\s*([A-Za-z' ]{3,45}?)\s*:?\s*$")

_OUTCOME_RULES = [  # (regex, raw outcome) — first match in the disposition wins
    (r"\bnew trial\b", "new trial ordered"),
    (r"\b(?:allowed|granted) in part\b|\bpartly allowed\b", "partly allowed"),
    (r"\bremit(?:ted)?\b|\bremanded?\b", "remitted"),
    (r"\bacquit", "acquitted"),
    (r"\bnot guilty\b", "not guilty"),
    (r"\bappeal (?:is |be )?(?:allowed|granted)\b|\bapplication (?:is )?granted\b", "appeal allowed"),
    (r"\bconvict", "convicted"),
    (r"\bappeal (?:is |be )?dismissed\b|\bapplication (?:is )?dismissed\b", "appeal dismissed"),
    (r"\bguilty\b", "guilty"),
]


def pdf_text(path: Path) -> str:
    with pdfplumber.open(path) as pdf:
        return "\n".join((page.extract_text() or "") for page in pdf.pages)


def split_sections(text: str) -> dict[str, str]:
    current, out = "facts", {k: [] for k in HEADINGS}
    for line in text.split("\n"):
        m = _HEAD_RE.match(line)
        if m and m.group(1).strip().lower() in _HEAD_LOOKUP:
            current = _HEAD_LOOKUP[m.group(1).strip().lower()]
            continue
        out[current].append(line)
    return {k: clean_text("\n".join(v)) for k, v in out.items() if "".join(v).strip()}


# The counsel / solicitors-of-record block that ends most Canadian decisions.
_BACK_MATTER = re.compile(r"\n\s*(?:FEDERAL COURT(?: OF APPEAL)?\s*\n\s*)?(?:NAMES OF )?"
                          r"(?:COUNSEL AND )?SOLICITORS OF RECORD\b", re.IGNORECASE)


def section_split_ok(sections: dict[str, str], min_share: float = 0.2) -> bool:
    """True when headings separated the court's analysis from the record.

    If reasoning + disposition hold less than ``min_share`` of the text, the
    analysis almost certainly sits inside "facts" (common in short appellate
    reasons with no headings) and would leak into the model input.
    """
    total = sum(len(v) for v in sections.values())
    court = len(sections.get("reasoning", "")) + len(sections.get("disposition", ""))
    return total > 0 and court / total >= min_share


def infer_outcome(sections: dict[str, str]) -> str | None:
    """Raw outcome string for the decision, or None if it can't be read reliably.

    The court's final verdict on the main appeal / application wins: verdict
    statements are collected across the whole decision (headings are too
    inconsistent to rely on a 'disposition' section), procedural history in the
    past tense ("was dismissed by the Federal Court") is ignored, and the last
    present/future verdict is taken. Decisions that only dispose of motions
    return 'motion granted' / 'motion dismissed', which the label map leaves
    unmapped, so they're dropped rather than mislabelled.
    """
    order = ["facts", "evidence", "witness_statements", "plaintiff_arguments",
             "defendant_arguments", "reasoning", "disposition"]
    text = "\n".join(sections[k] for k in order if sections.get(k))
    m = _BACK_MATTER.search(text)
    if m:
        text = text[:m.start()]

    verdicts = [v for v in find_verdicts(text) if not v["past"] and not v["hypothetical"]]
    main = [v for v in verdicts if v["subj"] != "motion" and not v["cross"]]
    # A decision whose final ruling is on a motion (to strike, adjourn, extend time,
    # intervene...) is interlocutory even if it talks about the appeal along the way.
    if verdicts and verdicts[-1]["subj"] == "motion":
        return f"motion {verdicts[-1]['verb']}"
    if main:
        v = main[-1]
        if v["in_part"]:
            return "partly allowed"
        if v["verb"] == "allowed":
            if re.search(r"\bnew trial\b", text[v["pos"]:], re.IGNORECASE):
                return "new trial ordered"
            return f"{v['subj']} allowed" if v["subj"] == "appeal" else "application granted"
        return f"{v['subj']} dismissed"

    # Criminal trial decisions have no appeal/application verdict: fall back to the
    # keyword rules on the closing part of the decision.
    tail = sections.get("disposition") or text[-2500:]
    for pat, raw in _OUTCOME_RULES:
        if re.search(pat, tail, re.IGNORECASE):
            return raw
    if verdicts:
        return f"motion {verdicts[-1]['verb']}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-chars", type=int, default=200, help="skip PDFs with less text than this")
    ap.add_argument("--labels", type=Path, help="CSV with columns file,outcome")
    ap.add_argument("--infer-outcome", action="store_true",
                    help="guess the outcome from the disposition section (review before training)")
    args = ap.parse_args()

    labels = {}
    if args.labels:
        with open(args.labels, newline="", encoding="utf-8") as f:
            labels = {r["file"]: r["outcome"] for r in csv.DictReader(f)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    stats, n = Counter(), 0
    with open(args.out, "w", encoding="utf-8") as fout:
        for pdf in sorted(args.pdf_dir.glob("*.pdf")):
            try:
                secs = split_sections(pdf_text(pdf))
            except Exception as e:  # corrupt / scanned PDFs
                print(f"skip {pdf.name}: {e}", file=sys.stderr)
                stats["error"] += 1
                continue
            if sum(len(v) for v in secs.values()) < args.min_chars:
                print(f"skip {pdf.name}: little or no text (scanned? needs OCR)", file=sys.stderr)
                stats["no_text"] += 1
                continue
            outcome = labels.get(pdf.name) or (infer_outcome(secs) if args.infer_outcome else None)
            stats[outcome or "UNLABELLED"] += 1
            fout.write(json.dumps({"id": pdf.stem, "source_file": pdf.name, **secs,
                                   "split_ok": section_split_ok(secs),
                                   "outcome": outcome}, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} cases to {args.out}")
    print("outcome counts:", dict(stats.most_common()))


if __name__ == "__main__":
    main()
