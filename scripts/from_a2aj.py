"""Build a training file from the A2AJ Canadian Case Law dataset on Hugging Face.

    python scripts/from_a2aj.py data/cases.jsonl --courts FCA FC --limit 20000

Each decision's full text is split into sections with the same heading rules as
the PDF ingester, and the outcome is guessed from the disposition section.
Rows whose outcome can't be inferred are written with outcome=null and dropped
at training time. Hand-check a few hundred labels before trusting results.

Licence: the dataset is open access but carries upstream terms (including
non-commercial restrictions) — see the dataset card.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest_pdfs import infer_outcome, section_split_ok, split_sections  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--courts", nargs="*", default=["FCA", "FC"],
                    help="values of the dataset's 'dataset' column, e.g. SCC FCA FC TCC")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min-chars", type=int, default=2000)
    args = ap.parse_args()

    from datasets import load_dataset
    stats, n = Counter(), 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for court in args.courts:
            ds = load_dataset("a2aj/canadian-case-law", data_dir=court, split="train", streaming=True)
            for row in ds:
                text = row.get("unofficial_text_en") or ""
                if len(text) < args.min_chars:
                    continue
                secs = split_sections(text)
                outcome = infer_outcome(secs)
                stats[(court, outcome)] += 1
                stats[(court, "split_ok" if section_split_ok(secs) else "UNSPLIT")] += 1
                f.write(json.dumps({"id": row.get("citation_en") or f"{court}-{n}",
                                    "court": court, "name": row.get("name_en"),
                                    "date": str(row.get("document_date_en")),
                                    **secs, "split_ok": section_split_ok(secs),
                                    "outcome": outcome}, ensure_ascii=False) + "\n")
                n += 1
                if args.limit and n >= args.limit:
                    break
            if args.limit and n >= args.limit:
                break
    print(f"wrote {n} decisions to {args.out}")
    for (court, outcome), c in sorted(stats.items(), key=lambda kv: -kv[1]):
        print(f"  {court:5s} {str(outcome):20s} {c}")


if __name__ == "__main__":
    main()
