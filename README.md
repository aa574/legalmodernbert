# Explainable judgment prediction with ModernBERT

A re-implementation of *Explainable AI in Court Case Analysis* (Khandekar, AIJFR 2026) with
**ModernBERT** in place of LegalBERT. Same pipeline as the paper: ingest judgments → clean and
assemble sections → fine-tune a 3-class classifier (Negative / Neutral / Positive) → explain with
SHAP and Integrated Gradients → serve through FastAPI with a web UI. Several things are changed
deliberately (see [Differences from the paper](#differences-from-the-paper)).

```
config.yaml            all settings (model, labels, sections, training, explanations)
scripts/ingest_pdfs.py judgment PDFs → sectioned JSONL (+ optional outcome inference)
scripts/from_a2aj.py   A2AJ Canadian Case Law (Hugging Face) → sectioned JSONL
src/lj/preprocess.py   cleaning, section assembly, verdict-sentence scrubbing, label mapping
src/lj/data.py         loading, stratified or grouped train/val/test split
src/lj/train.py        fine-tuning, class-weighted loss, baselines, metrics, confusion matrix
src/lj/model.py        shared head+tail tokenisation, Predictor
src/lj/explain.py      Integrated Gradients (words), KernelSHAP (sentences), narrative
api/app.py             FastAPI: /predict, /explain, /health, serves the UI
web/index.html         single-page UI (probabilities, narrative, IG heatmap, SHAP bars)
tests/                 offline smoke tests with a tiny random ModernBERT
```

## Run on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aa574/legalmodernbert/blob/main/notebooks/colab.ipynb)

Open the notebook, pick **Runtime → Change runtime type → T4 GPU**, and run the cells top to
bottom. It streams the data from Hugging Face (nothing to upload), sizes the config to the GPU you
got, trains, shows metrics against the baselines, explains a test case, can open the web UI, and
saves the model to Google Drive. A free T4 takes roughly 30–60 minutes for ~3,000 decisions.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Data (pick one)
python scripts/from_a2aj.py data/cases.jsonl --courts FCA FC --limit 20000
python scripts/ingest_pdfs.py path/to/pdfs data/cases.jsonl --labels labels.csv

# 2. Train (GPU strongly recommended; see "Hardware" below)
PYTHONPATH=src python -m lj.train --config config.yaml
#   → outputs/modernbert-legal/{final/, metrics.json, confusion_matrix.png, splits.json}

# 3. Serve
uvicorn api.app:app --port 8000      # open http://localhost:8000
```

Tests (CPU, offline, ~10 s): `pytest -q tests`

## Data format

One case per line in JSONL (or one per row in a CSV with the same columns):

```json
{"id": "2021 FCA 12", "facts": "...", "evidence": "...", "witness_statements": "...",
 "plaintiff_arguments": "...", "defendant_arguments": "...",
 "reasoning": "...", "disposition": "...", "outcome": "appeal dismissed"}
```

* Any subset of the section fields is fine. A row with none of them but a `text` field uses `text`.
* `outcome` (or `label`) can be a raw string mapped through `labels.map` in `config.yaml`, or a
  class name directly (`Positive`). Unmapped outcomes are **dropped and counted**, never guessed.
* `reasoning` and `disposition` are kept in the file for auditing but **excluded from the model
  input** (see below).
* `split_ok` (written by both importers) is `false` when no headings separated the court's analysis
  from the facts. Short appellate reasons often have none, and their "facts" field then holds the
  whole judgment. With `data.require_section_split: true` (default) those rows are dropped. Rows
  without the field are kept.

**How outcomes are inferred.** The importers search the whole decision for verdict statements
("I would dismiss the appeal", "the application is allowed in part"). They skip the counsel block,
past-tense procedural history ("was dismissed by the Federal Court") and conditionals ("if this
appeal is dismissed"), then take the court's last verdict. When that verdict is on a motion, the
decision is labelled `motion …` and dropped as interlocutory. The same verdict patterns drive the
scrubber, so any sentence the labeller can read a verdict from is removed from the model input.

**What else is scrubbed** (`data.scrub_court_views`, on by default). Decisions often state the
court's view before any "Analysis" heading, for example an Overview saying "For the reasons that
follow, I find the Minister's decision was reasonable". The scrubber removes:

* any paragraph that opens with "For the reasons that follow"
* the court's own findings ("I find / I am not persuaded / in my view / no reviewable error /
  the Board erred / was reasonable")
* post-decision header lines: "delivered from the Bench", dissent and concurrence markers, the
  delivery date

It keeps the parties' submissions ("X submits the judge erred"), findings it attributes to a lower
decision-maker ("the officer concluded…"), issue statements, questions and concessions. On ~2,500
FCA and FC decisions, the removed sentences predict the outcome on their own (TF-IDF macro-F1 0.58,
where chance is 0.5), so they are leakage. They are only ~1.4% of the text, and removing them does
not change the TF-IDF baseline (0.618 before, 0.619 after).

**Choosing what "Positive" means.** The paper never defines it. This config defines it from the
appellant's, accused's or applicant's side (acquitted / appeal allowed / application granted),
which matches the paper's description of Positive cases as ones with "valid alibis" and
"insufficient evidence". Change `labels.map` if your question is different.

**Data sources.** [A2AJ Canadian Case Law](https://huggingface.co/datasets/a2aj/canadian-case-law)
gives bulk, open-access full text for Canadian courts, including SCC, FCA and FC. Check its
upstream licence terms, which include non-commercial restrictions. For a benchmark with
expert-checked labels, ILDC (Malik et al., 2021, the paper's ref. 1) is the standard reference
point. Outcomes inferred from disposition text with regexes are noisy, so hand-check a sample
before you trust your metrics.

## Differences from the paper

| | Paper | Here | Why |
|---|---|---|---|
| Encoder | LegalBERT (512 tokens) | ModernBERT-base/large (8,192 tokens) | Long context, faster attention (RoPE, alternating local/global, unpadding) |
| Long documents | Sliding window | Single pass up to `max_length`; head+tail truncation beyond that | Most judgments fit in 4–8k tokens, so there's no window aggregation to tune. The UI marks any dropped middle section |
| Lower-casing | Yes | **No** | ModernBERT is cased; *R. v.*, *Crown*, *Charter* carry signal |
| Model input | Facts, evidence, arguments, **reasoning, verdict** | Facts, evidence, witnesses, arguments only, with verdict sentences scrubbed | Feeding in the court's reasoning or disposition leaks the label. That is the most common reason these papers report ~95% |
| Split | Random | Stratified, or **grouped** by file number (`data.group_field`) | Related decisions (trial and appeal, companion cases) must not straddle train and test |
| Baselines | None | Majority class + TF-IDF logistic regression in `metrics.json` | A 93% figure can't be interpreted without knowing what a bag of words gets |
| Model selection | Not stated | Best validation **macro-F1**, early stopping | Accuracy flatters the majority class |
| SHAP | Token-level | **Sentence-level** KernelSHAP | Token SHAP on 4k-token documents needs tens of thousands of forward passes to be stable; sentences are what a reviewer reads. IG covers the token level |
| IG | Yes | Yes, on the embedding layer, with convergence delta reported | Lets you see when attributions are unreliable |
| Narrative | "Why the model favoured the verdict" | Built only from IG/SHAP outputs, with explicit caveats | Attributions show what the model relied on. They are not legal reasons |

The paper also reports three different accuracies (≈95% in the abstract, 91–99% in §3E, ≈93% in
§4–5), gives no dataset size or class balance, and cites several works in its literature survey
(e.g. Thomas & Verma 2024, Rao & Kulkarni 2023) that are missing from its reference list. Treat
its numbers as unverified. Don't expect to reproduce them, especially with the leakage removed.

## Hardware and settings

| Setup | Suggested config |
|---|---|
| 24 GB GPU (RTX 4090 / A10) | base, `max_length: 4096`, `batch_size: 4`, `grad_accum: 4`, grad checkpointing (bf16 is picked automatically) |
| 40–80 GB (A100/H100) | base or large, `max_length: 8192`, install `flash-attn` and set `attn_implementation: flash_attention_2` |
| T4 / Colab free | base, `max_length: 2048`, `batch_size: 2`, `grad_accum: 8` (fp16 is picked automatically) |

ModernBERT fine-tuning tends to prefer slightly higher learning rates than BERT. Sweep `3e-5`,
`5e-5` and `8e-5` for base.

Explanations cost more than prediction. IG runs `ig_steps` forward and backward passes. SHAP runs
about `shap_max_evals` forward passes. Both are configurable, and the UI can switch either off.

## Responsible use

This predicts how a text resembles past outcomes. It does not assess the merits of a case. Don't
use it to make or recommend decisions about real parties. If it's used near any operational
process, expect scrutiny of fairness across case types, of drift over time, and of the error
rates behind each prediction, not only the headline accuracy.
