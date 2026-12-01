"""FastAPI service: prediction + explanations + a small web UI.

    MODEL_DIR=outputs/modernbert-legal/final uvicorn api.app:app --port 8000
"""
from __future__ import annotations

import os
import sys
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lj import load_config  # noqa: E402
from lj.explain import explain  # noqa: E402
from lj.model import Predictor  # noqa: E402
from lj.preprocess import assemble_input  # noqa: E402

CONFIG = load_config(os.environ.get("LJ_CONFIG", ROOT / "config.yaml"))
MAX_CHARS = 200_000

app = FastAPI(title="Explainable judgment prediction (ModernBERT)", version="1.0")


@lru_cache(maxsize=1)
def predictor() -> Predictor:
    model_dir = os.environ.get("MODEL_DIR", str(ROOT / CONFIG["train"]["output_dir"] / "final"))
    if not Path(model_dir).exists():
        raise HTTPException(503, f"No trained model at {model_dir}. Train first or set MODEL_DIR.")
    m = CONFIG["model"]
    return Predictor(model_dir, max_length=m["max_length"], head_tokens=m["head_tokens"])


def prepare(text: str) -> str:
    """Build the model input exactly as training does: section header, cleaning,
    and verdict-sentence scrubbing. Pasted text is treated as the facts section."""
    return assemble_input({"facts": text}, ["facts"], CONFIG["data"].get("scrub_outcome_phrases", True),
                          CONFIG["data"].get("scrub_court_views", True))


class CaseIn(BaseModel):
    text: str = Field(..., min_length=20, max_length=MAX_CHARS)


class ExplainIn(CaseIn):
    shap: bool = True
    ig: bool = True


@app.get("/health")
def health():
    p = predictor()
    return {"status": "ok", "labels": p.labels, "device": p.device, "max_length": p.max_length}


@app.post("/predict")
def predict(case: CaseIn):
    t0 = time.perf_counter()
    r = predictor().predict(prepare(case.text))
    return {"label": r.label, "probs": r.probs, "n_tokens": r.n_tokens,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.post("/explain")
def explain_case(case: ExplainIn):
    if not (case.shap or case.ig):
        raise HTTPException(422, "enable at least one of shap / ig")
    t0 = time.perf_counter()
    e = CONFIG["explain"]
    exp = explain(predictor(), prepare(case.text), ig_steps=e["ig_steps"],
                  shap_max_evals=e["shap_max_evals"], top_k=e["top_k"],
                  use_shap=case.shap, use_ig=case.ig)
    return {**exp.to_dict(), "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")
