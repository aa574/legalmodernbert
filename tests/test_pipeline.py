"""Offline smoke tests. They use a tiny random ModernBERT, so they check the
plumbing, not model quality.

    pytest -q tests
"""
import os
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from lj.preprocess import assemble_input, head_tail_ids, map_label, scrub_outcome  # noqa: E402


@pytest.fixture(scope="session")
def fixtures(tmp_path_factory):
    import make_fixtures  # tests/ is on sys.path under pytest
    d = tmp_path_factory.mktemp("fx")
    make_fixtures.main(d)
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    cfg["model"].update(name=str(d / "tiny-modernbert"), max_length=128, head_tokens=48)
    cfg["data"].update(path=str(d / "cases.jsonl"), group_field="file_no")
    cfg["train"].update(output_dir=str(d / "out"), epochs=30, batch_size=8, grad_accum=1,
                        learning_rate=2e-3, gradient_checkpointing=False, mixed_precision=False,
                        early_stopping_patience=30)  # a tiny random model plateaus early
    cfg["explain"].update(ig_steps=8, shap_max_evals=40)
    path = d / "config.yaml"
    yaml.safe_dump(cfg, open(path, "w"))
    return d, path


def test_scrub_removes_verdict_sentences():
    text, n = scrub_outcome("The accused testified. The appeal is allowed. A new trial is ordered. Costs follow.")
    assert n == 2 and "allowed" not in text and "testified" in text


def test_reasoning_and_disposition_excluded():
    rec = {"facts": "The car was stopped at night by police.",
           "reasoning": "The search breached s. 8.", "disposition": "Appeal allowed."}
    out = assemble_input(rec, ["facts", "evidence"])
    assert "stopped" in out and "s. 8" not in out and "Appeal" not in out


def test_label_mapping():
    names = ["Negative", "Neutral", "Positive"]
    m = {"acquitted": "Positive", "convicted": "Negative"}
    assert map_label(" Acquitted ", m, names) == 2
    assert map_label("Neutral", m, names) == 1
    assert map_label("something else", m, names) is None


def test_head_tail():
    assert head_tail_ids(list(range(10)), 6, 2) == [0, 1, 6, 7, 8, 9]
    assert head_tail_ids(list(range(4)), 6, 2) == [0, 1, 2, 3]


def test_train_explain_and_api(fixtures):
    d, cfg_path = fixtures
    from lj.train import main as train_main
    report = train_main(["--config", str(cfg_path)])
    assert (d / "out" / "final").exists()
    assert set(report["baselines"]) == {"majority_class", "tfidf_logreg"}
    assert report["test"]["macro_f1"] >= 0.5          # tiny model learns the synthetic task

    from lj.explain import explain
    from lj.model import Predictor
    pred = Predictor(str(d / "out" / "final"), max_length=128, head_tokens=48)
    text = ("It was argued that the alibi was corroborated by two independent witnesses. "
            "The court noted that the DNA sample was mishandled. Several exhibits were filed.")
    exp = explain(pred, text, ig_steps=8, shap_max_evals=40)
    assert exp.ig_words and exp.shap_sentences and exp.narrative
    # SHAP efficiency: base + sum(values) == model probability for the predicted class.
    # SHAP scores texts in padded batches while probs come from one unpadded pass, and
    # padding shifts float results by ~1e-3, hence the tolerance.
    total = exp.shap_base_value + sum(s.score for s in exp.shap_sentences)
    assert abs(total - exp.probs[exp.label]) < 1e-2

    long = text + " " + "Counsel made written submissions. " * 40
    exp2 = explain(pred, long, ig_steps=4, use_shap=False)
    assert exp2.truncated_tokens > 0 and any(w.start is None for w in exp2.ig_words)

    os.environ["MODEL_DIR"] = str(d / "out" / "final")
    os.environ["LJ_CONFIG"] = str(cfg_path)
    from fastapi.testclient import TestClient
    from api.app import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/predict", json={"text": text})
    assert r.status_code == 200 and r.json()["label"] in pred.labels
    assert c.post("/explain", json={"text": text, "shap": False}).status_code == 200
    assert c.post("/predict", json={"text": "short"}).status_code == 422
    assert c.get("/").status_code == 200


# ---------------------------------------------------------------- outcomes ---
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.mark.parametrize("closing, expected", [
    ("For these reasons, I would dismiss the appeal with costs.", "appeal dismissed"),
    ("The appeal will be dismissed with costs.", "appeal dismissed"),
    ("I would therefore allow the appeal, set aside the judgment and remit the matter.", "appeal allowed"),
    ("I would allow the application for judicial review, without costs.", "application granted"),
    ("I would dismiss the application for judicial review with costs here and below.", "application dismissed"),
    ("This being said, I propose to allow the appeals in part, each party bearing its costs.", "partly allowed"),
    # final ruling is on a motion -> interlocutory, dropped at training time
    ("Accordingly, we will grant the motion to dismiss the appeal for mootness.", "motion allowed"),
])
def test_infer_outcome(closing, expected):
    from ingest_pdfs import infer_outcome
    facts = ("The appellant applied for benefits. The application was dismissed by the Federal Court. "
             "If this appeal is dismissed, the appellant says she will be left without a remedy. ")
    assert infer_outcome({"facts": facts + closing}) == expected


def test_lower_court_history_is_not_the_verdict():
    from ingest_pdfs import infer_outcome
    assert infer_outcome({"facts": "Justice Woods dismissed the appeal. The appeal was dismissed by the "
                                   "Tax Court. Several exhibits were filed."}) is None


def test_scrub_catches_what_the_labeller_reads():
    for s in ["The appeal will be dismissed with costs.", "I would consequently dismiss this appeal.",
              "We propose to allow the application in part.", "Order: the appeal is allowed."]:
        assert scrub_outcome(f"The facts are agreed. {s} Costs follow.")[1] == 1, s
    # paragraph breaks and section headers survive scrubbing
    text, _ = scrub_outcome("Facts:\nThe car was stopped.\n\nEvidence:\nI would allow the appeal. A knife was found.")
    assert text == "Facts:\nThe car was stopped.\n\nEvidence:\nA knife was found."


def test_scrub_court_views_keeps_arguments():
    text = ("Rebel News submits that the Federal Court erred in refusing its affidavit evidence.\n"
            "For the reasons that follow, I find that the Minister followed a fair process. Accordingly, "
            "I would dismiss the appeal.\n"
            "The officer concluded that there were reasonable grounds to believe the claim. "
            "In my view, the officer made no reviewable error. The Board erred in law. "
            "Did the Minister commit a reviewable error? Counsel conceded that the Board erred.")
    out, n = scrub_outcome(text)
    assert "submits that the Federal Court erred" in out          # party's argument kept
    assert "fair process" not in out and "dismiss" not in out      # overview conclusion paragraph gone
    assert "reasonable grounds" in out                              # lower decision-maker's finding kept
    assert "In my view" not in out and "The Board erred in law" not in out
    assert "Did the Minister" in out and "conceded" in out          # questions / concessions kept
    assert scrub_outcome(text, court_views=False)[0].count("In my view") == 1


def test_post_decision_header_lines_removed():
    hdr = ("CORAM: LOCKE J.A.\nBIRINGER J.A.\nHeard at Toronto, Ontario, on September 10, 2026.\n"
           "Judgment delivered from the Bench at Ottawa, Ontario, on September 10, 2026.\n"
           "PUBLIC REASONS FOR JUDGMENT BY:\nBIRINGER J.A.\nPUBLIC DISSENTING REASONS BY:\nLOCKE J.A.\n"
           "(Delivered Orally from the Bench and Subsequently Edited)\n"
           "The Crown appeals a decision of the Tax Court.")
    out, _ = scrub_outcome(hdr)
    assert "Heard at Toronto" in out and "CORAM" in out and "The Crown appeals" in out
    assert "Bench" not in out and "DISSENTING" not in out and "REASONS FOR JUDGMENT" not in out
