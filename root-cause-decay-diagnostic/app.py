"""
Root Cause Identifier - FastAPI service (port 9201)
===================================================
Run:   uv run python app.py            (or: uv run uvicorn app:app --port 9201)
Docs:  http://127.0.0.1:9201/docs

The model explains WHY a learner answered an item INCORRECTLY:
    cognitive_fatigue | linguistic_misunderstanding |
    normal_performance_variation | structural_prerequisite_failure

Two ways to call it
    POST /predict               you send the already-engineered features
    POST /predict-from-history  you send the raw event log (recommended);
                                the service computes every feature itself, with
                                exactly the code used to build the training data.
"""
from __future__ import annotations

import math
import statistics
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import softmax

PORT = 9201
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "root-cause-identifier-model.pkl"

NAN = float("nan")
SESSION_GAP_S = 30 * 60
SKILLS = ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08"]
DIRECT_PREREQ = {
    "S01": [], "S02": ["S01"], "S03": ["S01", "S02"], "S04": ["S03"],
    "S05": ["S03", "S04"], "S06": ["S01"], "S07": ["S02", "S03"], "S08": ["S02"],
}


def _ancestors(skill: str) -> set[str]:
    out: set[str] = set()
    for p in DIRECT_PREREQ[skill]:
        out.add(p)
        out |= _ancestors(p)
    return out


ANCESTORS = {s: sorted(_ancestors(s)) for s in SKILLS}

ACTIONS = {
    "cognitive_fatigue": "Suggest a short break or switch to a low-load review activity; shorten the session.",
    "structural_prerequisite_failure": "Route the learner to remedial practice on the weakest prerequisite skill before continuing.",
    "linguistic_misunderstanding": "Offer a glossary/plain-language rewording or a symbolic version of the same item.",
    "normal_performance_variation": "No intervention needed; continue the normal progression.",
}


# --------------------------------------------------------------------------
# Feature builder - IDENTICAL to build_features() in
# data/root-cause-identifier-synthetic-dataset-generator.py (checked by
# model/root-cause-identifier-test.py).  Do not change one without the other.
# --------------------------------------------------------------------------
def build_features(history: list[dict], cur: dict) -> dict:
    f: dict = {}
    n = len(history)
    err = [0 if h["correct"] else 1 for h in history]
    t = cur["t"]
    skill = cur["skill_id"]

    f["total_prior_attempts"] = n
    hist_err = sum(err) / n if n else NAN
    rec = err[-10:]
    recent = sum(rec) / len(rec) if rec else NAN
    f["historical_error_rate"] = hist_err
    f["recent_error_rate_10"] = recent
    f["error_rate_change"] = recent - hist_err if n else NAN

    same = [0 if h["correct"] else 1 for h in history if h["skill_id"] == skill][-5:]
    f["same_skill_error_rate"] = sum(same) / len(same) if same else NAN
    f["same_skill_window_n"] = len(same)

    anc = set(ANCESTORS[skill])
    pre = [0 if h["correct"] else 1 for h in history if h["skill_id"] in anc][-10:]
    f["prereq_error_rate"] = sum(pre) / len(pre) if pre else NAN
    f["prereq_window_n"] = len(pre)

    worst = NAN
    for a in sorted(anc):
        ea = [0 if h["correct"] else 1 for h in history if h["skill_id"] == a][-5:]
        if len(ea) >= 2:
            r = sum(ea) / len(ea)
            worst = r if math.isnan(worst) else max(worst, r)
    f["prereq_worst_skill_error_rate"] = worst

    w = [e for h, e in zip(history, err) if h["is_word_problem"]]
    s = [e for h, e in zip(history, err) if not h["is_word_problem"]]
    f["word_vs_symbolic_gap"] = (sum(w) / len(w) - sum(s) / len(s)) if len(w) >= 3 and len(s) >= 3 else NAN

    last_same = None
    for h in reversed(history):
        if h["skill_id"] == skill:
            last_same = h["t"]
            break
    f["days_since_skill_last_practiced"] = (t - last_same).total_seconds() / 86400 if last_same else NAN
    f["question_attempt_number"] = 1 + sum(1 for h in history if h["item_id"] == cur["item_id"])

    last20 = [h["response_time_ms"] for h in history[-20:]]
    f["rt_ratio_to_own_median"] = cur["response_time_ms"] / statistics.median(last20) if len(last20) >= 3 else NAN
    f["minutes_since_previous_item"] = (t - history[-1]["t"]).total_seconds() / 60 if n else NAN

    sess: list[dict] = []
    prev_t = t
    for h in reversed(history):
        if (prev_t - h["t"]).total_seconds() > SESSION_GAP_S:
            break
        sess.append(h)
        prev_t = h["t"]
    sess.reverse()
    f["session_item_index"] = len(sess) + 1
    f["session_minutes_elapsed"] = (t - sess[0]["t"]).total_seconds() / 60 if sess else 0.0
    s_err = [0 if h["correct"] else 1 for h in sess]
    f["session_error_rate"] = sum(s_err) / len(s_err) if s_err else NAN
    if len(sess) >= 8:
        first_rt = statistics.median(h["response_time_ms"] for h in sess[:4])
        last_rt = statistics.median(h["response_time_ms"] for h in sess[-4:])
        f["rt_drift_in_session"] = last_rt / first_rt
        f["session_error_drift"] = sum(s_err[-4:]) / 4 - sum(s_err[:4]) / 4
    else:
        f["rt_drift_in_session"] = NAN
        f["session_error_drift"] = NAN

    f["interaction_hour"] = t.hour
    f["item_error_rate"] = cur["item_error_rate"]
    f["is_word_problem"] = int(cur["is_word_problem"])
    f["question_word_count"] = cur["question_word_count"]
    f["response_time_ms"] = cur["response_time_ms"]
    f["time_to_first_action_ms"] = cur["time_to_first_action_ms"]
    f["reading_ms_per_word"] = cur["time_to_first_action_ms"] / max(cur["question_word_count"], 1)
    f["hints_used"] = cur["hints_used"] if cur["hints_used"] is not None else NAN
    f["glossary_lookups"] = cur["glossary_lookups"] if cur["glossary_lookups"] is not None else NAN
    f["answer_changes"] = cur["answer_changes"] if cur["answer_changes"] is not None else NAN
    return {k: (round(v, 6) if isinstance(v, float) and not math.isnan(v) else v) for k, v in f.items()}


# --------------------------------------------------------------------------
# Request schemas
# --------------------------------------------------------------------------
Rate = Annotated[float, Field(ge=0, le=1)]
OptRate = Annotated[float | None, Field(default=None, ge=0, le=1)]
SkillId = Literal["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08"]


class FeatureInput(BaseModel):
    """Engineered features of ONE incorrect response. null = not available (never fake a 0)."""
    model_config = ConfigDict(extra="forbid")

    skill_id: SkillId
    # item metadata + current-response telemetry
    item_error_rate: Rate
    is_word_problem: Annotated[int, Field(ge=0, le=1)]
    question_word_count: Annotated[int, Field(ge=1, le=500)]
    response_time_ms: Annotated[float, Field(gt=0, le=3_600_000)]
    time_to_first_action_ms: Annotated[float, Field(ge=0, le=3_600_000)]
    reading_ms_per_word: Annotated[float, Field(ge=0)]
    hints_used: Annotated[int | None, Field(default=None, ge=0, le=100)]
    glossary_lookups: Annotated[int | None, Field(default=None, ge=0, le=100)]
    answer_changes: Annotated[int | None, Field(default=None, ge=0, le=100)]
    # history (strictly earlier responses of this learner)
    question_attempt_number: Annotated[int, Field(ge=1)]
    total_prior_attempts: Annotated[int, Field(ge=0)]
    historical_error_rate: OptRate
    recent_error_rate_10: OptRate
    error_rate_change: Annotated[float | None, Field(default=None, ge=-1, le=1)]
    same_skill_error_rate: OptRate
    same_skill_window_n: Annotated[int, Field(ge=0, le=5)]
    prereq_error_rate: OptRate
    prereq_window_n: Annotated[int, Field(ge=0, le=10)]
    prereq_worst_skill_error_rate: OptRate
    word_vs_symbolic_gap: Annotated[float | None, Field(default=None, ge=-1, le=1)]
    days_since_skill_last_practiced: Annotated[float | None, Field(default=None, ge=0)]
    rt_ratio_to_own_median: Annotated[float | None, Field(default=None, ge=0)]
    # session / time
    minutes_since_previous_item: Annotated[float | None, Field(default=None, ge=0)]
    session_item_index: Annotated[int, Field(ge=1)]
    session_minutes_elapsed: Annotated[float, Field(ge=0)]
    session_error_rate: OptRate
    rt_drift_in_session: Annotated[float | None, Field(default=None, ge=0)]
    session_error_drift: Annotated[float | None, Field(default=None, ge=-1, le=1)]
    interaction_hour: Annotated[int, Field(ge=0, le=23)]


class HistoryEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp: datetime
    item_id: str
    skill_id: SkillId
    correct: bool
    response_time_ms: Annotated[float, Field(gt=0, le=3_600_000)]
    is_word_problem: bool


class HistoryRequest(BaseModel):
    """The response to diagnose (must be incorrect) + the learner's earlier responses."""
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime = Field(description="Submit time of the incorrect response, learner-local wall clock.")
    item_id: str
    skill_id: SkillId
    correct: bool = False
    is_word_problem: bool
    question_word_count: Annotated[int, Field(ge=1, le=500)]
    item_error_rate: Rate = Field(description="Share of earlier responses by all learners to this item that were wrong (smoothed).")
    response_time_ms: Annotated[float, Field(gt=0, le=3_600_000)]
    time_to_first_action_ms: Annotated[float, Field(ge=0, le=3_600_000)]
    hints_used: Annotated[int | None, Field(default=None, ge=0, le=100)]
    glossary_lookups: Annotated[int | None, Field(default=None, ge=0, le=100)]
    answer_changes: Annotated[int | None, Field(default=None, ge=0, le=100)]
    history: Annotated[list[HistoryEvent], Field(max_length=2000)] = []

    @model_validator(mode="after")
    def _checks(self):
        if self.correct:
            raise ValueError("Root cause is only defined for INCORRECT responses (correct must be false).")
        if self.time_to_first_action_ms > self.response_time_ms:
            raise ValueError("time_to_first_action_ms cannot exceed response_time_ms.")
        return self


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model bundle not found: {MODEL_PATH}. Run model/root-cause-identifier-train.py first.")
    bundle = joblib.load(MODEL_PATH)          # pickle: only load files you trained yourself
    if len(bundle["class_names"]) != len(bundle["model"].classes_):
        raise ValueError("class_names do not match the model.")
    app.state.bundle = bundle
    yield


app = FastAPI(
    title="Root Cause Identifier API",
    description="Explains why a learner answered incorrectly (fatigue, prerequisite gap, language, normal variation). "
                "Decision support only - trained on SIMULATED data, validate on real learners before relying on it.",
    version="2.0.0",
    lifespan=lifespan,
)


def _bundle(request: Request) -> dict:
    b = getattr(request.app.state, "bundle", None)
    if b is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return b


def _predict(bundle: dict, feats: dict, skill_id: str) -> dict:
    row = {c: (NAN if feats.get(c) is None else float(feats[c])) for c in bundle["numeric_features"]}
    for s in bundle["skills"]:
        row[f"skill_{s}"] = 1.0 if s == skill_id else 0.0
    frame = pd.DataFrame([row], columns=bundle["model_columns"])
    margins = bundle["model"].predict(frame, output_margin=True)
    proba = softmax(margins / bundle["temperature"], axis=1)[0]
    names = bundle["class_names"]
    probs = {names[int(c)]: float(p) for c, p in zip(bundle["model"].classes_, proba)}
    top = max(probs, key=probs.get)
    confident = probs[top] >= bundle["confidence_threshold"]
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    notes = []
    if feats.get("total_prior_attempts", 0) is not None and feats.get("total_prior_attempts", 0) < 10:
        notes.append("Fewer than 10 earlier responses: history-based features are unreliable (cold start).")
    if feats.get("hints_used") is None:
        notes.append("Telemetry (hints / glossary / answer changes) missing for this response.")
    return {
        "root_cause": top,
        "confidence": probs[top],
        "confident": confident,
        "probabilities": probs,
        "second_most_likely": ranked[1][0],
        "recommended_action": ACTIONS[top] if confident else
        f"Evidence is ambiguous (top probability below {bundle['confidence_threshold']}); collect more responses before acting. "
        f"If a decision is required, the leading hypothesis is: {ACTIONS[top]}",
        "notes": notes,
    }


@app.get("/")
def root() -> dict:
    return {"service": "Root Cause Identifier", "port": PORT, "docs": "/docs",
            "endpoints": ["GET /health", "GET /model-info", "POST /predict", "POST /predict-from-history"]}


@app.get("/health")
def health(request: Request) -> dict:
    b = _bundle(request)
    return {"status": "ok", "model_type": type(b["model"]).__name__, "classes": b["class_names"]}


@app.get("/model-info")
def model_info(request: Request) -> dict:
    b = _bundle(request)
    return {
        "classes": b["class_names"], "features": b["model_columns"], "confidence_threshold": b["confidence_threshold"],
        "temperature": b["temperature"], "test_metrics": b["test_metrics"], "stress_test_macro_f1": b["stress_test_macro_f1"],
        "trained_on": b["trained_on"], "library_versions": b["versions"],
        "warning": "Metrics come from SIMULATED learners; they are not real-world accuracy.",
    }


@app.post("/predict")
def predict(payload: FeatureInput, request: Request) -> dict:
    """Root cause from already-engineered features (see README for the exact formulas)."""
    feats = payload.model_dump()
    return _predict(_bundle(request), feats, payload.skill_id)


@app.post("/predict-from-history")
def predict_from_history(payload: HistoryRequest, request: Request) -> dict:
    """Root cause from the raw event log. Features are computed server-side from strictly earlier events."""
    now = payload.timestamp.replace(tzinfo=None)
    history = []
    for h in payload.history:
        ts = h.timestamp.replace(tzinfo=None)
        if ts >= now:
            raise HTTPException(status_code=422, detail="history must contain only events strictly earlier than the current response (leakage guard).")
        history.append(dict(t=ts, item_id=h.item_id, skill_id=h.skill_id, correct=h.correct,
                            response_time_ms=h.response_time_ms, is_word_problem=h.is_word_problem))
    history.sort(key=lambda e: e["t"])
    cur = dict(t=now, item_id=payload.item_id, skill_id=payload.skill_id, is_word_problem=payload.is_word_problem,
               question_word_count=payload.question_word_count, item_error_rate=payload.item_error_rate,
               response_time_ms=payload.response_time_ms, time_to_first_action_ms=payload.time_to_first_action_ms,
               hints_used=payload.hints_used, glossary_lookups=payload.glossary_lookups, answer_changes=payload.answer_changes)
    feats = build_features(history, cur)
    out = _predict(_bundle(request), feats, payload.skill_id)
    out["computed_features"] = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in feats.items()}
    return out


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT)
