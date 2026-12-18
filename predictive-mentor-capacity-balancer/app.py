"""
Predictive Mentor Capacity Balancer - FastAPI service (port 9221)

Run:   uv run python app.py            (or: uv run uvicorn app:app --host 0.0.0.0 --port 9221)
Docs:  http://127.0.0.1:9221/docs

Endpoints
  GET  /               service description
  GET  /health         model + roster status
  GET  /features       every model feature: where it comes from and how it is calculated
  POST /predict-risk   student feature rows -> calibrated risk, flag, warning signs
  POST /allocate-mentors  score students, then match flagged students to mentors within capacity
  POST /forecast-demand   expected at-risk students by course end and mentors needed
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

PORT = 9221
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "predictive-mentor-capacity-balancer-model.pkl"
RECOMMENDER_PATH = ROOT / "model" / "predictive-mentor-capacity-balancer-recommender.py"
DEMO_ROSTER = ROOT / "data" / "predictive-mentor-capacity-balancer-mentor-dataset.csv"
MAX_ROWS = 50_000


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if not MODEL_PATH.is_file():
    raise RuntimeError(f"Model not found: {MODEL_PATH}. Run model/predictive-mentor-capacity-balancer-train.py first.")

rec = _load_module(RECOMMENDER_PATH, "mcb_recommender")
BUNDLE = joblib.load(MODEL_PATH)
FEATURES: list[str] = BUNDLE["features"]
THRESHOLD: float = round(float(BUNDLE["threshold"]), 4)

app = FastAPI(
    title="Predictive Mentor Capacity Balancer",
    version="2.0.0",
    description="Calibrated student-risk scoring and capacity-constrained mentor allocation.",
)


# --------------------------------------------------------------------------
# request models. Feature columns are free-form numeric fields (see GET /features);
# they are validated against bounds by the recommender and answered with HTTP 422.
# --------------------------------------------------------------------------
class StudentRow(BaseModel):
    model_config = ConfigDict(extra="allow")
    student_id: str | int
    course_code: str | None = Field(default=None, description="module code used for specialist matching")


class MentorRow(BaseModel):
    model_config = ConfigDict(extra="allow")
    mentor_id: str
    specialization: str
    max_student_capacity: int = Field(ge=0)
    secondary_specialization: str | None = ""
    experience_years: float | None = 0
    current_assigned_students: int | None = 0
    weekly_mentoring_hours: float | None = None
    department: str | None = ""


class ScoreRequest(BaseModel):
    students: list[StudentRow] = Field(min_length=1)
    threshold: float | None = Field(default=None, ge=0, le=1, description="override the trained alert threshold")


class AllocationRequest(ScoreRequest):
    mentors: list[MentorRow] | None = Field(default=None, description="omit to use the sample roster in data/")
    max_students: int | None = Field(default=None, ge=1)


def _students_frame(students: list[StudentRow]) -> pd.DataFrame:
    if len(students) > MAX_ROWS:
        raise HTTPException(413, f"at most {MAX_ROWS} students per request")
    return pd.DataFrame([s.model_dump() for s in students])


def _mentors_frame(mentors: list[MentorRow] | None) -> pd.DataFrame:
    if mentors:
        return pd.DataFrame([m.model_dump() for m in mentors])
    if DEMO_ROSTER.is_file():
        return pd.read_csv(DEMO_ROSTER).fillna({"secondary_specialization": ""})
    raise HTTPException(422, "no mentors supplied and no sample roster available")


def _clean(obj):
    """Make numpy / NaN values JSON safe."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(obj) or math.isinf(obj) else float(obj)
    return obj


def _score(frame: pd.DataFrame, threshold: float | None) -> pd.DataFrame:
    try:
        scores = rec.score_students(BUNDLE, frame, threshold)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    out = frame[["student_id"]].copy()
    out["student_id"] = out["student_id"].astype(str)
    out["course_code"] = frame["course_code"].fillna("") if "course_code" in frame else ""
    return pd.concat([out, scores], axis=1)


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------
@app.get("/")
def root():
    return {"service": "Predictive Mentor Capacity Balancer", "port": PORT, "docs": "/docs",
            "target": "probability that a currently enrolled student fails or withdraws by course end",
            "alert_threshold": THRESHOLD, "algorithm": BUNDLE["algorithm"]}


@app.get("/health")
def health():
    return {"status": "ok", "model": BUNDLE["algorithm"], "features": len(FEATURES),
            "trained_on": BUNDLE["trained_on"], "test_metrics": BUNDLE["test_metrics"],
            "sample_roster_available": DEMO_ROSTER.is_file(), "notes": BUNDLE["notes"]}


@app.get("/features")
def features():
    return {"count": len(FEATURES),
            "features": [{"name": f, **BUNDLE["feature_catalog"][f],
                          "may_be_missing": f in rec.NULLABLE_FEATURES} for f in FEATURES]}


@app.post("/predict-risk")
def predict_risk(request: ScoreRequest):
    frame = _students_frame(request.students)
    scored = _score(frame, request.threshold)
    scored["risk_flags"] = [rec.risk_flags(row) for _, row in frame.iterrows()]
    return _clean({"threshold": request.threshold if request.threshold is not None else THRESHOLD,
                   "students": scored.to_dict(orient="records")})


@app.post("/allocate-mentors")
def allocate_mentors(request: AllocationRequest):
    frame = _students_frame(request.students)
    scored = _score(frame, request.threshold)
    thr = request.threshold if request.threshold is not None else THRESHOLD
    try:
        result = rec.allocate_mentors(scored, _mentors_frame(request.mentors), thr, request.max_students)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _clean({"threshold": thr, "summary": result["summary"],
                   "assignments": result["assignments"].to_dict(orient="records"),
                   "mentor_load": result["mentor_load"][result["mentor_load"]["newly_assigned"] > 0]
                   .to_dict(orient="records")})


@app.post("/forecast-demand")
def forecast_demand(request: ScoreRequest | AllocationRequest):
    frame = _students_frame(request.students)
    scored = _score(frame, request.threshold)
    thr = request.threshold if request.threshold is not None else THRESHOLD
    mentors = getattr(request, "mentors", None)
    try:
        outlook = rec.demand_outlook(scored["risk_probability"].to_numpy(), thr, _mentors_frame(mentors))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _clean({"threshold": thr, **outlook,
                   "assumption": "re-score weekly; the probability already looks ahead to the end of the course"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
