"""
app.py — Student Motivation & Engagement Scoring API (FastAPI, port 9201)
=========================================================================
Endpoints
  GET  /                          health + model metadata
  GET  /model/info                metrics, thresholds, feature list
  GET  /features                  how every model input is measured/calculated
  GET  /students/{enrollment_id}  profile for a historical OULAD snapshot
  POST /predict                   real-time scoring from aggregated LMS counts
  POST /predict/from-events       real-time scoring from raw LMS click/submission logs

Both POST routes run through the same feature code used to build the training
data (data/...-preprocessing.py), so there is no train/serve skew.

Run:  uvicorn app:app --host 0.0.0.0 --port 9201     (or: python app.py)
"""

from __future__ import annotations

import importlib.util
import math
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

PORT = 9201
ROOT = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


prep = _load(ROOT / "data" / "motivation-and-engagement-scoring-dataset-preprocessing.py", "mes_preprocessing")
trainer = _load(ROOT / "model" / "motivation-and-engagement-scoring-train.py", "mes_train")
MODEL_PATH = trainer.MODEL_PATH
DATASET_PATH = prep.DATASET_PATH

STATE: dict = {"bundle": None, "dataset": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if MODEL_PATH.exists():
        STATE["bundle"] = joblib.load(MODEL_PATH)
        print(f"Loaded model bundle: {STATE['bundle']['model_name']}")
    else:
        print(f"WARNING: model not found at {MODEL_PATH}; run the training script first.")
    if DATASET_PATH.exists():
        STATE["dataset"] = pd.read_csv(DATASET_PATH)
        print(f"Loaded {len(STATE['dataset']):,} historical snapshots for /students lookups.")
    yield


app = FastAPI(
    title="Student Motivation & Engagement Scoring API",
    description="28-day course-withdrawal early warning + transparent engagement scoring, "
                "built only from measurable LMS/SIS signals.",
    version="2.0.0",
    lifespan=lifespan,
)


# -----------------------------------------------------------------------------
# SCHEMAS
# -----------------------------------------------------------------------------
class CourseContext(BaseModel):
    snapshot_day: int = Field(..., ge=0, description="Days since official course start (today)")
    module_presentation_length: int = Field(..., gt=0, le=400, description="Course length in days (timetable)")
    date_registration: int = Field(..., le=400, description="Registration day relative to course start (e.g. -30)")
    num_of_prev_attempts: int = Field(0, ge=0, le=10)
    studied_credits: int = Field(60, ge=0, le=700)
    cohort_median_clicks_14d: Optional[float] = Field(
        None, ge=0, description="Median clicks in the last 14 days of currently enrolled classmates. "
                                "If omitted, a training reference for the nearest snapshot day is used.")

    @model_validator(mode="after")
    def _check_ctx(self):
        if self.snapshot_day > self.module_presentation_length:
            raise ValueError("snapshot_day cannot exceed module_presentation_length")
        if self.date_registration > self.snapshot_day:
            raise ValueError("student was not registered yet on snapshot_day")
        return self


class AggregatedFeatures(CourseContext):
    clicks_before_start: int = Field(0, ge=0)
    clicks_last_14d: int = Field(..., ge=0)
    clicks_prev_14d: int = Field(..., ge=0)
    active_days_last_14d: int = Field(..., ge=0, le=14)
    active_days_prev_14d: int = Field(..., ge=0, le=14)
    distinct_resources_last_14d: int = Field(..., ge=0)
    active_days_since_start: int = Field(..., ge=0)
    weeks_active_last_4: int = Field(..., ge=0, le=4)
    days_since_last_activity: int = Field(..., ge=0)
    longest_inactive_streak: int = Field(..., ge=0)
    forum_clicks_28d: int = Field(0, ge=0)
    quiz_clicks_28d: int = Field(0, ge=0)
    assessments_due: int = Field(..., ge=0)
    assessments_submitted_due: int = Field(..., ge=0)
    late_submissions: int = Field(0, ge=0)
    mean_submission_lead_days: Optional[float] = Field(None, description="mean(deadline - submitted day)")
    days_to_next_deadline: Optional[float] = Field(None, ge=0)
    next_deadline_weight: Optional[float] = Field(None, ge=0, le=100)
    graded_assessments: int = Field(0, ge=0)
    avg_graded_score: Optional[float] = Field(None, ge=0, le=100)

    @model_validator(mode="after")
    def _check_consistency(self):
        errs = []
        if self.assessments_submitted_due > self.assessments_due:
            errs.append("assessments_submitted_due > assessments_due")
        if (self.clicks_last_14d == 0) != (self.active_days_last_14d == 0):
            errs.append("clicks_last_14d and active_days_last_14d must both be zero or both positive")
        if (self.clicks_prev_14d == 0) != (self.active_days_prev_14d == 0):
            errs.append("clicks_prev_14d and active_days_prev_14d must both be zero or both positive")
        if self.active_days_last_14d > 0 and self.days_since_last_activity > 13:
            errs.append("days_since_last_activity must be <= 13 when active in the last 14 days")
        if self.active_days_since_start > self.snapshot_day + 1:
            errs.append("active_days_since_start > snapshot_day + 1")
        if self.forum_clicks_28d + self.quiz_clicks_28d > self.clicks_last_14d + self.clicks_prev_14d:
            errs.append("forum + quiz clicks exceed total clicks in last 28 days")
        if self.avg_graded_score is not None and self.graded_assessments == 0:
            errs.append("avg_graded_score given but graded_assessments == 0")
        if self.longest_inactive_streak > self.snapshot_day + 1:
            errs.append("longest_inactive_streak > snapshot_day + 1")
        if errs:
            raise ValueError("; ".join(errs))
        return self


class ClickEvent(BaseModel):
    date: int = Field(..., description="Day relative to course start")
    id_site: int = Field(..., description="LMS resource id")
    clicks: int = Field(..., ge=1)
    activity_type: str = Field("resource", description="e.g. resource, oucontent, forumng, quiz")


class ScheduledAssessment(BaseModel):
    id_assessment: int
    deadline: int
    weight: float = Field(0, ge=0, le=100)


class Submission(BaseModel):
    id_assessment: int
    date_submitted: int
    is_banked: bool = False
    score: Optional[float] = Field(None, ge=0, le=100)


class EventPayload(CourseContext):
    events: list[ClickEvent] = Field(default_factory=list)
    assessments: list[ScheduledAssessment] = Field(default_factory=list, description="Non-exam schedule")
    submissions: list[Submission] = Field(default_factory=list)


class PredictionResponse(BaseModel):
    withdrawal_risk_28d: float
    risk_tier: str
    overall_engagement_score: float
    engagement_level: str
    sub_scores: dict
    trend_direction: str
    warning_reasons: list[str]
    advisor_action: str
    features: dict
    model: str


class StudentProfileResponse(PredictionResponse):
    enrollment_id: str
    snapshot_day: int
    available_snapshot_days: list[int]
    actual_withdrew_within_28d: int


# -----------------------------------------------------------------------------
# CORE SCORING
# -----------------------------------------------------------------------------
def _bundle() -> dict:
    if STATE["bundle"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run the training script first.")
    return STATE["bundle"]


def _cohort_median(ctx: CourseContext, bundle: dict) -> float:
    if ctx.cohort_median_clicks_14d is not None:
        return float(ctx.cohort_median_clicks_14d)
    ref = bundle["cohort_median_reference"]
    nearest = min(ref, key=lambda d: abs(d - ctx.snapshot_day))
    return float(ref[nearest])


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if math.isnan(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    return v


def score_feature_row(row: dict, bundle: dict) -> dict:
    X = pd.DataFrame([{f: row[f] for f in bundle["features"]}]).astype(float)
    prob = float(bundle["model"].predict_proba(X)[0, 1])
    feats = {f: _clean(row[f]) for f in bundle["features"]}
    feats_nan = {k: (float("nan") if v is None else v) for k, v in feats.items()}
    profile = trainer.engagement_profile(feats_nan, bundle["engagement_reference"])
    reasons, action = trainer.advisor_guidance(feats_nan)
    return {
        "withdrawal_risk_28d": round(prob, 4),
        "risk_tier": trainer.risk_tier(prob, bundle["thresholds"]),
        "overall_engagement_score": profile["overall_engagement_score"],
        "engagement_level": profile["engagement_level"],
        "sub_scores": profile["sub_scores"],
        "trend_direction": profile["trend_direction"],
        "warning_reasons": reasons,
        "advisor_action": action,
        "features": feats,
        "model": bundle["model_name"],
    }


def features_from_aggregates(body: AggregatedFeatures, bundle: dict) -> dict:
    d = body.model_dump()
    d["cohort_median_clicks_14d"] = _cohort_median(body, bundle)
    for k in ("mean_submission_lead_days", "days_to_next_deadline", "next_deadline_weight", "avg_graded_score"):
        if d[k] is None:
            d[k] = np.nan
    row = prep.add_derived_features(pd.DataFrame([d])).iloc[0].to_dict()
    return row


def features_from_events(body: EventPayload, bundle: dict) -> dict:
    T = body.snapshot_day
    enr = pd.DataFrame([{
        "eid": 0, "enrollment_id": "LIVE", "id_student": 0, "code_module": "LIVE", "code_presentation": "LIVE",
        "date_registration": float(body.date_registration), "date_unregistration": np.nan,
        "module_presentation_length": body.module_presentation_length,
        "num_of_prev_attempts": body.num_of_prev_attempts, "studied_credits": body.studied_credits,
    }])
    ev = pd.DataFrame([e.model_dump() for e in body.events],
                      columns=["date", "id_site", "clicks", "activity_type"])
    vle = pd.DataFrame({
        "eid": np.zeros(len(ev), dtype=np.int32),
        "date": ev["date"].astype(np.int32).to_numpy(),
        "id_site": ev["id_site"].astype(np.int32).to_numpy(),
        "clicks": ev["clicks"].astype(np.int32).to_numpy(),
        "is_forum": ev["activity_type"].isin(prep.FORUM_TYPES).to_numpy(),
        "is_quiz": ev["activity_type"].isin(prep.QUIZ_TYPES).to_numpy(),
    })
    assess = pd.DataFrame([a.model_dump() for a in body.assessments],
                          columns=["id_assessment", "deadline", "weight"]).astype(float)
    assess["code_module"], assess["code_presentation"] = "LIVE", "LIVE"
    subs = pd.DataFrame([s.model_dump() for s in body.submissions],
                        columns=["id_assessment", "date_submitted", "is_banked", "score"])
    subs["eid"] = 0
    subs["date_submitted"] = subs["date_submitted"].astype(float)
    subs["score"] = subs["score"].astype(float)
    subs["is_banked"] = subs["is_banked"].astype(bool)
    unknown = set(subs["id_assessment"]) - set(assess["id_assessment"])
    if unknown:
        raise HTTPException(status_code=422, detail=f"submissions reference unknown assessments: {sorted(unknown)}")

    out = prep.build_snapshot_features(
        enr, vle, assess, subs, [T], require_horizon=False,
        cohort_median_override=_cohort_median(body, bundle),
    )
    if out.empty:
        raise HTTPException(status_code=422, detail="Student is not enrolled on snapshot_day")
    return out.iloc[0].to_dict()


# -----------------------------------------------------------------------------
# ROUTES
# -----------------------------------------------------------------------------
@app.get("/")
def health():
    b = STATE["bundle"]
    return {
        "status": "online",
        "service": "Student Motivation & Engagement Scoring API",
        "port": PORT,
        "model_loaded": b is not None,
        "model": b["model_name"] if b else None,
        "historical_snapshots": 0 if STATE["dataset"] is None else len(STATE["dataset"]),
    }


@app.get("/model/info")
def model_info():
    b = _bundle()
    return {
        "model": b["model_name"],
        "target": f"{b['target']}: student withdraws within the next {b['horizon_days']} days",
        "features": b["features"],
        "thresholds": b["thresholds"],
        "train_prevalence": b["train_prevalence"],
        "splits": b["splits"],
        "test_metrics": b["test_metrics"],
        "marking_lag_days": b["marking_lag_days"],
    }


@app.get("/features")
def feature_dictionary():
    return prep.FEATURE_DICTIONARY


@app.get("/students/{enrollment_id}", response_model=StudentProfileResponse)
def student_profile(enrollment_id: str,
                    snapshot_day: Optional[int] = Query(None, description="Defaults to the latest snapshot")):
    b = _bundle()
    ds = STATE["dataset"]
    if ds is None:
        raise HTTPException(status_code=503, detail="Historical dataset not loaded.")
    rows = ds[ds["enrollment_id"] == enrollment_id]
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"Enrollment '{enrollment_id}' not found (format AAA_2013J_11391).")
    days = sorted(int(d) for d in rows["snapshot_day"])
    if snapshot_day is None:
        snapshot_day = days[-1]
    row = rows[rows["snapshot_day"] == snapshot_day]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"No snapshot on day {snapshot_day}; available: {days}")
    r = row.iloc[0].to_dict()
    result = score_feature_row(r, b)
    return StudentProfileResponse(
        **result, enrollment_id=enrollment_id, snapshot_day=snapshot_day,
        available_snapshot_days=days, actual_withdrew_within_28d=int(r[prep.TARGET_COLUMN]),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(body: AggregatedFeatures):
    b = _bundle()
    return score_feature_row(features_from_aggregates(body, b), b)


@app.post("/predict/from-events", response_model=PredictionResponse)
def predict_from_events(body: EventPayload):
    b = _bundle()
    return score_feature_row(features_from_events(body, b), b)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=PORT)
