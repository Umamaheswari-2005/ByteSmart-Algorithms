"""
FastAPI service - Faculty Burnout Risk classifier.

Run:   python app.py            (serves on http://127.0.0.1:9224)
Docs:  http://127.0.0.1:9224/docs

Environment overrides: PORT (default 9224), HOST (default 127.0.0.1),
MODEL_PATH (default model/faculty-burnout-risk-model.pkl)
"""

import importlib.util
import os
import sys
from pathlib import Path
from typing import List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "model" / "faculty-burnout-risk-model.pkl"))
TRAIN_SCRIPT = ROOT / "model" / "faculty-burnout-risk-train.py"
PORT = int(os.environ.get("PORT", "9224"))
HOST = os.environ.get("HOST", "127.0.0.1")
MAX_BATCH = 500

ACTIONS = {
    "Low": "Routine monitoring. No intervention needed.",
    "Medium": "Check in with the faculty member; review committee load, TA allocation and next-term course mix.",
    "High": "Priority workload review by the chair: consider course release, TA/grading support, "
            "or redistributing service. Offer confidential wellbeing resources.",
}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_artifacts():
    try:
        train = _load_module(TRAIN_SCRIPT, "faculty_burnout_train")
        bundle = joblib.load(MODEL_PATH)
        return train, bundle, None
    except Exception as exc:  # keep the API up so /health can report the problem
        return None, None, f"{type(exc).__name__}: {exc}"


TRAIN, BUNDLE, LOAD_ERROR = _load_artifacts()


class FacultyRecord(BaseModel):
    """One faculty member's operational snapshot (field -> source system in README)."""

    model_config = ConfigDict(extra="forbid")

    faculty_id: str = Field(..., min_length=1, max_length=40)
    appointment_type: Literal["Tenure-Track", "Teaching-Track"]
    years_of_service: int = Field(..., ge=0, le=50)
    sections_taught: int = Field(..., ge=1, le=10)
    credit_hours_taught: int = Field(..., ge=1, le=30)
    course_contact_hours: int = Field(..., ge=1, le=45)
    student_headcount: int = Field(..., ge=1, le=800)
    distinct_course_levels: int = Field(..., ge=1, le=3)
    course_preparations: int = Field(..., ge=1, le=10)
    new_course_preparations: int = Field(..., ge=0, le=10)
    lms_instructor_actions_per_week: Optional[int] = Field(None, ge=0, le=2000)
    assigned_undergraduate_advisees: int = Field(..., ge=0, le=120)
    committee_leadership_roles: int = Field(..., ge=0, le=8)
    overload_semesters_last_6: int = Field(..., ge=0, le=6)
    ta_support_hours_per_week: int = Field(..., ge=0, le=40)
    active_funded_grants: int = Field(..., ge=0, le=10)

    @model_validator(mode="after")
    def cross_field_rules(self):
        errors = []
        if self.course_contact_hours < self.credit_hours_taught:
            errors.append("course_contact_hours cannot be lower than credit_hours_taught")
        if self.course_preparations > self.sections_taught:
            errors.append("course_preparations cannot exceed sections_taught")
        if self.new_course_preparations > self.course_preparations:
            errors.append("new_course_preparations cannot exceed course_preparations")
        if self.distinct_course_levels > self.course_preparations:
            errors.append("distinct_course_levels cannot exceed course_preparations")
        if self.overload_semesters_last_6 > max(2 * self.years_of_service, 1):
            errors.append("overload_semesters_last_6 is longer than the faculty member's service")
        if self.student_headcount < self.sections_taught:
            errors.append("student_headcount must be at least sections_taught")
        if errors:
            raise ValueError("; ".join(errors))
        return self


class BatchRequest(BaseModel):
    records: List[FacultyRecord] = Field(..., min_length=1, max_length=MAX_BATCH)


def to_frame(records: List[FacultyRecord]) -> pd.DataFrame:
    """API field names (lower snake) -> training column names."""
    rename = {c.lower(): c for c in TRAIN.RAW_FEATURES}
    rows = [r.model_dump() for r in records]
    df = pd.DataFrame(rows).rename(columns=rename)
    df["LMS_Instructor_Actions_Per_Week"] = df["LMS_Instructor_Actions_Per_Week"].astype(float)
    return df


def score_records(records: List[FacultyRecord]) -> List[dict]:
    raw = to_frame(records)
    features = TRAIN.engineer_features(raw)
    proba = BUNDLE["model"].predict_proba(features)
    classes = BUNDLE["classes"]
    threshold = BUNDLE["high_alert_threshold"]
    labels = TRAIN.decide_risk(proba, classes, threshold)
    out = []
    for i, rec in enumerate(records):
        p = {c: round(float(proba[i, j]), 4) for j, c in enumerate(classes)}
        hours = float(features["Estimated_Weekly_Hours"].iloc[i])
        out.append({
            "faculty_id": rec.faculty_id,
            "predicted_burnout_risk": str(labels[i]),
            "risk_probabilities": {c: p[c] for c in TRAIN.CLASS_ORDER},
            "high_risk_alert": bool(proba[i, classes.index("High")] >= threshold),
            "estimated_weekly_hours": round(hours, 1),
            "hours_over_capacity": round(hours - BUNDLE["weekly_capacity_hours"], 1),
            "recommended_action": ACTIONS[str(labels[i])],
        })
    return out


app = FastAPI(title="Faculty Burnout Risk API", version="2.0.0",
              description="Early-warning classifier trained on SYNTHETIC data. Decision support only.")


def require_model():
    if BUNDLE is None:
        raise HTTPException(status_code=503, detail={"error": "Model not loaded", "details": LOAD_ERROR})


@app.get("/")
def home():
    return {"service": "Faculty Burnout Risk API", "model_loaded": BUNDLE is not None, "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok" if BUNDLE is not None else "degraded", "model_loaded": BUNDLE is not None,
            "error": LOAD_ERROR}


@app.get("/model-info")
def model_info():
    require_model()
    return {
        "model": BUNDLE["model_name"],
        "classes": BUNDLE["classes"],
        "raw_features": BUNDLE["raw_features"],
        "high_alert_threshold": BUNDLE["high_alert_threshold"],
        "weekly_capacity_hours": BUNDLE["weekly_capacity_hours"],
        "holdout_metrics": BUNDLE["metrics"],
        "trained_rows": BUNDLE["trained_rows"],
        "trained_with": BUNDLE["versions"],
        "data_source": BUNDLE["data_source"],
    }


@app.post("/predict")
def predict(record: FacultyRecord):
    require_model()
    return score_records([record])[0]


@app.post("/predict/batch")
def predict_batch(request: BatchRequest):
    require_model()
    return {"count": len(request.records), "results": score_records(request.records)}


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, reload=False)
