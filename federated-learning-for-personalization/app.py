"""
Federated Learning for Personalization - FastAPI inference service (port 9201).

Input = values that an institution's SIS, attendance system, gradebook and LMS
record by the END OF WEEK 6 of a term. The service computes the model features
with the same formulas used in training, scores the institution's personalized
model (or the global model for an unknown institution) and returns the at-risk
probability, the main drivers and actionable recommendations.

Run:  uv run python app.py      (or)  uvicorn app:app --host 0.0.0.0 --port 9201
"""
from __future__ import annotations

import importlib.util
import math
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parent
PORT = 9201
_spec = importlib.util.spec_from_file_location("fl_train", ROOT / "model" / "federated-learning-for-personalization-train.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

with open(T.MODEL_PATH, "rb") as fh:
    ART = pickle.load(fh)

app = FastAPI(
    title="Federated Learning for Personalization API",
    version="2.0.0",
    description="Week-6 early-warning at-risk prediction from a federated (FedProx) model with per-institution personalization.",
)


class StudentCourseSnapshot(BaseModel):
    institution_id: Optional[str] = Field(None, description="INST_A / INST_B / INST_C -> personalized model; otherwise global model")
    student_id: Optional[str] = None
    course_code: Optional[str] = None
    # --- SIS / registrar ---
    semester_number: int = Field(..., ge=1, le=12)
    entry_qualification_pct: float = Field(..., ge=0, le=100)
    is_first_semester: int = Field(..., ge=0, le=1)
    prior_cgpa: Optional[float] = Field(None, ge=0, le=10, description="null for first-semester students")
    prev_term_sgpa: Optional[float] = Field(None, ge=0, le=10)
    prior_failed_courses: int = Field(0, ge=0)
    backlogs_pending: int = Field(0, ge=0)
    is_repeat_attempt: int = Field(0, ge=0, le=1)
    credits_registered_term: float = Field(..., gt=0, le=40)
    fee_overdue_flag: int = Field(0, ge=0, le=1)
    course_credits: float = Field(..., gt=0, le=6)
    course_prior_pass_rate: float = Field(..., ge=0, le=1, description="pass rate of this course in earlier terms")
    # --- attendance (weeks 1-6) ---
    classes_held_to_date: int = Field(..., ge=1)
    classes_attended_to_date: int = Field(..., ge=0)
    classes_held_last_2_weeks: int = Field(..., ge=1)
    classes_attended_last_2_weeks: int = Field(..., ge=0)
    # --- gradebook (weeks 1-6) ---
    quiz1_pct: float = Field(..., ge=0, le=100)
    quiz2_pct: float = Field(..., ge=0, le=100)
    quizzes_missed_to_date: int = Field(0, ge=0, le=2)
    assignment1_submitted: int = Field(..., ge=0, le=1)
    assignment1_late: int = Field(0, ge=0, le=1)
    assignment1_pct: float = Field(..., ge=0, le=100)
    # --- LMS (weeks 1-6) ---
    lms_logins_to_date: int = Field(..., ge=0)
    lms_active_days_to_date: int = Field(..., ge=0, le=42)
    lms_active_minutes_to_date: float = Field(..., ge=0)
    days_since_last_lms_login: float = Field(..., ge=0, le=42)
    practice_attempts_to_date: int = Field(..., ge=0)
    practice_correct_to_date: int = Field(..., ge=0)
    weakest_unit: Optional[str] = None
    weakest_unit_accuracy_pct: Optional[float] = Field(None, ge=0, le=100)

    @model_validator(mode="after")
    def consistency(self):
        if self.classes_attended_to_date > self.classes_held_to_date:
            raise ValueError("classes_attended_to_date cannot exceed classes_held_to_date")
        if self.classes_attended_last_2_weeks > self.classes_held_last_2_weeks:
            raise ValueError("classes_attended_last_2_weeks cannot exceed classes_held_last_2_weeks")
        if self.classes_held_last_2_weeks > self.classes_held_to_date:
            raise ValueError("classes_held_last_2_weeks cannot exceed classes_held_to_date")
        if self.practice_correct_to_date > self.practice_attempts_to_date:
            raise ValueError("practice_correct_to_date cannot exceed practice_attempts_to_date")
        if self.lms_active_days_to_date > self.lms_logins_to_date:
            raise ValueError("lms_active_days_to_date cannot exceed lms_logins_to_date")
        if self.assignment1_late and not self.assignment1_submitted:
            raise ValueError("assignment1_late requires assignment1_submitted = 1")
        if self.is_first_semester and self.prior_cgpa is not None:
            raise ValueError("first-semester students have no prior_cgpa")
        return self


FEATURE_LABELS = {
    "attendance_pct_to_date": "attendance so far", "quiz_avg_pct": "quiz average",
    "assignment1_pct": "assignment 1 score", "practice_accuracy_smoothed_pct": "practice accuracy",
    "prior_cgpa": "prior CGPA", "prev_term_sgpa": "previous-term SGPA", "assignment1_submitted": "assignment 1 submission",
    "quizzes_missed_to_date": "missed quizzes", "log_backlogs_pending": "pending backlogs",
    "lms_active_day_ratio": "LMS active days", "days_since_last_lms_login": "days since last LMS login",
    "attendance_trend_pts": "recent attendance trend", "course_prior_pass_rate": "course historical pass rate",
    "log_practice_attempts": "practice volume", "weakest_unit_accuracy_pct": "weakest-unit accuracy",
}


def _score(rows: list[StudentCourseSnapshot]):
    raw = pd.DataFrame([r.model_dump() for r in rows])
    feat = T.engineer_features(raw)
    X = T.to_matrix(feat, ART["preprocessing"])
    out = []
    for i, r in enumerate(rows):
        inst = r.institution_id if r.institution_id in ART["personalized_params"] else None
        params = ART["personalized_params"][inst] if inst else ART["global_params"]
        thr = ART["thresholds"][inst] if inst else ART["thresholds"]["global"]
        x = X[i:i + 1]
        p = float(T.forward(params, x)[0])
        # driver attribution by occlusion: replace one feature with the federated mean (0 after scaling)
        drivers = []
        for j, name in enumerate(T.FEATURES):
            xo = x.copy()
            xo[0, j] = 0.0
            drivers.append((name, p - float(T.forward(params, xo)[0])))
        drivers = sorted(drivers, key=lambda d: -abs(d[1]))[:5]
        out.append((r, feat.iloc[i], p, thr, inst, drivers))
    return out


def _recommendations(r: StudentCourseSnapshot, f: pd.Series) -> list[str]:
    recs = []
    att = f["attendance_pct_to_date"]
    projected_total = math.ceil(r.classes_held_to_date / T.CUTOFF_WEEK * 16)
    remaining = projected_total - r.classes_held_to_date
    needed = math.ceil(0.75 * projected_total) - r.classes_attended_to_date
    if att < 75:
        if needed > remaining:
            recs.append(f"Attendance {att:.0f}%: even full attendance cannot reach 75% by term end "
                        f"(needs {needed} of {remaining} remaining classes). Raise with the advisor about condonation now.")
        else:
            recs.append(f"Attendance {att:.0f}% is below 75%: must attend at least {needed} of the remaining ~{remaining} classes to sit the end-semester exam.")
    elif f["attendance_trend_pts"] < -15:
        recs.append(f"Attendance dropped {abs(f['attendance_trend_pts']):.0f} points in the last two weeks; check in with the student.")
    if f["quiz_avg_pct"] < 50:
        unit = f" focusing on {r.weakest_unit}" if r.weakest_unit and r.weakest_unit != "Unknown" else ""
        recs.append(f"Quiz average {f['quiz_avg_pct']:.0f}%: schedule remedial practice{unit} before the mid-term (week 8).")
    if r.weakest_unit_accuracy_pct is not None and r.weakest_unit_accuracy_pct < 55 and r.weakest_unit:
        recs.append(f"{r.weakest_unit} practice accuracy is {r.weakest_unit_accuracy_pct:.0f}%: assign targeted question-bank sets for that unit.")
    if not r.assignment1_submitted:
        recs.append("Assignment 1 not submitted: follow up and agree a submission plan for assignment 2.")
    if r.quizzes_missed_to_date:
        recs.append(f"{r.quizzes_missed_to_date} quiz(zes) missed: confirm whether a make-up is allowed.")
    if r.days_since_last_lms_login > 10:
        recs.append(f"No LMS login for {r.days_since_last_lms_login:.0f} days: send a nudge with this week's materials.")
    if r.practice_attempts_to_date < 5:
        recs.append("Very little practice-bank activity: recommend at least 2 short practice sets per week.")
    if r.backlogs_pending >= 3:
        recs.append(f"{r.backlogs_pending} backlog courses pending: refer to academic advising for a load/clearing plan.")
    return recs or ["On track - keep current attendance and practice routine."]


def _format(r, f, p, thr, inst, drivers):
    level = "high" if p >= thr else "medium" if p >= thr / 2 else "low"
    return {
        "student_id": r.student_id, "course_code": r.course_code,
        "model_used": f"personalized:{inst}" if inst else "global",
        "at_risk_probability": round(p, 4), "pass_probability": round(1 - p, 4),
        "decision_threshold": round(thr, 2), "risk_level": level, "flagged_at_risk": p >= thr,
        "computed_features": {k: (None if pd.isna(v) else round(float(v), 3)) for k, v in f.items()},
        "top_drivers": [{"feature": n, "description": FEATURE_LABELS.get(n, n),
                         "effect_on_risk": round(d, 4), "direction": "increases risk" if d > 0 else "decreases risk"}
                        for n, d in drivers],
        "recommendations": _recommendations(r, f),
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "port": PORT}


@app.get("/model/info")
def model_info():
    return {
        "model_type": ART["model_type"], "target": ART["target"], "prediction_point": ART["prediction_point"],
        "institutions_with_personalized_model": list(ART["personalized_params"]),
        "thresholds": ART["thresholds"], "features": ART["feature_names"], "raw_inputs": ART["raw_inputs"],
        "train_terms": ART["train_terms"], "val_terms": ART["val_terms"], "test_terms": ART["test_terms"],
        "test_metrics_global": ART["test_metrics_global"].get("ALL"), "note": ART["note"],
    }


@app.post("/predict")
def predict(snapshot: StudentCourseSnapshot):
    return _format(*_score([snapshot])[0])


@app.post("/predict/batch")
def predict_batch(snapshots: list[StudentCourseSnapshot]):
    if not snapshots:
        raise HTTPException(422, "Empty batch.")
    if len(snapshots) > 5000:
        raise HTTPException(413, "Batch limit is 5000 rows.")
    results = [_format(*s) for s in _score(snapshots)]
    return {"count": len(results), "flagged": sum(r["flagged_at_risk"] for r in results), "results": results}


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=PORT)
