"""
FastAPI service for Metacognitive Skill Assessment.

Run:
    python app.py                # serves on http://localhost:9114
    # or: uvicorn app:app --host 0.0.0.0 --port 9114

Docs: http://localhost:9114/docs
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

MODEL_PATH = (Path(__file__).resolve().parent / "model"
              / "metacognitive-skill-assessment-model.pkl")
PORT = int(os.environ.get("PORT", 9114))
DIFFICULTY_MAP = {"Easy": 0, "Medium": 1, "Hard": 2}
OPTIONAL_COLUMNS = ["average_response_time_seconds", "study_duration_minutes",
                    "practice_completion_rate", "study_plan_adherence"]

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. Run the training script first.")
    state["bundle"] = joblib.load(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(
    title="Metacognitive Skill Assessment API",
    description=("Predicts a 0-100 metacognitive skill score from self-reported "
                 "confidence, assessment accuracy and study behaviour. "
                 "The model is trained on SYNTHETIC data and must be re-validated "
                 "on real data before real-world use."),
    version="1.0.0",
    lifespan=lifespan,
)


class AssessmentInput(BaseModel):
    subject: Literal["Mathematics", "Computer Science", "Biology", "Chemistry",
                     "Physics", "Psychology", "Economics", "English"]
    question_difficulty: Literal["Easy", "Medium", "Hard"]
    assessment_question_count: int = Field(..., ge=1, le=200)
    correct_answers: int = Field(..., ge=0)
    confidence_score: float = Field(..., ge=0, le=100)
    expected_performance_score: float = Field(..., ge=0, le=100)
    average_response_time_seconds: Optional[float] = Field(None, ge=0, le=600)
    average_attempt_count: float = Field(..., ge=1, le=10)
    answer_revision_count: int = Field(..., ge=0)
    study_duration_minutes: Optional[float] = Field(None, ge=0, le=1440)
    study_session_frequency_30d: int = Field(..., ge=0, le=90)
    revision_frequency_30d: int = Field(..., ge=0, le=90)
    hint_usage_count: int = Field(..., ge=0)
    practice_completion_rate: Optional[float] = Field(None, ge=0, le=100)
    study_plan_adherence: Optional[float] = Field(None, ge=0, le=100)
    break_frequency: int = Field(..., ge=0, le=50)
    incorrect_answer_review_count: int = Field(..., ge=0)

    @model_validator(mode="after")
    def check_consistency(self):
        q = self.assessment_question_count
        if self.correct_answers > q:
            raise ValueError("correct_answers cannot exceed assessment_question_count")
        if self.answer_revision_count > q:
            raise ValueError("answer_revision_count cannot exceed assessment_question_count")
        if self.hint_usage_count > q:
            raise ValueError("hint_usage_count cannot exceed assessment_question_count")
        if self.incorrect_answer_review_count > q:
            raise ValueError("incorrect_answer_review_count cannot exceed assessment_question_count")
        if self.revision_frequency_30d > self.study_session_frequency_30d:
            raise ValueError("revision_frequency_30d cannot exceed study_session_frequency_30d")
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "subject": "Computer Science", "question_difficulty": "Medium",
                "assessment_question_count": 20, "correct_answers": 15,
                "confidence_score": 76.0, "expected_performance_score": 73.0,
                "average_response_time_seconds": 36.0, "average_attempt_count": 1.1,
                "answer_revision_count": 4, "study_duration_minutes": 105,
                "study_session_frequency_30d": 15, "revision_frequency_30d": 11,
                "hint_usage_count": 1, "practice_completion_rate": 92.0,
                "study_plan_adherence": 91.0, "break_frequency": 2,
                "incorrect_answer_review_count": 5,
            }
        }
    }


class PredictionOutput(BaseModel):
    metacognitive_skill_score: float
    metacognitive_skill_level: str
    actual_accuracy: float
    confidence_accuracy_gap: float
    confidence_calibration_category: str
    self_assessment_accuracy: float
    model_used: str
    disclaimer: str


def engineer_features(raw, columns):
    """Mirror of the feature engineering used in training (feature_version 2)."""
    d = raw[columns].copy()
    num = [c for c in d.columns if c not in ("subject", "question_difficulty")]
    d[num] = d[num].apply(pd.to_numeric, errors="coerce")   # None -> NaN
    q = d["assessment_question_count"].astype(float)
    incorrect = q - d["correct_answers"]

    d["actual_accuracy"] = 100.0 * d["correct_answers"] / q
    d["confidence_accuracy_gap"] = d["confidence_score"] - d["actual_accuracy"]
    d["abs_confidence_gap"] = d["confidence_accuracy_gap"].abs()
    d["expectation_gap"] = d["expected_performance_score"] - d["actual_accuracy"]
    d["self_assessment_accuracy"] = (100.0 - d["expectation_gap"].abs()).clip(0, 100)
    d["confidence_expectation_diff"] = d["confidence_score"] - d["expected_performance_score"]
    d["difficulty_level"] = d["question_difficulty"].map(DIFFICULTY_MAP)
    d["review_rate"] = d["incorrect_answer_review_count"] / incorrect.clip(lower=1)
    d["hint_rate"] = d["hint_usage_count"] / q
    d["revision_rate"] = d["answer_revision_count"] / q
    d["revision_ratio_30d"] = (d["revision_frequency_30d"]
                               / d["study_session_frequency_30d"].clip(lower=1))

    def scaled(s, top):
        return (s / top * 100.0).clip(0, 100)

    def mean_of(*cols):
        return pd.concat(cols, axis=1).mean(axis=1)

    d["calibration_index"] = mean_of(
        (100.0 - d["abs_confidence_gap"]).clip(0, 100), d["self_assessment_accuracy"])
    d["self_regulation_index"] = mean_of(
        d["study_plan_adherence"], scaled(d["study_session_frequency_30d"], 20))
    d["strategy_index"] = mean_of(
        d["practice_completion_rate"],
        scaled(d["revision_frequency_30d"], 15),
        scaled(d["incorrect_answer_review_count"] / q, 1.0),
        scaled(d["study_duration_minutes"], 150))
    d["composite_index"] = mean_of(
        d["calibration_index"], d["self_regulation_index"], d["strategy_index"])
    d["n_missing_inputs"] = d[OPTIONAL_COLUMNS].isna().sum(axis=1)
    return d.drop(columns=["question_difficulty"])


def skill_level(score: float) -> str:
    if score >= 80:
        return "High"
    if score >= 60:
        return "Moderate"
    return "Needs Improvement"


def calibration_label(gap: float) -> str:
    if gap > 12:
        return "Overconfident"
    if gap < -12:
        return "Underconfident"
    return "Well-Calibrated"


@app.get("/")
def root():
    bundle = state["bundle"]
    return {
        "service": "Metacognitive Skill Assessment API",
        "status": "ok",
        "model": bundle["best_model_name"],
        "features_used": bundle["selected_features"],
        "held_out_metrics": {k: round(v, 4) for k, v in bundle["metrics"].items()},
        "docs": "/docs",
        "warning": bundle["training_note"],
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: AssessmentInput):
    bundle = state["bundle"]
    try:
        raw = pd.DataFrame([payload.model_dump()])
        features = engineer_features(raw, bundle["raw_input_columns"])
        score = float(bundle["pipeline"].predict(features)[0])
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    score = min(max(score, 0.0), 100.0)
    gap = float(features["confidence_accuracy_gap"].iloc[0])
    return PredictionOutput(
        metacognitive_skill_score=round(score, 2),
        metacognitive_skill_level=skill_level(score),
        actual_accuracy=round(float(features["actual_accuracy"].iloc[0]), 2),
        confidence_accuracy_gap=round(gap, 2),
        confidence_calibration_category=calibration_label(gap),
        self_assessment_accuracy=round(float(features["self_assessment_accuracy"].iloc[0]), 2),
        model_used=bundle["best_model_name"],
        disclaimer=("Estimate from a model trained on synthetic data; "
                    "not a validated psychological assessment."),
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=PORT)
