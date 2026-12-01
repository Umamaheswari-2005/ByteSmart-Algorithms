"""FastAPI service for alumni donor propensity predictions."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = "Alumni-Donor-Propensity-Forecaster-model_pipeline.pkl"
DEFAULT_MODEL_PATH = BASE_DIR / "model" / MODEL_FILE
MODEL_PATH = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)).expanduser().resolve()
REFERENCE_YEAR = 2026
logger = logging.getLogger("uvicorn.error")
model: Any | None = None
model_load_error: str | None = None

PositiveInt = Annotated[int, Field(ge=0)]


class AlumniInput(BaseModel):
    """Raw alumni features expected by the saved training pipeline."""

    model_config = ConfigDict(extra="forbid")

    graduation_year: int = Field(ge=1980, le=2026)
    age: int = Field(ge=18, le=100)
    events_attended: PositiveInt = Field(le=10)
    emails_received: int = Field(ge=0, le=1000)
    emails_opened: int = Field(ge=0, le=1000)
    newsletter_clicks: PositiveInt = Field(le=1000)
    volunteer_events: PositiveInt = Field(le=100)
    previous_donations: PositiveInt = Field(le=1000)
    total_donation_amount: float = Field(ge=0)
    donation_frequency: PositiveInt = Field(le=1000)
    days_since_last_donation: PositiveInt = Field(le=10000)
    career_level: str = Field(min_length=1)
    industry: str = Field(min_length=1)
    days_since_last_interaction: PositiveInt = Field(le=10000)

    @model_validator(mode="after")
    def validate_alumni_counts(self):
        if self.emails_opened > self.emails_received:
            raise ValueError("emails_opened cannot exceed emails_received")
        if self.donation_frequency > self.previous_donations:
            raise ValueError("donation_frequency cannot exceed previous_donations")
        if self.previous_donations == 0 and self.total_donation_amount != 0:
            raise ValueError("total_donation_amount must be zero when previous_donations is zero")
        return self


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model, model_load_error
    try:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
        model = joblib.load(MODEL_PATH)
        if not callable(getattr(model, "predict", None)) or not callable(getattr(model, "predict_proba", None)):
            raise TypeError("Saved object must expose predict() and predict_proba()")
        model_load_error = None
        logger.info("Loaded alumni donor model from %s", MODEL_PATH)
    except Exception as exc:
        model = None
        model_load_error = f"{type(exc).__name__}: {exc}"
        logger.exception("Could not load alumni donor model")
    yield
    model = None


app = FastAPI(
    title="Alumni Donor Propensity Forecaster",
    version="1.0.0",
    description="Estimates whether an alumnus is likely to donate in the next 12 months.",
    lifespan=lifespan,
)


def engineer_features(frame: pd.DataFrame, reference_year: int = REFERENCE_YEAR) -> pd.DataFrame:
    """Apply the exact feature engineering used by the training pipeline."""
    result = frame.copy()
    result["years_since_graduation"] = reference_year - result["graduation_year"]
    result["email_open_rate"] = np.where(
        result["emails_received"] > 0,
        result["emails_opened"] / result["emails_received"],
        0.0,
    ).clip(0, 1)
    result["average_donation_amount"] = np.where(
        result["previous_donations"] > 0,
        result["total_donation_amount"] / result["previous_donations"],
        0.0,
    )
    result["donation_recency_score"] = 1 / (1 + result["days_since_last_donation"])
    result["event_engagement"] = (result["events_attended"] / 10).clip(0, 1)
    result["newsletter_engagement"] = (result["newsletter_clicks"] / 15).clip(0, 1)
    result["volunteer_engagement"] = (result["volunteer_events"] / 5).clip(0, 1)
    result["interaction_recency"] = (1 - result["days_since_last_interaction"] / 500).clip(0, 1)
    result["engagement_score"] = (
        0.30 * result["event_engagement"]
        + 0.30 * result["email_open_rate"]
        + 0.15 * result["newsletter_engagement"]
        + 0.15 * result["volunteer_engagement"]
        + 0.10 * result["interaction_recency"]
    ) * 100
    return result


def _score_one(alumni: AlumniInput) -> dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model is unavailable: {model_load_error}")
    features = engineer_features(pd.DataFrame([alumni.model_dump()]))
    prediction = int(np.asarray(model.predict(features)).reshape(-1)[0])
    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    positive_index = classes.index(1) if 1 in classes else classes.index(True)
    probability = float(probabilities[positive_index])
    score = probability * 100
    if score >= 80:
        category, interpretation = "High", "Likely to Donate"
    elif score >= 50:
        category, interpretation = "Medium", "Moderate Donation Likelihood"
    else:
        category, interpretation = "Low", "Lower Donation Likelihood"
    return {
        "prediction": prediction,
        "donation_probability": round(probability, 4),
        "propensity_score": round(score, 2),
        "category": category,
        "interpretation": interpretation,
    }


@app.get("/")
def home():
    return {
        "service": "Alumni Donor Propensity Forecaster",
        "status": "running",
        "port": int(os.environ.get("PORT", "9104")),
        "endpoints": {"health": "GET /health", "predict": "POST /predict", "model_info": "GET /model-info", "docs": "/docs"},
    }


@app.get("/health")
def health():
    return {"status": "ok" if model is not None else "degraded", "model_loaded": model is not None}


@app.get("/predict")
def predict_help():
    return {
        "message": "POST one alumni record or a JSON array of alumni records.",
        "required_fields": list(AlumniInput.model_fields),
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": "Alumni Donor Propensity Forecaster",
        "algorithm": "Selected model pipeline",
        "model_file": MODEL_FILE,
        "model_path": str(MODEL_PATH),
        "model_loaded": model is not None,
    }


@app.post("/predict")
def predict(payload: Annotated[AlumniInput | list[AlumniInput], Body()]):
    is_batch = isinstance(payload, list)
    alumni_records = payload if is_batch else [payload]
    if not alumni_records:
        raise HTTPException(status_code=422, detail="The alumni batch cannot be empty.")
    results = [_score_one(alumni) for alumni in alumni_records]
    return results if is_batch else results[0]


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "9104")))
