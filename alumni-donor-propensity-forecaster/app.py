"""FastAPI service for alumni donor propensity predictions.

Scores are model outputs on synthetic development data, not validated donation
probabilities. Production use requires institutional outcome and governance review.
"""
from __future__ import annotations

import logging
import os
import hashlib
import hmac
import json
import threading
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Any

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = "Alumni-Donor-Propensity-Forecaster-model_pipeline.pkl"
DEFAULT_MODEL_PATH = BASE_DIR / "model" / MODEL_FILE
MODEL_PATH = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)).expanduser().resolve()
REFERENCE_DATE = date.fromisoformat(os.environ.get("REFERENCE_DATE", "2026-12-31"))
REFERENCE_YEAR = REFERENCE_DATE.year
MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", "100"))
MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", "1048576"))
RATE_LIMIT = int(os.environ.get("RATE_LIMIT", "60"))
RATE_WINDOW_SECONDS = int(os.environ.get("RATE_WINDOW_SECONDS", "60"))
DECISION_THRESHOLD = float(os.environ.get("DECISION_THRESHOLD", "0.5"))
API_KEY = os.environ.get("API_KEY")
REQUIRE_API_KEY = os.environ.get("REQUIRE_API_KEY", "1").strip().lower() not in {"0", "false", "no"}
MANIFEST_PATH = BASE_DIR / "sha256-checksums.txt"
logger = logging.getLogger("uvicorn.error")
model: Any | None = None
model_load_error: str | None = None
model_integrity_ok = False
artifact_sha256: str | None = None
model_metadata: dict[str, Any] = {}
inference_lock = threading.RLock()
rate_lock = threading.Lock()
rate_events: dict[str, list[float]] = {}
monitor = {"requests": 0, "predictions": 0, "errors": 0, "batches": 0, "scores": [], "latencies_ms": [], "categories": {"High": 0, "Medium": 0, "Low": 0}, "missing_history": 0, "unknown_categories": 0}

PositiveInt = Annotated[int, Field(ge=0)]


class AlumniInput(BaseModel):
    """Raw alumni features expected by the saved training pipeline."""

    model_config = ConfigDict(extra="forbid")

    graduation_year: int = Field(ge=1980, le=9999)
    as_of_date: date | None = None
    age: int = Field(ge=18, le=100)
    events_attended: PositiveInt | None = Field(default=None, le=10)
    emails_received: int | None = Field(default=None, ge=0, le=1000)
    emails_opened: int | None = Field(default=None, ge=0, le=1000)
    newsletter_clicks: PositiveInt | None = Field(default=None, le=1000)
    volunteer_events: PositiveInt | None = Field(default=None, le=100)
    previous_donations: PositiveInt | None = Field(default=None, le=1000)
    total_donation_amount: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    donation_frequency: PositiveInt | None = Field(default=None, le=1000)
    days_since_last_donation: PositiveInt | None = Field(default=None, le=10000)
    donation_history_status: str = Field(default="complete", pattern="^(complete|verified_zero|incomplete|unavailable|new_alumnus)$")
    career_level: str | None = Field(default=None, min_length=1, max_length=80)
    industry: str | None = Field(default=None, min_length=1, max_length=100)
    days_since_last_interaction: PositiveInt | None = Field(default=None, le=10000)

    @field_validator("career_level", "industry", mode="before")
    @classmethod
    def normalize_categories(cls, value, info: ValidationInfo):
        if value is None:
            return None
        if not isinstance(value, str):
            return value
        cleaned = " ".join(value.split())
        vocabularies = {
            "career_level": {"entry": "Entry", "mid": "Mid", "senior": "Senior", "executive": "Executive"},
            "industry": {name.casefold(): name for name in ("Technology", "Finance", "Healthcare", "Education", "Manufacturing", "Other")},
        }
        return vocabularies[info.field_name].get(cleaned.casefold(), cleaned)

    @model_validator(mode="after")
    def validate_alumni_counts(self):
        if self.emails_opened is not None and self.emails_received is not None and self.emails_opened > self.emails_received:
            raise ValueError("emails_opened cannot exceed emails_received")
        if self.donation_frequency is not None and self.previous_donations is not None and self.donation_frequency > self.previous_donations:
            raise ValueError("donation_frequency cannot exceed previous_donations")
        if self.previous_donations == 0 and self.total_donation_amount not in (None, 0):
            raise ValueError("total_donation_amount must be zero when previous_donations is zero")
        if self.emails_received == 0 and self.emails_opened not in (None, 0):
            raise ValueError("emails_opened must be zero when emails_received is zero")
        reference_year = (self.as_of_date or REFERENCE_DATE).year
        if self.graduation_year > reference_year:
            raise ValueError("graduation_year cannot be after the prediction reference date")
        if self.age < 18 or self.age > 100:
            raise ValueError("age must be between 18 and 100")
        if self.donation_history_status == "verified_zero" and any(v not in (None, 0) for v in (self.previous_donations, self.donation_frequency, self.total_donation_amount)):
            raise ValueError("verified_zero history requires zero donation values")
        return self


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model, model_load_error, model_integrity_ok, artifact_sha256, model_metadata
    try:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError("Model artifact is unavailable")
        if MODEL_PATH.parent != (BASE_DIR / "model").resolve() and os.environ.get("ALLOW_EXTERNAL_MODEL_PATH") != "1":
            raise ValueError("MODEL_PATH must point to the approved model directory")
        expected = {}
        if MANIFEST_PATH.is_file():
            for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    expected[parts[1].strip().lstrip("*./")] = parts[0].lower()
        relative = MODEL_PATH.relative_to(BASE_DIR).as_posix()
        expected_hash = expected.get(relative)
        actual_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        if not expected_hash or not hmac.compare_digest(actual_hash, expected_hash):
            raise ValueError("Model integrity verification failed")
        run_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".run.json")
        run_relative = run_path.relative_to(BASE_DIR).as_posix()
        run_expected = expected.get(run_relative)
        if not run_path.is_file() or not run_expected or not hmac.compare_digest(hashlib.sha256(run_path.read_bytes()).hexdigest(), run_expected):
            raise ValueError("Model run metadata integrity verification failed")
        run_metadata = json.loads(run_path.read_text(encoding="utf-8"))
        if run_metadata.get("model_sha256") != actual_hash:
            raise ValueError("Model and run metadata hashes do not match")
        model = joblib.load(MODEL_PATH)
        if not callable(getattr(model, "predict", None)) or not callable(getattr(model, "predict_proba", None)):
            raise TypeError("Saved object must expose predict() and predict_proba()")
        model_load_error = None
        model_integrity_ok = True
        artifact_sha256 = actual_hash
        model_metadata = run_metadata
        logger.info("Alumni donor model loaded and integrity verified")
    except Exception as exc:
        model = None
        model_load_error = f"{type(exc).__name__}: {exc}"
        model_integrity_ok = False
        artifact_sha256 = None
        model_metadata = {}
        logger.error("Model startup verification failed (%s)", type(exc).__name__)
    yield
    model = None


app = FastAPI(
    title="Alumni Donor Propensity Forecaster",
    version="1.0.0",
    description="Estimates whether an alumnus is likely to donate in the next 12 months.",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def safe_validation_error(_: Request, exc: RequestValidationError):
    """Return schema diagnostics without echoing submitted personal values."""
    safe_errors = [{"loc": list(error.get("loc", ())), "msg": error.get("msg", "Invalid request"), "type": error.get("type", "value_error")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": safe_errors})


@app.middleware("http")
async def request_guards(request: Request, call_next):
    tracked_prediction = request.method == "POST" and request.url.path == "/predict"
    started = time.monotonic()
    if tracked_prediction:
        monitor["requests"] += 1

    def reject(status_code: int, detail: str):
        if tracked_prediction:
            monitor["errors"] += 1
            monitor["latencies_ms"].append((time.monotonic() - started) * 1000)
        return JSONResponse(status_code=status_code, content={"detail": detail})

    if tracked_prediction:
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > MAX_BODY_BYTES:
            return reject(413, "Request payload exceeds the configured limit.")
        if not content_length:
            body = await request.body()
            if len(body) > MAX_BODY_BYTES:
                return reject(413, "Request payload exceeds the configured limit.")
        now = time.monotonic()
        client = request.client.host if request.client else "unknown"
        with rate_lock:
            events = [t for t in rate_events.get(client, []) if now - t < RATE_WINDOW_SECONDS]
            if len(events) >= RATE_LIMIT:
                rate_events[client] = events
                return reject(429, "Request rate limit exceeded.")
            events.append(now)
            rate_events[client] = events
        started = time.monotonic()
    else:
        started = time.monotonic()
    protected = (request.method == "POST" and request.url.path == "/predict") or request.url.path == "/monitoring"
    if protected:
        if MAX_BATCH_SIZE < 1 or MAX_BODY_BYTES < 1 or RATE_LIMIT < 1 or RATE_WINDOW_SECONDS < 1 or not 0 < DECISION_THRESHOLD < 1:
            return reject(503, "Prediction service configuration is invalid.")
        if REQUIRE_API_KEY and not API_KEY:
            return reject(503, "Prediction authentication is not configured.")
        if API_KEY and not hmac.compare_digest(request.headers.get("x-api-key", ""), API_KEY):
            return reject(401, "Authentication required.")
    response = await call_next(request)
    if tracked_prediction:
        monitor["latencies_ms"].append((time.monotonic() - started) * 1000)
        del monitor["latencies_ms"][:-10000]
        if response.status_code >= 400:
            monitor["errors"] += 1
    return response


def engineer_features(frame: pd.DataFrame, reference_year: int = REFERENCE_YEAR) -> pd.DataFrame:
    """Apply the exact feature engineering used by the training pipeline."""
    result = frame.copy()
    for column, default in (("previous_donations", 0), ("total_donation_amount", 0.0), ("donation_frequency", 0), ("days_since_last_donation", 10000)):
        if column not in result:
            result[column] = default
        else:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    result["donation_history_known"] = result.get("donation_history_status", pd.Series("complete", index=result.index)).isin(["complete", "verified_zero"]).astype(int)
    for column in ("events_attended", "emails_received", "emails_opened", "newsletter_clicks", "volunteer_events", "days_since_last_interaction"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["years_since_graduation"] = reference_year - result["graduation_year"]
    rate_missing = result["emails_received"].isna() | result["emails_opened"].isna()
    result["email_open_rate"] = np.where(rate_missing, np.nan, np.where(
        result["emails_received"] > 0,
        result["emails_opened"] / result["emails_received"], 0.0)).clip(0, 1)
    donation_average_missing = result["previous_donations"].isna() | result["total_donation_amount"].isna()
    result["average_donation_amount"] = np.where(donation_average_missing, np.nan, np.where(
        result["previous_donations"] > 0,
        result["total_donation_amount"] / result["previous_donations"], 0.0))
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
        raise HTTPException(status_code=503, detail="Prediction service is temporarily unavailable")
    raw = alumni.model_dump()
    known_career = {"Entry", "Mid", "Senior", "Executive"}
    known_industry = {"Technology", "Finance", "Healthcare", "Education", "Manufacturing", "Other"}
    unknown_category = raw["career_level"] not in known_career or raw["industry"] not in known_industry
    if unknown_category:
        monitor["unknown_categories"] += 1
    history_unavailable = raw["donation_history_status"] in {"unavailable", "new_alumnus", "incomplete"} or any(raw[k] is None for k in ("previous_donations", "total_donation_amount", "donation_frequency", "days_since_last_donation"))
    missing_critical = any(raw[k] is None for k in ("events_attended", "emails_received", "emails_opened", "newsletter_clicks", "volunteer_events", "days_since_last_interaction", "career_level", "industry"))
    reference_year = (alumni.as_of_date or REFERENCE_DATE).year
    years_since_graduation = reference_year - raw["graduation_year"]
    inconsistent_profile = raw["age"] + 1 < years_since_graduation
    insufficient = history_unavailable or missing_critical
    raw["donation_history_status"] = raw["donation_history_status"]
    features = engineer_features(pd.DataFrame([raw]), reference_year=reference_year)
    with inference_lock:
        probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    if 1 not in classes and True not in classes:
        raise HTTPException(status_code=503, detail="Model does not contain the configured positive class")
    positive_index = classes.index(1) if 1 in classes else classes.index(True)
    probability = float(probabilities[positive_index])
    if not np.isfinite(probability) or probability < 0 or probability > 1:
        raise HTTPException(status_code=503, detail="Model returned an invalid probability")
    prediction = int(probability >= DECISION_THRESHOLD)
    if insufficient:
        probability = None
        prediction = 0
        monitor["missing_history"] += 1
    score = 50.0 if insufficient else probability * 100
    if score >= 80:
        category, interpretation = "High", "High propensity band; score is not independently validated"
    elif score >= 50:
        category, interpretation = "Medium", "Medium propensity band; score is not independently validated"
    else:
        category, interpretation = "Low", "Low propensity band; score is not independently validated"
    monitor["scores"].append(score)
    monitor["predictions"] += 1
    monitor["categories"][category] += 1
    del monitor["scores"][:-10000]
    explanation = {"basis": "Neutral cold-start fallback; no donation-history evidence used.", "contributions": [], "causal_claim": False}
    if not insufficient:
        try:
            preprocessor = model.named_steps["preprocessor"]
            estimator = model.named_steps["model"]
            transformed = preprocessor.transform(features)
            values = transformed.toarray()[0] if hasattr(transformed, "toarray") else np.asarray(transformed)[0]
            weights = np.asarray(estimator.coef_)[0]
            names = preprocessor.get_feature_names_out()
            impacts = values * weights
            selected = np.argsort(np.abs(impacts))[-5:][::-1]
            explanation = {"basis": "Largest signed Logistic Regression feature contributions before probability transformation.",
                           "contributions": [{"feature": str(names[i]).replace("num__", "").replace("cat__", "").replace("_", " ").strip().title(), "direction": "positive" if impacts[i] >= 0 else "negative", "log_odds_contribution": round(float(impacts[i]), 4)} for i in selected],
                           "causal_claim": False}
        except (AttributeError, KeyError, TypeError, ValueError):
            explanation = {"basis": "Model prediction; feature contribution details unavailable.", "contributions": [], "causal_claim": False}
    return {
        "prediction": prediction,
        "donation_probability": round(probability, 4) if probability is not None else None,
        "propensity_score": round(score, 2),
        "category": category,
        "interpretation": interpretation,
        "score_interpretation": "Insufficient-evidence fallback score, not a donation probability." if insufficient else "Synthetic-development model score; not a calibrated real-world donation probability.",
        "prediction_status": "fallback_insufficient_data" if insufficient else "model_prediction_unvalidated",
        "decision_threshold": DECISION_THRESHOLD,
        "model_version": f"{model_metadata.get('model_version', 'unknown')}-{(artifact_sha256 or 'unverified')[:12]}",
        "reference_date": str(alumni.as_of_date or REFERENCE_DATE),
        "review_required": insufficient or unknown_category or inconsistent_profile,
        "review_reason": "; ".join(reason for reason, active in (("Donation history is incomplete, missing, or unavailable", history_unavailable), ("Critical engagement or profile information is missing", missing_critical), ("Unseen categorical value; model encodes it as unknown", unknown_category), ("Age and graduation year appear inconsistent; staff review required", inconsistent_profile)) if active) or None,
        "explanation": explanation,
    }


@app.get("/")
def home():
    return {
        "service": "Alumni Donor Propensity Forecaster",
        "status": "running",
        "port": int(os.environ.get("PORT", "9104")),
        "endpoints": {"health": "GET /health", "predict": "POST /predict", "model_info": "GET /model-info", "monitoring": "GET /monitoring (authenticated)", "docs": "/docs"},
    }


@app.get("/health")
def health():
    auth_ready = not REQUIRE_API_KEY or bool(API_KEY)
    ready = model is not None and model_integrity_ok and auth_ready
    return {"status": "ready" if ready else "degraded", "application_available": True,
            "model_loaded": model is not None, "model_integrity_verified": model_integrity_ok,
            "prediction_ready": ready, "configuration_ready": MAX_BATCH_SIZE > 0 and MAX_BODY_BYTES > 0 and RATE_LIMIT > 0 and RATE_WINDOW_SECONDS > 0 and 0 < DECISION_THRESHOLD < 1 and auth_ready,
            "dependencies_ready": True,
            "validation": "synthetic-development-only"}


@app.get("/predict")
def predict_help():
    return {
        "message": "POST one alumni record or a JSON array of alumni records.",
        "required_fields": [name for name, field in AlumniInput.model_fields.items() if field.is_required()],
        "optional_fields": [name for name, field in AlumniInput.model_fields.items() if not field.is_required()],
        "maximum_batch_size": MAX_BATCH_SIZE,
        "maximum_payload_bytes": MAX_BODY_BYTES,
        "authentication_header": "x-api-key",
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": "Alumni Donor Propensity Forecaster",
        "algorithm": type(model.named_steps.get("model")).__name__ if model is not None and hasattr(model, "named_steps") else "Unavailable",
        "model_version": f"{model_metadata.get('model_version', 'unknown')}-{(artifact_sha256 or 'unverified')[:12]}",
        "dataset_sha256": model_metadata.get("dataset_sha256"),
        "decision_threshold": DECISION_THRESHOLD,
        "model_loaded": model is not None,
        "integrity_verified": model_integrity_ok,
        "probability_calibration": "not established: no independent future-outcome data",
    }


@app.get("/monitoring")
def monitoring():
    scores = monitor["scores"]
    latencies = monitor["latencies_ms"]
    return {"request_count": monitor["requests"], "error_count": monitor["errors"],
            "prediction_count": monitor["predictions"], "batch_request_count": monitor["batches"],
            "recent_score_count": len(scores),
            "recent_score_mean": round(sum(scores) / len(scores), 2) if scores else None,
            "recent_category_counts": dict(monitor["categories"]),
            "recent_latency_p95_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else None,
            "missing_history_count": monitor["missing_history"],
            "unknown_category_count": monitor["unknown_categories"],
            "model_version": f"{model_metadata.get('model_version', 'unknown')}-{(artifact_sha256 or 'unverified')[:12]}", "model_integrity_verified": model_integrity_ok,
            "drift_status": "not_assessed: prediction distributions alone do not establish outcome drift"}


@app.post("/predict")
def predict(payload: Annotated[AlumniInput | list[AlumniInput], Body()]):
    is_batch = isinstance(payload, list)
    alumni_records = payload if is_batch else [payload]
    if not alumni_records:
        raise HTTPException(status_code=422, detail="The alumni batch cannot be empty.")
    if len(alumni_records) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=413, detail=f"Batch exceeds maximum size of {MAX_BATCH_SIZE} records.")
    if is_batch:
        monitor["batches"] += 1
    results = [_score_one(alumni) for alumni in alumni_records]
    return results if is_batch else results[0]


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "9104")))
