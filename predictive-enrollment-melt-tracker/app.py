"""
Enrollment Melt Tracker - FastAPI service (port 9221).

Run:   python app.py            (or: uvicorn app:app --port 9221)
Docs:  http://localhost:9221/docs

The service loads ONE artifact (model/enrollment-melt-tracker-model.pkl) that carries the
calibrated model, the feature order, the risk thresholds and the training ranges, so the
API can never drift from the training code.
"""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

PORT = int(os.environ.get("PORT", 9221))
MODEL_PATH = Path(os.environ.get(
    "MODEL_PATH", Path(__file__).resolve().parent / "model" / "enrollment-melt-tracker-model.pkl"))
MAX_BATCH = 1000

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("enrollment-melt-tracker")

Binary = Annotated[int, Field(ge=0, le=1)]   # strict int: rejects true/false, "1", 1.0


class StudentSnapshot(BaseModel):
    """Features of ONE deposited student, measured as of the scoring (snapshot) date."""
    model_config = ConfigDict(extra="forbid", strict=True)   # typos / strings / booleans are rejected

    student_id: Optional[str] = Field(None, max_length=64, description="Echoed back; never used by the model")
    days_since_deposit: int = Field(..., ge=1, le=730)
    days_to_term_start: int = Field(..., ge=0, le=365)
    admitted_early_round: Binary
    distance_from_campus_km: Optional[float] = Field(None, ge=0, le=20100, description="NULL if geocoding failed")
    net_price_usd: Optional[float] = Field(None, ge=0, le=300000, description="NULL if no award letter yet")
    fafsa_filed: Binary
    financial_aid_docs_pending: int = Field(..., ge=0, le=50)
    financial_aid_verified: Binary
    orientation_registered: Binary
    orientation_fee_paid: Binary
    housing_submitted: Binary
    final_transcript_received: Binary
    portal_logins_last_30d: int = Field(..., ge=0, le=1000)
    days_since_last_login: int = Field(..., ge=0, le=730)
    email_click_rate_30d: float = Field(..., ge=0, le=1)
    email_reply_count: int = Field(..., ge=0, le=500)
    advisor_meetings_attended: int = Field(..., ge=0, le=100)

    @model_validator(mode="after")
    def check_logical_consistency(self):
        """Same data contract the training data satisfies; contradictory records are source-system bugs."""
        window = min(30, self.days_since_deposit)
        errors = []
        if self.orientation_fee_paid and not self.orientation_registered:
            errors.append("orientation_fee_paid=1 requires orientation_registered=1")
        if not self.fafsa_filed and (self.financial_aid_docs_pending or self.financial_aid_verified):
            errors.append("financial_aid_docs_pending must be 0 and financial_aid_verified 0 when fafsa_filed=0")
        if self.financial_aid_verified and self.financial_aid_docs_pending:
            errors.append("financial_aid_verified=1 requires financial_aid_docs_pending=0")
        if self.days_since_last_login > self.days_since_deposit:
            errors.append("days_since_last_login cannot exceed days_since_deposit")
        if self.portal_logins_last_30d > 0 and self.days_since_last_login >= window:
            errors.append("portal_logins_last_30d>0 requires a last login inside the 30-day window")
        if self.portal_logins_last_30d == 0 and self.days_since_last_login < window:
            errors.append("portal_logins_last_30d=0 requires days_since_last_login >= the 30-day window")
        if errors:
            raise ValueError("; ".join(errors))
        return self


class Prediction(BaseModel):
    student_id: Optional[str]
    melt_probability: float = Field(description="Calibrated probability of NOT enrolling by census date")
    risk_level: Literal["Low", "Medium", "High"]
    predicted_outcome: Literal["Melted", "Matriculated"]
    model_version: str
    warnings: List[str] = []


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    students: List[StudentSnapshot] = Field(..., min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    count: int
    predictions: List[Prediction]


class ModelStore:
    bundle: Optional[dict] = None
    error: Optional[str] = None


store = ModelStore()


def load_bundle():
    try:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
        bundle = joblib.load(MODEL_PATH)
        for key in ("model", "feature_columns", "thresholds", "model_version"):
            if key not in bundle:
                raise KeyError(f"model bundle is missing '{key}'")
        if bundle.get("sklearn_version") != sklearn.__version__:
            logger.warning("Model trained with scikit-learn %s but %s is installed; retrain if results look wrong.",
                           bundle.get("sklearn_version"), sklearn.__version__)
        if bundle.get("training_data") == "synthetic":
            logger.warning("This model was trained on SYNTHETIC data. Do not use for real decisions "
                           "until retrained and validated on real historical cohorts.")
        store.bundle, store.error = bundle, None
    except Exception as exc:  # noqa: BLE001
        store.bundle, store.error = None, str(exc)
        logger.exception("Model could not be loaded")


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_bundle()
    yield


app = FastAPI(title="Enrollment Melt Tracker API", version="2.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    """422 without echoing the offending input (NaN / huge payloads are not JSON-serialisable)."""
    detail = [{"field": ".".join(str(part) for part in e["loc"] if part != "body"), "message": e["msg"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


def require_bundle():
    if store.bundle is None:
        raise HTTPException(status_code=503, detail="Model unavailable; check service logs")
    return store.bundle


def risk_level(p: float, thr: dict) -> str:
    return "High" if p >= thr["high"] else "Medium" if p >= thr["medium"] else "Low"


def applicability_warnings(row: StudentSnapshot, ranges: dict) -> List[str]:
    """Flag inputs outside the range the model was trained on (predictions there are extrapolation)."""
    out = []
    for feature, (lo, hi) in ranges.items():
        value = getattr(row, feature, None)
        if value is not None and not (lo <= value <= hi):
            out.append(f"{feature}={value} is outside the training range [{lo:g}, {hi:g}]; treat the score with caution")
    if row.net_price_usd is None:
        out.append("net_price_usd missing: imputed with the training median")
    if row.distance_from_campus_km is None:
        out.append("distance_from_campus_km missing: imputed with the training median")
    return out


def score(rows: List[StudentSnapshot]) -> List[Prediction]:
    bundle = require_bundle()
    features = bundle["feature_columns"]
    frame = pd.DataFrame([r.model_dump() for r in rows])[features].astype(float)   # None -> NaN
    try:
        probs = bundle["model"].predict_proba(frame)[:, 1]
    except Exception:  # noqa: BLE001
        logger.exception("Model inference failed")
        raise HTTPException(status_code=500, detail="Prediction failed")
    thr = bundle["thresholds"]
    ranges = bundle.get("training_ranges", {})
    return [
        Prediction(
            student_id=row.student_id,
            melt_probability=round(float(p), 4),
            risk_level=risk_level(float(p), thr),
            predicted_outcome="Melted" if p >= thr["medium"] else "Matriculated",
            model_version=bundle["model_version"],
            warnings=applicability_warnings(row, ranges),
        )
        for row, p in zip(rows, probs)
    ]


@app.get("/")
def home():
    return {"message": "Enrollment Melt Tracker API is running", "docs": "/docs",
            "endpoints": ["/health", "/model-info", "/predict", "/predict/batch"], "port": PORT}


@app.get("/health")
def health():
    require_bundle()
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    b = require_bundle()
    return {k: b.get(k) for k in ("model_name", "model_version", "training_data", "trained_cohorts",
                                  "validated_holdout_cohort", "validated_holdout_metrics", "thresholds",
                                  "feature_columns", "sklearn_version")}


@app.post("/predict", response_model=Prediction)
def predict(student: StudentSnapshot):
    return score([student])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest):
    predictions = score(request.students)
    return BatchResponse(count=len(predictions), predictions=predictions)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
