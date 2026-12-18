"""FastAPI service for the Unified Persistence Correlator.

Serves the model trained by ``model/unified-persistence-correlator-train.py``.
A request carries one student's month-3 snapshot (the fields in
``SnapshotFeatures``). Any field may be missing: absent values are replaced
with training medians and flagged, and the model's missing-value indicators
(GPA history, survey, feedback) are derived here exactly as in training. A
request is rejected when fewer than half of the fields are provided.

Run from the project root after training::

    uv run uvicorn app:app --reload

Endpoints: ``GET /health``, ``GET /model-info``, ``POST /predict``.

Operational notes
-----------------
* **Safe model loading.** The pickle is read with an unpickler that refuses to
  import any class or function, so a tampered file cannot run code. Set
  ``MODEL_PATH`` to use another file.
* **Optional authentication.** If the ``API_KEY`` environment variable is set,
  every endpoint except ``/health`` requires a matching ``X-API-Key`` header.
* **Privacy.** Logs record request outcomes and completeness, never feature
  values or identifiers. Scores are decision *support* for a human advisor, not
  an automated decision about a student.
* **Rate limiting and TLS** belong at the gateway or reverse proxy in front of
  this service.
"""

from __future__ import annotations

import logging
import os
import pickle
import secrets
from functools import lru_cache
from pathlib import Path
import uvicorn

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("persistence_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent / "model" / "unified-persistence-correlator-model.pkl"
)
MIN_COMPLETENESS = 0.5


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class SnapshotFeatures(BaseModel):
    """One student's month-3 snapshot. Every field is optional.

    Unknown fields are rejected so typos cannot silently become missing data.
    """

    model_config = ConfigDict(extra="forbid")

    Avg_Monthly_Logins: float | None = Field(None, ge=0, le=1000, description="Mean LMS logins per month this term")
    Login_Trend: float | None = Field(None, ge=-10, le=10, description="ln((month-3 logins + 1) / (month-1 logins + 1))")
    Weekly_Active_Hours: float | None = Field(None, ge=0, le=100)
    Assignment_Submission_Rate: float | None = Field(None, ge=0, le=1, description="Cumulative share submitted")
    Lecture_Attendance_Rate: float | None = Field(None, ge=0, le=100, description="Cumulative attendance %")
    Days_Since_Last_Login: float | None = Field(None, ge=0, le=365)
    Current_GPA: float | None = Field(None, ge=0, le=10, description="Prior cumulative GPA; omit for new students")
    Failed_Subject_Count: float | None = Field(None, ge=0, le=50, description="Prior failed subjects")
    Assessment_Average: float | None = Field(None, ge=0, le=100, description="Average of graded work so far")
    Credits_Enrolled: float | None = Field(None, ge=0, le=60)
    Study_Year: float | None = Field(None, ge=1, le=8)
    Outstanding_Fee_Ratio: float | None = Field(None, ge=0, le=5, description="Outstanding fee / (tuition - scholarship)")
    Scholarship_Ratio: float | None = Field(None, ge=0, le=1, description="Scholarship / tuition fee")
    Fee_Payment_Delay_Days: float | None = Field(None, ge=0, le=365)
    Feedback_Sentiment_Score: float | None = Field(None, ge=-1, le=1, description="Latest answer this term")
    Academic_Stress_Survey_Score: float | None = Field(None, ge=0, le=100, description="Latest answer this term")
    Support_Request_Count: float | None = Field(None, ge=0, le=500)
    Counseling_Session_Count: float | None = Field(None, ge=0, le=500)


class PredictionResponse(BaseModel):
    """Persistence estimate with context for a human reviewer.

    Attributes
    ----------
    persistence_probability : float
        Calibrated probability of continuing next term.
    persistence_score : float
        Probability on a 0-100 scale.
    risk_of_leaving : float
        ``1 - persistence_probability``.
    at_risk : bool
        True when ``risk_of_leaving`` reaches ``risk_threshold``.
    risk_threshold : float
        Validation-selected flagging threshold.
    component_risk_scores : dict[str, float]
        0-100 chance of leaving implied by each feature group on its own
        (uncalibrated, for explanation only).
    missing_fields : list[str]
        Fields that were absent and replaced by training medians.
    data_completeness : float
        Share of the input fields that were supplied.
    warnings : list[str]
        Out-of-range notes and low-completeness cautions.
    model_version : str
        Version of the loaded model.
    interpretation : str
        Reminder about how to use the result.
    """

    persistence_probability: float
    persistence_score: float
    risk_of_leaving: float
    at_risk: bool
    risk_threshold: float
    component_risk_scores: dict[str, float]
    missing_fields: list[str]
    data_completeness: float
    warnings: list[str]
    model_version: str
    interpretation: str


app = FastAPI(
    title="Unified Persistence Correlator API",
    description="Estimates next-term persistence from a month-3 student snapshot.",
    version="2.0.0",
)


# ---------------------------------------------------------------------------
# Safe model loading
# ---------------------------------------------------------------------------

class _PlainDataUnpickler(pickle.Unpickler):
    """Unpickler that allows plain data only and forbids every global."""

    def find_class(self, module: str, name: str):
        """Refuse every class and function lookup.

        Raises
        ------
        pickle.UnpicklingError
            Always, because the model file must contain only plain types.
        """
        raise pickle.UnpicklingError(f"Model file may not reference {module}.{name}")


@lru_cache(maxsize=1)
def load_model() -> dict:
    """Load and cache the model artifact using the restricted unpickler.

    Returns
    -------
    dict
        Plain-Python model parameters.

    Raises
    ------
    FileNotFoundError
        If the model file does not exist.
    pickle.UnpicklingError
        If the file tries to reference any class or function.
    """
    path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found at {path}. Run model/unified-persistence-correlator-train.py or set MODEL_PATH."
        )
    with path.open("rb") as handle:
        return _PlainDataUnpickler(handle).load()


def require_model() -> dict:
    """Return the model or raise HTTP 503 when it cannot be loaded.

    Returns
    -------
    dict
        Loaded model artifact.
    """
    try:
        return load_model()
    except (FileNotFoundError, pickle.UnpicklingError) as exc:
        logger.error("model unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def check_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enforce ``X-API-Key`` when the ``API_KEY`` environment variable is set.

    Parameters
    ----------
    x_api_key : str or None
        Header value supplied by the caller.

    Raises
    ------
    HTTPException
        With status 401 when a key is required and missing or wrong.
    """
    expected = os.environ.get("API_KEY")
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _sigmoid(z: float) -> float:
    """Return the bounded logistic function of a scalar."""
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -35, 35))))


def score_snapshot(model: dict, values: dict[str, float | None]) -> dict:
    """Score one snapshot with the saved model using NumPy only.

    Parameters
    ----------
    model : dict
        Loaded model artifact.
    values : dict[str, float or None]
        Raw field values; ``None`` marks a missing field.

    Returns
    -------
    dict
        Probability, component risks and diagnostic fields.
    """
    row = {name: (np.nan if values.get(name) is None else float(values[name])) for name in model["raw_fields"]}
    for indicator, source in model["missing_indicators"].items():
        row[indicator] = 1.0 if np.isnan(row[source]) else 0.0

    components: dict[str, float] = {}
    logits = []
    for name, group in model["groups"].items():
        x = np.array([row[f] for f in group["features"]], dtype=float)
        x = np.where(np.isnan(x), np.asarray(group["medians"]), x)
        z = float(((x - np.asarray(group["mean"])) / np.asarray(group["scale"])) @ np.asarray(group["coef"])
                  + group["intercept"])
        logits.append(z)
        components[name] = round(100 * (1 - _sigmoid(z)), 2)
    meta = float(np.asarray(logits) @ np.asarray(model["meta"]["coef"]) + model["meta"]["intercept"])
    probability = _sigmoid(model["calibration"]["slope"] * meta + model["calibration"]["intercept"])
    return {"probability": probability, "components": components}


def build_warnings(model: dict, values: dict[str, float | None], completeness: float) -> list[str]:
    """List cautions for a request: low completeness and out-of-range values.

    Parameters
    ----------
    model : dict
        Loaded model artifact (provides training bounds).
    values : dict[str, float or None]
        Raw field values.
    completeness : float
        Share of fields supplied.

    Returns
    -------
    list[str]
        Human-readable warnings.
    """
    notes = []
    if completeness < 0.8:
        notes.append("Less than 80% of fields were supplied; treat the estimate as less reliable.")
    for name, (low, high) in model["feature_bounds"].items():
        value = values.get(name)
        if value is not None and not (low <= value <= high):
            notes.append(f"{name}={value:g} lies outside the training range [{low:g}, {high:g}].")
    return notes


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict[str, str]:
    """Report whether the model can be loaded.

    Returns
    -------
    dict[str, str]
        ``{"status": "ok"}`` or ``{"status": "model_not_loaded"}``.
    """
    try:
        load_model()
    except (FileNotFoundError, pickle.UnpicklingError):
        return {"status": "model_not_loaded"}
    return {"status": "ok"}


@app.get("/model-info", dependencies=[Depends(check_api_key)])
def model_info() -> dict:
    """Describe the loaded model and its evaluation.

    Returns
    -------
    dict
        Version, prediction month, trained terms, threshold, groups, metrics
        and usage notes.
    """
    model = require_model()
    return {
        "version": model["version"],
        "prediction_month": model["prediction_month"],
        "trained_terms": model["trained_terms"],
        "risk_threshold": model["risk_threshold"],
        "feature_groups": {name: g["features"] for name, g in model["groups"].items()},
        "metrics": model["metrics"],
        "notes": model["notes"],
    }


@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(check_api_key)])
def predict(features: SnapshotFeatures) -> PredictionResponse:
    """Estimate next-term persistence for one student snapshot.

    Parameters
    ----------
    features : SnapshotFeatures
        Snapshot fields; any may be omitted or null.

    Returns
    -------
    PredictionResponse
        Calibrated estimate, flag, component risks and data-quality notes.

    Raises
    ------
    HTTPException
        422 when fewer than half the fields are supplied; 503 when the model
        is unavailable.
    """
    model = require_model()
    values = features.model_dump()
    missing = [name for name in model["raw_fields"] if values.get(name) is None]
    completeness = 1 - len(missing) / len(model["raw_fields"])
    if completeness < MIN_COMPLETENESS:
        logger.info("rejected: completeness=%.2f", completeness)
        raise HTTPException(
            status_code=422,
            detail=f"Too many missing fields ({len(missing)} of {len(model['raw_fields'])}); "
                   f"at least {int(MIN_COMPLETENESS * 100)}% must be supplied.",
        )
    scored = score_snapshot(model, values)
    probability = scored["probability"]
    risk = 1 - probability
    logger.info("scored: completeness=%.2f at_risk=%s", completeness, risk >= model["risk_threshold"])
    return PredictionResponse(
        persistence_probability=round(probability, 6),
        persistence_score=round(100 * probability, 3),
        risk_of_leaving=round(risk, 6),
        at_risk=bool(risk >= model["risk_threshold"]),
        risk_threshold=model["risk_threshold"],
        component_risk_scores=scored["components"],
        missing_fields=missing,
        data_completeness=round(completeness, 3),
        warnings=build_warnings(model, values, completeness),
        model_version=model["version"],
        interpretation="Estimated chance of continuing next term. Use as a prompt for human follow-up, "
                       "not as an automated decision about a student.",
    )


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "9220")),
    )