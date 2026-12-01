"""
app.py  (FastAPI version - replaces the Flask version)
======================================================
REST API for the Forgetting Curve model.

Endpoints
---------
GET  /          -> home page: lists every endpoint and how to call it
GET  /health    -> is the API alive and which model is loaded?
POST /predict   -> JSON in (one learner/concept record), JSON out
                   (recall probability + cautious next-review interval)

The model path comes from the MODEL_PATH environment variable
(default: forgetting_model.pkl in the current folder).
"""

# ----------------------------------------------------------------------------------
# IMPORTS
# ----------------------------------------------------------------------------------
import json                                                  # pretty-print the home page JSON
import os                                                    # read environment variables
from contextlib import asynccontextmanager                   # start-up / shut-down hook for FastAPI
from typing import Literal, Optional                         # exact allowed values / optional fields

import pandas as pd                                          # build a one-row table from the request
import numpy as np                                           # math and arrays
import uvicorn                                               # server used by "python app.py"
import pickle  
from fastapi import FastAPI, Request                         # FastAPI application and request object
from fastapi.exceptions import RequestValidationError        # raised when the input JSON is invalid
from fastapi.responses import JSONResponse, Response        # JSON error responses and the pretty home page
from pydantic import BaseModel, Field, model_validator       # input validation models
from starlette.exceptions import HTTPException as StarletteHTTPException   # 404 / 405 errors

MIN_INTERVAL_DAYS = 1.0 / 24.0                    # never schedule sooner than 1 hour
MAX_INTERVAL_DAYS = 180.0                         # search horizon = longest gap seen in training (no extrapolation)
GRID = np.geomspace(MIN_INTERVAL_DAYS, MAX_INTERVAL_DAYS, 120)   # candidate gaps, log-spaced (days) 
RETENTION_REF = 0.9 
CONCEPT_TYPES = ["vocabulary", "formula", "procedure", "conceptual"]   # distinct concept types

# Smoothing constants used by student_avg_accuracy (Beta prior: 8 "virtual" successes, 2 failures).
ACC_PRIOR_SUCCESS = 8.0
ACC_PRIOR_FAIL = 2.0

# Smoothing strength used by concept_complexity (acts like k "virtual" average reviews).
COMPLEXITY_SMOOTHING_K = 20.0

# Final 13 model inputs. The ORDER here is the order the model sees.
NUMERIC_FEATURES = [
    "time_delta", "log_time_delta",
    "history_correct", "history_wrong",
    "scaled_correct", "scaled_wrong",
    "success_streak", "last_rating",
    "response_duration", "concept_complexity",
    "student_avg_accuracy", "retrievability",
]
CATEGORICAL_FEATURES = ["concept_type"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES   # 12 numeric + 1 categorical = 13
TARGET_COLUMN = "recalled" 

PORT = 9107                                                  # port used by "python app.py"
MODEL_PATH = os.environ.get("MODEL_PATH", "forgetting-curve-prediction-model.pkl")   # where the .pkl file is

RAW_REQUIRED = ["time_delta", "history_correct", "history_wrong", "success_streak",
                "last_rating", "response_duration", "concept_type", "student_avg_accuracy"]

# ----------------------------------------------------------------------------------
# LOADING AND INPUT PREPARATION
# ----------------------------------------------------------------------------------
def load_bundle(path):
    """Loads the pickle bundle created by train_model.py."""
    with open(path, "rb") as f:                   # "rb" = read binary
        return pickle.load(f)                     # <-- pickle, not joblib

def predict_probability(bundle, prepared):
    """P(recalled = 1) for each prepared row."""
    return bundle["model"].predict_proba(prepared[bundle["feature_columns"]])[:, 1]

# ----------------------------------------------------------------------------------
# SHARED FEATURE FORMULAS (vectorised: work on numbers, numpy arrays or pandas columns)
# ----------------------------------------------------------------------------------
def scaled_count(count):
    """scaled_correct / scaled_wrong = sqrt(1 + count)  (diminishing returns, Duolingo HLR style)."""
    return np.sqrt(1.0 + count)

def log_time(time_delta_days):
    """log_time_delta = ln(1 + time_delta)  (compresses the very skewed review gaps)."""
    return np.log1p(time_delta_days)

def prepare_inputs(bundle, raw):
    """
    Takes a table of raw columns, fills concept_complexity if only concept_id is given,
    then adds the derived features with the shared formulas.
    """
    df = raw.copy()                                                          # do not touch the caller's data
    if "concept_complexity" not in df.columns or df["concept_complexity"].isna().any():
        table = bundle["concept_complexity_table"]                           # concept_id -> complexity
        fallback = float(np.mean(list(table.values())))                      # unseen concept -> average
        if "concept_id" in df.columns:
            looked_up = df["concept_id"].map(table).fillna(fallback)
        else:
            looked_up = pd.Series(fallback, index=df.index)
        df["concept_complexity"] = df.get("concept_complexity", looked_up).fillna(looked_up)
    missing = [c for c in RAW_REQUIRED if c not in df.columns]               # check required inputs
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    unknown = set(df["concept_type"]) - set(bundle["concept_types"])         # check category names
    if unknown:
        raise ValueError(f"Unknown concept_type {unknown}; allowed: {bundle['concept_types']}")
    return add_engineered_features(df)                                       # scaled, log, stability, R

# ----------------------------------------------------------------------------------
# REVIEW INTERVAL (the second prediction target)
# ----------------------------------------------------------------------------------
def probability_curves(bundle, rows):
    """
    For every row, predicts recall probability at every gap in GRID (history held fixed).
    Returns (raw_curves, enforced_curves), both shaped (n_rows, n_grid).
    'enforced' applies a running minimum so recall can never rise with a longer gap (cautious).
    """
    n, g = len(rows), len(GRID)
    repeated = rows.loc[rows.index.repeat(g)].reset_index(drop=True)         # each row repeated g times
    repeated["time_delta"] = np.tile(GRID, n)                                # try every candidate gap
    repeated = add_engineered_features(repeated)                             # recompute time-based features
    raw = predict_probability(bundle, repeated).reshape(n, g)                # one curve per row
    return raw, np.minimum.accumulate(raw, axis=1)


def intervals_from_curves(curves, target):
    """Finds, per row, when the curve first drops below `target` (linear interpolation in log-time)."""
    n = curves.shape[0]
    below = curves < target                                                  # True where recall < target
    has_cross = below.any(axis=1)                                            # does it ever drop below?
    first = np.where(has_cross, below.argmax(axis=1), -1)                    # index of first drop, -1 if never
    result = np.full(n, GRID[-1])                                            # never drops -> horizon (180 days)
    result[first == 0] = GRID[0]                                             # already below at 1 hour
    mid = first > 0                                                          # normal case: crossing inside grid
    idx = first[mid]
    p_lo = curves[mid, idx - 1]                                              # probability just before the drop
    p_hi = curves[mid, idx]                                                  # probability just after the drop
    frac = (p_lo - target) / (p_lo - p_hi)                                   # how far between the two points
    log_t = np.log(GRID[idx - 1]) + frac * (np.log(GRID[idx]) - np.log(GRID[idx - 1]))
    result[mid] = np.exp(log_t)
    return result

def add_engineered_features(df):
    """
    Adds the derived columns to a table that already has the raw columns:
    time_delta, history_correct, history_wrong, last_rating, concept_complexity,
    student_avg_accuracy.  Returns a NEW DataFrame (the input is not modified).
    """
    out = df.copy()                                                     # never edit the caller's table
    out["log_time_delta"] = log_time(out["time_delta"])                 # ln(1 + t)
    out["scaled_correct"] = scaled_count(out["history_correct"])        # sqrt(1 + correct)
    out["scaled_wrong"] = scaled_count(out["history_wrong"])            # sqrt(1 + wrong)
    out["estimated_stability"] = estimate_stability(                    # baseline memory strength
        out["scaled_correct"], out["scaled_wrong"], out["concept_complexity"],
        out["last_rating"], out["student_avg_accuracy"])
    out["retrievability"] = retrievability(out["time_delta"], out["estimated_stability"])  # 0.9^(t/S)
    return out

def recommend_review_interval(bundle, record, target_retention=0.90, safety_factor=0.85):
    """
    CAUTIOUS recommendation for ONE record (dict).
      model_interval = time when predicted recall falls to target_retention
      safe_interval  = model_interval * safety_factor  (review a bit EARLY rather than late)
    """
    prepared = prepare_inputs(bundle, pd.DataFrame([record]))
    _, curves = probability_curves(bundle, prepared)
    model_interval = float(intervals_from_curves(curves, target_retention)[0])
    safe_interval = max(MIN_INTERVAL_DAYS, model_interval * safety_factor)
    return model_interval, safe_interval

def estimate_stability(scaled_correct, scaled_wrong, concept_complexity, last_rating, student_avg_accuracy):
    """
    estimated_stability S (in days, 0.9-form) from PAST information only.
    HLR-style log-linear model:  S = exp(theta . x)
    The theta weights are fixed, hand-chosen starting values (a transparent baseline,
    NOT the hidden simulator rule).  The ML model can then improve on this baseline.
    """
    log_s = (1.2                                   # intercept: about 3.3 days with no history
             + 0.60 * scaled_correct               # more successes   -> stronger memory
             - 0.35 * scaled_wrong                 # more failures    -> weaker memory
             - 1.00 * concept_complexity           # harder concept   -> weaker memory
             + 0.15 * (last_rating - 3.0)          # last rating above "Good" -> stronger
             + 1.00 * (student_avg_accuracy - 0.8))  # better student than average -> stronger
    return np.clip(np.exp(log_s), 0.05, 365.0)      # keep S inside a sane range (days)

def retrievability(time_delta_days, stability_days):
    """R(t, S) = 0.9 ** (t / S)  : probability of recall after t days with stability S."""
    return np.power(RETENTION_REF, time_delta_days / stability_days)

# ----------------------------------------------------------------------------------
# APP SETUP: the model is loaded ONCE when the server starts
# ----------------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle(MODEL_PATH)               # unpickle the model bundle
    yield                                                    # the API runs here
    # (nothing to clean up on shut-down)


app = FastAPI(title="Forgetting Curve Prediction API", version="1.0.0", lifespan=lifespan,
              docs_url=None)                                   # /docs (Swagger page) is switched off


# ----------------------------------------------------------------------------------
# INPUT AND OUTPUT SCHEMAS (validation replaces the manual checks of the Flask version)
# ----------------------------------------------------------------------------------
class PredictRequest(BaseModel):
    time_delta: float = Field(ge=0.0001, le=3650, description="days since the previous review")
    history_correct: int = Field(ge=0, le=10000, description="past successful recalls")
    history_wrong: int = Field(ge=0, le=10000, description="past failed recalls")
    success_streak: int = Field(ge=0, le=10000, description="consecutive successes before now")
    last_rating: int = Field(ge=1, le=4, description="1 Again, 2 Hard, 3 Good, 4 Easy")
    response_duration: float = Field(ge=0, le=3600, description="previous answer time in seconds")
    student_avg_accuracy: float = Field(ge=0, le=1, description="student's overall past recall rate")
    concept_type: Literal["vocabulary", "formula", "procedure", "conceptual"]
    concept_complexity: Optional[float] = Field(default=None, ge=0, le=1)   # give this ...
    concept_id: Optional[str] = None                                        # ... or this (looked up)
    target_retention: float = Field(default=0.90, gt=0, le=0.99, description="review when recall falls to this")
    safety_factor: float = Field(default=0.85, gt=0, le=1, description="multiply the interval by this (<1 = earlier)")

    @model_validator(mode="after")
    def need_complexity_or_id(self):
        """Either concept_complexity or concept_id must be supplied."""
        if self.concept_complexity is None and not self.concept_id:
            raise ValueError("Provide either concept_complexity or concept_id.")
        return self


class PredictResponse(BaseModel):
    recall_probability: float
    estimated_stability_days: float
    target_retention: float
    model_interval_days: float
    safe_interval_days: float
    safe_interval_hours: float
    interval_capped_at_horizon: bool
    model_used: str


# ----------------------------------------------------------------------------------
# ROUTES (plain "def" functions: FastAPI runs them in a thread pool, which suits
# CPU-bound model prediction and does not block the server)
# ----------------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def home(request: Request):
    """Home page: shows every endpoint of this API and how to call it."""
    base = str(request.base_url).rstrip("/")                  # e.g. http://127.0.0.1:9107
    page = {
        "service": "Forgetting Curve Prediction API",
        "status": "running",
        "what_it_does": "Predicts the chance that a student recalls a concept and recommends when to review it again.",
        "endpoints": [
            {
                "method": "GET",
                "url": f"{base}/",
                "what_it_does": "This page: lists every endpoint and how to call it.",
            },
            {
                "method": "GET",
                "url": f"{base}/health",
                "what_it_does": "Checks that the server is up and shows the loaded model details.",
            },
            {
                "method": "POST",
                "url": f"{base}/predict",
                "what_it_does": "Gives the recall probability now and tells when the student should review this concept again.",
                "how_to_send": [
                    "Method: POST",
                    f"URL: {base}/predict",
                    "Header: Content-Type: application/json",
                    "Body: JSON with the fields below (see example_request)",
                ],
                "fields": {
                    "time_delta": {"required": True, "meaning": "Days since the previous review of this concept (0.0001 to 3650)"},
                    "history_correct": {"required": True, "meaning": "Number of past successful recalls of this concept"},
                    "history_wrong": {"required": True, "meaning": "Number of past failed recalls of this concept"},
                    "success_streak": {"required": True, "meaning": "Consecutive successful recalls just before now"},
                    "last_rating": {"required": True, "meaning": "Rating of the previous review: 1 = Again, 2 = Hard, 3 = Good, 4 = Easy"},
                    "response_duration": {"required": True, "meaning": "Answer time of the previous review, in seconds"},
                    "student_avg_accuracy": {"required": True, "meaning": "Student's overall past recall rate (0 to 1)"},
                    "concept_type": {"required": True, "meaning": "One of: vocabulary, formula, procedure, conceptual"},
                    "concept_complexity": {"required": False, "meaning": "Concept difficulty (0 = easy, 1 = hard). Send this OR concept_id; one of the two is required."},
                    "concept_id": {"required": False, "meaning": "Concept id from training (e.g. C0042); its complexity is looked up. Send this OR concept_complexity."},
                    "target_retention": {"required": False, "meaning": "Review when predicted recall falls to this level", "default": 0.9},
                    "safety_factor": {"required": False, "meaning": "Multiply the interval by this (below 1 = review earlier, more cautious)", "default": 0.85},
                },
                "example_request": {
                    "time_delta": 7,
                    "history_correct": 3,
                    "history_wrong": 1,
                    "success_streak": 2,
                    "last_rating": 3,
                    "response_duration": 5.0,
                    "student_avg_accuracy": 0.85,
                    "concept_type": "formula",
                    "concept_complexity": 0.2,
                    "target_retention": 0.9,
                    "safety_factor": 0.85,
                },
            },
        ],
    }
    return Response(content=json.dumps(page, indent=2), media_type="application/json")   # pretty-printed JSON


@app.get("/health")
def health(request: Request):
    """Simple check used by you, Docker or a load balancer."""
    bundle = request.app.state.bundle
    return {"status": "ok", "model": bundle["model_name"],
            "trained_at_utc": bundle["trained_at_utc"],
            "sklearn_version": bundle["sklearn_version"]}


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    """Takes one record as JSON and returns the prediction as JSON."""
    bundle = request.app.state.bundle
    record = body.model_dump(exclude={"target_retention", "safety_factor"}, exclude_none=True)

    prepared = prepare_inputs(bundle, pd.DataFrame([record]))             # add derived features
    probability = float(predict_probability(bundle, prepared)[0])         # P(recalled = 1)
    model_days, safe_days = recommend_review_interval(
        bundle, record, body.target_retention, body.safety_factor)

    return PredictResponse(
        recall_probability=round(probability, 4),
        estimated_stability_days=round(float(prepared["estimated_stability"].iloc[0]), 2),
        target_retention=body.target_retention,
        model_interval_days=round(model_days, 2),
        safe_interval_days=round(safe_days, 2),                           # <- schedule the next review with this
        safe_interval_hours=round(safe_days * 24, 1),
        interval_capped_at_horizon=bool(model_days >= MAX_INTERVAL_DAYS * 0.999),
        model_used=bundle["model_name"],
    )


# ----------------------------------------------------------------------------------
# ERROR HANDLERS: keep the same JSON style and 400 status code as the Flask version
# ----------------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    first = exc.errors()[0]                                               # report the first problem
    where = ".".join(str(part) for part in first["loc"] if part != "body")
    message = first["msg"].removeprefix("Value error, ")
    return JSONResponse(status_code=400, content={"error": f"{where}: {message}" if where else message})


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(_: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        text = "Not found. Open GET / to see every endpoint."
    elif exc.status_code == 405:
        text = "Method not allowed for this URL."
    else:
        text = str(exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"error": text})


# ----------------------------------------------------------------------------------
# DEVELOPMENT ENTRY POINT:  uv run python app.py
# ----------------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
