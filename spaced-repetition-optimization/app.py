"""FastAPI service for the Spaced Repetition model.

Run from the project root:
    uv run python app.py

Home page (list of endpoints): http://127.0.0.1:9105/
Swagger UI (try the API):      http://127.0.0.1:9105/docs
"""
import json, pickle
import sys
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np



MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent
DATA_CANDIDATES = [PROJECT_ROOT / "data" / "training.csv",
                   PROJECT_ROOT / "data" / "data" / "training.csv"]
REGRESSOR_PATH = MODEL_DIR / "model" / "interval_regressor.pkl"
CLASSIFIER_PATH = MODEL_DIR / "model" / "recall_classifier.pkl"
METADATA_PATH = MODEL_DIR / "model" / "model_metadata.json"

LABEL = "recall_success"
TARGET = "days_since_last_review"
NUMERIC_FEATURES = [
    "days_since_last_review",
    "previous_assessment_score_pct",
    "items_attempted",
    "empirical_difficulty",
]
REGRESSOR_FEATURES = [
    "previous_assessment_score_pct", "items_attempted", "empirical_difficulty"
]
CLASSIFIER_FEATURES = NUMERIC_FEATURES

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)          # only load .pkl files that you trained yourself


def load_models():
    for path in (REGRESSOR_PATH, CLASSIFIER_PATH, METADATA_PATH):
        if not path.exists():
            raise FileNotFoundError(f"{path.name} not found. Run training_model.py first.")
    reg, clf = load_pickle(REGRESSOR_PATH), load_pickle(CLASSIFIER_PATH)
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return reg, clf, meta

def make_features(state, gap=None):
    if not state.get("review_timestamp"):
        raise ValueError("review_timestamp is required, e.g. '2026-10-09 18:00:00'.")
    row = {
        "days_since_last_review": state.get("days_since_last_review", 1) if gap is None else gap,
        "previous_assessment_score_pct": state.get("previous_assessment_score_pct"),
        "items_attempted": state.get("items_attempted"),
        "empirical_difficulty": state.get("empirical_difficulty"),
    }
    missing = [k for k, v in row.items() if v is None]
    if missing:
        raise ValueError(f"Missing required feature values: {missing}")
    return pd.DataFrame([row])[CLASSIFIER_FEATURES], pd.DataFrame([row])[REGRESSOR_FEATURES]


def recommend_next_review(state, target_recall=0.5, models=None):
    reg, clf, _ = models if models is not None else load_models()
    _, reg_x = make_features(state)
    predicted_gap = int(np.clip(round(float(reg.predict(reg_x)[0])), 1, 60))
    ts = pd.Timestamp(state["review_timestamp"])
    # Test possible gaps up to the model's predicted historical interval.
    candidates = list(range(1, predicted_gap + 1))
    rows = []
    for gap in candidates:
        clf_x, _ = make_features(state, gap=gap)
        rows.append(clf_x.iloc[0].to_dict())
    probs = clf.predict_proba(pd.DataFrame(rows)[CLASSIFIER_FEATURES])[:, 1]
    valid = [i for i, p in enumerate(probs) if p >= target_recall]
    idx = valid[-1] if valid else 0
    days, probability = candidates[idx], float(probs[idx])
    due = (ts + pd.Timedelta(days=days)).normalize()
    return {
        "headline": f"Review this topic again in {days} day(s), on {due:%Y-%m-%d}.",
        "recommendation": {
            "review_in_days": days,
            "review_on": due.strftime("%Y-%m-%d"),
            "expected_chance_of_recall": f"{probability:.0%}",
            "recall_level": "High" if probability >= 0.75 else "Moderate" if probability >= 0.5 else "Low"
        },
        "how_this_was_decided": {
            "model_suggestion_days": predicted_gap,
            "target_recall": f"{target_recall:.0%}",
            "note": "The available CSV contains days_since_last_review (a past gap), not a true next-review interval. Treat the interval output as a baseline estimate."
        }
    }

PORT = 9105          # change the port here

EXAMPLE_REQUEST = {
    "review_timestamp": "2026-10-09T18:00:00",
    "days_since_last_review": 5,
    "previous_assessment_score_pct": 70,
    "items_attempted": 8,
    "empirical_difficulty": 0.45,
    "target_recall": 0.5,
}

# Models are loaded ONCE when the server starts, not on every request.
MODELS = load_models()

app = FastAPI(
    title="Spaced Repetition Recommendation API",
    version="1.0.0",
    description="Recommends when a student should review a topic again.",
)


class ReviewRequest(BaseModel):
    review_timestamp: datetime = Field(..., description="When the review just finished, e.g. 2026-10-09T18:00:00")
    days_since_last_review: float = Field(1, ge=0, description="Days since the previous review of this topic")
    previous_assessment_score_pct: float = Field(..., ge=0, le=100, description="Earlier assessment score (0-100)")
    items_attempted: int = Field(..., ge=1, description="Number of questions attempted in this review")
    empirical_difficulty: float = Field(..., ge=0, le=1, description="Topic difficulty (0 = easy, 1 = hard)")
    target_recall: float = Field(0.5, gt=0, lt=1, description="Minimum chance of recall the schedule must keep")

    model_config = {"json_schema_extra": {"examples": [EXAMPLE_REQUEST]}}


@app.get("/")
def home(request: Request):
    """Home page: shows every endpoint and how to send a request (plain JSON)."""
    base = str(request.base_url).rstrip("/")
    fields = {}
    for name, field in ReviewRequest.model_fields.items():
        info = {"required": field.is_required(), "meaning": field.description}
        if not field.is_required():
            info["default"] = field.default
        fields[name] = info
    page = {
        "service": app.title,
        "status": "running",
        "what_it_does": app.description,
        "endpoints": [
            {"method": "GET", "url": f"{base}/", "what_it_does": "This page: lists every endpoint and how to call it."},
            {"method": "GET", "url": f"{base}/health", "what_it_does": "Checks that the server is up and shows the loaded model details."},
            {
                "method": "POST",
                "url": f"{base}/recommend",
                "what_it_does": "Tells when the student should review this topic again.",
                "how_to_send": [
                    "Method: POST",
                    f"URL: {base}/recommend",
                    "Header: Content-Type: application/json",
                    "Body: JSON with the fields below (see example_request)",
                ],
                "fields": fields,
                "example_request": EXAMPLE_REQUEST,
            },
            {"method": "GET", "url": f"{base}/docs", "what_it_does": "Swagger page: try the API in the browser."},
        ],
    }
    return Response(json.dumps(page, indent=2), media_type="application/json")


@app.get("/health")
def health():
    """Shows that the server is up and which model is loaded."""
    meta = MODELS[2]
    return {
        "status": "ok",
        "model_trained_at": meta.get("created_at_utc"),
        "holdout_metrics": meta.get("holdout_metrics"),
        "note": meta.get("note"),
    }


@app.post("/recommend")
def recommend(request: ReviewRequest):
    """Returns when to review this topic again, in plain-language JSON."""
    state = request.model_dump(mode="json", exclude={"target_recall"})
    try:
        return recommend_next_review(state, request.target_recall, models=MODELS)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=PORT)
