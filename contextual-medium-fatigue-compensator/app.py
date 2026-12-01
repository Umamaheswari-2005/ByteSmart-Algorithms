r"""
Contextual Medium Fatigue Compensator - FastAPI service (port 9108)

Commands:
    uv sync
    uv run python app.py

What this code does:
    1. Loads model/Contextual-Medium-Fatigue-Compensator-model.pkl once at start-up.
    2. GET  /         -> JSON home page: algorithm name, GET and POST request formats,
                         example input and example output.
    3. GET  /predict  -> JSON description of how to call POST /predict, with an example input.
    4. POST /predict  -> validates the JSON body, builds the model features (fills missing quiz
                         values, derives is_first_session and quiz_available), predicts the
                         fatigue probability and, when it reaches the saved threshold, returns
                         the best alternative medium to switch to.
"""

import json
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "model" / "contextual-medium-fatigue-compensator-model.pkl"
ALGORITHM_NAME = "Contextual Medium Fatigue Compensator"
PORT = 9108

state: dict = {}

Medium = Literal["video", "text", "audio", "interactive"]
PreviousMedium = Literal["video", "text", "audio", "interactive", "none"]
TimeOfDay = Literal["morning", "afternoon", "evening", "night"]
Subject = Literal["mathematics", "science", "english", "computer_science"]
Difficulty = Literal["easy", "medium", "hard"]
CourseType = Literal["theory", "practical", "mixed"]


class PredictRequest(BaseModel):
    student_medium_preference: Medium
    subject_area: Subject
    content_difficulty: Difficulty
    course_type: CourseType
    estimated_learning_minutes: int = Field(ge=1, le=600)
    content_unit_count: int = Field(ge=1, le=200)
    current_medium: Medium
    previous_medium: PreviousMedium = "none"
    local_time_of_day: TimeOfDay
    session_duration_seconds: int = Field(ge=1)
    active_time_seconds: float = Field(ge=0)
    pause_count: int = Field(ge=0)
    seek_count: int = Field(ge=0)
    playback_speed_changes: int = Field(default=0, ge=0)
    content_completion_rate: float = Field(ge=0, le=100)
    interaction_count: int = Field(ge=0)
    recent_quiz_accuracy: Optional[float] = Field(default=None, ge=0, le=100)
    response_time_seconds: Optional[float] = Field(default=None, ge=0)
    previous_session_engagement: float = Field(default=0.5, ge=0, le=1)
    previous_same_medium_engagement: float = Field(default=0.5, ge=0, le=1)
    previous_medium_switches: int = Field(default=0, ge=0)
    previous_fatigue_rate: float = Field(default=0.25, ge=0, le=1)
    same_medium_streak: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def check_consistency(self):
        if self.active_time_seconds > self.session_duration_seconds:
            raise ValueError("active_time_seconds cannot be greater than session_duration_seconds")
        if (self.recent_quiz_accuracy is None) != (self.response_time_seconds is None):
            raise ValueError("send recent_quiz_accuracy and response_time_seconds together, or leave both null")
        return self


EXAMPLE_INPUT = {
    "student_medium_preference": "interactive",
    "subject_area": "computer_science",
    "content_difficulty": "hard",
    "course_type": "theory",
    "estimated_learning_minutes": 90,
    "content_unit_count": 12,
    "current_medium": "video",
    "previous_medium": "video",
    "local_time_of_day": "night",
    "session_duration_seconds": 2100,
    "active_time_seconds": 1150,
    "pause_count": 14,
    "seek_count": 9,
    "playback_speed_changes": 2,
    "content_completion_rate": 41.67,
    "interaction_count": 17,
    "recent_quiz_accuracy": 48.0,
    "response_time_seconds": 26.5,
    "previous_session_engagement": 0.52,
    "previous_same_medium_engagement": 0.55,
    "previous_medium_switches": 3,
    "previous_fatigue_rate": 0.4,
    "same_medium_streak": 4,
}

REQUEST_FORMAT = {
    "student_medium_preference": "string, required: video | text | audio | interactive",
    "subject_area": "string, required: mathematics | science | english | computer_science",
    "content_difficulty": "string, required: easy | medium | hard",
    "course_type": "string, required: theory | practical | mixed",
    "estimated_learning_minutes": "integer, required: 1 to 600",
    "content_unit_count": "integer, required: 1 to 200",
    "current_medium": "string, required: video | text | audio | interactive",
    "previous_medium": "string, optional (default none): video | text | audio | interactive | none (none = first session)",
    "local_time_of_day": "string, required: morning | afternoon | evening | night",
    "session_duration_seconds": "integer, required: >= 1",
    "active_time_seconds": "number, required: >= 0 and <= session_duration_seconds",
    "pause_count": "integer, required: >= 0",
    "seek_count": "integer, required: >= 0",
    "playback_speed_changes": "integer, optional (default 0): >= 0 (use 0 for text and interactive)",
    "content_completion_rate": "number, required: 0 to 100",
    "interaction_count": "integer, required: >= 0",
    "recent_quiz_accuracy": "number or null, optional: 0 to 100 (null when the session had no quiz; send together with response_time_seconds)",
    "response_time_seconds": "number or null, optional: >= 0 (average seconds per answer; null when the session had no quiz)",
    "previous_session_engagement": "number, optional (default 0.5): 0 to 1",
    "previous_same_medium_engagement": "number, optional (default 0.5): 0 to 1",
    "previous_medium_switches": "integer, optional (default 0): >= 0",
    "previous_fatigue_rate": "number, optional (default 0.25): 0 to 1",
    "same_medium_streak": "integer, optional (default 1): >= 1 (consecutive sessions in the current medium)",
}

RESPONSE_FORMAT = {
    "current_medium": "string",
    "recommended_medium": "string, best alternative when action is switch_format, otherwise the current medium",
    "medium_scores": "object, recommender score for each medium (sums to 1)",
    "note": "string",
}

NOTE = "Trained on synthetic data. The prediction is a simulated estimate, not a validated measure of real fatigue."


class PrettyJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return json.dumps(content, indent=2, ensure_ascii=False).encode("utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_FILE.exists():
        with open(MODEL_FILE, "rb") as f:
            state["bundle"] = pickle.load(f)
    else:
        print(f"WARNING: model file not found: {MODEL_FILE}")
        print("Train it first: uv run python model/Contextual-Medium-Fatigue-Compensator-train.py")
    yield
    state.clear()


app = FastAPI(
    title=ALGORITHM_NAME,
    version="1.0.0",
    lifespan=lifespan,
    default_response_class=PrettyJSONResponse,
)


def build_features(req: PredictRequest, bundle: dict) -> pd.DataFrame:
    row = req.model_dump()

    quiz_available = int(row["recent_quiz_accuracy"] is not None)
    if not quiz_available:
        fills = bundle["quiz_fill_values"][row["current_medium"]]
        row["recent_quiz_accuracy"] = fills["recent_quiz_accuracy"]
        row["response_time_seconds"] = fills["response_time_seconds"]
    row["quiz_available"] = quiz_available

    row["is_first_session"] = int(row["previous_medium"] == "none")
    if row["is_first_session"]:  # same values the training data uses for a first session
        row.update(previous_session_engagement=0.5, previous_same_medium_engagement=0.5,
                   previous_medium_switches=0, previous_fatigue_rate=0.25, same_medium_streak=1)

    return pd.DataFrame([row])[bundle["feature_columns"]]


def run_prediction(req: PredictRequest, bundle: dict) -> dict:
    X = build_features(req, bundle)  # CatBoost accepts the original DataFrame with native categorical columns
    probability = float(bundle["fatigue_model"].predict_proba(X)[0, 1])
    threshold = float(bundle["threshold"])
    fatigued = probability >= threshold

    scores = bundle["recommender_model"].predict_proba(X)[0]
    medium_scores = {m: round(float(s), 4) for m, s in zip(bundle["medium_classes"], scores)}

    current = req.current_medium
    if fatigued:
        alternatives = {m: s for m, s in medium_scores.items() if m != current}
        recommended = max(alternatives, key=alternatives.get)
    else:
        recommended = current

    return {
        "current_medium": current,
        "medium_change_required": "Yes" if fatigued else "No",
        **({"suggested_medium": recommended} if fatigued else {})

    }

def post_request_info() -> dict:
    return {
        "method": "POST",
        "url": f"http://localhost:{PORT}/predict",
        "headers": {"Content-Type": "application/json"},
        "request_format": REQUEST_FORMAT,
        "example_input": EXAMPLE_INPUT,
        "response_format": RESPONSE_FORMAT,
    }


@app.get("/")
def home():
    bundle = state.get("bundle")
    example_output = None
    if bundle is not None:
        example_output = run_prediction(PredictRequest(**EXAMPLE_INPUT), bundle)
    return {
        "algorithm_name": ALGORITHM_NAME,
        "description": (
            "Adaptive learning algorithm that monitors session activity and predicts whether the "
            "learner is getting fatigued with the current content format (video, text, audio or "
            "interactive). When fatigue is predicted it recommends an alternative format for the same topic."
        ),
        "status": {
            "model_loaded": bundle is not None,
            "port": PORT,
            "decision_threshold": bundle["threshold"] if bundle else None,
            "trained_at": bundle["trained_at"] if bundle else None,
        },
        "get_request_format": {
            "method": "GET",
            "url": f"http://localhost:{PORT}/",
            "body": None,
            "returns": "this JSON page",
            "also_available": {"method": "GET", "url": f"http://localhost:{PORT}/predict",
                               "returns": "the POST /predict request format and an example input"},
        },
        "post_request_format": post_request_info(),
        "example_input": EXAMPLE_INPUT,
        "example_output": example_output,
    }


@app.get("/predict")
def predict_info():
    return {
        "algorithm_name": ALGORITHM_NAME,
        "message": "Send a POST request with a JSON body to /predict.",
        "post_request_format": post_request_info(),
        "example_input": EXAMPLE_INPUT,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    bundle = state.get("bundle")
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Model file not found. Train first: "
                   "uv run python model/Contextual-Medium-Fatigue-Compensator-train.py",
        )
    return run_prediction(req, bundle)

@app.get("/health")
def health():
    bundle = state.get("bundle")
    return {
        "status": "ok" if bundle is not None else "model_not_loaded",
        "model_loaded": bundle is not None
    }

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=PORT)
