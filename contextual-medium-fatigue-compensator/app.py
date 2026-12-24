r"""
Contextual Medium Fatigue Compensator - FastAPI service (port 9108)

Commands:
    uv sync
    uv run python app.py

What this code does:
    1. Verifies a pinned SHA-256 digest before loading the checked-in model artifact.
    2. GET  /         -> JSON home page: algorithm name, GET and POST request formats,
                         example input and example output.
    3. GET  /predict  -> JSON description of how to call POST /predict, with an example input.
    4. POST /predict  -> validates the request and model outputs, then returns an
                         availability-aware recommendation or a structured abstention.
"""

import json
import hashlib
import hmac
import math
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator
from feature_contract import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION, canonical_feature_frame

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "model" / "contextual-medium-fatigue-compensator-model.pkl"
MODEL_MANIFEST = MODEL_FILE.with_suffix(".manifest.json")
ALGORITHM_NAME = "Contextual Medium Fatigue Compensator"
PORT = int(os.getenv("CMFC_PORT", "9108"))
# This digest pins the checked-in artifact before pickle deserialization. A release
# that retrains the model must update this value through a reviewed source change.
TRUSTED_MODEL_SHA256 = "8a2adc4a2e91c5d70be079351561550c708bc299d650b056bdfe1a2e68a71e48"

state: dict = {}
PRODUCTION_MODE = os.getenv("CMFC_ENV", "development").lower() == "production"
MAX_REQUEST_BYTES = int(os.getenv("CMFC_MAX_REQUEST_BYTES", "65536"))
if not 1 <= MAX_REQUEST_BYTES <= 1_048_576:
    raise RuntimeError("CMFC_MAX_REQUEST_BYTES must be between 1 and 1048576")

Medium = Literal["video", "text", "audio", "interactive"]
PreviousMedium = Literal["video", "text", "audio", "interactive", "none"]
TimeOfDay = Literal["morning", "afternoon", "evening", "night"]
Subject = Literal["mathematics", "science", "english", "computer_science"]
Difficulty = Literal["easy", "medium", "hard"]
CourseType = Literal["theory", "practical", "mixed"]


class PredictRequest(BaseModel):
    model_config = {"extra": "forbid", "allow_inf_nan": False}
    student_medium_preference: Medium
    subject_area: Subject
    content_difficulty: Difficulty
    course_type: CourseType
    estimated_learning_minutes: int = Field(ge=1, le=600)
    content_unit_count: int = Field(ge=1, le=200)
    current_medium: Medium
    previous_medium: PreviousMedium = "none"
    local_time_of_day: TimeOfDay
    session_duration_seconds: int = Field(ge=120, le=86400)
    active_time_seconds: float = Field(ge=0, le=86400)
    pause_count: int = Field(ge=0, le=10000)
    seek_count: int = Field(ge=0, le=10000)
    playback_speed_changes: int = Field(default=0, ge=0, le=10000)
    content_completion_rate: float = Field(ge=0, le=100)
    interaction_count: int = Field(ge=0, le=100000)
    recent_quiz_accuracy: Optional[float] = Field(default=None, ge=0, le=100)
    response_time_seconds: Optional[float] = Field(default=None, ge=0, le=86400)
    previous_session_engagement: float = Field(default=0.5, ge=0, le=1)
    previous_same_medium_engagement: float = Field(default=0.5, ge=0, le=1)
    previous_medium_switches: int = Field(default=0, ge=0, le=10000)
    previous_fatigue_rate: float = Field(default=0.25, ge=0, le=1)
    same_medium_streak: int = Field(default=1, ge=1, le=10000)
    available_media: list[Medium] = Field(default_factory=list, max_length=4, description="Development-only caller declaration; production uses ContentProvider")
    objective_equivalent_media: list[Medium] = Field(default_factory=list, max_length=4, description="Development-only caller declaration; production uses ContentProvider")
    accessibility_supported_media: list[Medium] = Field(default_factory=list, max_length=4, description="Development-only caller declaration; production uses ContentProvider")
    learner_override: Optional[Medium] = Field(default=None, description="Learner-selected format; must be available and supported")

    @model_validator(mode="after")
    def check_consistency(self):
        if self.active_time_seconds > self.session_duration_seconds:
            raise ValueError("active_time_seconds cannot be greater than session_duration_seconds")
        if (self.recent_quiz_accuracy is None) != (self.response_time_seconds is None):
            raise ValueError("send recent_quiz_accuracy and response_time_seconds together, or leave both null")
        for field_name in ("available_media", "objective_equivalent_media", "accessibility_supported_media"):
            values = getattr(self, field_name)
            if len(values) != len(set(values)):
                raise ValueError(f"{field_name} must not contain duplicates")
        if self.learner_override is not None and self.learner_override not in self.available_media:
            raise ValueError("learner_override must be listed in available_media")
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
    "session_duration_seconds": "integer, required: 120 to 86400",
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
    "available_media": "array of supported formats; development caller declaration only",
    "objective_equivalent_media": "array of supported formats; development caller declaration only",
    "accessibility_supported_media": "array of supported formats; development caller declaration only",
    "learner_override": "optional supported format listed in available_media",
}

RESPONSE_FORMAT = {
    "api_version": "1.1.0",
    "model_version": "string",
    "feature_schema_version": "string",
    "current_medium": "video | text | audio | interactive",
    "fatigue_score": "number in [0, 1], synthetic model score only",
    "decision_status": "possible_medium_specific_fatigue | no_supported_signal",
    "recommendation_status": "fatigue_not_detected | no_available_alternative | abstained | recommendation_available | learner_override",
    "suggested_medium": "medium or null",
    "medium_scores": "object keyed by medium, probabilities sum to 1",
    "reason_code": "string",
    "automatic_switch_performed": "always false; content delivery integration is not configured",
}

NOTE = "Trained on synthetic data. The prediction is a simulated estimate, not a validated measure of real fatigue."


class PrettyJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return json.dumps(content, indent=2, ensure_ascii=False).encode("utf-8")


class PredictResponse(BaseModel):
    api_version: Literal["1.1.0"]
    model_version: str
    feature_schema_version: str
    current_medium: Medium
    fatigue_score: float = Field(ge=0, le=1)
    decision_status: Literal["possible_medium_specific_fatigue", "no_supported_signal"]
    recommendation_status: Literal["fatigue_not_detected", "no_available_alternative", "abstained", "recommendation_available", "learner_override"]
    suggested_medium: Optional[Medium]
    medium_scores: dict[Medium, float]
    reason_code: str
    automatic_switch_performed: Literal[False]


class RequestSizeLimitMiddleware:
    """Enforce a bounded in-memory request body, including chunked requests."""
    def __init__(self, app, max_bytes: int = MAX_REQUEST_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("method") == "POST":
            chunks = []
            total = 0
            too_large = False
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                if message["type"] == "http.request":
                    total += len(message.get("body", b""))
                    if total > self.max_bytes:
                        too_large = True
                        chunks.clear()
                    elif not too_large:
                        chunks.append(message)
                    if not message.get("more_body", False):
                        break
            if too_large:
                response = JSONResponse(status_code=413, content={"detail": {"code": "PAYLOAD_TOO_LARGE"}})
                await response(scope, receive, send)
                return
            messages = iter(chunks)

            async def replay_receive():
                try:
                    return next(messages)
                except StopIteration:
                    return {"type": "http.request", "body": b"", "more_body": False}

            await self.app(scope, replay_receive, send)
            return
        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_FILE.exists():
        digest = hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()
        if not hmac.compare_digest(digest, TRUSTED_MODEL_SHA256):
            print("ERROR: model artifact hash does not match the pinned release digest")
        else:
            try:
                manifest = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))
                if manifest.get("artifact_sha256") != digest:
                    raise ValueError("release manifest artifact digest mismatch")
                if manifest.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
                    raise ValueError("release manifest feature schema mismatch")
                manifest_threshold = manifest.get("threshold")
                if isinstance(manifest_threshold, bool) or not isinstance(manifest_threshold, (int, float)) or not math.isfinite(manifest_threshold):
                    raise ValueError("release manifest threshold is invalid")
                if PRODUCTION_MODE:
                    raise ValueError("production signature verification is not configured")
                with open(MODEL_FILE, "rb") as f:
                    bundle = pickle.load(f)
                validate_bundle(bundle)
                if manifest.get("model_version") != bundle.get("model_version"):
                    raise ValueError("release manifest model version mismatch")
                if float(manifest.get("threshold")) != float(bundle["threshold"]):
                    raise ValueError("release manifest threshold mismatch")
                state["bundle"] = bundle
                state["release_manifest"] = manifest
            except Exception as exc:
                # Do not expose artifact internals in API responses or logs.
                print(f"ERROR: model bundle rejected ({type(exc).__name__})")
    else:
        print(f"WARNING: model file not found: {MODEL_FILE}")
        print("Train it first: uv run python model/Contextual-Medium-Fatigue-Compensator-train.py")
    yield
    state.clear()


app = FastAPI(
    title=ALGORITHM_NAME,
    version="1.1.0",
    lifespan=lifespan,
    default_response_class=PrettyJSONResponse,
)
app.add_middleware(RequestSizeLimitMiddleware)


@app.exception_handler(RequestValidationError)
async def safe_validation_error(_request: Request, exc: RequestValidationError):
    # Avoid echoing submitted values, which may contain private learner data.
    errors = [{"location": list(error.get("loc", ())), "type": error.get("type", "invalid"),
               "message": error.get("msg", "Invalid request value.")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": {"code": "INVALID_REQUEST", "errors": errors}})


def validate_bundle(bundle: object) -> None:
    if not isinstance(bundle, dict):
        raise ValueError("bundle must be a mapping")
    required = {"fatigue_model", "recommender_model", "medium_classes", "threshold", "feature_columns", "quiz_fill_values"}
    if not required.issubset(bundle):
        raise ValueError("bundle is missing required fields")
    threshold = float(bundle["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("invalid threshold")
    if list(bundle["feature_columns"]) != FEATURE_COLUMNS:
        raise ValueError("artifact feature schema does not match the serving feature contract")
    classes = list(bundle["medium_classes"])
    if len(classes) != len(set(classes)) or set(classes) != {"video", "text", "audio", "interactive"}:
        raise ValueError("invalid recommender class vocabulary")
    model_classes = getattr(bundle["recommender_model"], "classes_", None)
    if model_classes is not None and list(model_classes) != classes:
        raise ValueError("recommender class ordering does not match metadata")
    fatigue_classes = getattr(bundle["fatigue_model"], "classes_", None)
    if fatigue_classes is not None and list(fatigue_classes) != [0, 1]:
        raise ValueError("fatigue classifier class ordering is invalid")


def require_prediction_auth(x_api_key: Optional[str] = Header(default=None)) -> None:
    """Require a configured API key in production; local development stays explicit."""
    expected = os.getenv("CMFC_API_KEY")
    if os.getenv("CMFC_ENV", "development").lower() == "production":
        if not expected:
            raise HTTPException(status_code=503, detail={"code": "AUTH_NOT_CONFIGURED"})
        if not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED"})
        missing = [name for name in ("identity_provider", "history_provider", "content_provider") if state.get(name) is None]
        if missing:
            raise HTTPException(status_code=503, detail={"code": "INTEGRATIONS_UNAVAILABLE", "dependencies": missing})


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

    try:
        features = canonical_feature_frame(pd.DataFrame([row]))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_FEATURES", "reason": str(exc)}) from None
    return features.loc[:, bundle["feature_columns"]]


def run_prediction(req: PredictRequest, bundle: dict) -> dict:
    X = build_features(req, bundle)  # CatBoost accepts the original DataFrame with native categorical columns
    raw_fatigue = bundle["fatigue_model"].predict_proba(X)
    if getattr(raw_fatigue, "shape", None) != (1, 2):
        raise HTTPException(status_code=503, detail={"code": "INVALID_MODEL_OUTPUT"})
    fatigue_values = [float(value) for value in raw_fatigue[0]]
    if (any(not math.isfinite(value) or value < 0 or value > 1 for value in fatigue_values)
            or not math.isclose(sum(fatigue_values), 1.0, rel_tol=1e-5, abs_tol=1e-5)):
        raise HTTPException(status_code=503, detail={"code": "INVALID_MODEL_OUTPUT"})
    probability = fatigue_values[1]
    threshold = float(bundle["threshold"])
    if not math.isfinite(probability) or not 0 <= probability <= 1 or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise HTTPException(status_code=503, detail={"code": "INVALID_MODEL_OUTPUT"})
    fatigued = probability >= threshold

    raw_scores = bundle["recommender_model"].predict_proba(X)
    classes = list(bundle["medium_classes"])
    if getattr(raw_scores, "shape", None) != (1, len(classes)):
        raise HTTPException(status_code=503, detail={"code": "INVALID_MODEL_OUTPUT"})
    scores = [float(value) for value in raw_scores[0]]
    if any(not math.isfinite(value) or value < 0 or value > 1 for value in scores) or not math.isclose(sum(scores), 1.0, rel_tol=1e-5, abs_tol=1e-5):
        raise HTTPException(status_code=503, detail={"code": "INVALID_MODEL_OUTPUT"})
    medium_scores = {medium: round(score, 6) for medium, score in zip(classes, scores)}

    current = req.current_medium
    recommended = current
    status = "fatigue_not_detected" if not fatigued else "no_available_alternative"
    reason = "threshold_not_met" if not fatigued else "no_verified_alternative"
    eligible = set(req.available_media) & set(req.objective_equivalent_media) & set(req.accessibility_supported_media)
    eligible.discard(current)
    if req.learner_override is not None:
        recommended = req.learner_override
        status, reason = "learner_override", "learner_selected_available_format"
    elif fatigued and eligible:
        # Stable tie breaking: preference first, then lexical medium name.
        preferred = req.student_medium_preference
        best_score = max(medium_scores[m] for m in eligible)
        tied = [m for m in eligible if math.isclose(medium_scores[m], best_score, rel_tol=0, abs_tol=1e-12)]
        recommended = preferred if preferred in tied else sorted(tied)[0]
        status, reason = "recommendation_available", "fatigue_threshold_met"
    elif fatigued:
        status, reason = "abstained", "no_alternative_passed_availability_accessibility_and_objective_checks"

    return {
        "api_version": "1.1.0",
        "model_version": str(bundle.get("model_version", bundle.get("trained_at", "unknown"))),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "current_medium": current,
        "fatigue_score": round(probability, 6),
        "decision_status": "possible_medium_specific_fatigue" if fatigued else "no_supported_signal",
        "recommendation_status": status,
        "suggested_medium": recommended if status in {"recommendation_available", "learner_override"} else None,
        "medium_scores": medium_scores,
        "reason_code": reason,
        "automatic_switch_performed": False,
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
            "Request-driven prototype that evaluates supplied session context and estimates whether "
            "the learner may be experiencing medium-specific fatigue. It suggests an alternative "
            "only when availability, accessibility and objective-equivalence inputs are provided."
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


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, _: None = Depends(require_prediction_auth)):
    bundle = state.get("bundle")
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Model file not found. Train first: "
                   "uv run python model/Contextual-Medium-Fatigue-Compensator-train.py",
        )
    try:
        return run_prediction(req, bundle)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=503, detail={"code": "INFERENCE_UNAVAILABLE"}) from None


@app.get("/live")
def live():
    return {"status": "alive"}


@app.get("/ready")
def ready():
    bundle = state.get("bundle")
    if bundle is None:
        raise HTTPException(status_code=503, detail={"status": "not_ready", "reason": "model_bundle_unavailable_or_rejected"})
    if PRODUCTION_MODE:
        missing = [name for name in ("identity_provider", "history_provider", "content_provider") if state.get(name) is None]
        if not os.getenv("CMFC_API_KEY"):
            missing.append("api_key")
        manifest = state.get("release_manifest", {})
        if manifest.get("signature_status") != "SIGNED":
            missing.append("verified_release_signature")
        if missing:
            raise HTTPException(status_code=503, detail={"status": "not_ready", "dependencies": missing})
    return {"status": "ready", "model_loaded": True, "feature_schema_version": FEATURE_SCHEMA_VERSION}

@app.get("/health")
def health():
    bundle = state.get("bundle")
    return {
        "status": "ok" if bundle is not None else "model_not_loaded",
        "model_loaded": bundle is not None
    }

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=PORT)
