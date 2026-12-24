"""FastAPI app for the Proactive Mental Health Resource Router.

Endpoints: GET / (home + health) and POST /recommend.
Run with:  uv run python app.py   (port 9112)
The recommender is loaded from the saved model in model/ (build it first, see README).
Privacy: request bodies are never logged and never sent to any external service.
The result is supportive information, not a diagnosis.
"""
from __future__ import annotations

import importlib.util
import logging
import socket
import sys
from enum import Enum
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PREFIX = "proactive-mental-health-resource-router-"
RECOMMENDER_FILE = ROOT / "model" / f"{PREFIX}recommender.py"
_MODULE_NAME = "resource_router_recommender"


def load_recommender_module():
    """The recommender file name has hyphens, so a normal `import` is impossible. Load it by path."""
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, RECOMMENDER_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module  # register first (dataclasses need it)
    spec.loader.exec_module(module)
    return module


rec = load_recommender_module()
FREQUENCY_LEVELS, MAX_FREE_TEXT_CHARS, MAX_NEEDS = rec.FREQUENCY_LEVELS, rec.MAX_FREE_TEXT_CHARS, rec.MAX_NEEDS
SUPPORTED_NEEDS, SUPPORTED_REGIONS = rec.SUPPORTED_NEEDS, rec.SUPPORTED_REGIONS
InputValidationError, ResourceLoadError, ResourceRouter = rec.InputValidationError, rec.ResourceLoadError, rec.ResourceRouter
validate_input = rec.validate_input
MODEL_PATH, CATALOGUE_PATH, RULES_PATH = rec.MODEL_PATH, rec.CATALOGUE_PATH, rec.RULES_PATH
CLEANED_DATASET_PATH = DATA / f"{PREFIX}cleaned-dataset.csv"  # informational only; not needed at runtime
PORT = 9112

log = logging.getLogger("resource_router")

Need = Enum("Need", {n: n for n in SUPPORTED_NEEDS}, type=str)
Frequency = Enum("Frequency", {f: f for f in FREQUENCY_LEVELS}, type=str)
Region = Enum("Region", {r: r for r in SUPPORTED_REGIONS}, type=str)


class RecommendRequest(BaseModel):
    """What the student tells us. Every field is optional, but at least one must be given."""
    # extra="forbid": unsupported fields are rejected, not silently ignored
    needs: Optional[list[Need]] = Field(default_factory=list, max_length=MAX_NEEDS,
                              description="Topics the student wants help with.")
    free_text: Optional[str] = Field(None, max_length=MAX_FREE_TEXT_CHARS,
                                     description="Optional short description in the student's own words.")
    sleep_difficulty: Optional[Frequency] = Field(None, description="Trouble with sleep: how often?")
    academic_overwhelm: Optional[Frequency] = Field(None, description="Feeling overwhelmed by academic work: how often?")
    difficulty_relaxing: Optional[Frequency] = Field(None, description="Trouble relaxing: how often?")
    worry_control: Optional[Frequency] = Field(None, description="Not being able to control worrying: how often?")
    wants_professional_support: Optional[StrictBool] = Field(None, description="True if the student wants professional-support information.")
    region: Optional[Region] = Field(None, description="Where the student is, so region-limited services are only shown when available.")

    @field_validator("needs", mode="before")
    @classmethod
    def normalize_needs(cls, value):
        if isinstance(value, list):
            return [item.strip().lower() if isinstance(item, str) else item for item in value]
        return value

    @field_validator("sleep_difficulty", "academic_overwhelm", "difficulty_relaxing", "worry_control", "region", mode="before")
    @classmethod
    def normalize_enum_fields(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "needs": ["sleep_difficulties"], "sleep_difficulty": "more_than_half_the_days", "region": "in"}})


class CategoryOut(BaseModel):
    category: str
    label: str
    match_strength: float
    triggered_by: list[str]


class RecommendationOut(BaseModel):
    resource_id: str
    name: str
    category: str
    description: str
    intended_use: str
    url: str
    source_organisation: str
    availability_notes: str
    verification_status: str
    availability_status: str
    regional_eligibility_status: str
    content_verification_status: str
    owner_verification_status: str
    source_authority_status: str
    url_reachability_status: str
    institutional_availability: str
    individual_eligibility: str
    service_availability: str
    resource_type: str
    intended_audience: str
    scoring_details: dict[str, float]
    relevance_score: Optional[float] = Field(None, description="Match quality, NOT a risk score or probability.")
    why_recommended: list[str]


class RecommendResponse(BaseModel):
    status: str
    resource_state: str
    message: str
    clarifying_question: Optional[str]
    matched_categories: list[CategoryOut]
    recommendations: list[RecommendationOut]
    safety_notice: dict
    disclaimer: str
    choice_note: str
    score_note: str


def create_app(model_path: Path = MODEL_PATH, catalogue_path: Path = CATALOGUE_PATH,
               rules_path: Path = RULES_PATH) -> FastAPI:
    """Build the app. The saved model (.pkl) is loaded and checked ONCE here, not on every request."""
    app = FastAPI(title="Proactive Mental Health Resource Router", version="0.1.0",
                  description="Supportive resource navigation. Not a diagnosis and not a crisis service.")
    app.state.engine = None
    app.state.load_error = None
    app.state.paths = (Path(model_path), Path(catalogue_path), Path(rules_path))
    try:
        app.state.engine = ResourceRouter.load(model_path, catalogue_path, rules_path)
    except ResourceLoadError as exc:
        app.state.load_error = str(exc)
        log.error("Could not load resources: %s", exc)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        # Build our own message so submitted values are never echoed back.
        allowed_fields = set(RecommendRequest.model_fields)
        problems = []
        for error in exc.errors():
            path = [str(p) for p in error["loc"][1:]]
            field = ".".join(path) if path and path[0] in allowed_fields else "body"
            problems.append({"field": field, "message": error["msg"], "type": error["type"]})
        return JSONResponse(status_code=422, content={"detail": problems,
                            "note": "Submitted values are intentionally not echoed back."})

    @app.exception_handler(Exception)
    async def internal_error_handler(request: Request, exc: Exception):
        log.error("Unexpected request-processing failure (%s)", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "Internal processing error."})

    @app.middleware("http")
    async def privacy_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/")
    def home(request: Request):
        """Home page: what this service is, plus whether the saved model and files loaded."""
        engine = request.app.state.engine
        model_p, cat_p, rules_p = request.app.state.paths
        info = engine.info() if engine else {}
        verified_ready = bool(info.get("verified_resource_ready"))
        ready = bool(engine and info.get("ranking_ready") and verified_ready)
        body = {
            "service": "Proactive Mental Health Resource Router",
            "purpose": "Supportive resource navigation. Not a diagnosis, not a risk score, not a crisis service.",
            "status": "ok" if ready else "degraded",
            "process_available": True,
            "configuration_valid": engine is not None,
            "catalogue_valid": engine is not None,
            "usage": "POST /recommend with a JSON body (see /docs for the fields).",
            "model_file_found": model_p.is_file(),
            "catalogue_file_found": cat_p.is_file(),
            "rules_file_found": rules_p.is_file(),
            "model_loaded": engine is not None,
            "model_matches_catalogue": bool(info.get("model_matches_catalogue")),
            "ranking_ready": bool(info.get("ranking_ready")),
            "verified_resource_ready": verified_ready,
            "verified_resource_count": info.get("verified_resource_count", 0),
            "verified_service_resource_count": info.get("verified_service_resource_count", 0),
            "unverified_resource_count": info.get("unverified_resource_count", 0),
            "catalogue_coverage": info.get("catalogue_coverage", {}),
            "ranking_source": "pickle" if engine else None,
            "resource_count": len(engine.resources) if engine else 0,
            "model_built_at_utc": info.get("model_built_at_utc"),
            "warnings": engine.load_warnings if engine else [],
            "problem": None if ready else "The model or verified resource set is not ready for service delivery.",
            "cleaned_dataset_present": CLEANED_DATASET_PATH.is_file(),
            "note": "The cleaned survey dataset is not needed at runtime.",
        }
        return JSONResponse(status_code=200 if ready else 503, content=body)

    @app.get("/health")
    def health(request: Request):
        """Small health check: is the saved model loaded and usable?"""
        engine = request.app.state.engine
        info = engine.info() if engine else {}
        ready = bool(engine and info.get("ranking_ready") and info.get("verified_resource_ready"))
        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": "ok" if ready else "degraded",
                "process_available": True,
                "configuration_valid": engine is not None,
                "catalogue_valid": engine is not None,
                "model_loaded": engine is not None,
                "model_matches_catalogue": bool(info.get("model_matches_catalogue")),
                "ranking_ready": bool(info.get("ranking_ready")),
                "verified_resource_ready": bool(info.get("verified_resource_ready")),
                "resource_count": len(engine.resources) if engine else 0,
                "verified_resource_count": info.get("verified_resource_count", 0),
                "verified_service_resource_count": info.get("verified_service_resource_count", 0),
                "unverified_resource_count": info.get("unverified_resource_count", 0),
                "catalogue_coverage": info.get("catalogue_coverage", {}),
                "problem": None if ready else "The model or verified resource set is not ready for service delivery.",
            },
        )	

    @app.post("/recommend", response_model=RecommendResponse)
    def recommend(req: RecommendRequest, request: Request):
        engine = request.app.state.engine
        if engine is None:
            raise HTTPException(status_code=503, detail=[{"message": "The recommendation service is not configured."}])
        try:
            student = validate_input(req.model_dump(mode="json", exclude_none=True))
        except InputValidationError as exc:
            raise HTTPException(status_code=422, detail=[{"message": p} for p in exc.problems])
        return engine.recommend(student)

    return app


app = create_app()


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) != 0


if __name__ == "__main__":
    import uvicorn

    if not port_is_free(PORT):
        sys.exit(f"ERROR: port {PORT} is already in use. Stop the other program or free the port; "
                 "this app will not silently switch ports.")
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="127.0.0.1", port=PORT)
