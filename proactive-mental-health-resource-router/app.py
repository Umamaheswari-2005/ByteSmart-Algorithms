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
from pydantic import BaseModel, ConfigDict, Field, StrictBool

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
    needs: list[Need] = Field(default_factory=list, max_length=MAX_NEEDS,
                              description="Topics the student wants help with.")
    free_text: Optional[str] = Field(None, max_length=MAX_FREE_TEXT_CHARS,
                                     description="Optional short description in the student's own words.")
    sleep_difficulty: Optional[Frequency] = Field(None, description="Trouble with sleep: how often?")
    academic_overwhelm: Optional[Frequency] = Field(None, description="Feeling overwhelmed by academic work: how often?")
    difficulty_relaxing: Optional[Frequency] = Field(None, description="Trouble relaxing: how often?")
    worry_control: Optional[Frequency] = Field(None, description="Not being able to control worrying: how often?")
    wants_professional_support: Optional[StrictBool] = Field(None, description="True if the student wants professional-support information.")
    region: Optional[Region] = Field(None, description="Where the student is, so region-limited services are only shown when available.")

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
    relevance_score: Optional[float] = Field(None, description="Match quality, NOT a risk score or probability.")
    why_recommended: list[str]


class RecommendResponse(BaseModel):
    status: str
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
        problems = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body", "message": e["msg"], "type": e["type"]}
                    for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": problems,
                            "note": "Submitted values are intentionally not echoed back."})

    @app.get("/")
    def home(request: Request):
        """Home page: what this service is, plus whether the saved model and files loaded."""
        engine = request.app.state.engine
        model_p, cat_p, rules_p = request.app.state.paths
        body = {
            "service": "Proactive Mental Health Resource Router",
            "purpose": "Supportive resource navigation. Not a diagnosis, not a risk score, not a crisis service.",
            "status": "ok" if engine else "degraded",
            "usage": "POST /recommend with a JSON body (see /docs for the fields).",
            "model_file_found": model_p.is_file(),
            "catalogue_file_found": cat_p.is_file(),
            "rules_file_found": rules_p.is_file(),
            "model_loaded": engine is not None,
            "model_matches_catalogue": engine is not None,
            "ranking_ready": engine is not None,
            "ranking_source": "pickle" if engine else None,
            "resource_count": len(engine.resources) if engine else 0,
            "model_built_at_utc": engine.info()["model_built_at_utc"] if engine else None,
            "warnings": engine.load_warnings if engine else [],
            "problem": request.app.state.load_error,
            "cleaned_dataset_present": CLEANED_DATASET_PATH.is_file(),
            "note": "The cleaned survey dataset is not needed at runtime.",
        }
        return JSONResponse(status_code=200 if engine else 503, content=body)

    @app.get("/health")
    def health(request: Request):
        """Small health check: is the saved model loaded and usable?"""
        engine = request.app.state.engine
        ok = engine is not None
        return JSONResponse(
            status_code=200 if ok else 503,
            content={
                "status": "ok" if ok else "degraded",
                "model_loaded": ok,
                "resource_count": len(engine.resources) if ok else 0,
                "problem": request.app.state.load_error,
            },
        )	

    @app.post("/recommend", response_model=RecommendResponse)
    def recommend(req: RecommendRequest, request: Request):
        engine = request.app.state.engine
        if engine is None:
            raise HTTPException(status_code=503, detail=[{"message": "The saved model is not loaded. Open / to see the problem."}])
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
