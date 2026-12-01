"""FastAPI for predicting grant proposal funding success."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "yield_model_pipeline.pkl"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
REQUIRED_FIELDS = (
    "proposal_length",
    "requested_budget",
    "methodology_type",
    "agency",
    "strategic_alignment_score",
    "team_size",
    "avg_team_experience_years",
    "prior_grants_won",
    "avg_publication_count",
    "reviewer_focus_match",
)

PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
UnitScore = Annotated[float, Field(ge=0, le=1)]


class GrantProposal(BaseModel):
    """Input schema matching the trained grant proposal pipeline."""

    model_config = ConfigDict(extra="forbid")

    proposal_length: PositiveInt
    requested_budget: PositiveInt
    methodology_type: str = Field(min_length=1)
    agency: str = Field(min_length=1)
    strategic_alignment_score: UnitScore
    team_size: PositiveInt
    avg_team_experience_years: Annotated[float, Field(ge=0)]
    prior_grants_won: NonNegativeInt
    avg_publication_count: Annotated[float, Field(ge=0)]
    reviewer_focus_match: UnitScore


class PredictionResponse(BaseModel):
    funded_prediction: int
    funding_probability: float


model = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    yield
    model = None


app = FastAPI(
    title="Predictive Grant Funding Success Classifier API",
    version="1.0.0",
    description="Predicts grant proposal funding success from proposal and research-team features.",
    lifespan=lifespan,
)


@app.get("/")
def index():
    return {
        "service": "Predictive Grant Funding Success Classifier API",
        "status": "running",
        "port": int(os.getenv("PORT", "9103")),
        "endpoints": {"health": "GET /health", "predict": "POST /predict", "docs": "/docs"},
        "expected_fields": list(REQUIRED_FIELDS),
    }


@app.get("/health")
def health():
    return {"status": "ok" if model is not None else "starting", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(proposal: GrantProposal):
    if model is None:
        raise HTTPException(status_code=503, detail="The model is not loaded yet.")
    row = pd.DataFrame([proposal.model_dump()], columns=REQUIRED_FIELDS)
    try:
        prediction = int(model.predict(row)[0])
        probabilities = model.predict_proba(row)[0]
        class_index = list(model.classes_).index(1)
        probability = float(probabilities[class_index])
    except (ValueError, KeyError, IndexError) as exc:
        raise HTTPException(status_code=422, detail=f"Could not score proposal: {exc}") from exc
    return PredictionResponse(
        funded_prediction=prediction,
        funding_probability=round(probability, 4),
    )


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "9103")),
    )
