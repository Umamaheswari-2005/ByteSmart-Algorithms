"""
Curriculum Effectiveness API (FastAPI, port 9230).

    python app.py                       # serves on http://0.0.0.0:9230   (docs: /docs)
    uv run uvicorn app:app --port 9230

Endpoints
    GET  /health           readiness (model loaded)
    GET  /summary          population-level effect summary of the trained model
    POST /predict          one student  -> expected score gain if the student completes the asset
    POST /predict/batch    up to 1,000 students

Inputs are the 14 pre-assignment columns (see README "Feature dictionary"). Requests are validated against the
logic of the LMS window (e.g. active_days <= logins <= clicks, completions <= accesses <= 2) so impossible
records are rejected instead of silently scored. Every prediction also reports a low-overlap / out-of-range flag.
"""
from __future__ import annotations

import importlib.util
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parent
PORT = 9230
OBS_DAYS = 9            # LMS observation window used at training time
N_PRIOR_ASSETS = 2      # assets released before the focal asset
MAX_BATCH = 1000


def _load_train_module():
    """Single source of truth for feature engineering: the training script itself."""
    path = ROOT / "model" / "curriculum-effectiveness-train.py"
    spec = importlib.util.spec_from_file_location("cee_train", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cee_train"] = mod
    spec.loader.exec_module(mod)
    return mod


train = _load_train_module()


class StudentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    student_id: str | None = None
    age: int = Field(ge=14, le=60)
    education_level: Literal["K12", "University"]
    academic_year: Literal["Year_1", "Year_2", "Year_3"]
    days_since_enrollment: int = Field(ge=0, le=1000, description="assignment date - enrolment date")
    previous_academic_score: float = Field(ge=0, le=100)
    previous_subject_score: float = Field(ge=0, le=100)
    prior_attempts: int = Field(ge=0, le=10)
    baseline_score: float = Field(ge=0, le=100, description="pre-assessment score taken before assignment")
    previous_login_count: int = Field(ge=0, le=500, description="sessions in the 9-day window")
    previous_active_days: int = Field(ge=0, le=OBS_DAYS, description="distinct days with >=1 session")
    previous_total_clicks: int = Field(ge=0, le=20000)
    previous_asset_access_count: int = Field(ge=0, le=N_PRIOR_ASSETS)
    previous_asset_completion_count: int = Field(ge=0, le=N_PRIOR_ASSETS)
    average_session_duration: float = Field(ge=0, le=240, description="minutes; 0 when there was no session")

    @model_validator(mode="after")
    def _logic(self):
        if self.previous_active_days > self.previous_login_count:
            raise ValueError("previous_active_days cannot exceed previous_login_count")
        if self.previous_total_clicks < self.previous_login_count:
            raise ValueError("previous_total_clicks must be >= previous_login_count (>=1 click per session)")
        if self.previous_asset_completion_count > self.previous_asset_access_count:
            raise ValueError("previous_asset_completion_count cannot exceed previous_asset_access_count")
        if self.previous_login_count == 0 and (self.previous_total_clicks or self.average_session_duration
                                                or self.previous_asset_access_count):
            raise ValueError("with zero sessions, clicks, session duration and asset access must all be 0")
        return self


class Prediction(BaseModel):
    student_id: str | None = None
    predicted_effect_points: float
    benefit_segment: str
    estimated_completion_probability: float
    overlap_status: str
    out_of_range_features: list[str]
    warning: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = ROOT / "model" / "curriculum-effectiveness-model.pkl"
    if not path.exists():
        raise RuntimeError(f"{path} not found. Run: python model/curriculum-effectiveness-train.py")
    app.state.model = train.load_model(path)
    yield


app = FastAPI(title="Curriculum Effectiveness API", version="3.0.0", lifespan=lifespan,
              description="Expected post-assessment score gain from completing the focal learning asset "
                          "(causal-ML estimate trained on SYNTHETIC data).")


def _score(pkg, students: list[StudentInput]) -> list[Prediction]:
    raw = pd.DataFrame([s.model_dump(exclude={"student_id"}) for s in students])
    out = train.predict_effect(pkg, raw)
    preds = []
    for s, (_, r) in zip(students, out.iterrows()):
        warn = None
        if r.overlap_status == "low_overlap" or r.out_of_range_features:
            warn = ("Student lies in a sparsely observed region of the training data; the estimate is an "
                    "extrapolation and should not drive an individual decision.")
        preds.append(Prediction(student_id=s.student_id, predicted_effect_points=float(r.predicted_effect_points),
                                benefit_segment=r.benefit_segment,
                                estimated_completion_probability=float(r.estimated_completion_probability),
                                overlap_status=r.overlap_status, out_of_range_features=list(r.out_of_range_features),
                                warning=warn))
    return preds


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    return {"status": "ok", "model_version": request.app.state.model["version"]}


@app.get("/summary")
def summary(request: Request) -> dict:
    return request.app.state.model["summary"]


@app.post("/predict", response_model=Prediction)
def predict(student: StudentInput, request: Request) -> Prediction:
    return _score(request.app.state.model, [student])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(students: list[StudentInput], request: Request) -> list[Prediction]:
    if not 1 <= len(students) <= MAX_BATCH:
        raise HTTPException(status_code=422, detail=f"Send between 1 and {MAX_BATCH} students")
    return _score(request.app.state.model, students)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
