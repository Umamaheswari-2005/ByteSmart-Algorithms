#!/usr/bin/env python3
"""
Employer-candidate propensity matcher - FastAPI service (port 9201)

    python app.py                      # serves on http://0.0.0.0:9201
    open http://localhost:9201/docs    # Swagger UI

Endpoints
    GET  /health      liveness + model status
    GET  /model-info  training period, metrics, limitations
    POST /predict     score ONE resume against ONE job description
    POST /rank        score and rank MANY candidates for ONE job description

The score is a calibrated probability that this applicant ends up hired for this
job, in a pool like the one the model was trained on (see /model-info). It is a
decision-support signal, not a hiring decision; a human must review every outcome.

All parsing / feature code is imported from model/employer-candidate-propensity-matcher-train.py,
so serving uses exactly the code that produced the training features.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
PORT = 9201
log = logging.getLogger("propensity-matcher")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


core = _load_module("ecpm_core", ROOT / "model" / "employer-candidate-propensity-matcher-train.py")

Source = Literal["job_board", "company_site", "referral", "recruiter"]
MAX_TEXT = 30_000
MAX_CANDIDATES = 200
RECOMMENDATION = {"Strong": "Prioritise for interview", "Good": "Shortlist", "Moderate": "Review manually", "Low": "Low priority (human review still required)"}
DISCLAIMER = "Decision-support score only. Not a hiring decision; review by a human is required."


# ------------------------------- schemas ---------------------------------
class CandidateInput(BaseModel):
    resume_text: str = Field(..., min_length=20, max_length=MAX_TEXT, description="Full resume / profile text")
    candidate_id: Optional[str] = Field(None, max_length=100, description="Your own reference (echoed back)")
    experience_years: Optional[float] = Field(None, ge=0, le=60, description="Total years of experience (parsed from the resume if omitted)")
    expected_salary: Optional[float] = Field(None, gt=0, description="Annual expected salary, same currency as salary_budget_max")
    notice_period_days: Optional[int] = Field(None, ge=0, le=365)
    application_source: Optional[Source] = Field(None, description="Where the application came from")


class PredictRequest(CandidateInput):
    job_description: str = Field(..., min_length=20, max_length=MAX_TEXT, description="Complete job description")
    job_title: Optional[str] = Field(None, max_length=150, description="Derived from the job description if omitted")
    salary_budget_max: Optional[float] = Field(None, gt=0, description="Maximum annual budget for the role")

    model_config = {"json_schema_extra": {"example": {
        "resume_text": "Python developer with 3 years of experience. Skilled in Python, SQL, Django, REST APIs, PostgreSQL, Docker and AWS. Developed backend applications and REST APIs.",
        "job_description": "We are hiring a Python Backend Developer with 2+ years of experience. Required skills include Python, Django, REST API development, SQL, PostgreSQL, Docker and AWS.",
        "experience_years": 3}}}


class PredictResponse(BaseModel):
    candidate_id: Optional[str] = None
    hiring_propensity_percent: float = Field(..., description="Calibrated probability of being hired, in %")
    probability: float
    average_applicant_percent: float = Field(..., description="Base hire rate of the training pool, for context")
    lift_vs_average: float
    fit_band: Literal["Strong", "Good", "Moderate", "Low"]
    recommendation: str
    candidate_skills: list[str]
    job_required_skills: list[str]
    job_preferred_skills: list[str]
    matched_skills: list[str]
    unmatched_job_skills: list[str]
    experience_years: Optional[float]
    required_experience_years: Optional[float]
    reasons: list[str]
    warnings: list[str]
    feature_values: dict[str, Optional[float]]
    model_version: str
    disclaimer: str = DISCLAIMER


class RankRequest(BaseModel):
    job_description: str = Field(..., min_length=20, max_length=MAX_TEXT)
    job_title: Optional[str] = Field(None, max_length=150)
    salary_budget_max: Optional[float] = Field(None, gt=0)
    candidates: list[CandidateInput] = Field(..., min_length=1, max_length=MAX_CANDIDATES)


class RankedCandidate(BaseModel):
    rank: int
    candidate_id: Optional[str]
    hiring_propensity_percent: float
    fit_band: str
    matched_skills: list[str]
    missing_required_skills: list[str]
    reasons: list[str]
    warnings: list[str]


class RankResponse(BaseModel):
    job_title: str
    ranked: list[RankedCandidate]
    model_version: str
    disclaimer: str = DISCLAIMER


# ------------------------------- app -------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = None
    try:
        app.state.bundle = core.load_bundle()
        log.info("model loaded: %s (trained %s)", app.state.bundle["model_name"], app.state.bundle["created_at"])
    except FileNotFoundError:
        log.error("model file missing - run: python model/employer-candidate-propensity-matcher-train.py")
    except Exception:  # noqa: BLE001
        log.exception("model failed to load")
    yield


app = FastAPI(
    title="Employer-Candidate Propensity Matcher",
    description="Calibrated probability that a candidate is hired for a job, with explanations. Decision support only.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "*").split(","), allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    log.exception("unhandled error")
    return JSONResponse(status_code=500, content={"detail": "Internal error while scoring."})


def _bundle(request: Request) -> dict:
    b = request.app.state.bundle
    if b is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train it first: python model/employer-candidate-propensity-matcher-train.py")
    return b


def _version(b: dict) -> str:
    return f"{b['model_name']} | trained {b['created_at']}"


@app.get("/")
def home():
    return {"service": "Employer-Candidate Propensity Matcher", "status": "running", "docs": "/docs", "port": PORT}


@app.get("/health")
def health(request: Request):
    b = request.app.state.bundle
    return {"status": "healthy" if b else "model_not_loaded", "model": b["model_name"] if b else None, "trained_at": b["created_at"] if b else None}


@app.get("/model-info")
def model_info(request: Request):
    b = _bundle(request)
    return {
        "model": b["model_name"], "trained_at": b["created_at"], "training_period": b["train_period"],
        "features": b["features"], "average_applicant_hire_rate": b["base_rate"], "band_cutoffs_as_lift_vs_average": b["bands"],
        "test_metrics_future_unseen_jobs": b["test_metrics"], "test_ranking": b["test_ranking"],
        "trained_on": "synthetic ATS data (no real hiring outcomes)",
        "limitations": [
            "Trained on simulated hiring outcomes; re-train on your own ATS history before relying on the numbers.",
            "Probability is relative to a pool of ~20-25 applicants per opening; it is not the chance of passing a single interview.",
            "Skills are recognised from a fixed lexicon (~250 skills); unknown skills are ignored.",
            "No protected attributes are used; run a bias audit on real outcomes before production use.",
        ],
    }


def _record(c: CandidateInput, job_description: str, job_title: Optional[str], budget: Optional[float]) -> dict:
    return dict(resume_text=c.resume_text, job_description=job_description, job_title=job_title, experience_years=c.experience_years,
                expected_salary=c.expected_salary, salary_budget_max=budget, notice_period_days=c.notice_period_days,
                application_source=c.application_source)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    b = _bundle(request)
    try:
        r = core.score_records(b, [_record(req, req.job_description, req.job_title, req.salary_budget_max)])[0]
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    d = r["details"]
    return PredictResponse(
        candidate_id=req.candidate_id, hiring_propensity_percent=round(100 * r["probability"], 2), probability=round(r["probability"], 5),
        average_applicant_percent=round(100 * b["base_rate"], 2), lift_vs_average=round(r["lift_vs_average"], 2), fit_band=r["fit_band"],
        recommendation=RECOMMENDATION[r["fit_band"]], candidate_skills=d["resume_skills"], job_required_skills=d["required_skills"],
        job_preferred_skills=d["preferred_skills"], matched_skills=sorted(set(d["matched_required"]) | set(d["matched_preferred"])),
        unmatched_job_skills=sorted(set(d["missing_required"]) | set(d["missing_preferred"])), experience_years=d["experience_years"],
        required_experience_years=d["required_experience_min"], reasons=r["reasons"], warnings=r["warnings"], feature_values=r["features"],
        model_version=_version(b))


@app.post("/rank", response_model=RankResponse)
def rank(req: RankRequest, request: Request):
    b = _bundle(request)
    records = [_record(c, req.job_description, req.job_title, req.salary_budget_max) for c in req.candidates]
    try:
        results = core.score_records(b, records)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    order = sorted(range(len(results)), key=lambda i: -results[i]["probability"])
    ranked = []
    for pos, i in enumerate(order, 1):
        r, d = results[i], results[i]["details"]
        ranked.append(RankedCandidate(rank=pos, candidate_id=req.candidates[i].candidate_id or f"candidate_{i + 1}",
                                      hiring_propensity_percent=round(100 * r["probability"], 2), fit_band=r["fit_band"],
                                      matched_skills=sorted(set(d["matched_required"]) | set(d["matched_preferred"])),
                                      missing_required_skills=d["missing_required"], reasons=r["reasons"], warnings=r["warnings"]))
    title = results[0]["details"]["job_title"]
    return RankResponse(job_title=title, ranked=ranked, model_version=_version(b))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
