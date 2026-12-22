
"""Corporate Partnership Alignment Engine API (port 9111).

POST /match: university profile -> recommended companies.
POST /recommend: custom company profile -> recommended universities.
GET /recommend/{company_id}: existing company -> universities.
"""
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import re
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
DATA_DIR = ROOT / "data"

PREFIX = "corporate-partnership-alignment-engine-ml-algorithm-"
MODEL_METADATA_PATH = MODEL_DIR / (PREFIX + "model.json")
MODEL_ARRAYS_PATH = MODEL_DIR / (PREFIX + "model.npz")
logger = logging.getLogger("corporate_alignment")

from model.inference import MatchingModel
from model.scoring import OBJECTIVE_DESCRIPTIONS, objective_weights
from model.prediction_output import save_prediction_json


def normalize_text(value):
    value = str(value or "")

    replacements = {
        r"\bai\b": "artificial intelligence",
        r"\bml\b": "machine learning",
        r"\bdl\b": "deep learning",
        r"\bnlp\b": "natural language processing",
        r"\bllms?\b": "large language models",
    }

    for pattern, replacement in replacements.items():
        value = re.sub(
            pattern,
            replacement,
            value,
            flags=re.IGNORECASE,
        )

    return value


model = None
company_df = None
company_texts = []


def load_company_dataset():
    """Load the company CSV using supported project filenames."""

    candidates = [
        DATA_DIR / "company-profiles-active.csv",
        DATA_DIR / (PREFIX + "synthetic-company-dataset.csv"),
        DATA_DIR / "synthetic-company-dataset.csv",
    ]

    for csv_path in candidates:
        if csv_path.exists():
            frame = pd.read_csv(csv_path).fillna("")

            text_columns = [
                "industry",
                "company_description",
                "research_areas",
                "training_needs",
                "collaboration_interests",
            ]

            if "record_type" in frame and not frame["record_type"].astype(str).str.upper().str.contains("SYNTHETIC").all():
                verified_columns = [column for column in ("industry", "company_description", "research_areas", "training_needs", "collaboration_interests") if f"{column}_verification_status" in frame]
                if verified_columns:
                    frame = frame.copy()
                    for column in verified_columns:
                        frame.loc[~frame[f"{column}_verification_status"].astype(str).str.startswith("verified"), column] = ""

            texts = [normalize_text(" . ".join(str(row.get(column, "")) for column in text_columns)) for _, row in frame.iterrows()]

            return frame, texts, csv_path

    return None, [], candidates[0]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, company_df, company_texts

    model = None
    company_df = None
    company_texts = []

    try:
        model = MatchingModel.load_safe(MODEL_METADATA_PATH, MODEL_ARRAYS_PATH)

        logger.info("model_loaded", extra={"embedder": model.meta.get("embedder", "unknown")})

        company_df, company_texts, csv_path = load_company_dataset()

        if company_df is not None:
            if "company_id" not in company_df or company_df["company_id"].astype(str).tolist() != model.cids:
                raise ValueError("Company profile IDs/order do not match the fitted model artifact")
            logger.info("company_dataset_loaded", extra={"records": len(company_df), "path": str(csv_path)})
        else:
            raise FileNotFoundError(f"Company dataset not found: {csv_path}")

    except Exception as exc:
        logger.exception("service_startup_failed")
        raise RuntimeError("Required model or dataset could not be loaded") from exc

    yield

    model = None
    company_df = None
    company_texts = []


app = FastAPI(
    title="Corporate Partnership Alignment Engine",
    version="1.1.0",
    lifespan=lifespan,
)


# Request models
class UniversityProfileRequest(BaseModel):
    model_config = {"extra": "forbid"}
    description: str = Field(default="", max_length=10000)
    research_interests: list[str] = Field(default_factory=list, max_length=100)
    faculty_expertise: list[str] = Field(default_factory=list, max_length=100)
    graduate_skills: list[str] = Field(default_factory=list, max_length=200)
    academic_programs: list[str] = Field(default_factory=list, max_length=100)
    herd_research_fields: list[str] = Field(default_factory=list, max_length=100)
    graduation_outcomes: list[str] = Field(default_factory=list, max_length=100)
    graduation_related_information: list[str] = Field(default_factory=list, max_length=100)
    university_id: str = Field(default="", max_length=100)
    university_name: str = Field(default="", max_length=300)
    research_capability_summary: str = Field(default="", max_length=10000)
    partnership_objective: Literal["balanced", "research_sponsorship", "corporate_training", "hiring_pipeline"] = "balanced"
    k: int = Field(default=5, ge=1, le=120)


class CustomCompanyRequest(BaseModel):
    model_config = {"extra": "forbid"}
    company_name: str = Field(default="", max_length=300)
    description: str = Field(default="", max_length=10000)
    industry: str = Field(default="", max_length=500)
    research_areas: list[str] = Field(default_factory=list, max_length=100)
    research_projects: list[str] = Field(default_factory=list, max_length=100)
    training_needs: list[str] = Field(default_factory=list, max_length=100)
    collaboration_interests: list[str] = Field(default_factory=list, max_length=100)
    job_titles: list[str] = Field(default_factory=list, max_length=100)
    technology_stack: list[str] = Field(default_factory=list, max_length=100)
    required_skills: list[str] = Field(default_factory=list, max_length=200)
    partnership_objective: Literal["balanced", "research_sponsorship", "corporate_training", "hiring_pipeline"] = "balanced"
    k: int = Field(default=5, ge=1, le=60)


def require_model():
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model is not loaded. Check the safe model bundle and restart the API."
            ),
        )

    return model


def persist_prediction(**kwargs):
    try:
        return str(save_prediction_json(**kwargs))
    except OSError as exc:
        logger.exception("prediction_json_persistence_failed")
        raise HTTPException(status_code=500, detail="Recommendation was generated but its JSON prediction file could not be saved") from exc


def company_skill_sets(current):
    """Get required skill sets for each company."""

    if hasattr(current, "c_skills"):
        return [
            {
                str(skill).strip().lower()
                for skill in skills
                if str(skill).strip()
            }
            for skills in current.c_skills
        ]

    if (
        company_df is not None
        and "required_skills" in company_df.columns
    ):
        return [
            {
                skill.strip().lower()
                for skill in str(value).replace(";", ",").split(",")
                if skill.strip()
            }
            for value in company_df["required_skills"]
        ]

    return [set() for _ in current.cids]


def university_to_company_matches(current, payload):
    """Rank company profiles using the shared pair scorer and fixed artifact."""
    if company_df is None or not company_texts:
        raise HTTPException(status_code=503, detail="Company data is unavailable")

    raw_skills = sorted({str(skill).strip().casefold() for skill in payload.graduate_skills if str(skill).strip()})
    mapping = current.map_skills(raw_skills)
    university_skills = {term for entry in mapping.values() for term in entry["matched"]}
    objective = payload.partnership_objective
    if objective == "research_sponsorship":
        text_parts = [" ".join(payload.research_interests), " ".join(payload.faculty_expertise), " ".join(payload.herd_research_fields), payload.research_capability_summary, payload.description]
    elif objective == "corporate_training":
        text_parts = [" ".join(payload.academic_programs), " ".join(payload.graduate_skills), payload.research_capability_summary, payload.description]
    elif objective == "hiring_pipeline":
        text_parts = [" ".join(payload.graduate_skills), " ".join(payload.academic_programs), " ".join(payload.graduation_outcomes), " ".join(payload.graduation_related_information), payload.description]
    else:
        text_parts = [" ".join(payload.research_interests), " ".join(payload.faculty_expertise), " ".join(payload.academic_programs), " ".join(payload.herd_research_fields), " ".join(payload.graduation_outcomes), " ".join(payload.graduation_related_information), payload.research_capability_summary or payload.description]
    query = normalize_text(" . ".join(part.strip() for part in text_parts if part.strip()))
    if not query.strip() and not raw_skills:
        raise HTTPException(status_code=400, detail="Provide research/profile information or graduate skills.")

    if objective == "balanced":
        candidate_texts = company_texts
    else:
        candidate_texts = current.meta.get("company_objective_texts", {}).get(objective)
        if candidate_texts is None or len(candidate_texts) != len(current.cids):
            raise HTTPException(status_code=503, detail=f"Objective-specific {objective} company profiles are missing; retrain the model.")
    text_scores = current._similarity_to_texts(query, candidate_texts)
    weights = current.meta["weights"] if objective == "balanced" else objective_weights(objective)
    recommendations = []
    for index, company_id in enumerate(current.cids):
        components = current._score_objective_pair(float(text_scores[index]), current.c_skills[index], university_skills, objective, coverage_denominator=len(current.c_skills[index]))
        recommendations.append({
            "company_id": str(company_id),
            "company_name": str(current.cnames[index]),
            **{key: round(float(components[key]), 8) for key in ("score", "text_similarity", "skill_coverage", "graph_score")},
            "shared_skills": components["shared_skills"],
            "partnership_objective": objective,
            "explanation": {"objective_rationale": OBJECTIVE_DESCRIPTIONS[objective], "components": {key: round(float(components[key]), 8) for key in ("text_similarity", "skill_coverage", "graph_score")}, "weights": weights, "shared_skills": components["shared_skills"], "confidence": "uncalibrated; ranking alignment is not partnership-success probability"},
            "company_data_provenance": current.meta.get("company_data_provenance", [])[index]
            if index < len(current.meta.get("company_data_provenance", [])) else {"verification_status": "unknown"},
        })
    recommendations.sort(key=lambda item: (-item["score"], item["company_id"]))
    top = recommendations[:payload.k]
    status = "candidate_matches" if top and top[0]["score"] > 0 else "no_feature_overlap_detected"
    if query.strip() and not np.any(text_scores) and not university_skills:
        status = "insufficient_information"
    result = {
        "input_type": "university_profile",
        "count": len(top),
        "skill_mapping": mapping,
        "mapped_skills": sorted(skill for skill, result in mapping.items() if result["matched"]),
        "unmapped_skills": sorted(skill for skill, result in mapping.items() if not result["matched"]),
        "recommendations": top,
        "partnership_objective": objective,
        "objective_policy_status": current.meta.get("objective_policy", {}).get("version", "unavailable"),
        "objective_explanation": OBJECTIVE_DESCRIPTIONS[objective],
        "match_status": status,
        "confidence_assessment": "not_calibrated; independent expert relevance judgments are unavailable",
        "data_provenance": {"company_profiles": current.meta.get("dataset_lineage", {}).get("companies", {}).get("status", "unknown"), "university_profile": "user_supplied_unverified", "HERD_field_values": "unverified_user_input_unless_source_metadata_attached", "partnership_outcomes_used_for_scoring": False},
        "scoring_note": "Alignment rankings are not partnership-success probabilities. Zero feature overlap does not establish that no suitable partner exists.",
    }
    result["prediction_file"] = persist_prediction(
        model_version=current.meta.get("model_version", "unknown"),
        direction="university_to_company", objective=objective, recommendations=top,
        university_id=payload.university_id, university_name=payload.university_name,
        data_provenance=result["data_provenance"],
    )
    result["university_name"] = payload.university_name or None
    result["university_id"] = payload.university_id or None
    return result


@app.get("/")
def root():
    return {
        "project": "Corporate Partnership Alignment Engine",
        "status": (
            "ready" if model is not None else "model_not_loaded"
        ),
        "port": 9111,
        "endpoints": [
            "/health",
            "/ready",
            "/companies",
            "GET /recommend/{company_id}",
            "POST /recommend",
            "POST /match",
        ],
    }


@app.get("/health")
def health():
    return {
        "status": (
            "healthy" if model is not None else "model_not_loaded"
        ),
        "model_loaded": model is not None,
        "embedder": (
            model.meta.get("embedder")
            if model is not None
            else None
        ),
        "model_version": model.meta.get("model_version") if model is not None else None,
        "feature_schema_version": model.meta.get("feature_schema_version") if model is not None else None,
        "dataset_lineage": model.meta.get("dataset_lineage") if model is not None else None,
        "model_artifacts": [str(MODEL_METADATA_PATH), str(MODEL_ARRAYS_PATH)],
    }


@app.get("/ready")
def readiness():
    """Readiness probe: return 503 until required inference data is loaded."""
    if model is None or company_df is None:
        raise HTTPException(status_code=503, detail="Model or company data is unavailable")
    return {"status": "ready", "companies": len(company_df), "universities": len(model.uids)}


@app.get("/companies")
def companies():
    current = require_model()

    return {
        "count": len(current.cids),
        "companies": [
            {
                "company_id": company_id,
                "company_name": company_name,
            }
            for company_id, company_name in zip(
                current.cids,
                current.cnames,
            )
        ],
    }


@app.get("/recommend/{company_id}")
def recommend_existing(company_id: str, k: int = 5, partnership_objective: Literal["balanced", "research_sponsorship", "corporate_training", "hiring_pipeline"] = "balanced"):
    """Existing company ID in; recommended universities out."""

    current = require_model()

    if k < 1 or k > len(current.uids):
        raise HTTPException(
            status_code=400,
            detail=(
                f"k must be between 1 and {len(current.uids)}"
            ),
        )

    try:
        result = current.recommend(company_id, k=k, objective=partnership_objective)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    company_index = current._cindex[company_id]
    response = {
        "company_id": company_id,
        "company_name": current.cnames[company_index],
        "partnership_objective": partnership_objective,
        "count": len(result),
        "recommendations": result,
        "match_status": "candidate_matches" if result and result[0]["score"] > 0 else "no_feature_overlap_detected",
        "confidence_assessment": "not_calibrated; independent expert relevance judgments are unavailable",
        "score_interpretation": "Ranking alignment score; not a partnership-success probability.",
        "data_provenance": {"company_profiles": current.meta.get("dataset_lineage", {}).get("companies", {}).get("status", "unknown"), "university_capability_profiles": "synthetic_development_data"},
        "company_profile_provenance": current.meta.get("company_data_provenance", [])[company_index]
        if company_index < len(current.meta.get("company_data_provenance", [])) else {"verification_status": "unknown"},
    }
    response["prediction_file"] = persist_prediction(
        model_version=current.meta.get("model_version", "unknown"),
        direction="company_to_university", objective=partnership_objective,
        recommendations=result, company_id=company_id,
        company_name=current.cnames[company_index],
        data_provenance=response["data_provenance"],
    )
    return response


@app.post("/recommend")
def recommend_custom_company(payload: CustomCompanyRequest):
    """Custom company profile in; recommended universities out."""

    current = require_model()

    if payload.k > len(current.uids):
        raise HTTPException(
            status_code=400,
            detail=(
                "k cannot exceed the number of universities "
                f"({len(current.uids)})"
            ),
        )

    if (
        not payload.description.strip()
        and not payload.required_skills
        and not payload.industry.strip()
        and not any((payload.research_areas, payload.research_projects, payload.training_needs, payload.collaboration_interests, payload.job_titles, payload.technology_stack))
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Provide a company description or at least "
                "one required skill."
            ),
        )

    try:
        result = current.recommend_custom(
            description=payload.description,
            required_skills=payload.required_skills,
            k=payload.k,
            objective=payload.partnership_objective,
            objective_fields={
                "industry": payload.industry,
                "research_areas": " ".join(payload.research_areas),
                "research_projects": " ".join(payload.research_projects),
                "training_needs": " ".join(payload.training_needs),
                "collaboration_interests": " ".join(payload.collaboration_interests),
                "job_titles": " ".join(payload.job_titles),
                "technology_stack": " ".join(payload.technology_stack),
                "required_skills": " ".join(payload.required_skills),
            },
        )
        recs = result["recommendations"]
        if recs and recs[0]["score"] > 0:
            result["match_status"] = "candidate_matches"
        elif not payload.description.strip() and not payload.required_skills:
            result["match_status"] = "insufficient_information"
        elif not result["mapped_skills"] and all(item["text_similarity"] == 0 for item in recs):
            result["match_status"] = "insufficient_information"
        else:
            result["match_status"] = "no_feature_overlap_detected"
        result["confidence_assessment"] = "not_calibrated; independent expert relevance judgments are unavailable"
        result["partnership_objective"] = payload.partnership_objective
        result["company_name"] = payload.company_name or None
        result["objective_policy_status"] = current.meta.get("objective_policy", {}).get("version", "unavailable")
        result["data_provenance"] = {"company_profile": "user_supplied_unverified", "university_profiles": "synthetic_development_data"}
        result["score_interpretation"] = "Ranking alignment score; not a partnership-success probability."
        result["prediction_file"] = persist_prediction(
            model_version=current.meta.get("model_version", "unknown"),
            direction="company_to_university", objective=payload.partnership_objective,
            recommendations=recs, company_name=payload.company_name,
            data_provenance=result["data_provenance"],
        )
        return result
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@app.post("/match")
def match_university(payload: UniversityProfileRequest):
    """University profile in; recommended companies out."""

    current = require_model()

    if payload.k > len(current.cids):
        raise HTTPException(
            status_code=400,
            detail=(
                f"k cannot exceed the number of companies "
                f"({len(current.cids)})"
            ),
        )

    return university_to_company_matches(current, payload)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=9111,
        reload=False,
    )
