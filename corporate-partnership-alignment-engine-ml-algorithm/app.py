
"""Corporate Partnership Alignment Engine API (port 9111).

POST /match: university profile -> recommended companies.
POST /recommend: custom company profile -> recommended universities.
GET /recommend/{company_id}: existing company -> universities.
"""
from contextlib import asynccontextmanager
from pathlib import Path
import importlib.util
import pickle
import re
import sys

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
DATA_DIR = ROOT / "data"

PREFIX = "corporate-partnership-alignment-engine-ml-algorithm-"
MODEL_PATH = MODEL_DIR / (PREFIX + "model.pkl")
TEST_CLASS_PATH = MODEL_DIR / (PREFIX + "test.py")


# Load MatchingModel from test.py without importing train.py.
if not TEST_CLASS_PATH.exists():
    raise FileNotFoundError(
        f"Model inference class file not found: {TEST_CLASS_PATH}"
    )

spec = importlib.util.spec_from_file_location(
    "corporate_alignment_test_model",
    TEST_CLASS_PATH,
)

if spec is None or spec.loader is None:
    raise RuntimeError(
        f"Could not load model class from {TEST_CLASS_PATH}"
    )

test_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = test_module
spec.loader.exec_module(test_module)

if not hasattr(test_module, "MatchingModel"):
    raise RuntimeError(
        f"MatchingModel class not found in {TEST_CLASS_PATH}"
    )

MatchingModel = test_module.MatchingModel


class CompatibleUnpickler(pickle.Unpickler):
    """Load the saved model using the standalone MatchingModel class."""

    def find_class(self, module, name):
        if name == "MatchingModel":
            return MatchingModel
        return super().find_class(module, name)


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
        DATA_DIR / (PREFIX + "synthetic-company-dataset.csv"),
        DATA_DIR / "synthetic-company-dataset.csv",
        DATA_DIR / (PREFIX + "company-dataset.csv"),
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

            texts = [
                normalize_text(
                    " ".join(
                        str(row.get(column, ""))
                        for column in text_columns
                    )
                )
                for _, row in frame.iterrows()
            ]

            return frame, texts, csv_path

    return None, [], candidates[0]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, company_df, company_texts

    model = None
    company_df = None
    company_texts = []

    try:
        with MODEL_PATH.open("rb") as model_file:
            model = CompatibleUnpickler(model_file).load()

        print(
            f"Loaded model ({model.meta.get('embedder', 'unknown')}) "
            f"from {MODEL_PATH}"
        )

        company_df, company_texts, csv_path = load_company_dataset()

        if company_df is not None:
            print(
                f"Loaded {len(company_df)} company records "
                f"from {csv_path}"
            )
        else:
            print(f"Company dataset not found: {csv_path}")

    except Exception as exc:
        model = None
        print(f"Model or supporting file loading failed: {exc}")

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
    description: str = ""
    research_interests: list[str] = Field(default_factory=list)
    faculty_expertise: list[str] = Field(default_factory=list)
    graduate_skills: list[str] = Field(default_factory=list)
    academic_programs: list[str] = Field(default_factory=list)
    k: int = Field(default=5, ge=1, le=120)


class CustomCompanyRequest(BaseModel):
    description: str = ""
    required_skills: list[str] = Field(default_factory=list)
    k: int = Field(default=5, ge=1, le=60)


def require_model():
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model is not loaded. Check the model pickle and "
                "inference class paths, then restart the API."
            ),
        )

    return model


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
    """Find companies matching a supplied university profile."""

    if company_df is None or not company_texts:
        raise HTTPException(
            status_code=503,
            detail=(
                "Company CSV not found under the project's data folder."
            ),
        )

    parts = [
        payload.description,
        *payload.research_interests,
        *payload.faculty_expertise,
        *payload.graduate_skills,
        *payload.academic_programs,
    ]

    query = normalize_text(
        " ".join(
            str(item)
            for item in parts
            if str(item).strip()
        )
    )

    raw_skills = sorted({
        str(skill).strip().lower()
        for skill in payload.graduate_skills
        if str(skill).strip()
    })

    if not query.strip():
        raise HTTPException(
            status_code=400,
            detail="Provide at least one university profile field.",
        )

    # Calculate text similarity.
    embedder = current.meta.get("embedder", "tfidf")

    if embedder == "tfidf":
        query_vector = current.vectorizer.transform([query])
        company_vectors = current.vectorizer.transform(company_texts)

        text_scores = np.clip(
            np.asarray(
                (company_vectors @ query_vector.T).toarray()
            ).ravel(),
            0.0,
            1.0,
        )
    else:
        sentence_model = getattr(current, "_st", None)

        if sentence_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "This model requires sentence-transformers, "
                        "but the package is not installed."
                    ),
                ) from exc

            sentence_model = SentenceTransformer(
                current.meta["st_model"]
            )
            current._st = sentence_model

        query_vector = np.asarray(
            sentence_model.encode(
                [query],
                normalize_embeddings=True,
            ),
            dtype=np.float32,
        )[0]

        company_vectors = np.asarray(
            sentence_model.encode(
                company_texts,
                normalize_embeddings=True,
            ),
            dtype=np.float32,
        )

        text_scores = np.clip(
            (company_vectors @ query_vector + 1.0) / 2.0,
            0.0,
            1.0,
        )

    # Map university graduate skills to the model vocabulary.
    mapping = current.map_skills(raw_skills)

    university_skills = {
        target
        for entry in mapping.values()
        for target in entry.get("matched", [])
    }

    all_company_skills = list(company_skill_sets(current))
    expected_count = len(current.cids)

    if len(all_company_skills) < expected_count:
        all_company_skills.extend(
            [set()] * (expected_count - len(all_company_skills))
        )

    all_company_skills = all_company_skills[:expected_count]

    weights = current.meta.get(
        "weights",
        {"embed": 0.5, "skill": 0.3, "graph": 0.2},
    )

    skill_weights = current.meta.get("skill_weight", {})
    aa_max = float(current.meta.get("aa_max", 1.0)) or 1.0

    recommendations = []

    for index, company_id in enumerate(current.cids):
        required_skills = all_company_skills[index]
        shared_skills = sorted(
            required_skills & university_skills
        )

        skill_coverage = (
            len(shared_skills) / len(required_skills)
            if required_skills
            else 0.0
        )

        graph_score = min(
            1.0,
            sum(
                float(skill_weights.get(skill, 0.0))
                for skill in shared_skills
            ) / aa_max,
        )

        text_similarity = float(text_scores[index])

        score = (
            float(weights.get("embed", 0.5)) * text_similarity
            + float(weights.get("skill", 0.3)) * skill_coverage
            + float(weights.get("graph", 0.2)) * graph_score
        )

        recommendations.append({
            "company_id": str(company_id),
            "company_name": str(current.cnames[index]),
            "score": round(float(score), 4),
            "text_similarity": round(text_similarity, 4),
            "skill_coverage": round(float(skill_coverage), 4),
            "graph_score": round(float(graph_score), 4),
            "shared_skills": shared_skills,
        })

    recommendations.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    top_recommendations = recommendations[:payload.k]

    return {
        "input_type": "university_profile",
        "count": len(top_recommendations),
        "skill_mapping": mapping,
        "unmapped_skills": [
            skill
            for skill, result in mapping.items()
            if not result.get("matched")
        ],
        "recommendations": top_recommendations,
        "scoring_note": (
            "Scores combine text similarity, company-skill coverage, "
            "and shared-skill graph weighting. Partnership labels "
            "are synthetic."
        ),
    }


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
        "model_path": str(MODEL_PATH),
    }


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
def recommend_existing(company_id: str, k: int = 5):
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
        result = current.recommend(company_id, k=k)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    return {
        "company_id": company_id,
        "count": len(result),
        "recommendations": result,
    }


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
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Provide a company description or at least "
                "one required skill."
            ),
        )

    try:
        return current.recommend_custom(
            description=payload.description,
            required_skills=payload.required_skills,
            k=payload.k,
        )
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
