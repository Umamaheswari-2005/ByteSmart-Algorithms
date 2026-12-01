"""FastAPI endpoints for the Exploratory Cold-Start Recommender Engine."""
import importlib.util
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
RECOMMENDER_PATH = PROJECT_ROOT / "recommender-system" / "exploratory-cold-star-recommender-engine-recommender-system.py"

spec = importlib.util.spec_from_file_location("cold_start_recommender", RECOMMENDER_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load recommender module: {RECOMMENDER_PATH}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
load_recommender = module.load_recommender
recommend_courses = module.recommend_courses

model_bundle: dict[str, Any] | None = None
startup_error: str | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_bundle, startup_error
    try:
        model_bundle = load_recommender()
        startup_error = None
        print(f"Recommender loaded: {len(model_bundle['courses'])} courses indexed.")
    except Exception as exc:
        model_bundle = None
        startup_error = str(exc)
        print(f"Recommender initialization failed: {startup_error}")
    yield

app = FastAPI(
    title="Exploratory Cold-Start Recommender Engine",
    description="Content-based course recommendations using TF-IDF and cosine similarity.",
    version="1.0.0",
    lifespan=lifespan,
)

class RecommendRequest(BaseModel):
    course_title: str = Field(..., min_length=1, examples=["Introduction to Generative AI"])
    subject: str = Field(default="", examples=["CS"])
    description: str = Field(default="", examples=["Learn AI, machine learning, large language models, and AI applications."])
    top_n: int = Field(default=5, ge=1, le=20)

@app.get("/")
def home():
    return {
        "message": "Exploratory Cold-Start Recommender Engine API is running.",
        "docs": "/docs",
        "health": "/health",
        "recommend_endpoint": "POST /recommend",
        "port": 9110,
    }

@app.get("/health")
def health():
    if model_bundle is None:
        return {"status": "not_ready", "model_loaded": False, "detail": startup_error or "Model not loaded."}
    return {
        "status": "ok",
        "model_loaded": True,
        "courses_indexed": len(model_bundle["courses"]),
        "model_file": str(PROJECT_ROOT / "recommender-system" / "Exploratory_Cold-Star_Recommender_Engine-recommender-system-model.pkl"),
    }

@app.post("/recommend")
def recommend(request: RecommendRequest):
    if model_bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Recommender is not ready. Check /health and ensure the course CSV exists in data/."
        )
    try:
        return recommend_courses(
            course_title=request.course_title,
            subject=request.subject,
            description=request.description,
            top_n=request.top_n,
            model_bundle=model_bundle,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {exc}") from exc


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9110)


if __name__ == "__main__":
    main()
