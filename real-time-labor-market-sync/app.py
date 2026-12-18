"""FastAPI service. Run: python app.py  (http://127.0.0.1:9201/docs)"""
import importlib.util
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

spec = importlib.util.spec_from_file_location("lms", Path(__file__).parent / "model" / "real-time-labor-market-sync-train.py")
lms = importlib.util.module_from_spec(spec); spec.loader.exec_module(lms)
state = {}

@asynccontextmanager
async def lifespan(_):
    state["model"] = lms.load_model()
    yield

app = FastAPI(title="Labor Market Sync Recommender", version="0.2.0", lifespan=lifespan)

class Profile(BaseModel):
    skills: list[str] = Field(default_factory=list, max_length=50)
    experience_years: float = Field(ge=0, le=50)
    education_level: int = Field(ge=0, le=4, description="0 none, 1 associate, 2 bachelor, 3 master, 4 PhD")
    country: str = Field(min_length=2, max_length=60)
    target_role: str = Field(default="", max_length=120)
    max_seniority: int | None = Field(default=None, ge=1, le=4)
    top_k: int = Field(default=10, ge=1, le=50)

class Skills(BaseModel):
    skills: list[str] = Field(min_length=1, max_length=50)
    top_k: int = Field(default=5, ge=1, le=20)

def age_days():
    return (datetime.now(timezone.utc) - pd.to_datetime(state["model"]["data_collected_at"], utc=True)).days

@app.get("/health")
def health():
    return {"status": "ok", "data_age_days": age_days(), "stale": age_days() > 7}

@app.get("/model-info")
def model_info():
    m = state["model"]
    return {k: m[k] for k in ("trained_at", "data_collected_at", "metrics")} | {"postings": len(m["jobs"]), "skills": m["vocab"]}

@app.post("/recommend")
def recommend(p: Profile):
    try:
        return {"data_age_days": age_days(), **lms.recommend(state["model"], **p.model_dump())}
    except ValueError as e:
        raise HTTPException(422, str(e))

@app.post("/skills/next")
def skills_next(s: Skills):
    try:
        return {"suggestions": lms.next_skills(state["model"], s.skills, s.top_k)}
    except ValueError as e:
        raise HTTPException(422, str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=9113)
