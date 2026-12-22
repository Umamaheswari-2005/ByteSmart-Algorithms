"""Persist recommendation results in the requested JSON document shape."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "prediction_outputs"


FIELD_DEFINITIONS = {
    "company_id": {"label": "Company ID", "description": "Company profile identifier when the input refers to a stored company."},
    "company_name": {"label": "Company", "description": "Company name from the stored profile or supplied request."},
    "university_id": {"label": "University ID", "description": "University or college identifier when known."},
    "university_name": {"label": "University or College", "description": "Institution name from a stored profile or supplied request."},
    "partnership_objective": {"label": "Partnership Objective", "description": "Research sponsorship, corporate training, hiring pipeline, or balanced matching."},
    "rank": {"label": "Recommendation Rank", "description": "Position in this recommendation response; lower numbers rank higher."},
    "alignment_score": {"label": "Alignment Score", "description": "Model alignment score from 0 to 1; not a partnership-success probability."},
    "text_similarity": {"label": "Text Similarity", "description": "Batch-invariant profile text similarity component."},
    "skill_coverage": {"label": "Skill Coverage", "description": "Share of the relevant supplied or stored skill set matched by the other profile."},
    "graph_score": {"label": "Graph Score", "description": "Weighted shared-skill score from the company-university graph."},
    "shared_skills": {"label": "Shared Skills", "description": "Skills matched between the company and institution profiles."},
    "explanation": {"label": "Explanation", "description": "Objective, component, weight, evidence, and confidence explanation returned by the model."},
    "data_provenance": {"label": "Data Provenance", "description": "Available source and verification information for the profiles used in this record."},
}


def _slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")
    return value[:48] or "recommendations"


def _prediction_record(recommendation, rank, direction, objective, company_id, company_name, university_id, university_name, data_provenance):
    if direction == "company_to_university":
        company_id = company_id or None
        company_name = company_name or None
        university_id = recommendation.get("university_id")
        university_name = recommendation.get("university_name")
        provenance = {
            "company": data_provenance.get("company_profile", data_provenance.get("company_profiles", "unknown")),
            "university": data_provenance.get("university_profiles", data_provenance.get("university_capability_profiles", "unknown")),
            "university_research_evidence": recommendation.get("research_expenditure_evidence"),
        }
    else:
        company_id = recommendation.get("company_id")
        company_name = recommendation.get("company_name")
        university_id = university_id or None
        university_name = university_name or None
        provenance = {
            "company": recommendation.get("company_data_provenance", data_provenance.get("company_profiles", "unknown")),
            "university": data_provenance.get("university_profile", "user_supplied_unverified"),
            "herd_fields": data_provenance.get("HERD_field_values", "not_supplied"),
        }
    return {
        "company_id": company_id,
        "company_name": company_name,
        "university_id": university_id,
        "university_name": university_name,
        "partnership_objective": objective,
        "rank": int(rank),
        "alignment_score": float(recommendation.get("score", 0.0)),
        "text_similarity": float(recommendation.get("text_similarity", 0.0)),
        "skill_coverage": float(recommendation.get("skill_coverage", 0.0)),
        "graph_score": float(recommendation.get("graph_score", 0.0)),
        "shared_skills": recommendation.get("shared_skills", []),
        "explanation": recommendation.get("explanation", {}),
        "data_provenance": provenance,
    }


def save_prediction_json(*, model_version, direction, objective, recommendations, company_id=None, company_name=None, university_id=None, university_name=None, data_provenance=None, output_dir=None):
    """Write a complete prediction document atomically and return its path."""
    if direction not in {"company_to_university", "university_to_company"}:
        raise ValueError("Unsupported prediction direction")
    output_dir = Path(output_dir or os.environ.get("CORPORATE_ALIGNMENT_PREDICTION_DIR", DEFAULT_OUTPUT_DIR))
    timestamp = datetime.now(timezone.utc)
    iso_timestamp = timestamp.isoformat(timespec="seconds").replace("+00:00", "Z")
    doc = {
        "algorithm": {
            "name": "Corporate Partnership Alignment Engine",
            "version": str(model_version),
            "entity_type": "company_university_partnership",
            "description": "Ranks company-university partnership alignment for research sponsorship, corporate training, and hiring pipeline objectives. Scores are not partnership-success probabilities.",
        },
        "generated_at": iso_timestamp,
        "fields": FIELD_DEFINITIONS,
        "records": [
            _prediction_record(item, index, direction, objective, company_id, company_name, university_id, university_name, data_provenance or {})
            for index, item in enumerate(recommendations, start=1)
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{timestamp.strftime('%Y%m%dT%H%M%SZ')}_{_slug(objective)}_{_slug(direction)}_{uuid4().hex[:8]}.json"
    output_path = output_dir / filename
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output_dir, prefix=".prediction-", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            json.dump(doc, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, output_path)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    return output_path
