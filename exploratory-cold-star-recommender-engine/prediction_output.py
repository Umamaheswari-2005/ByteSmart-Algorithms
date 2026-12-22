"""Persist course recommendation predictions as JSON documents."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "prediction_outputs"

FIELD_DEFINITIONS = {
    "requester_type": {"label": "Requester Type", "description": "Optional type of person or organization that requested the recommendation."},
    "requester_id": {"label": "Requester ID", "description": "Optional identifier supplied for the requester."},
    "requester_name": {"label": "Requester Name", "description": "Optional student, institution, or company name supplied by the requester."},
    "query": {"label": "Query Course", "description": "Course title, subject, and description used to request recommendations."},
    "recommendations_found": {"label": "Recommendations Found", "description": "Number of related courses returned."},
    "related_courses": {"label": "Related Courses", "description": "Catalog courses ranked by text similarity; scores are not probabilities."},
    "model_version": {"label": "Model Version", "description": "Version identifier for the recommender and catalog used."},
}


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")[:48] or "recommendations"


def save_prediction_json(*, result: dict, model_version: str, requester_type: str | None = None,
                         requester_id: str | None = None, requester_name: str | None = None,
                         output_dir: str | Path | None = None) -> Path:
    """Write one complete prediction document atomically and return its path."""
    timestamp = datetime.now(timezone.utc)
    doc = {
        "algorithm": {
            "name": "Exploratory Cold-Start Recommender Engine",
            "version": str(model_version),
            "entity_type": "course_recommendation",
            "description": "Ranks catalog courses by content similarity. Similarity scores are not probabilities or evidence of academic equivalence.",
        },
        "generated_at": timestamp.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "fields": FIELD_DEFINITIONS,
        "records": [{
            "requester_type": requester_type,
            "requester_id": requester_id,
            "requester_name": requester_name,
            "query": result["new_course"],
            "recommendations_found": result["recommendations_found"],
            "related_courses": result["related_courses"],
            "model_version": result["model_version"],
        }],
    }
    destination = Path(output_dir or os.environ.get("RECOMMENDER_PREDICTION_DIR", DEFAULT_OUTPUT_DIR))
    destination.mkdir(parents=True, exist_ok=True)
    filename = f"{timestamp.strftime('%Y%m%dT%H%M%SZ')}_{_slug(result['new_course']['course_title'])}_{uuid4().hex[:8]}.json"
    path = destination / filename
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination, prefix=".prediction-", suffix=".tmp", delete=False) as handle:
            temporary_path = Path(handle.name)
            json.dump(doc, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return path
