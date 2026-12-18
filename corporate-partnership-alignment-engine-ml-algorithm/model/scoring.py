"""Batch-invariant, explainable scoring for one company-university pair."""
from __future__ import annotations

import math


# Explicit policy weights, not fitted from outcome labels. Keep this distinction
# visible until independent expert judgments are available for calibration.
OBJECTIVE_WEIGHTS = {
    "balanced": {"embed": 0.5, "skill": 0.3, "graph": 0.2},
    "research_sponsorship": {"embed": 0.55, "skill": 0.2, "graph": 0.25},
    "corporate_training": {"embed": 0.4, "skill": 0.4, "graph": 0.2},
    "hiring_pipeline": {"embed": 0.3, "skill": 0.5, "graph": 0.2},
}


OBJECTIVE_DESCRIPTIONS = {
    "balanced": "Balanced partnership alignment across research, training, and hiring features.",
    "research_sponsorship": "Prioritizes research areas, projects, faculty expertise, research capability, and verified HERD field evidence.",
    "corporate_training": "Prioritizes corporate training needs and job titles against academic programs and graduate skills.",
    "hiring_pipeline": "Prioritizes corporate required skills, job titles, and technology stack against graduate skills, programs, and any supplied graduation outcomes.",
}


def objective_weights(objective):
    try:
        return OBJECTIVE_WEIGHTS[objective]
    except KeyError as exc:
        raise ValueError(f"objective must be one of: {', '.join(OBJECTIVE_WEIGHTS)}") from exc


def score_pair(text_similarity, company_skills, university_skills, skill_weights, weights, coverage_denominator=None):
    """Score a pair without using the set or order of other candidate records."""
    shared = set(company_skills) & set(university_skills)
    required = set(company_skills)
    denominator_count = max(len(required), int(coverage_denominator or 0))
    coverage = len(shared) / denominator_count if denominator_count else 0.0
    denominator = math.fsum(float(skill_weights.get(skill, 0.0)) for skill in required)
    graph = (
        math.fsum(float(skill_weights.get(skill, 0.0)) for skill in shared) / denominator
        if denominator > 0 else 0.0
    )
    graph = min(1.0, max(0.0, graph))
    text = min(1.0, max(0.0, float(text_similarity)))
    score = (
        float(weights["embed"]) * text
        + float(weights["skill"]) * coverage
        + float(weights["graph"]) * graph
    )
    return {
        "score": min(1.0, max(0.0, score)),
        "text_similarity": text,
        "skill_coverage": coverage,
        "graph_score": graph,
        "shared_skills": sorted(shared),
    }


def occupation_idf_weights(catalog):
    """Derive fixed skill rarity weights from the versioned O*NET catalog."""
    occupation_count = max(1, catalog["occupation_code"].nunique())
    counts = catalog.groupby("skill_name_normalized")["occupation_code"].nunique()
    return {
        str(skill): math.log1p(occupation_count / (1.0 + int(count)))
        for skill, count in counts.items()
        if skill and int(count) > 0
    }
