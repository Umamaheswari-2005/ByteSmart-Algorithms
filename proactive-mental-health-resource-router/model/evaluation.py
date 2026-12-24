"""Evidence-gated evaluation for independently reviewed resource relevance labels.

This module never creates labels. Ranking metrics require a fully judged eligible set
for each included query; unknown relevance is not treated as negative relevance.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import math
import re
from typing import Iterable

LABEL_VALUES = {"not_relevant", "somewhat_relevant", "relevant", "highly_relevant"}
REQUIRED_LABEL_FIELDS = {
    "query_id", "resource_id", "label", "reviewer_id", "annotated_at",
    "provenance", "evidence_ref", "adjudication_status",
}


class EvaluationBlocked(ValueError):
    """Evaluation cannot safely produce metrics from the supplied evidence."""


def validate_labels(rows: Iterable[dict]) -> dict[str, dict[str, dict]]:
    """Validate independent labels and return query -> resource -> annotation.

    Duplicate reviewer annotations are retained under ``reviews``; disagreements
    require an explicit adjudication record before the resource gets a final label.
    """
    grouped: dict[tuple[str, str], list[dict]] = {}
    seen: set[tuple[str, str, str]] = set()
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or REQUIRED_LABEL_FIELDS - row.keys():
            raise EvaluationBlocked(f"label row {number} is missing required fields")
        if not isinstance(row["label"], str) or row["label"] not in LABEL_VALUES:
            raise EvaluationBlocked(f"label row {number} has an unsupported relevance label")
        for key in ("query_id", "resource_id", "reviewer_id", "provenance", "evidence_ref"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise EvaluationBlocked(f"label row {number} has empty {key}")
        if not re.fullmatch(r"rev-[A-Za-z0-9_-]{1,64}", row["reviewer_id"].strip()):
            raise EvaluationBlocked(f"label row {number} requires an approved pseudonymous reviewer id")
        try:
            datetime.fromisoformat(row["annotated_at"].replace("Z", "+00:00"))
        except (AttributeError, ValueError):
            raise EvaluationBlocked(f"label row {number} has an invalid annotation timestamp") from None
        status = row["adjudication_status"]
        if not isinstance(status, str) or status not in {"pending", "adjudicated", "no_disagreement"}:
            raise EvaluationBlocked(f"label row {number} has invalid adjudication_status")
        if status == "adjudicated":
            adjudication = row.get("adjudication")
            if (not isinstance(adjudication, dict) or not isinstance(adjudication.get("label"), str)
                    or adjudication["label"] not in LABEL_VALUES
                    or not all(isinstance(adjudication.get(k), str) and adjudication[k].strip()
                               for k in ("reviewer_id", "timestamp", "provenance"))):
                raise EvaluationBlocked(f"label row {number} is missing its adjudication record")
        key = (row["query_id"], row["resource_id"])
        reviewer_key = (*key, row["reviewer_id"])
        if reviewer_key in seen:
            raise EvaluationBlocked(f"duplicate annotation for query/resource/reviewer at row {number}")
        seen.add(reviewer_key)
        grouped.setdefault(key, []).append(dict(row))

    result: dict[str, dict[str, dict]] = {}
    for (query, resource), reviews in grouped.items():
        if any(r["adjudication_status"] == "no_disagreement" for r in reviews) and len(reviews) < 2:
            raise EvaluationBlocked(f"no_disagreement requires at least two reviewers for {query}/{resource}")
        values = {r["label"] for r in reviews}
        agreement = (sum(a["label"] == b["label"] for i, a in enumerate(reviews) for b in reviews[i + 1:])
                     / (len(reviews) * (len(reviews) - 1) / 2)) if len(reviews) > 1 else None
        unresolved = False
        adjudications = [r["adjudication"] for r in reviews if r["adjudication_status"] == "adjudicated"]
        adjudicated_labels = {a["label"] for a in adjudications}
        if len(values) > 1:
            if len(adjudicated_labels) != 1:
                final_label, unresolved = None, True
            else:
                final_label = next(iter(adjudicated_labels))
        else:
            unresolved = any(r["adjudication_status"] == "pending" for r in reviews)
            final_label = None if unresolved else next(iter(adjudicated_labels or values))
        result.setdefault(query, {})[resource] = {"label": final_label, "reviews": reviews,
                                                  "reviewer_agreement": agreement,
                                                  "adjudication_status": "unresolved" if unresolved else "resolved"}
    if not result:
        raise EvaluationBlocked("no independently reviewed relevance labels were supplied")
    return result


def evaluate_rankings(rankings: dict[str, list[str]], labels: dict[str, dict[str, dict]],
                      eligible_by_query: dict[str, set[str]], k: int = 5) -> dict:
    """Calculate P@K, R@K, NDCG@K, MAP, hit rate, and coverage on fully judged queries."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    missing = set(rankings) - set(labels)
    if missing:
        raise EvaluationBlocked("no labels for one or more ranked queries")
    judged, rows, no_relevant_count, no_recommendation_count = 0, [], 0, 0
    eligible_universe: set[str] = set()
    exposure: Counter[str] = Counter()
    for query, ranked in rankings.items():
        truth = labels[query]
        eligible = eligible_by_query.get(query, set())
        if any(truth.get(resource, {}).get("adjudication_status") == "unresolved" for resource in eligible):
            continue
        if not eligible or not eligible.issubset(truth):
            continue  # incomplete judgments are unknown, never negative
        if len(ranked) != len(set(ranked)) or not set(ranked).issubset(eligible):
            raise EvaluationBlocked(f"ranking for {query} contains duplicates or ineligible resources")
        eligible_universe.update(eligible)
        judged += 1
        top = ranked[:k]
        gains = {resource: (0, 1, 2, 3)[("not_relevant", "somewhat_relevant", "relevant", "highly_relevant").index(truth[resource]["label"])]
                 for resource in eligible}
        relevant = {resource for resource, gain in gains.items() if gain >= 2}
        no_relevant_count += not bool(relevant)
        no_recommendation_count += not bool(top)
        hits = [resource for resource in top if resource in relevant]
        precision = len(hits) / k
        recall = len(hits) / len(relevant) if relevant else None
        dcg = sum((2 ** gains.get(resource, 0) - 1) / math.log2(position + 2)
                  for position, resource in enumerate(top))
        ideal = sorted((2 ** gain - 1 for gain in gains.values()), reverse=True)[:k]
        idcg = sum(gain / math.log2(position + 2) for position, gain in enumerate(ideal))
        cumulative, ap = 0, 0.0
        for position, resource in enumerate(top, 1):
            if resource in relevant:
                cumulative += 1
                ap += cumulative / position
        rows.append({"precision_at_k": precision, "recall_at_k": recall,
                     "ndcg_at_k": dcg / idcg if idcg else None,
                     "average_precision": ap / len(relevant) if relevant else None,
                     "hit_rate_at_k": float(bool(hits))})
        exposure.update(top)
    if not rows:
        raise EvaluationBlocked("no queries have complete independent judgments over their eligible resources")
    def mean(field: str):
        values = [r[field] for r in rows if r[field] is not None]
        return sum(values) / len(values) if values else None
    recommended_unique = set().union(*(set(r) for r in rankings.values())) if rankings else set()
    return {"status": "evaluated", "k": k, "query_count": len(rankings), "judged_query_count": judged,
            "excluded_incomplete_query_count": len(rankings) - judged,
            "no_relevant_resource_query_count": no_relevant_count,
            "no_recommendation_query_count": no_recommendation_count,
            "precision_at_k": mean("precision_at_k"), "recall_at_k": mean("recall_at_k"),
            "ndcg_at_k": mean("ndcg_at_k"), "map": mean("average_precision"),
            "hit_rate_at_k": mean("hit_rate_at_k"), "catalogue_coverage_count": len(recommended_unique),
            "catalogue_coverage_rate": len(recommended_unique & eligible_universe) / len(eligible_universe) if eligible_universe else None,
            "resource_exposure": dict(exposure),
            "uncertainty": "Not estimated: provide a prespecified sampling design and sufficient independent queries."}


def compare_rankings(hybrid: dict[str, list[str]], baseline: dict[str, list[str]],
                     labels: dict[str, dict[str, dict]], eligible_by_query: dict[str, set[str]],
                     k: int = 5) -> dict:
    """Paired metric comparison; both methods must cover the same fully judged cohort."""
    cohort = set(hybrid) & set(baseline)
    if cohort != set(hybrid) or cohort != set(baseline):
        raise EvaluationBlocked("hybrid and baseline rankings must cover the identical query cohort")
    a = evaluate_rankings(hybrid, labels, eligible_by_query, k)
    b = evaluate_rankings(baseline, labels, eligible_by_query, k)
    metrics = ("precision_at_k", "recall_at_k", "ndcg_at_k", "map", "hit_rate_at_k")
    return {"status": "compared", "cohort_count": len(cohort), "hybrid": a, "rule_only_baseline": b,
            "paired_delta_hybrid_minus_baseline": {name: (a[name] - b[name]) if a[name] is not None and b[name] is not None else None
                                                   for name in metrics},
            "uncertainty": "No confidence interval: use a prespecified paired resampling design with adequate independent queries."}


def coverage_and_exposure(catalogue: list[dict], query_regions: dict[str, str | None],
                          rankings: dict[str, list[str]], k: int = 5) -> dict:
    """Descriptive catalogue and recommendation exposure; not a fairness verdict."""
    by_id = {r["resource_id"]: r for r in catalogue}
    categories = sorted({c for r in catalogue for c in [r["category"], *r.get("also_categories", [])]})
    regions = sorted({region for region in query_regions.values() if region is not None})
    exposure = Counter(resource for recs in rankings.values() for resource in recs[:k])
    category_exposure: Counter[str] = Counter(by_id[r]["category"] for recs in rankings.values()
                                              for r in recs[:k] if r in by_id)
    regional_exposure: dict[str, dict[str, int]] = {}
    for query, recs in rankings.items():
        region = query_regions.get(query)
        if region is not None:
            counts = regional_exposure.setdefault(region, Counter())
            counts.update(by_id[r]["category"] for r in recs[:k] if r in by_id)
    return {
        "catalogue_size": len(catalogue),
        "category_resource_counts": {category: sum(category in [r["category"], *r.get("also_categories", [])]
                                                     for r in catalogue) for category in categories},
        "region_eligible_counts": {region: sum("any" in r["eligible_regions"] or region in r["eligible_regions"]
                                                  for r in catalogue) for region in regions},
        "unknown_region_count": sum(region is None for region in query_regions.values()),
        "resource_exposure": dict(exposure),
        "category_exposure": dict(category_exposure),
        "regional_category_exposure": {region: dict(counts) for region, counts in regional_exposure.items()},
        "unmapped_recommendations": sorted(set(exposure) - set(by_id)),
        "interpretation": "Descriptive catalogue and exposure counts only; they do not establish equal access or fairness.",
    }
