"""Independent, data-driven evaluation and governance helpers for Explainable Learning Path.

No fairness or educational validity is inferred when the required external labels are absent.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import os
import uuid
import fcntl

import numpy as np


def validate_student_splits(train_ids, validation_ids, test_ids) -> dict:
    parts = [set(train_ids), set(validation_ids), set(test_ids)]
    overlaps = [len(parts[i] & parts[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    return {"valid": not any(overlaps), "overlap_counts": overlaps}


def validate_temporal_rows(rows, user_key="user_id", time_key="order_id") -> dict:
    """Validate per-user nondecreasing event order; rows must already be in model input order."""
    last, violations = {}, []
    for idx, row in enumerate(rows):
        user, stamp = row[user_key], row[time_key]
        if user in last and stamp < last[user]:
            violations.append(idx)
        last[user] = stamp
    return {"valid": not violations, "violation_rows": violations}


def validate_group_splits(train_groups, validation_groups, test_groups) -> dict:
    """Check institution or classroom-held-out partitions without mixing source groups."""
    return validate_student_splits(train_groups, validation_groups, test_groups)


def validate_vocabulary(skills, crosswalk) -> dict:
    known, mapped = set(map(str, skills)), set(map(str, crosswalk))
    return {"supported": sorted(known & mapped), "unknown_skills": sorted(known - mapped),
            "unused_crosswalk_skills": sorted(mapped - known), "valid": known <= mapped}


def expected_calibration_error(y_true, probability, bins=10) -> float:
    y, p = np.asarray(y_true, float), np.asarray(probability, float)
    if y.ndim != 1 or p.shape != y.shape or not len(y) or not np.isfinite(p).all():
        raise ValueError("Calibration inputs must be nonempty, finite, aligned vectors")
    p = np.clip(p, 0, 1)
    cuts = np.linspace(0, 1, bins + 1)
    error = 0.0
    for i in range(bins):
        mask = (p >= cuts[i]) & ((p <= cuts[i + 1]) if i == bins - 1 else (p < cuts[i + 1]))
        if np.any(mask):
            error += float(mask.mean() * abs(np.mean(y[mask]) - np.mean(p[mask])))
    return float(error)


def _wilson_interval(successes: int, n: int, z: float = 1.96) -> list[float] | None:
    if n <= 0:
        return None
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def _mean_interval(values, z: float = 1.96) -> list[float] | None:
    arr = np.asarray(values, dtype=float)
    if not len(arr):
        return None
    margin = z * float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return [float(np.mean(arr) - margin), float(np.mean(arr) + margin)]


def _has_missing(value) -> bool:
    if isinstance(value, dict):
        return any(bool(v) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(bool(v) for v in value)
    return bool(value)


def evaluate_fairness(records, group_key, min_group_n=30, approved_thresholds=None,
                      thresholds_approved=False) -> dict:
    """Group audit. It never reports PASS without sufficient samples and approved thresholds."""
    groups = defaultdict(list)
    for row in records:
        if group_key not in row or row[group_key] is None:
            continue
        groups[str(row[group_key])].append(row)
    report = {"group_attribute": group_key,
              "status": "INSUFFICIENT_DATA" if not groups else "PENDING_EXTERNAL_VALIDATION",
              "minimum_group_n": min_group_n,
              "threshold_status": "approved" if thresholds_approved and approved_thresholds else "not_approved",
              "groups": {}}
    observed = {}
    for name, rows in sorted(groups.items()):
        n = len(rows)
        eligible = [r for r in rows if r.get("correct_next_topic") is not None]
        covered = [r for r in rows if r.get("recommended") is not None]
        exposure = defaultdict(int)
        for row in covered:
            exposure[str(row["recommended"])] += 1
        predicted = [r for r in eligible if r.get("predicted_next_topic") is not None]
        accuracy = (sum(bool(r["correct_next_topic"]) for r in eligible) / len(eligible)
                    if eligible else None)
        missing_rate = float(np.mean([_has_missing(r.get("missing_measurements", False)) for r in rows]))
        unknown_rate = float(np.mean([bool(r.get("unknown_skill")) for r in rows]))
        confidence = [float(r["confidence"]) for r in rows if r.get("confidence") is not None]
        observed[name] = {"accuracy": accuracy, "coverage": len(covered) / n,
                          "confidence": float(np.mean(confidence)) if confidence else None,
                          "missing_rate": missing_rate, "unknown_skill_rate": unknown_rate}
        report["groups"][name] = {
            "n": n, "eligible_n": len(eligible), "recommendation_coverage": len(covered) / n,
            "abstention_rate": 1.0 - len(covered) / n,
            "topic_exposure": dict(sorted(exposure.items())),
            "top1_accuracy": (sum(bool(r["correct_next_topic"]) for r in eligible) / len(eligible)
                              if eligible else None),
            "top1_accuracy_95pct_ci": (_wilson_interval(sum(bool(r["correct_next_topic"]) for r in eligible),
                                                         len(eligible)) if eligible else None),
            "prediction_error_count": (sum(not bool(r["correct_next_topic"]) for r in predicted)
                                       if predicted else None),
            "mean_confidence": float(np.mean(confidence)) if confidence else None,
            "mean_confidence_95pct_ci": _mean_interval(confidence),
            "missing_measurement_rate": missing_rate,
            "unknown_skill_rate": unknown_rate,
            "small_sample": n < min_group_n,
        }
    sufficiently_sampled = len(groups) >= 2 and all(len(rows) >= min_group_n for rows in groups.values())
    required_thresholds = {"max_accuracy_gap", "max_coverage_gap", "max_confidence_gap",
                           "max_missing_rate_gap", "max_unknown_skill_rate_gap"}
    if (sufficiently_sampled and thresholds_approved and approved_thresholds and
            required_thresholds.issubset(approved_thresholds)):
        gaps = {}
        metric_names = {"accuracy": "max_accuracy_gap", "coverage": "max_coverage_gap",
                        "confidence": "max_confidence_gap", "missing_rate": "max_missing_rate_gap",
                        "unknown_skill_rate": "max_unknown_skill_rate_gap"}
        for metric, threshold_name in metric_names.items():
            values = [entry[metric] for entry in observed.values() if entry[metric] is not None]
            gaps[metric] = max(values) - min(values) if len(values) >= 2 else None
        report["disparity_gaps"] = gaps
        try:
            thresholds_valid = all(math.isfinite(float(approved_thresholds[name])) and
                                   0 <= float(approved_thresholds[name]) <= 1
                                   for name in required_thresholds)
        except (TypeError, ValueError):
            thresholds_valid = False
        comparisons = ([gaps[key] <= float(approved_thresholds[name])
                        for key, name in metric_names.items() if gaps[key] is not None]
                       if thresholds_valid else [])
        report["status"] = ("INSUFFICIENT_DATA" if len(comparisons) != len(metric_names) else
                            "PASS" if all(comparisons) else "FAIL")
    elif groups:
        report["status"] = "INSUFFICIENT_DATA" if not sufficiently_sampled else "PENDING_EXTERNAL_VALIDATION"
    report["limitation"] = ("Group attributes and thresholds must be institution-approved; no threshold means no fairness pass.")
    return report


def compare_mastery_assessments(estimates, assessments) -> dict:
    """Compare estimates with independent assessments keyed by (student, skill, assessment_id)."""
    keyed = {(r["student_id"], r["skill_id"], r["assessment_id"]): float(r["mastery"])
             for r in assessments}
    pairs = [(float(r["estimated_mastery"]), keyed[(r["student_id"], r["skill_id"], r["assessment_id"])])
             for r in estimates if (r["student_id"], r["skill_id"], r["assessment_id"]) in keyed]
    if not pairs:
        return {"status": "pending_independent_assessments", "n": 0}
    est, actual = np.asarray(pairs).T
    return {"status": "evaluated", "n": len(pairs), "brier": float(np.mean((est - actual) ** 2)),
            "mae": float(np.mean(np.abs(est - actual)))}


def curriculum_graph_report(edges, approved_edges=(), known_skill_ids=None) -> dict:
    """Validate IDs, detect cycles, and compare inferred edges to educator-approved edges."""
    graph, invalid, duplicates = defaultdict(list), [], []
    inferred = set()
    seen = set()
    for edge in edges:
        pre, target = edge.get("skill_id"), edge.get("target_skill_id")
        if (pre is None or target is None or pre == target or
                (known_skill_ids is not None and (pre not in known_skill_ids or target not in known_skill_ids))):
            invalid.append(edge)
            continue
        if (pre, target) in seen:
            duplicates.append(edge)
            continue
        seen.add((pre, target))
        graph[target].append(pre)
        inferred.add((pre, target))
    visiting, visited, cycles = set(), set(), []
    def visit(node, path):
        if node in visiting:
            cycles.append(path + [node])
            return
        if node in visited:
            return
        visiting.add(node)
        for parent in graph[node]:
            visit(parent, path + [node])
        visiting.remove(node)
        visited.add(node)
    for node in list(graph):
        visit(node, [])
    approved = set(map(tuple, approved_edges))
    return {"valid": not invalid and not duplicates and not cycles, "invalid_edges": invalid,
            "duplicate_edges": duplicates, "cycles": cycles,
            "inferred_not_approved": sorted(inferred - approved),
            "approved_not_inferred": sorted(approved - inferred),
            "approved_edge_count": len(approved), "inferred_edge_count": len(inferred)}


def validate_annotation(row: dict) -> None:
    required = {"annotation_id", "context", "proposed_skill_id", "reviewer_id", "decision", "reasoning"}
    if not required.issubset(row) or row["decision"] not in {"approve", "reject"}:
        raise ValueError("Annotation requires IDs, context, reviewer, decision and reasoning")
    if not row["reasoning"].strip():
        raise ValueError("Reviewer reasoning must not be empty")


def create_review_record(recommendation: dict, final_skill_id, reviewer_id: str, decision: str,
                         reason: str, student_ref: str | None = None) -> dict:
    if decision not in {"approve", "reject", "override"} or not reviewer_id.strip() or not reason.strip():
        raise ValueError("Review requires a reviewer, supported decision and reason")
    return {"review_id": f"review-{uuid.uuid4()}",
            "timestamp": datetime.now(timezone.utc).isoformat(), "reviewer_id": reviewer_id,
            "student_ref": student_ref, "original_recommendation": recommendation.get("recommended_skill_id"),
            "final_recommendation": final_skill_id, "decision": decision, "reason": reason}


class DuplicateReviewError(ValueError):
    pass


def append_review_record(path: Path, record: dict) -> None:
    """Append a review record with owner-only file permissions where supported."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with os.fdopen(fd, "a+", encoding="utf-8") as stream:
            key = record.get("idempotency_key")
            if key:
                stream.seek(0)
                for line in stream:
                    if line.strip() and json.loads(line).get("idempotency_key") == key:
                        raise DuplicateReviewError("Review idempotency key was already used")
            stream.seek(0, os.SEEK_END)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def read_review_history(path: Path, limit: int = 100, offset: int = 0) -> list[dict]:
    if not path.exists():
        return []
    if not 1 <= limit <= 1000 or not 0 <= offset <= 10000:
        raise ValueError("Review history pagination is outside supported bounds")
    from collections import deque
    recent = deque(maxlen=limit + offset)
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                recent.append(json.loads(line))
    entries = list(recent)
    end = len(entries) - offset if offset else len(entries)
    start = max(0, end - limit)
    return entries[start:end]


def monitor_thresholds() -> dict:
    """Technical provisional thresholds; replace via deployment config after stakeholder approval."""
    return {"missing_rate": float(__import__("os").getenv("ELP_ALERT_MISSING_RATE", "0.20")),
            "unknown_skill_rate": float(__import__("os").getenv("ELP_ALERT_UNKNOWN_SKILL_RATE", "0.01")),
            "error_rate": float(__import__("os").getenv("ELP_ALERT_ERROR_RATE", "0.02")),
            "p95_latency_ms": float(__import__("os").getenv("ELP_ALERT_P95_LATENCY_MS", "1000")),
            "thresholds_status": "provisional_not_stakeholder_approved"}


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
