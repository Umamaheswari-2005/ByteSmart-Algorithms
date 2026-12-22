"""Stateless shared feature engineering and CatBoost recommendation logic."""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

FEATURES = ["elapsed_days", "last_unassisted_score", "success_count", "failure_count", "hint_count", "difficulty", "previous_assessment_score_pct"]
MONOTONE_CONSTRAINTS = [-1, 1, 1, -1, -1, -1, 1]
MAX_INTERVAL_DAYS = int(os.getenv("MAX_INTERVAL_DAYS", "180"))
DEFAULT_INTERVALS = (1, 3, 7, 14, 30)


def gap_days(review_at: datetime, previous_at: datetime | None, learning_date: date) -> float:
    """Elapsed days from the last completed review, or learning date for the first."""
    end = review_at.astimezone(timezone.utc)
    start = previous_at.astimezone(timezone.utc) if previous_at else datetime.combine(learning_date, datetime.min.time(), timezone.utc)
    return max(0.0, (end - start).total_seconds() / 86400.0)


def review_label(correct: int, attempted: int, hints: int) -> int | None:
    if attempted <= 0:
        return None
    if correct < 0 or correct > attempted or hints < 0 or hints > attempted:
        raise ValueError("review counts are inconsistent")
    if attempted < 5:
        return None
    return int(hints == 0 and correct >= math.ceil(0.8 * attempted))


def normalize_history(history: list[dict], review_timestamp: datetime, learning_date: date) -> list[dict]:
    """Validate, sort, and drop duplicate and abandoned history entries."""
    unique: dict[str, dict] = {}
    for raw in history:
        ts = raw["review_timestamp"]
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts)
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError("every review history timestamp must include a UTC offset")
        if ts > review_timestamp:
            raise ValueError("review history cannot contain future reviews")
        attempted, correct, hints = int(raw["items_attempted"]), int(raw["items_correct"]), int(raw["hints_used"])
        if attempted < 0 or correct < 0 or hints < 0 or correct > attempted or hints > attempted:
            raise ValueError("review history counts are out of range")
        # Keep first occurrence of duplicate timestamp. Abandoned entries do not count as reviews.
        if attempted == 0 or ts.date() < learning_date:
            continue
        key = ts.astimezone(timezone.utc).isoformat()
        unique.setdefault(key, {"review_timestamp": ts, "items_attempted": attempted,
                                "items_correct": correct, "hints_used": hints,
                                "recalled": review_label(correct, attempted, hints)})
    return sorted(unique.values(), key=lambda row: row["review_timestamp"])


def feature_state(learning_date: date, at: datetime, history: list[dict], difficulty: float, assessment_score: float | None = None) -> dict:
    elapsed = max(0.0, (at.astimezone(timezone.utc) - datetime.combine(learning_date, datetime.min.time(), timezone.utc)).total_seconds() / 86400.0)
    prior = [r for r in history if r["review_timestamp"] < at]
    scored = [r for r in prior if r["recalled"] is not None]
    last = scored[-1] if scored else None
    score = (last["items_correct"] / last["items_attempted"]) if last else 0.5
    labels = [r["recalled"] for r in prior]
    return {"elapsed_days": elapsed, "last_unassisted_score": score,
            "success_count": sum(v == 1 for v in labels), "failure_count": sum(v == 0 for v in labels),
            "hint_count": sum(r["hints_used"] for r in prior), "difficulty": difficulty,
            "previous_assessment_score_pct": np.nan if assessment_score is None else float(assessment_score)}


def training_features(events: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Create strictly lagged features: the outcome event is never in its own history."""
    ordered = events.sort_values(["student_id", "topic_id", "review_timestamp"], kind="mergesort").reset_index(drop=True).copy()
    records = []
    for _, group in ordered.groupby(["student_id", "topic_id"], sort=False):
        history: list[dict] = []
        learned = pd.Timestamp(group.iloc[0]["learning_date"]).date()
        difficulty = float(group.iloc[0]["empirical_difficulty"])
        for _, row in group.iterrows():
            ts = pd.Timestamp(row["review_timestamp"]).to_pydatetime()
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            score=row.get("previous_assessment_score_pct")
            record = feature_state(learned, ts, history, difficulty, None if pd.isna(score) else float(score))
            records.append(record)
            label = review_label(int(row["items_correct"]), int(row["items_attempted"]), int(row["hints_used"]))
            history.append({"review_timestamp": ts, "items_attempted": int(row["items_attempted"]),
                            "items_correct": int(row["items_correct"]), "hints_used": int(row["hints_used"]), "recalled": label})
    X = pd.DataFrame(records, columns=FEATURES)
    y = ordered["recall_success"].astype(int).to_numpy()
    return X, y, ordered


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def metadata_payload_sha256(metadata: dict) -> str:
    payload={k:v for k,v in metadata.items() if k!='metadata_payload_sha256'}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def load_verified_model(model_path: Path, metadata_path: Path):
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = meta.get("model_sha256")
    if not expected or not model_path.is_file() or sha256(model_path) != expected:
        raise ValueError("CatBoost model artifact missing or SHA-256 mismatch")
    model = CatBoostClassifier()
    model.load_model(str(model_path), format="cbm")
    return model, meta


def recommend(state: dict, model: CatBoostClassifier, target_recall: float = 0.8,
              max_interval_days: int | None = None, fixed_control_fraction: float | None = None) -> dict:
    review_at = state["review_timestamp"]
    if isinstance(review_at, str):
        review_at = datetime.fromisoformat(review_at)
    if review_at.tzinfo is None or review_at.utcoffset() is None:
        raise ValueError("review_timestamp must include a UTC offset")
    learned = state["learning_date"]
    if isinstance(learned, str):
        learned = date.fromisoformat(learned)
    history = normalize_history(state["review_history"], review_at, learned)
    if not history or history[-1]["review_timestamp"].astimezone(timezone.utc) != review_at.astimezone(timezone.utc):
        return {"status": "needs_teacher_review", "reason": "review_history_must_include_the_review_just_finished", "target_met": False}
    latest = history[-1]
    if latest["items_attempted"] < 5:
        return {"status": "needs_teacher_review", "reason": "finished_review_has_fewer_than_5_items", "target_met": False}
    response_count = state.get("topic_response_count")
    difficulty = state.get("empirical_difficulty")
    if response_count is None or response_count < 30:
        difficulty = state.get("course_difficulty_prior")
        if difficulty is None:
            return {"status": "needs_teacher_review", "reason": "topic_has_fewer_than_30_responses_and_course_prior_is_missing", "target_met": False}
    if difficulty is None or not math.isfinite(float(difficulty)) or not 0 <= float(difficulty) <= 1:
        return {"status": "needs_teacher_review", "reason": "topic_difficulty_missing_or_out_of_range", "target_met": False}
    prior_interval = state.get("previous_interval_days")
    if prior_interval is not None and (not math.isfinite(float(prior_interval)) or float(prior_interval) < 1):
        return {"status": "needs_teacher_review", "reason": "previous_interval_out_of_range", "target_met": False}
    configured_limit = MAX_INTERVAL_DAYS if max_interval_days is None else int(max_interval_days)
    limit = max(1, min(180, configured_limit))
    score=state.get("previous_assessment_score_pct")
    score_at=state.get("previous_assessment_timestamp")
    if (score is None)!=(score_at is None):
        return {"status":"needs_teacher_review","reason":"previous_assessment_score_and_timestamp_must_be_supplied_together","target_met":False}
    if score is not None:
        if isinstance(score_at,str): score_at=datetime.fromisoformat(score_at)
        if score_at.tzinfo is None or score_at.utcoffset() is None or score_at>=review_at or not math.isfinite(float(score)) or not 0<=float(score)<=100:
            return {"status":"needs_teacher_review","reason":"previous_assessment_must_be_valid_and_earlier_than_review","target_met":False}
    observed_features=feature_state(learned,review_at,history[:-1],float(difficulty),score)
    grid=np.arange(1,limit+1,dtype=int)
    candidate_base=feature_state(learned,review_at,history,float(difficulty),score)
    candidate_matrix=np.tile(np.asarray([candidate_base[k] for k in FEATURES],dtype=float),(len(grid),1))
    candidate_matrix[:,FEATURES.index('elapsed_days')]+=grid
    combined=np.vstack([np.asarray([[observed_features[k] for k in FEATURES]],dtype=float),candidate_matrix])
    probabilities=model.predict_proba(combined,thread_count=1)[:,1]
    observed_probability=float(probabilities[0]); candidate_probability=probabilities[1:]
    feasible=np.flatnonzero(candidate_probability>=target_recall)
    if len(feasible)==0:
        return {"status":"needs_teacher_review","reason":"target_recall_unreachable_within_interval_limit","target_met":False,"completed_review_probability":observed_probability}
    candidate=int(grid[int(feasible[-1])])
    latest_success = bool(latest["recalled"])
    mode = state.get("schedule_mode", "catboost")
    if mode == "fixed_control":
        fraction = 0.0 if fixed_control_fraction is None else fixed_control_fraction
        if not 0 <= fraction <= 1:
            raise ValueError("fixed_control_fraction must be between 0 and 1")
        digest = hashlib.sha256(f"{state['student_id']}:{state['topic_id']}".encode()).digest()
        if int.from_bytes(digest[:4], "big") / 2**32 < fraction:
            schedule = DEFAULT_INTERVALS
            n = min(len(schedule) - 1, max(0, len(history) - 1))
            candidate = min(limit, schedule[n])
    if prior_interval is not None:
        if latest_success:
            candidate = max(candidate, min(limit, math.ceil(float(prior_interval))))
        else:
            candidate = min(candidate, math.floor(float(prior_interval))) if prior_interval >= 1 else 1
    candidate = min(limit, max(1, candidate))
    probability = float(candidate_probability[candidate-1])
    if max(probability, 1 - probability) < float(os.getenv("MIN_CONFIDENCE", "0.55")):
        return {"status": "needs_teacher_review", "reason": "model_confidence_below_threshold", "target_met": False,"completed_review_probability":observed_probability}
    due_utc = review_at.astimezone(timezone.utc) + timedelta(days=candidate)
    due_local = due_utc.astimezone(ZoneInfo(state.get("institution_timezone", "UTC")))
    return {"status": "ok", "recommended_interval_days": candidate, "review_on": due_local.date().isoformat(),
            "expected_chance_of_recall": probability, "completed_review_probability":observed_probability,"target_recall": target_recall,
            "target_met": probability >= target_recall}
