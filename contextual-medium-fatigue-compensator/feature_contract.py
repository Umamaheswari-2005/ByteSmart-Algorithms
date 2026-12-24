"""Canonical feature vocabulary and validation shared by training and serving."""
from __future__ import annotations

import math

import pandas as pd

FEATURE_SCHEMA_VERSION = "1.0.0"

CATEGORICAL_COLUMNS = [
    "student_medium_preference", "subject_area", "content_difficulty", "course_type",
    "current_medium", "previous_medium", "local_time_of_day",
]
NUMERIC_COLUMNS = [
    "estimated_learning_minutes", "content_unit_count", "session_duration_seconds",
    "active_time_seconds", "pause_count", "seek_count", "playback_speed_changes",
    "content_completion_rate", "interaction_count", "recent_quiz_accuracy",
    "response_time_seconds", "previous_session_engagement",
    "previous_same_medium_engagement", "previous_medium_switches",
    "previous_fatigue_rate", "same_medium_streak", "is_first_session", "quiz_available",
]
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
CATEGORY_DOMAINS = {
    "student_medium_preference": {"video", "text", "audio", "interactive"},
    "subject_area": {"mathematics", "science", "english", "computer_science"},
    "content_difficulty": {"easy", "medium", "hard"},
    "course_type": {"theory", "practical", "mixed"},
    "current_medium": {"video", "text", "audio", "interactive"},
    "previous_medium": {"video", "text", "audio", "interactive", "none"},
    "local_time_of_day": {"morning", "afternoon", "evening", "night"},
}
NUMERIC_RANGES = {
    "estimated_learning_minutes": (1, 600), "content_unit_count": (1, 200),
    "session_duration_seconds": (120, 86400), "active_time_seconds": (0, 86400),
    "pause_count": (0, 10000), "seek_count": (0, 10000),
    "playback_speed_changes": (0, 10000), "content_completion_rate": (0, 100),
    "interaction_count": (0, 100000), "recent_quiz_accuracy": (0, 100),
    "response_time_seconds": (0, 86400), "previous_session_engagement": (0, 1),
    "previous_same_medium_engagement": (0, 1), "previous_medium_switches": (0, 10000),
    "previous_fatigue_rate": (0, 1), "same_medium_streak": (1, 10000),
    "is_first_session": (0, 1), "quiz_available": (0, 1),
}


def canonical_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the exact model input contract and return columns in fixed order."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("feature input must be a non-empty DataFrame")
    missing = [name for name in FEATURE_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"missing model features: {missing}")
    result = frame.loc[:, FEATURE_COLUMNS].copy()
    for column, domain in CATEGORY_DOMAINS.items():
        invalid = sorted(set(result[column].dropna().astype(str)) - domain)
        if invalid:
            raise ValueError(f"unsupported category in {column}: {invalid}")
        if result[column].isna().any():
            raise ValueError(f"missing categorical feature: {column}")
    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(result[column], errors="coerce")
        if values.isna().any() or not all(math.isfinite(float(value)) for value in values):
            raise ValueError(f"invalid numeric feature: {column}")
        low, high = NUMERIC_RANGES[column]
        if not values.between(low, high).all():
            raise ValueError(f"numeric feature outside supported range: {column}")
        result[column] = values
    if (result["active_time_seconds"] > result["session_duration_seconds"]).any():
        raise ValueError("active_time_seconds cannot exceed session_duration_seconds")
    return result
