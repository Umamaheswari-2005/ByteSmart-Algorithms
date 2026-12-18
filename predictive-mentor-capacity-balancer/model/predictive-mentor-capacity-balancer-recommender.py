"""
Predictive Mentor Capacity Balancer - scoring and mentor allocation engine

Replaces forecast_component.py + mentor_management.py. Three responsibilities:

1. score_students      validated feature rows -> calibrated risk probability + flag
2. allocate_mentors    capacity-constrained, risk-prioritised student -> mentor matching
3. demand_outlook      how much mentoring capacity is needed now and by course end

Why the "6-month / final-exam projection" of the old forecast_component.py was removed
  It extrapolated clicks and scores linearly into the future and fed these invented
  feature values to a classifier that had never seen them. With a 134-day horizon and a
  180-day "six month" window both horizons were identical (see old StudentPredictions.csv).
  The trained target is already forward-looking: P(student fails or withdraws by the end
  of the course). So demand is expressed with that probability directly:
      expected at-risk by course end  = sum(p_i)
      variance (independence assumed) = sum(p_i * (1 - p_i))
  and the cohort is re-scored on every new snapshot (weekly) instead of being extrapolated.

Allocation cost (lower is better), for student s with risk r in [0,1] and mentor m
      cost(s, m) = 40 * mismatch(s, m)
                 + 30 * (assigned_m + 1) / capacity_m
                 + 20 * r * (1 - min(experience_m, 20) / 20)
  mismatch = 0 primary specialisation, 0.5 secondary specialisation / unknown course, 1 other
  term 1 keeps students with a subject specialist, term 2 balances workload (a mentor at
  90 % load is pricier than one at 30 %), term 3 sends the highest-risk students to the
  most experienced mentors. Students are processed from highest to lowest risk, and a
  mentor can never exceed max_student_capacity (hard constraint).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

W_SPECIALISATION = 40.0
W_WORKLOAD = 30.0
W_EXPERIENCE = 20.0
EXPERIENCE_CAP_YEARS = 20.0
TARGET_UTILISATION = 0.80

# Features that may legitimately be missing (no graded work / nothing due yet). Everything else is required.
NULLABLE_FEATURES = {
    "assessment_completion_rate", "weighted_completion_rate", "late_submission_rate",
    "mean_submission_delay_days", "avg_score", "latest_score", "weighted_avg_score", "score_std",
    "score_trend_per_30d", "failing_score_share", "score_vs_cohort_mean", "registration_lead_days",
}
# physical / logical bounds used to reject impossible input before it reaches the model
FEATURE_BOUNDS = {
    "course_progress": (0, 1), "num_of_prev_attempts": (0, 50), "studied_credits": (0, 1000),
    "highest_education_level": (0, 4), "registration_lead_days": (0, 1000),
    "assessment_completion_rate": (0, 1), "weighted_completion_rate": (0, 1), "late_submission_rate": (0, 1),
    "avg_score": (0, 100), "latest_score": (0, 100), "weighted_avg_score": (0, 100), "score_std": (0, 50),
    "failing_score_share": (0, 1), "active_day_ratio": (0, 1), "clicks_percentile": (0, 1),
    "recent_clicks_percentile": (0, 1), "forum_click_share": (0, 1), "quiz_click_share": (0, 1),
    "content_click_share": (0, 1), "score_vs_cohort_mean": (-100, 100),
}
NON_NEGATIVE_SUFFIXES = ("_clicks", "_days", "_assessments", "_submitted", "_due", "_resources", "_types", "_14d")


# --------------------------------------------------------------------------
# 1. scoring
# --------------------------------------------------------------------------
def validate_features(rows: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Return the model matrix or raise ValueError with every problem found."""
    missing = [f for f in features if f not in rows.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    X = rows[features].apply(pd.to_numeric, errors="coerce")
    problems = []
    for f in features:
        nulls = X[f].isna() & rows[f].notna()
        if nulls.any():
            problems.append(f"{f}: non-numeric value in {int(nulls.sum())} row(s)")
        if f not in NULLABLE_FEATURES and X[f].isna().any():
            problems.append(f"{f}: required, but missing in {int(X[f].isna().sum())} row(s)")
        if not np.isfinite(X[f].dropna()).all():
            problems.append(f"{f}: contains infinity")
        bounds = FEATURE_BOUNDS.get(f)
        if bounds is None and f.endswith(NON_NEGATIVE_SUFFIXES) and f != "mean_submission_delay_days":
            bounds = (0, np.inf)
        if bounds is not None:
            bad = X[f].dropna()
            bad = bad[(bad < bounds[0]) | (bad > bounds[1])]
            if len(bad):
                problems.append(f"{f}: {len(bad)} value(s) outside [{bounds[0]}, {bounds[1]}]")
    if problems:
        raise ValueError("; ".join(problems))
    return X


def score_students(bundle: dict, rows: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Calibrated P(fail or withdraw) for every row."""
    X = validate_features(rows, bundle["features"])
    p = np.round(bundle["model"].predict_proba(X)[:, 1], 4)      # flag on the same rounded value that is reported
    thr = bundle["threshold"] if threshold is None else threshold
    return pd.DataFrame({"risk_probability": p, "is_flagged": (p >= thr).astype(int)}, index=rows.index)


def risk_flags(row: pd.Series, limit: int = 3) -> list[str]:
    """Transparent rule-based warning signs for a mentor to discuss. NOT a model attribution."""
    def val(name):
        v = row.get(name)
        return None if v is None or pd.isna(v) else float(v)

    flags = []
    d = val("days_since_last_activity")
    if d is not None and d >= 14:
        flags.append(f"no learning-platform activity for {int(d)} days")
    c, due = val("assessment_completion_rate"), val("assessments_due")
    if c is not None and due and c < 0.6:
        flags.append(f"submitted only {c:.0%} of the {int(due)} assessments already due")
    t = val("engagement_ratio_14d")
    if t is not None and (val("prior14_clicks") or 0) > 0 and t < 0.5:
        flags.append("activity in the last 14 days is less than half of the 14 days before")
    s = val("avg_score")
    if s is not None and s < 50:
        flags.append(f"average graded score is {s:.0f}")
    tr = val("score_trend_per_30d")
    if tr is not None and tr <= -5:
        flags.append(f"scores are falling by about {abs(tr):.0f} points per month")
    pc = val("clicks_percentile")
    if pc is not None and pc <= 0.2:
        flags.append("engagement is in the bottom 20 % of the cohort")
    if (val("upcoming_unsubmitted_14d") or 0) >= 1 and d is not None and d >= 7:
        flags.append("an assessment is due within 14 days and the student has been inactive")
    return flags[:limit]


# --------------------------------------------------------------------------
# 2. allocation
# --------------------------------------------------------------------------
def prepare_mentors(mentors: pd.DataFrame) -> pd.DataFrame:
    m = mentors.copy()
    required = ["mentor_id", "specialization", "max_student_capacity"]
    miss = [c for c in required if c not in m.columns]
    if miss:
        raise ValueError(f"mentor data is missing columns: {miss}")
    if m.empty:
        raise ValueError("mentor data is empty")
    if m["mentor_id"].isna().any() or m["mentor_id"].astype(str).duplicated().any():
        raise ValueError("mentor_id must be present and unique")
    m["mentor_id"] = m["mentor_id"].astype(str)
    for col, default in (("secondary_specialization", ""), ("department", ""), ("employment_type", "")):
        if col not in m.columns:
            m[col] = default
        m[col] = m[col].fillna("").astype(str)
    for col, default in (("experience_years", 0), ("weekly_mentoring_hours", np.nan), ("current_assigned_students", 0)):
        if col not in m.columns:
            m[col] = default
        m[col] = pd.to_numeric(m[col], errors="coerce")
    m["experience_years"] = m["experience_years"].fillna(0).clip(lower=0)
    m["max_student_capacity"] = pd.to_numeric(m["max_student_capacity"], errors="coerce")
    if m["max_student_capacity"].isna().any() or (m["max_student_capacity"] < 0).any():
        raise ValueError("max_student_capacity must be a non-negative number")
    m["max_student_capacity"] = m["max_student_capacity"].astype(int)
    m["current_assigned_students"] = m["current_assigned_students"].fillna(0).astype(int)
    if (m["current_assigned_students"] > m["max_student_capacity"]).any():
        bad = m.loc[m["current_assigned_students"] > m["max_student_capacity"], "mentor_id"].tolist()
        raise ValueError(f"current caseload exceeds capacity for mentors: {bad[:10]}")
    return m.sort_values("mentor_id").reset_index(drop=True)


def capacity_snapshot(mentors: pd.DataFrame) -> dict:
    cap = int(mentors["max_student_capacity"].sum())
    used = int(mentors["current_assigned_students"].sum())
    return {"mentors": int(len(mentors)), "total_capacity": cap, "current_caseload": used,
            "free_capacity": cap - used, "average_utilisation_pct": round(100 * used / cap, 1) if cap else 0.0}


def allocate_mentors(students: pd.DataFrame, mentors: pd.DataFrame, threshold: float,
                     max_students: int | None = None) -> dict:
    """
    students: columns student_id, course_code (optional), risk_probability
    Only students with risk_probability >= threshold are allocated, highest risk first.
    """
    for c in ("student_id", "risk_probability"):
        if c not in students.columns:
            raise ValueError(f"students need column '{c}'")
    m = prepare_mentors(mentors)
    s = students.copy()
    s["student_id"] = s["student_id"].astype(str)
    if "course_code" not in s.columns:
        s["course_code"] = ""
    s["course_code"] = s["course_code"].fillna("").astype(str)
    # one student may be enrolled in several courses; each (student, course) is a separate case
    if s.duplicated(["student_id", "course_code"]).any():
        raise ValueError("each (student_id, course_code) pair must appear only once")
    s["risk_probability"] = pd.to_numeric(s["risk_probability"], errors="raise")
    if not s["risk_probability"].between(0, 1).all():
        raise ValueError("risk_probability must be within [0, 1]")

    flagged = s[s["risk_probability"] >= threshold].sort_values(["risk_probability", "student_id"],
                                                               ascending=[False, True])
    if max_students is not None:
        flagged = flagged.head(max_students)

    primary = m["specialization"].to_numpy()
    secondary = m["secondary_specialization"].to_numpy()
    cap = m["max_student_capacity"].to_numpy(dtype=float)
    assigned = m["current_assigned_students"].to_numpy(dtype=float).copy()
    exp_norm = np.minimum(m["experience_years"].to_numpy(dtype=float), EXPERIENCE_CAP_YEARS) / EXPERIENCE_CAP_YEARS
    new_count = np.zeros(len(m), dtype=int)
    safe_cap = np.where(cap > 0, cap, 1.0)

    rows = []
    for sid, course, risk in zip(flagged["student_id"], flagged["course_code"], flagged["risk_probability"]):
        free = assigned < cap
        if not free.any():
            rows.append({"student_id": sid, "course_code": course, "risk_probability": risk,
                         "status": "unallocated", "mentor_id": None, "match": "none",
                         "reason": "no mentor has free capacity"})
            continue
        if course:
            mismatch = np.where(primary == course, 0.0, np.where(secondary == course, 0.5, 1.0))
        else:
            mismatch = np.full(len(m), 0.5)
        cost = (W_SPECIALISATION * mismatch
                + W_WORKLOAD * (assigned + 1) / safe_cap
                + W_EXPERIENCE * risk * (1 - exp_norm))
        cost = np.where(free, cost, np.inf)
        j = int(np.argmin(cost))
        assigned[j] += 1
        new_count[j] += 1
        kind = {0.0: "primary_specialisation", 0.5: "secondary_or_unknown", 1.0: "capacity_fallback"}[float(mismatch[j])]
        rows.append({"student_id": sid, "course_code": course, "risk_probability": risk,
                     "status": "allocated", "mentor_id": m.at[j, "mentor_id"], "match": kind,
                     "reason": f"cost={cost[j]:.1f}, mentor load after = {assigned[j]:.0f}/{cap[j]:.0f}"})

    assignments = pd.DataFrame(rows, columns=["student_id", "course_code", "risk_probability", "status",
                                              "mentor_id", "match", "reason"])
    load = m[["mentor_id", "specialization", "max_student_capacity", "current_assigned_students"]].copy()
    load["newly_assigned"] = new_count
    load["total_assigned"] = load["current_assigned_students"] + load["newly_assigned"]
    load["utilisation_pct"] = np.round(100 * load["total_assigned"] / np.where(load["max_student_capacity"] > 0,
                                                                              load["max_student_capacity"], 1), 1)
    n_unalloc = int((assignments["status"] == "unallocated").sum())
    mean_cap = float(m.loc[m["max_student_capacity"] > 0, "max_student_capacity"].mean() or 1)
    summary = {
        "students_flagged": int(len(flagged)),
        "allocated": int(len(flagged) - n_unalloc),
        "unallocated": n_unalloc,
        "specialist_match_pct": round(100 * float((assignments["match"] == "primary_specialisation").mean()), 1)
        if len(assignments) else 0.0,
        "additional_mentors_required": int(math.ceil(n_unalloc / mean_cap)) if n_unalloc else 0,
        "capacity_before": capacity_snapshot(m),
        "mentor_utilisation_after_pct": {
            "mean": round(float(load["utilisation_pct"].mean()), 1),
            "max": round(float(load["utilisation_pct"].max()), 1),
            "std": round(float(load["utilisation_pct"].std(ddof=0)), 1),
        },
    }
    return {"assignments": assignments, "mentor_load": load, "summary": summary}


# --------------------------------------------------------------------------
# 3. demand outlook
# --------------------------------------------------------------------------
def demand_outlook(probabilities: np.ndarray, threshold: float, mentors: pd.DataFrame) -> dict:
    p = np.asarray(probabilities, dtype=float)
    m = prepare_mentors(mentors)
    cap = capacity_snapshot(m)
    flagged = int((p >= threshold).sum())
    expected = float(p.sum())
    sd = math.sqrt(float((p * (1 - p)).sum()))
    mean_cap = float(m.loc[m["max_student_capacity"] > 0, "max_student_capacity"].mean() or 1)
    return {
        "enrolled_students_scored": int(len(p)),
        "flagged_now": flagged,
        "flagged_share_pct": round(100 * flagged / len(p), 1) if len(p) else 0.0,
        "expected_at_risk_by_course_end": round(expected, 1),
        "expected_at_risk_90pct_interval": [round(max(0.0, expected - 1.645 * sd), 1), round(expected + 1.645 * sd, 1)],
        "interval_note": "assumes independent students and a calibrated model; real uncertainty is larger "
                         "because cohort-wide shocks (a hard module, an outage) move all students together",
        "capacity": cap,
        "capacity_gap_now": max(0, flagged - cap["free_capacity"]),
        "mentors_needed_for_expected_demand": int(math.ceil(expected / (mean_cap * TARGET_UTILISATION))),
        "mentors_available": cap["mentors"],
    }
