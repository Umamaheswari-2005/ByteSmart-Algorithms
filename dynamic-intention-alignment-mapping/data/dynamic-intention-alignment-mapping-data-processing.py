"""
DIAM Dataset Processing
-----------------------
Builds leakage-safe student-term features from the raw synthetic DIAM data.

Input:
    data/student_profile.csv
    data/intention_history.csv
    data/course_catalog.csv
    data/program_requirements.csv
    data/course_enrollment.csv
    data/academic_progress.csv
    data/advising_history.csv

Output:
    data/diam_student_term_features.csv
    data/diam_training_table.csv
    data/diam_intention_change_report.csv

DIAM flow implemented here:
    Intention Change -> Re-map Goal -> Measure Current Path
        -> Calculate Alignment -> Predict Alignment Status
        -> Trigger Advising / Path Adjustment

1. Intention change: previous_intention vs intended_program, with the
   transition type (Level Upgrade / Lateral Change / Level Downgrade).
2. Re-map goal: courses and credits are re-measured against the NEW program
   and, for comparison, against the OLD program.
3. Measure current path: course match, credit carry-over, gateway courses,
   credit velocity (and its trend), GPA, advising plan updates since change.
4. Alignment: current_path_alignment_score / _status (diagnostic, uses only
   information known at term T).
5. Prediction target: will the current path REMAIN aligned with the new
   intention next term? (next_term_alignment_status, uses T+1 outcomes.)
6. Advising trigger: diam_intention_change_report.csv lists students whose
   intention changed in the last 2 terms, with reasons and a recommended action.

Prediction setup:
    Features at term T
        ->
    predict next_term_alignment_status at T+1

The next-term label is calculated against the intention known at T.
This prevents future intention changes from leaking into the target.
Columns starting with next_term_ are targets and must never be model inputs.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


TERMS = [
    "2023-Fall",
    "2024-Spring",
    "2024-Fall",
    "2025-Spring",
    "2025-Fall",
    "2026-Spring",
]

STATUS_ORDER = ["Misaligned", "At Risk", "Aligned"]

LEVEL_RANK = {"Certificate": 1, "Associate": 2, "Bachelor": 3}
PREFIX_LEVEL = {"CERT": "Certificate", "AS": "Associate", "BS": "Bachelor", "BA": "Bachelor"}

# The intention window used for the advising report (terms since the change).
CHANGE_WINDOW_TERMS = 1


def default_data_dir() -> Path:
    """Folder of this script if it is already named 'data', else <script folder>/data."""
    here = Path(__file__).resolve().parent
    return here if here.name == "data" else here / "data"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default=str(default_data_dir()),
        help="Directory containing raw CSVs. Default: the data folder next to this script",
    )
    return parser.parse_args()


def term_idx(term: str) -> int:
    return TERMS.index(term)


def program_level(program_id) -> str:
    return PREFIX_LEVEL.get(str(program_id).split("-")[0], "Unknown")


def program_major(program_id) -> str:
    parts = str(program_id).split("-", 1)
    return parts[1] if len(parts) == 2 else "Unknown"


def transition_type(old_program, new_program) -> str:
    """How the new intention relates to the goal the student held before."""
    if old_program is None or old_program == new_program:
        return "None"
    diff = LEVEL_RANK.get(program_level(new_program), 0) - LEVEL_RANK.get(
        program_level(old_program), 0
    )
    if diff > 0:
        return "Level Upgrade"
    if diff < 0:
        return "Level Downgrade"
    return "Lateral Change"


def status_from_score(score: float) -> str:
    if score >= 0.70:
        return "Aligned"
    if score >= 0.45:
        return "At Risk"
    return "Misaligned"


def current_path_alignment(
    course_match: float,
    velocity: float,
    gateway_ratio: float,
    carryover: float,
    gpa: float,
    enrollment_status: str,
):
    """
    Diagnostic alignment of the CURRENT path with the CURRENT (new) intention.
    Uses only information known at term T, so it is safe as a model feature.
    It is not the training target.
    """
    gpa_support = min(1.0, max(0.0, (float(gpa) - 1.5) / 1.5))

    score = (
        0.35 * course_match
        + 0.20 * velocity
        + 0.15 * gateway_ratio
        + 0.20 * carryover
        + 0.10 * gpa_support
    )

    if enrollment_status == "Stop-Out":
        score = min(score, 0.30)

    return round(float(score), 4), status_from_score(score)


def explain_alignment(
    course_match,
    velocity,
    gateway_ratio,
    carryover,
    gpa,
    intention_changed_before,
    plan_updates_since_change,
):
    reasons = [
        "\u2713 Current courses match the new program"
        if course_match >= 0.60
        else "\u2717 Few current courses count toward the new program",
        "\u2713 Earned credits carry over to the new program"
        if carryover >= 0.60
        else "\u2717 Many earned credits do not count toward the new program",
        "\u2713 Gateway courses progressing"
        if gateway_ratio >= 0.50
        else "\u2717 Gateway courses not progressing yet",
        "\u2713 Academic velocity is sufficient"
        if velocity >= 0.75
        else "\u2717 Credit velocity is too slow",
        "\u2713 GPA supports the pathway"
        if float(gpa) >= 2.5
        else "\u2717 GPA is a risk for the pathway",
    ]
    if intention_changed_before:
        reasons.append(
            "\u2713 Academic plan updated after the intention change"
            if plan_updates_since_change >= 1
            else "\u2717 No academic plan update after the intention change"
        )
    return " | ".join(reasons)


def recommended_action(status: str) -> str:
    if status == "Aligned":
        return "Monitor: path supports the new intention"
    if status == "At Risk":
        return "Advisor check-in: review course plan against the new intention"
    return "Trigger advising: re-plan the path for the new intention"


def safe_div(a, b):
    if b is None or b == 0 or pd.isna(b):
        return 0.0
    return float(a) / float(b)


def load_data(data_dir: Path):
    required = [
        "student_profile.csv",
        "intention_history.csv",
        "course_catalog.csv",
        "program_requirements.csv",
        "course_enrollment.csv",
        "academic_progress.csv",
        "advising_history.csv",
    ]

    missing = [name for name in required if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required CSV files:\n" + "\n".join(missing)
        )

    return {
        "students": pd.read_csv(data_dir / "student_profile.csv"),
        "intentions": pd.read_csv(data_dir / "intention_history.csv"),
        "courses": pd.read_csv(data_dir / "course_catalog.csv"),
        "requirements": pd.read_csv(data_dir / "program_requirements.csv"),
        "enrollment": pd.read_csv(data_dir / "course_enrollment.csv"),
        "progress": pd.read_csv(data_dir / "academic_progress.csv"),
        "advising": pd.read_csv(data_dir / "advising_history.csv"),
    }


def prepare_requirement_maps(requirements: pd.DataFrame):
    req_maps = {}

    for program_id, group in requirements.groupby("program_id"):
        course_reqs = group[group["course_id"].fillna("").astype(str).str.len() > 0]
        elective_rows = group[group["course_group"] == "FREE_ELECTIVE"]

        req_maps[program_id] = {
            "required_course_ids": set(course_reqs["course_id"].astype(str)),
            "major_course_ids": set(
                course_reqs.loc[
                    course_reqs["requirement_type"] == "Major Core", "course_id"
                ].astype(str)
            ),
            "gened_course_ids": set(
                course_reqs.loc[
                    course_reqs["requirement_type"] == "General Education", "course_id"
                ].astype(str)
            ),
            "gateway_course_ids": set(
                course_reqs.loc[
                    course_reqs["is_gateway"].astype(int) == 1, "course_id"
                ].astype(str)
            ),
            "required_credits": float(group["required_credits"].sum()),
            "elective_credits": float(
                elective_rows["required_credits"].sum()
            ),
        }

    return req_maps


def build_course_history(enrollment: pd.DataFrame, courses: pd.DataFrame):
    merged = enrollment.merge(
        courses[
            [
                "course_id",
                "credits",
                "subject_area",
                "course_level",
                "prerequisite_course_id",
            ]
        ],
        on="course_id",
        how="left",
        validate="many_to_one",
    )

    merged["passed_flag"] = merged["final_grade"].isin(["A", "B", "C", "D"]).astype(int)
    merged["failed_flag"] = merged["final_grade"].eq("F").astype(int)
    merged["withdrawn_flag"] = merged["final_grade"].eq("W").astype(int)

    # One passed course should only count once for degree progress.
    merged["earned_credit_valid"] = np.where(
        merged["passed_flag"].eq(1),
        merged["credits_earned"],
        0.0,
    )

    return merged


def aggregate_advising(advising: pd.DataFrame):
    if advising.empty:
        return pd.DataFrame(
            columns=[
                "student_id",
                "term",
                "advising_visits_term",
                "academic_plan_updates_term",
                "program_change_requests_term",
            ]
        )

    agg = (
        advising.groupby(["student_id", "term"], as_index=False)
        .agg(
            advising_visits_term=("appointment_id", "count"),
            academic_plan_updates_term=("academic_plan_updated", "sum"),
            program_change_requests_term=("program_change_requested", "sum"),
        )
    )
    return agg


def applied_credits_for_program(
    student_courses: pd.DataFrame,
    program_id: str,
    req_map: dict,
):
    """
    Calculates credits that can reasonably be applied to the target program:
    - exact required courses count when passed;
    - additional passed credits can satisfy the program's elective bucket.
    """
    if student_courses.empty:
        return {
            "major_credits": 0.0,
            "gened_credits": 0.0,
            "required_course_credits": 0.0,
            "elective_credits": 0.0,
            "gateway_completed": 0.0,
            "passed_credits_total": 0.0,
        }

    passed = student_courses[student_courses["passed_flag"] == 1].copy()

    # Deduplicate repeated passed courses.
    passed = passed.sort_values(["term"]).drop_duplicates(
        subset=["course_id"], keep="last"
    )

    major = passed[passed["course_id"].isin(req_map["major_course_ids"])]
    gened = passed[passed["course_id"].isin(req_map["gened_course_ids"])]
    required = passed[passed["course_id"].isin(req_map["required_course_ids"])]
    gateway = passed[passed["course_id"].isin(req_map["gateway_course_ids"])]

    major_credits = float(major["credits_earned"].sum())
    gened_credits = float(gened["credits_earned"].sum())
    required_credits = float(required["credits_earned"].sum())

    # Any passed credits not already mapped to explicit requirements can fill
    # the synthetic free-elective bucket.
    all_passed_credits = float(passed["credits_earned"].sum())
    extra = max(0.0, all_passed_credits - required_credits)
    elective_credits = min(extra, req_map["elective_credits"])

    return {
        "major_credits": major_credits,
        "gened_credits": gened_credits,
        "required_course_credits": required_credits,
        "elective_credits": elective_credits,
        "gateway_completed": float(len(gateway)),
        "passed_credits_total": all_passed_credits,
    }


def alignment_score(
    current_program: str,
    next_term_courses: pd.DataFrame,
    next_progress: pd.Series | None,
    req_map: dict,
    program_total_credits: float,
):
    """
    Rule-based label generator used only to create a supervised target.

    It intentionally uses next-term outcomes. Those values must NEVER be used
    as features for the same row.
    """
    if next_progress is None:
        return 0.0, "Misaligned"

    if next_progress["enrollment_status"] == "Stop-Out":
        return 0.30, "Misaligned"

    if next_term_courses.empty:
        velocity = 0.0
        course_match = 0.0
    else:
        attempted = float(next_term_courses["credits_attempted"].sum())
        target_credits = float(
            next_term_courses.loc[
                next_term_courses["course_id"].isin(req_map["required_course_ids"]),
                "credits_attempted",
            ].sum()
        )
        course_match = safe_div(target_credits, attempted)

        velocity = min(
            1.0,
            safe_div(
                float(next_progress["credits_earned_term"]),
                15.0 if next_progress["enrollment_status"] == "Full-Time" else 9.0,
            ),
        )

    target_progress = safe_div(
        float(next_progress["cumulative_credits_earned"]),
        program_total_credits,
    )

    # Course relevance and immediate academic progress dominate the label.
    score = (
        0.55 * course_match
        + 0.30 * velocity
        + 0.15 * min(1.0, target_progress)
    )

    # A high-quality term with mostly target courses is clearly aligned.
    if score >= 0.70:
        status = "Aligned"
    elif score >= 0.45:
        status = "At Risk"
    else:
        status = "Misaligned"

    return round(float(score), 4), status


def main():
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()

    data = load_data(data_dir)
    students = data["students"]
    intentions = data["intentions"]
    courses = data["courses"]
    requirements = data["requirements"]
    enrollment = data["enrollment"]
    progress = data["progress"]
    advising = data["advising"]

    req_maps = prepare_requirement_maps(requirements)

    # Program totals are read from the requirement table instead of hardcoding
    # them again in the feature builder.
    program_totals = (
        requirements.groupby("program_id")["required_credits"]
        .sum()
        .to_dict()
    )

    course_history = build_course_history(enrollment, courses)
    course_history["term_idx"] = course_history["term"].map(term_idx)
    student_history = {
        sid: group for sid, group in course_history.groupby("student_id")
    }
    empty_history = course_history.iloc[0:0]
    advising_agg = aggregate_advising(advising)

    progress = progress.sort_values(["student_id", "term"]).copy()
    intentions = intentions.sort_values(["student_id", "term"]).copy()

    # Fast dictionaries avoid repeated DataFrame filtering in the student loop.
    progress_map = {
        (r.student_id, r.term): r._asdict()
        for r in progress.itertuples(index=False)
    }

    intention_map = {
        (r.student_id, r.term): r.intended_program
        for r in intentions.itertuples(index=False)
    }

    if "intention_type" in intentions.columns:
        intention_type_map = {
            (r.student_id, r.term): r.intention_type
            for r in intentions.itertuples(index=False)
        }
    else:
        intention_type_map = {}

    advising_map = {
        (r.student_id, r.term): r
        for r in advising_agg.itertuples(index=False)
    }

    enrollment_groups = {
        key: group.copy()
        for key, group in course_history.groupby(["student_id", "term"])
    }

    student_entry = students.set_index("student_id").to_dict("index")

    rows = []
    report_rows = []

    for student_id, profile in student_entry.items():
        student_terms = [
            t for t in TERMS
            if (student_id, t) in progress_map
            and (student_id, t) in intention_map
        ]

        previous_intention = None
        old_intention = None  # goal held before the most recent change
        last_change_idx = None
        velocity_hist = []
        plan_update_hist = []
        prior_gpa = None
        prior_credits = 0.0
        prior_attempted = 0.0

        for local_pos, term in enumerate(student_terms):
            idx = term_idx(term)
            current_intention = intention_map[(student_id, term)]

            # IMPORTANT:
            # These are derived from history rather than stored in raw tables.
            intention_changed = int(
                previous_intention is not None
                and current_intention != previous_intention
            )

            if intention_changed:
                last_change_idx = local_pos
                old_intention = previous_intention

            terms_since_change = (
                None
                if last_change_idx is None
                else local_pos - last_change_idx
            )

            current_progress = progress_map[(student_id, term)]
            current_courses = enrollment_groups.get(
                (student_id, term),
                pd.DataFrame(columns=course_history.columns),
            )
            req_map = req_maps[current_intention]

            student_hist = student_history.get(student_id, empty_history)
            hist_upto = student_hist[student_hist["term_idx"] <= idx]

            applied = applied_credits_for_program(
                student_courses=hist_upto,
                program_id=current_intention,
                req_map=req_map,
            )

            total_target_credits = float(program_totals[current_intention])

            target_course_enrolled = (
                current_courses[
                    current_courses["course_id"].isin(
                        req_map["required_course_ids"]
                    )
                ]
                if not current_courses.empty
                else current_courses
            )

            current_attempted = float(current_progress["credits_attempted_term"])
            current_earned = float(current_progress["credits_earned_term"])

            course_match_ratio = safe_div(
                target_course_enrolled["credits_attempted"].sum()
                if not target_course_enrolled.empty
                else 0.0,
                current_attempted,
            )

            expected_load = (
                15.0
                if current_progress["enrollment_status"] == "Full-Time"
                else 9.0
            )

            progress_ratio = min(
                1.0,
                safe_div(applied["required_course_credits"], total_target_credits),
            )

            velocity_ratio = min(1.0, safe_div(current_earned, expected_load))

            # ---- Re-map goal: measure the same path against the OLD goal ----
            if old_intention is not None:
                old_req_map = req_maps[old_intention]
                applied_old = applied_credits_for_program(
                    student_courses=hist_upto,
                    program_id=old_intention,
                    req_map=old_req_map,
                )
                old_course_match = safe_div(
                    current_courses.loc[
                        current_courses["course_id"].isin(
                            old_req_map["required_course_ids"]
                        ),
                        "credits_attempted",
                    ].sum()
                    if not current_courses.empty
                    else 0.0,
                    current_attempted,
                )
                old_applicable_credits = applied_old["required_course_credits"]
            else:
                old_course_match = 0.0
                old_applicable_credits = 0.0

            passed_total = applied["passed_credits_total"]
            carryover_ratio = (
                1.0
                if passed_total <= 0
                else min(1.0, safe_div(applied["required_course_credits"], passed_total))
            )

            prior_velocity = velocity_hist[-1] if velocity_hist else None
            velocity_trend = (
                0.0 if prior_velocity is None else velocity_ratio - prior_velocity
            )
            recent_velocity = velocity_hist[-1:] + [velocity_ratio]
            avg_velocity_2term = sum(recent_velocity) / len(recent_velocity)

            gateway_total = max(1, len(req_map["gateway_course_ids"]))
            gateway_ratio = min(
                1.0,
                safe_div(applied["gateway_completed"], gateway_total),
            )

            advising_current = advising_map.get((student_id, term))
            advising_visits = (
                int(advising_current.advising_visits_term)
                if advising_current is not None
                else 0
            )
            plan_updates = (
                int(advising_current.academic_plan_updates_term)
                if advising_current is not None
                else 0
            )
            program_requests = (
                int(advising_current.program_change_requests_term)
                if advising_current is not None
                else 0
            )

            plan_update_hist.append((local_pos, plan_updates))
            plan_updates_since_change = (
                0
                if last_change_idx is None
                else sum(u for pos, u in plan_update_hist if pos >= last_change_idx)
            )

            current_gpa_value = float(current_progress["cumulative_gpa"])
            path_score, path_status = current_path_alignment(
                course_match=course_match_ratio,
                velocity=velocity_ratio,
                gateway_ratio=gateway_ratio,
                carryover=carryover_ratio,
                gpa=current_gpa_value,
                enrollment_status=current_progress["enrollment_status"],
            )

            # Recent advising window, useful for detecting rising activity
            # before intention changes.
            recent_visits = 0
            recent_plan_updates = 0
            for prior_term in student_terms:
                if term_idx(prior_term) <= idx and term_idx(prior_term) >= idx - 1:
                    a = advising_map.get((student_id, prior_term))
                    if a is not None:
                        recent_visits += int(a.advising_visits_term)
                        recent_plan_updates += int(a.academic_plan_updates_term)

            # Temporal label: predict next term using only information available
            # at the current term. The future intention is deliberately ignored.
            next_term = TERMS[idx + 1] if idx + 1 < len(TERMS) else None
            has_next = next_term is not None and (student_id, next_term) in progress_map

            target_score = np.nan
            target_status = np.nan

            if has_next:
                next_progress = progress_map[(student_id, next_term)]
                next_courses = enrollment_groups.get(
                    (student_id, next_term),
                    pd.DataFrame(columns=course_history.columns),
                )

                target_score, target_status = alignment_score(
                    current_program=current_intention,
                    next_term_courses=next_courses,
                    next_progress=next_progress,
                    req_map=req_map,
                    program_total_credits=total_target_credits,
                )

            row = {
                "student_id": student_id,
                "term": term,
                "term_index": idx,
                "intended_program": current_intention,
                "degree_level": profile["entry_degree_level"],
                "major_area": profile["major_area"],
                "first_time_student": profile["first_time_student"],
                "transfer_student": profile["transfer_student"],
                "prior_credits_accepted": profile["prior_credits_accepted"],
                "institution_type": profile["institution_type"],
                "enrollment_status": current_progress["enrollment_status"],
                "registration_hold_flag": current_progress["registration_hold_flag"],
                "class_level": current_progress["class_level"],
                "current_gpa": current_progress["cumulative_gpa"],
                "term_gpa": current_progress["term_gpa"],
                "credits_attempted_term": current_attempted,
                "credits_earned_term": current_earned,
                "cumulative_credits_attempted": current_progress["cumulative_credits_attempted"],
                "cumulative_credits_earned": current_progress["cumulative_credits_earned"],
                "failed_courses_term": current_progress["failed_courses_term"],
                "withdrawn_courses_term": current_progress["withdrawn_courses_term"],
                "remaining_program_credits": current_progress["remaining_program_credits"],
                "projected_graduation_term": current_progress["projected_graduation_term"],
                "program_completion_flag": current_progress["program_completion_flag"],
                "previous_intention": "" if old_intention is None else old_intention,
                "previous_degree_level": (
                    "" if old_intention is None else program_level(old_intention)
                ),
                "current_degree_level": program_level(current_intention),
                "intention_transition_type": transition_type(
                    old_intention, current_intention
                ),
                "major_area_changed": int(
                    old_intention is not None
                    and program_major(old_intention) != program_major(current_intention)
                ),
                "intention_is_inferred": int(
                    intention_type_map.get((student_id, term), "Stated") == "Inferred"
                ),
                "intention_changed_this_term": intention_changed,
                "terms_since_intention_change": (
                    -1 if terms_since_change is None else terms_since_change
                ),
                "intention_change_window": int(
                    terms_since_change is not None
                    and terms_since_change <= CHANGE_WINDOW_TERMS
                ),
                "credits_applicable_new_program": round(
                    applied["required_course_credits"], 2
                ),
                "credits_applicable_old_program": round(old_applicable_credits, 2),
                "credit_carryover_ratio": round(carryover_ratio, 4),
                "old_goal_course_match_ratio": round(old_course_match, 4),
                "goal_shift_course_gap": round(course_match_ratio - old_course_match, 4),
                "velocity_trend": round(velocity_trend, 4),
                "avg_velocity_2term": round(avg_velocity_2term, 4),
                "plan_updates_since_change": plan_updates_since_change,
                "current_path_alignment_score": path_score,
                "current_path_alignment_status": path_status,
                "course_match_ratio": round(course_match_ratio, 4),
                "program_progress_ratio": round(progress_ratio, 4),
                "major_core_credits_completed": round(applied["major_credits"], 2),
                "general_ed_credits_completed": round(applied["gened_credits"], 2),
                "elective_credits_completed": round(applied["elective_credits"], 2),
                "gateway_completion_ratio": round(gateway_ratio, 4),
                "velocity_ratio": round(velocity_ratio, 4),
                "advising_visits_term": advising_visits,
                "recent_2term_advising_visits": recent_visits,
                "academic_plan_updates_term": plan_updates,
                "recent_2term_plan_updates": recent_plan_updates,
                "program_change_requests_term": program_requests,
                "gpa_change_from_prior_term": (
                    0.0 if prior_gpa is None
                    else round(float(current_progress["cumulative_gpa"]) - prior_gpa, 4)
                ),
                "credits_earned_change": round(
                    current_progress["cumulative_credits_earned"] - prior_credits, 2
                ),
                "credits_attempted_change": round(
                    current_progress["cumulative_credits_attempted"] - prior_attempted, 2
                ),
                "next_term_alignment_score": target_score,
                "next_term_alignment_status": target_status,
            }

            rows.append(row)

            if row["intention_change_window"] == 1:
                report_rows.append(
                    {
                        "student_id": student_id,
                        "term": term,
                        "previous_intention": old_intention,
                        "current_intention": current_intention,
                        "intention_transition_type": row["intention_transition_type"],
                        "intention_changed": "Yes" if intention_changed else "No (recent change)",
                        "terms_since_intention_change": terms_since_change,
                        "alignment_score": path_score,
                        "alignment_status": path_status,
                        "reasons": explain_alignment(
                            course_match=course_match_ratio,
                            velocity=velocity_ratio,
                            gateway_ratio=gateway_ratio,
                            carryover=carryover_ratio,
                            gpa=current_gpa_value,
                            intention_changed_before=True,
                            plan_updates_since_change=plan_updates_since_change,
                        ),
                        "recommended_action": recommended_action(path_status),
                    }
                )

            velocity_hist.append(velocity_ratio)
            previous_intention = current_intention
            prior_gpa = float(current_progress["cumulative_gpa"])
            prior_credits = float(current_progress["cumulative_credits_earned"])
            prior_attempted = float(current_progress["cumulative_credits_attempted"])

    features = pd.DataFrame(rows)

    # The first/last rows are intentionally not forced into the training table
    # if no next-term target exists.
    training = features[
        features["next_term_alignment_status"].notna()
    ].copy()

    # Make the categorical target an ordered category for downstream modeling.
    training["next_term_alignment_status"] = pd.Categorical(
        training["next_term_alignment_status"],
        categories=STATUS_ORDER,
        ordered=True,
    )

    report = pd.DataFrame(report_rows)

    features.to_csv(data_dir / "diam_student_term_features.csv", index=False)
    training.to_csv(data_dir / "diam_training_table.csv", index=False)
    # utf-8-sig so the check/cross marks open correctly in Excel.
    report.to_csv(
        data_dir / "diam_intention_change_report.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Created: {data_dir / 'diam_student_term_features.csv'}")
    print(f"Rows:    {len(features):,}")
    print()
    print(f"Created: {data_dir / 'diam_training_table.csv'}")
    print(f"Rows:    {len(training):,}")
    print()
    print("Target distribution:")
    print(training["next_term_alignment_status"].value_counts(dropna=False))
    print()
    print("Target percentages:")
    print(
        (training["next_term_alignment_status"].value_counts(normalize=True) * 100)
        .round(2)
    )
    print()
    print("Target by intention change window (1 = changed in last 2 terms):")
    print(
        pd.crosstab(
            training["intention_change_window"],
            training["next_term_alignment_status"],
            normalize="index",
        ).round(3)
    )
    print()
    print(f"Created: {data_dir / 'diam_intention_change_report.csv'}")
    print(f"Rows:    {len(report):,}")
    if not report.empty:
        print(report["alignment_status"].value_counts())


if __name__ == "__main__":
    main()
