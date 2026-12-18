#!/usr/bin/env python3
"""
Original synthetic dataset generator for Metacognitive Skill Assessment.

All records are simulated. They are NOT real student observations.

Design principles (what makes the data realistic):
  1. Each student has persistent latent traits (knowledge, self-regulation,
     strategy quality, calibration skill). Sessions are repeated noisy
     measurements of those traits -> rows from one student are correlated,
     so the model MUST be evaluated with a student-level split.
  2. Confidence bias is derived from the student's calibration skill
     (poor calibration -> large over/under-confidence), with a mild
     Dunning-Kruger effect (weaker students overestimate more) and a
     difficulty effect (hard tests are overestimated, easy ones underestimated).
  3. The target `metacognitive_skill_score` is an instrument-style score that
     blends the student's latent trait (with unobserved variation) and the
     behaviour shown in the session, plus measurement noise. It is NOT a
     closed-form function of the observed columns, so models cannot
     reverse-engineer a formula (no target leakage).
  4. Telemetry / self-report columns have a small share of missing values.

Run:
    python metacognitive-skill-assessment-synthetic-dataset-generator.py

Dependencies:
    pip install pandas numpy
"""

from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_STUDENTS = 500
SESSIONS_PER_STUDENT = 6
MISSING_RATE = 0.015
MISSING_COLUMNS = [
    "practice_completion_rate",
    "study_plan_adherence",
    "average_response_time_seconds",
    "study_duration_minutes",
]

SUBJECT_TOPICS = {
    "Mathematics": ["Calculus", "Linear Algebra", "Statistics", "Discrete Mathematics"],
    "Computer Science": ["Programming", "Data Structures", "Algorithms", "Database Systems"],
    "Biology": ["Genetics", "Cell Biology", "Ecology", "Human Physiology"],
    "Chemistry": ["Organic Chemistry", "Chemical Bonding", "Stoichiometry", "Thermodynamics"],
    "Physics": ["Mechanics", "Electricity and Magnetism", "Waves", "Modern Physics"],
    "Psychology": ["Cognitive Psychology", "Research Methods", "Developmental Psychology"],
    "Economics": ["Microeconomics", "Macroeconomics", "Econometrics", "Market Structures"],
    "English": ["Academic Writing", "Literary Analysis", "Reading Comprehension", "Rhetoric"],
}

PROFILES = {
    "overconfident": 0.22,
    "underconfident": 0.18,
    "well_calibrated": 0.35,
    "developing": 0.25,
}

# Calibration skill (0-1) by profile: (mean, sd). Higher = better calibrated.
CALIBRATION_SKILL = {
    "overconfident": (0.45, 0.12),
    "underconfident": (0.50, 0.12),
    "well_calibrated": (0.82, 0.08),
    "developing": (0.62, 0.10),
}

# Maximum bias in points when calibration skill is 0, per profile.
BIAS_SCALE = {
    "overconfident": 28.0,
    "underconfident": 26.0,
    "well_calibrated": 20.0,
    "developing": 24.0,
}


def clipped_normal(rng, mean, sd, low, high):
    return float(np.clip(rng.normal(mean, sd), low, high))


def generate_dataset():
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    start_date = pd.Timestamp("2025-01-06")

    profile_names = list(PROFILES)
    profile_probs = list(PROFILES.values())

    for student_num in range(1, N_STUDENTS + 1):
        student_id = f"STU{student_num:04d}"
        profile = str(rng.choice(profile_names, p=profile_probs))

        # ---- Persistent student-level traits ----
        knowledge = clipped_normal(rng, 0.59, 0.15, 0.18, 0.93)
        self_regulation = clipped_normal(rng, 0.62, 0.17, 0.15, 0.97)
        strategy_quality = clipped_normal(rng, 0.60, 0.18, 0.12, 0.98)

        mean_c, sd_c = CALIBRATION_SKILL[profile]
        calibration_skill = clipped_normal(rng, mean_c, sd_c, 0.05, 0.98)

        # Bias direction and size follow the profile and calibration skill.
        if profile == "overconfident":
            direction = 1.0
        elif profile == "underconfident":
            direction = -1.0
        else:
            direction = float(rng.choice([-1.0, 1.0]))

        confidence_bias = (
            direction * (1.0 - calibration_skill) * BIAS_SCALE[profile]
            + (0.59 - knowledge) * 25.0          # Dunning-Kruger tendency
            + rng.normal(0, 3.0)
        )

        learning_trend = rng.normal(0.012, 0.012)
        volatility = clipped_normal(rng, 0.055, 0.025, 0.015, 0.13)
        base_study_minutes = clipped_normal(rng, 75, 28, 20, 180)
        base_sessions_30d = int(np.clip(round(rng.normal(9, 4)), 1, 24))
        base_revision_30d = int(np.clip(
            round(base_sessions_30d * strategy_quality * rng.uniform(0.45, 0.95)),
            0, 24))

        # Latent metacognitive trait (what the real instrument would measure).
        # Includes variation that no observed column captures.
        latent_metacognition = (
            100.0 * (0.40 * calibration_skill
                     + 0.30 * self_regulation
                     + 0.30 * strategy_quality)
            + rng.normal(0, 3.0)
        )

        student_subjects = list(rng.choice(list(SUBJECT_TOPICS), size=3, replace=False))

        for session_num in range(1, SESSIONS_PER_STUDENT + 1):
            session_id = f"{student_id}_SES{session_num:02d}"
            subject = student_subjects[(session_num - 1) % len(student_subjects)]
            topic = str(rng.choice(SUBJECT_TOPICS[subject]))

            session_date = start_date + pd.Timedelta(
                days=(session_num - 1) * 14 + int(rng.integers(0, 5)) + (student_num % 21)
            )

            difficulty = str(rng.choice(["Easy", "Medium", "Hard"], p=[0.28, 0.50, 0.22]))
            difficulty_effect = {"Easy": 0.09, "Medium": 0.0, "Hard": -0.12}[difficulty]
            difficulty_bias_shift = {"Easy": -2.5, "Medium": 0.0, "Hard": 3.5}[difficulty]
            question_count = int(rng.integers(10, 26))

            # ---- Study behaviour ----
            study_minutes = int(np.clip(
                rng.normal(base_study_minutes * (0.75 + 0.55 * self_regulation), 18),
                10, 240))
            study_sessions_30d = int(np.clip(round(rng.normal(
                base_sessions_30d * (0.65 + 0.55 * self_regulation), 2.5)), 0, 30))
            revision_sessions_30d = int(np.clip(round(rng.normal(
                base_revision_30d * (0.65 + 0.65 * strategy_quality), 2)),
                0, study_sessions_30d))
            practice_rate = clipped_normal(
                rng, 35 + 58 * strategy_quality + 8 * self_regulation, 13, 0, 100)
            plan_adherence = clipped_normal(
                rng, 25 + 70 * self_regulation, 14, 0, 100)
            breaks = int(np.clip(rng.poisson(max(0.2, study_minutes / 55)), 0, 6))
            review_count = int(np.clip(round(rng.normal(
                question_count * (0.10 + 0.48 * strategy_quality), 1.8)),
                0, question_count))

            # ---- Performance ----
            session_learning = (session_num - 1) * learning_trend
            preparation_effect = 0.0009 * practice_rate + 0.0005 * plan_adherence
            latent_accuracy = float(np.clip(
                knowledge + session_learning + preparation_effect
                + difficulty_effect + rng.normal(0, volatility),
                0.08, 0.98))

            correct = int(rng.binomial(question_count, latent_accuracy))
            incorrect = question_count - correct
            actual_accuracy = 100.0 * correct / question_count

            # ---- Self-report ----
            session_bias = confidence_bias + difficulty_bias_shift
            confidence = clipped_normal(
                rng, actual_accuracy + session_bias + rng.normal(0, 4), 9, 0, 100)
            expected_performance = clipped_normal(
                rng, actual_accuracy + session_bias * 0.62 + rng.normal(0, 8), 11, 0, 100)

            # ---- Assessment behaviour ----
            average_response_time = clipped_normal(
                rng,
                38 + {"Easy": -9, "Medium": 0, "Hard": 17}[difficulty]
                + (1 - latent_accuracy) * 22 + rng.normal(0, 5),
                13, 5, 180)
            average_attempts = clipped_normal(
                rng,
                1.05 + (1 - latent_accuracy) * 0.75
                + {"Easy": -0.08, "Medium": 0, "Hard": 0.18}[difficulty]
                - 0.12 * strategy_quality,
                0.22, 1.0, 3.5)
            answer_revisions = int(np.clip(rng.poisson(
                0.5 + question_count * (0.05 + 0.13 * strategy_quality)),
                0, question_count))
            hints = int(np.clip(rng.poisson(max(
                0.1,
                question_count * (0.04 + 0.20 * (1 - knowledge))
                * (1.0 if difficulty == "Hard" else 0.75))),
                0, question_count))

            # ---- Derived observable features ----
            confidence_gap = confidence - actual_accuracy
            self_assessment_accuracy = float(np.clip(
                100 - abs(expected_performance - actual_accuracy), 0, 100))

            if confidence_gap > 12:
                calibration_category = "Overconfident"
            elif confidence_gap < -12:
                calibration_category = "Underconfident"
            else:
                calibration_category = "Well-Calibrated"

            # ---- Target: enduring trait + what this session demonstrated ----
            # An instrument-style score reflects (a) the student's stable
            # metacognitive trait, which no single session reveals fully, and
            # (b) behaviour shown in the session (calibration, self-assessment,
            # self-regulation, study strategy). Blending them, plus rater/
            # measurement noise, keeps the score informative but NOT a
            # deterministic function of the observed columns.
            calibration_component = float(np.clip(100 - abs(confidence_gap), 0, 100))
            self_regulation_component = (
                0.65 * plan_adherence
                + 0.35 * float(np.clip(study_sessions_30d / 20 * 100, 0, 100)))
            strategy_component = (
                0.40 * practice_rate
                + 0.20 * float(np.clip(revision_sessions_30d / 15 * 100, 0, 100))
                + 0.25 * float(np.clip(review_count / question_count * 100, 0, 100))
                + 0.15 * float(np.clip(study_minutes / 150 * 100, 0, 100)))
            session_composite = (
                0.30 * calibration_component
                + 0.25 * self_assessment_accuracy
                + 0.25 * self_regulation_component
                + 0.20 * strategy_component)

            growth = 0.35 * (session_num - 1) * (1 + 40 * learning_trend)
            metacognitive_score = float(np.clip(
                0.55 * (latent_metacognition + growth)
                + 0.45 * session_composite
                + rng.normal(0, 4.0),
                0, 100))

            rows.append({
                "student_id": student_id,
                "session_id": session_id,
                "session_date": session_date.strftime("%Y-%m-%d"),
                "subject": subject,
                "topic": topic,
                "assessment_question_count": question_count,
                "confidence_score": round(confidence, 2),
                "expected_performance_score": round(expected_performance, 2),
                "correct_answers": correct,
                "incorrect_answers": incorrect,
                "actual_accuracy": round(actual_accuracy, 2),
                "confidence_accuracy_gap": round(confidence_gap, 2),
                "self_assessment_accuracy": round(self_assessment_accuracy, 2),
                "average_response_time_seconds": round(average_response_time, 2),
                "question_difficulty": difficulty,
                "average_attempt_count": round(average_attempts, 2),
                "answer_revision_count": answer_revisions,
                "study_duration_minutes": study_minutes,
                "study_session_frequency_30d": study_sessions_30d,
                "revision_frequency_30d": revision_sessions_30d,
                "hint_usage_count": hints,
                "practice_completion_rate": round(practice_rate, 2),
                "study_plan_adherence": round(plan_adherence, 2),
                "break_frequency": breaks,
                "incorrect_answer_review_count": review_count,
                "metacognitive_skill_score": round(metacognitive_score, 2),
                "confidence_calibration_category": calibration_category,
            })

    df = pd.DataFrame(rows)

    df["metacognitive_skill_level"] = pd.cut(
        df["metacognitive_skill_score"],
        bins=[-0.001, 59.999, 79.999, 100],
        labels=["Needs Improvement", "Moderate", "High"],
    ).astype(str)

    # Small share of missing telemetry / self-report values.
    for col in MISSING_COLUMNS:
        mask = rng.random(len(df)) < MISSING_RATE
        df[col] = df[col].astype("float64")
        df.loc[mask, col] = np.nan

    columns = [
        "student_id", "session_id", "session_date", "subject", "topic",
        "assessment_question_count", "confidence_score",
        "expected_performance_score", "correct_answers", "incorrect_answers",
        "actual_accuracy", "confidence_accuracy_gap", "self_assessment_accuracy",
        "average_response_time_seconds", "question_difficulty",
        "average_attempt_count", "answer_revision_count",
        "study_duration_minutes", "study_session_frequency_30d",
        "revision_frequency_30d", "hint_usage_count",
        "practice_completion_rate", "study_plan_adherence", "break_frequency",
        "incorrect_answer_review_count", "metacognitive_skill_score",
        "metacognitive_skill_level", "confidence_calibration_category",
    ]
    return df[columns]


def validate_dataset(df):
    assert len(df) == N_STUDENTS * SESSIONS_PER_STUDENT
    assert df["student_id"].nunique() == N_STUDENTS
    assert not df["session_id"].duplicated().any()
    assert (df.groupby("student_id").size() == SESSIONS_PER_STUDENT).all()
    assert (df["correct_answers"] + df["incorrect_answers"]
            == df["assessment_question_count"]).all()
    assert (df["assessment_question_count"] > 0).all()
    assert (df["average_response_time_seconds"].dropna() >= 0).all()
    assert (df["study_duration_minutes"].dropna() >= 0).all()
    assert (df["average_attempt_count"] >= 1).all()
    assert (df["revision_frequency_30d"] <= df["study_session_frequency_30d"]).all()
    assert (df["incorrect_answer_review_count"] <= df["assessment_question_count"]).all()

    for col in ["confidence_score", "expected_performance_score", "actual_accuracy",
                "self_assessment_accuracy", "practice_completion_rate",
                "study_plan_adherence", "metacognitive_skill_score"]:
        assert df[col].dropna().between(0, 100).all(), f"Out-of-range: {col}"

    assert df["confidence_accuracy_gap"].between(-100, 100).all()

    missing = df.isna().sum()
    assert set(missing[missing > 0].index) <= set(MISSING_COLUMNS)
    assert (missing / len(df) < 0.03).all()

    assert set(df["question_difficulty"].unique()) <= {"Easy", "Medium", "Hard"}
    assert set(df["metacognitive_skill_level"].unique()) <= {"High", "Moderate", "Needs Improvement"}
    assert set(df["confidence_calibration_category"].unique()) <= {
        "Overconfident", "Underconfident", "Well-Calibrated"}


def main():
    output_path = Path(__file__).resolve().parent / "metacognitive-skill-assessment-dataset.csv"

    df = generate_dataset()
    validate_dataset(df)
    df.to_csv(output_path, index=False)

    print(f"Dataset dimensions: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Unique students: {df['student_id'].nunique()}")
    print(f"Sessions per student: {SESSIONS_PER_STUDENT}")
    print("\nFirst five records:")
    print(df.head().to_string(index=False))
    print("\nMissing-value counts (only telemetry/self-report columns):")
    print(df.isna().sum()[lambda s: s > 0].to_string())
    print("\nTarget summary:")
    print(df["metacognitive_skill_score"].describe().round(2).to_string())
    print("\nMetacognitive skill level distribution:")
    print(df["metacognitive_skill_level"].value_counts().to_string())
    print("\nConfidence calibration category distribution:")
    print(df["confidence_calibration_category"].value_counts().to_string())
    print("\nValidation: PASSED")
    print(f"\nCSV saved to: {output_path}")


if __name__ == "__main__":
    main()
