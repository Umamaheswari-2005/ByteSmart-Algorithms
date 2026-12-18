#!/usr/bin/env python3
"""
Evaluate the trained Metacognitive Skill Assessment model with five
different input payloads and print the results in the terminal.

Run:
    python model/metacognitive-skill-assessment-test.py
"""

from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "metacognitive-skill-assessment-model.pkl"
DIFFICULTY_MAP = {"Easy": 0, "Medium": 1, "Hard": 2}
OPTIONAL_COLUMNS = ["average_response_time_seconds", "study_duration_minutes",
                    "practice_completion_rate", "study_plan_adherence"]


def engineer_features(raw, columns):
    """Mirror of the feature engineering used in training (feature_version 2)."""
    d = raw[columns].copy()
    num = [c for c in d.columns if c not in ("subject", "question_difficulty")]
    d[num] = d[num].apply(pd.to_numeric, errors="coerce")   # None -> NaN
    q = d["assessment_question_count"].astype(float)
    incorrect = q - d["correct_answers"]

    d["actual_accuracy"] = 100.0 * d["correct_answers"] / q
    d["confidence_accuracy_gap"] = d["confidence_score"] - d["actual_accuracy"]
    d["abs_confidence_gap"] = d["confidence_accuracy_gap"].abs()
    d["expectation_gap"] = d["expected_performance_score"] - d["actual_accuracy"]
    d["self_assessment_accuracy"] = (100.0 - d["expectation_gap"].abs()).clip(0, 100)
    d["confidence_expectation_diff"] = d["confidence_score"] - d["expected_performance_score"]
    d["difficulty_level"] = d["question_difficulty"].map(DIFFICULTY_MAP)
    d["review_rate"] = d["incorrect_answer_review_count"] / incorrect.clip(lower=1)
    d["hint_rate"] = d["hint_usage_count"] / q
    d["revision_rate"] = d["answer_revision_count"] / q
    d["revision_ratio_30d"] = (d["revision_frequency_30d"]
                               / d["study_session_frequency_30d"].clip(lower=1))

    def scaled(s, top):
        return (s / top * 100.0).clip(0, 100)

    def mean_of(*cols):
        return pd.concat(cols, axis=1).mean(axis=1)

    d["calibration_index"] = mean_of(
        (100.0 - d["abs_confidence_gap"]).clip(0, 100), d["self_assessment_accuracy"])
    d["self_regulation_index"] = mean_of(
        d["study_plan_adherence"], scaled(d["study_session_frequency_30d"], 20))
    d["strategy_index"] = mean_of(
        d["practice_completion_rate"],
        scaled(d["revision_frequency_30d"], 15),
        scaled(d["incorrect_answer_review_count"] / q, 1.0),
        scaled(d["study_duration_minutes"], 150))
    d["composite_index"] = mean_of(
        d["calibration_index"], d["self_regulation_index"], d["strategy_index"])
    d["n_missing_inputs"] = d[OPTIONAL_COLUMNS].isna().sum(axis=1)
    return d.drop(columns=["question_difficulty"])


def skill_level(score):
    if score >= 80:
        return "High"
    if score >= 60:
        return "Moderate"
    return "Needs Improvement"


def calibration_label(gap):
    if gap > 12:
        return "Overconfident"
    if gap < -12:
        return "Underconfident"
    return "Well-Calibrated"


PAYLOADS = [
    {
        "name": "1. Well-calibrated, disciplined, strategic learner",
        "expectation": "High",
        "data": {
            "subject": "Computer Science", "question_difficulty": "Medium",
            "assessment_question_count": 20, "correct_answers": 15,
            "confidence_score": 76.0, "expected_performance_score": 73.0,
            "average_response_time_seconds": 36.0, "average_attempt_count": 1.1,
            "answer_revision_count": 4, "study_duration_minutes": 105,
            "study_session_frequency_30d": 15, "revision_frequency_30d": 11,
            "hint_usage_count": 1, "practice_completion_rate": 92.0,
            "study_plan_adherence": 91.0, "break_frequency": 2,
            "incorrect_answer_review_count": 5,
        },
    },
    {
        "name": "2. Overconfident, low accuracy, weak study habits",
        "expectation": "Needs Improvement",
        "data": {
            "subject": "Mathematics", "question_difficulty": "Hard",
            "assessment_question_count": 18, "correct_answers": 7,
            "confidence_score": 88.0, "expected_performance_score": 80.0,
            "average_response_time_seconds": 62.0, "average_attempt_count": 2.1,
            "answer_revision_count": 1, "study_duration_minutes": 35,
            "study_session_frequency_30d": 4, "revision_frequency_30d": 1,
            "hint_usage_count": 6, "practice_completion_rate": 38.0,
            "study_plan_adherence": 32.0, "break_frequency": 0,
            "incorrect_answer_review_count": 2,
        },
    },
    {
        "name": "3. Underconfident but high-performing and organised",
        "expectation": "Moderate",
        "data": {
            "subject": "Biology", "question_difficulty": "Easy",
            "assessment_question_count": 15, "correct_answers": 14,
            "confidence_score": 62.0, "expected_performance_score": 68.0,
            "average_response_time_seconds": 27.0, "average_attempt_count": 1.0,
            "answer_revision_count": 5, "study_duration_minutes": 95,
            "study_session_frequency_30d": 12, "revision_frequency_30d": 9,
            "hint_usage_count": 0, "practice_completion_rate": 85.0,
            "study_plan_adherence": 80.0, "break_frequency": 2,
            "incorrect_answer_review_count": 1,
        },
    },
    {
        "name": "4. Developing learner with average habits",
        "expectation": "Moderate",
        "data": {
            "subject": "Economics", "question_difficulty": "Medium",
            "assessment_question_count": 22, "correct_answers": 13,
            "confidence_score": 70.0, "expected_performance_score": 64.0,
            "average_response_time_seconds": 42.0, "average_attempt_count": 1.5,
            "answer_revision_count": 4, "study_duration_minutes": 70,
            "study_session_frequency_30d": 9, "revision_frequency_30d": 5,
            "hint_usage_count": 3, "practice_completion_rate": 65.0,
            "study_plan_adherence": 62.0, "break_frequency": 1,
            "incorrect_answer_review_count": 5,
        },
    },
    {
        "name": "5. Struggling, disorganised learner with missing telemetry",
        "expectation": "Needs Improvement",
        "data": {
            "subject": "Physics", "question_difficulty": "Hard",
            "assessment_question_count": 12, "correct_answers": 4,
            "confidence_score": 35.0, "expected_performance_score": 55.0,
            "average_response_time_seconds": None, "average_attempt_count": 2.6,
            "answer_revision_count": 0, "study_duration_minutes": 25,
            "study_session_frequency_30d": 2, "revision_frequency_30d": 0,
            "hint_usage_count": 5, "practice_completion_rate": None,
            "study_plan_adherence": 22.0, "break_frequency": 0,
            "incorrect_answer_review_count": 1,
        },
    },
]


def main():
    bundle = joblib.load(MODEL_PATH)
    pipeline = bundle["pipeline"]
    columns = bundle["raw_input_columns"]
    metrics = bundle["metrics"]

    print("=" * 78)
    print("METACOGNITIVE SKILL ASSESSMENT - MODEL TEST")
    print("=" * 78)
    print(f"Model loaded : {bundle['best_model_name']}")
    print(f"Features used: {len(bundle['selected_features'])} -> "
          f"{', '.join(bundle['selected_features'])}")
    print(f"Held-out metrics (training run): MAE={metrics['MAE']:.3f}, "
          f"RMSE={metrics['RMSE']:.3f}, R2={metrics['R2']:.3f}")
    if "ensemble_weights" in bundle:
        mix = ", ".join(f"{k} {v:.2f}" for k, v in bundle["ensemble_weights"].items())
        print(f"Ensemble weights: {mix}")
    half = bundle.get("prediction_interval_80_halfwidth")
    print(f"Note: {bundle['training_note']}")

    rows = []
    for payload in PAYLOADS:
        raw = pd.DataFrame([payload["data"]])
        features = engineer_features(raw, columns)
        score = float(pipeline.predict(features)[0])
        score = min(max(score, 0.0), 100.0)
        gap = float(features["confidence_accuracy_gap"].iloc[0])

        d = payload["data"]
        print("\n" + "-" * 78)
        print(payload["name"])
        print("-" * 78)
        print(f"  Subject / difficulty : {d['subject']} / {d['question_difficulty']}")
        print(f"  Accuracy             : {features['actual_accuracy'].iloc[0]:.1f}% "
              f"({d['correct_answers']}/{d['assessment_question_count']})")
        print(f"  Confidence           : {d['confidence_score']:.1f}  "
              f"(gap {gap:+.1f} -> {calibration_label(gap)})")
        print(f"  Self-assessment acc. : {features['self_assessment_accuracy'].iloc[0]:.1f}")
        print(f"  Plan adherence       : {d['study_plan_adherence']}")
        print(f"  Practice completion  : {d['practice_completion_rate']}")
        print(f"  Predicted score      : {score:.2f} / 100"
              + (f"  (80% range {max(score - half, 0):.1f} - {min(score + half, 100):.1f})"
                 if half else ""))
        print(f"  Predicted level      : {skill_level(score)}  "
              f"(expected: {payload['expectation']})")
        rows.append({
            "Payload": payload["name"].split(".")[0],
            "Accuracy %": round(features["actual_accuracy"].iloc[0], 1),
            "Gap": round(gap, 1),
            "Calibration": calibration_label(gap),
            "Predicted score": round(score, 2),
            "Predicted level": skill_level(score),
            "Expected level": payload["expectation"],
        })

    summary = pd.DataFrame(rows)
    summary["Match"] = summary["Predicted level"] == summary["Expected level"]
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(summary.to_string(index=False))
    print(f"\nLevel agreement with expectation: {int(summary['Match'].sum())}/{len(summary)}")
    print("Scores are model estimates trained on synthetic data - not real "
          "student assessments.")


if __name__ == "__main__":
    main()
