"""Generate synthetic weekly campus-wellness data.

Adapted from the user-provided Colab conversion. This dataset has a campus-
wellness schema and is separate from the grant-proposal dataset/model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_STUDENTS = 1_000
N_WEEKS = 12
OUTPUT_PATH = ROOT / "data" / "Predictive-Campus-Life-Wellness-Sentinel-dataset.csv"

US_STATES = [
    "California", "Texas", "Florida", "New York", "Pennsylvania",
    "Illinois", "Ohio", "Georgia", "North Carolina", "Michigan",
    "Washington", "Arizona", "Massachusetts", "Virginia", "Colorado",
    "Oregon", "Minnesota", "Tennessee", "Maryland", "Wisconsin",
]
INSTITUTION_TYPES = ["Public University", "Private University", "Community College"]
DEPARTMENTS = [
    "Computer Science", "Information Technology", "Data Science",
    "Artificial Intelligence", "Electrical Engineering", "Mechanical Engineering",
    "Civil Engineering", "Business Administration", "Psychology", "Biology", "Nursing",
]


def generate_student_profiles(n_students: int, rng: np.random.Generator) -> pd.DataFrame:
    records = []
    for i in range(1, n_students + 1):
        records.append({
            "Student_ID": f"US{i:05d}",
            "State": rng.choice(US_STATES),
            "Institution_Type": rng.choice(INSTITUTION_TYPES, p=[0.55, 0.25, 0.20]),
            "Department": rng.choice(DEPARTMENTS),
            "Graduation_Year": int(rng.choice([2026, 2027, 2028, 2029, 2030])),
            "Cumulative_GPA": round(float(np.clip(rng.normal(3.0, 0.45), 1.5, 4.0)), 2),
            "Engagement_Level": float(np.clip(rng.normal(0.60, 0.18), 0.15, 0.95)),
            "Activity_Tendency": float(np.clip(rng.normal(0.55, 0.20), 0.10, 0.95)),
            "Achievement_Tendency": float(np.clip(rng.normal(0.35, 0.20), 0.05, 0.90)),
        })
    return pd.DataFrame(records)


def generate_weekly_record(student: pd.Series, week: int, engagement: float,
                           rng: np.random.Generator) -> dict:
    lms_login_count = int(np.clip(rng.poisson(3 + engagement * 15), 0, 25))
    lms_active_days = int(np.clip(round(rng.normal(1 + engagement * 6, 0.8)), 0, 7))
    attendance = round(float(np.clip(55 + engagement * 40 + rng.normal(0, 5), 40, 100)), 2)
    academic_average = round(float(np.clip(
        55 + student["Cumulative_GPA"] * 8 + engagement * 12 + rng.normal(0, 5), 40, 100
    )), 2)
    assignment_rate = round(float(np.clip(45 + engagement * 55 + rng.normal(0, 6), 30, 100)), 2)
    library_count = int(np.clip(rng.poisson(max(engagement * 5, 0.05)), 0, 10))

    achievement_probability = float(np.clip(
        student["Achievement_Tendency"] * student["Activity_Tendency"] * engagement * 0.15,
        0, 0.20,
    ))
    achievement_count = int(rng.binomial(1, achievement_probability))
    cultural_count = int(np.clip(rng.poisson(max(student["Activity_Tendency"] * engagement * 2.5, 0.02)), 0, 5))
    club_sports_count = int(np.clip(rng.poisson(max(student["Activity_Tendency"] * engagement * 2.0, 0.02)), 0, 5))
    mentor_probability = float(np.clip(0.05 + engagement * 0.20, 0, 0.30))
    mentor_count = int(rng.binomial(1, mentor_probability))

    return {
        "Student_ID": student["Student_ID"],
        "Week": week,
        "State": student["State"],
        "Institution_Type": student["Institution_Type"],
        "Department": student["Department"],
        "Graduation_Year": student["Graduation_Year"],
        "Achievement_Award_Count": achievement_count,
        "LMS_Login_Count": lms_login_count,
        "LMS_Active_Days": lms_active_days,
        "Attendance_Percentage": attendance,
        "Library_Login_Count": library_count,
        "Academic_Assessment_Average": academic_average,
        "Assignment_Submission_Rate": assignment_rate,
        "Cultural_Event_Participation_Count": cultural_count,
        "Club_Sports_Participation_Count": club_sports_count,
        "Academic_Advisor_Mentor_Meeting_Count": mentor_count,
        "Cumulative_GPA": student["Cumulative_GPA"],
    }


def generate_dataset(profiles: pd.DataFrame, n_weeks: int,
                     rng: np.random.Generator) -> pd.DataFrame:
    records = []
    for _, student in profiles.iterrows():
        engagement = student["Engagement_Level"]
        trend_type = rng.choice(["improving", "stable", "declining"], p=[0.20, 0.55, 0.25])
        if trend_type == "improving":
            weekly_trend = rng.uniform(0.005, 0.025)
        elif trend_type == "declining":
            weekly_trend = rng.uniform(-0.030, -0.008)
        else:
            weekly_trend = rng.uniform(-0.005, 0.005)

        for week in range(1, n_weeks + 1):
            engagement = float(np.clip(engagement + weekly_trend + rng.normal(0, 0.025), 0.05, 0.98))
            records.append(generate_weekly_record(student, week, engagement, rng))
    return pd.DataFrame(records)


def add_target_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    engagement_columns = [
        "LMS_Login_Count", "LMS_Active_Days", "Attendance_Percentage",
        "Library_Login_Count", "Assignment_Submission_Rate",
        "Cultural_Event_Participation_Count", "Club_Sports_Participation_Count",
        "Academic_Advisor_Mentor_Meeting_Count",
    ]
    engagement_score = sum(df[column].rank(pct=True) for column in engagement_columns) / len(engagement_columns)
    df["Risk_Level"] = pd.cut(
        engagement_score,
        bins=[-np.inf, 0.35, 0.65, np.inf],
        labels=["High", "Medium", "Low"],
    ).astype(str)

    assert df["Risk_Level"].notna().all()
    assert df["Cumulative_GPA"].between(1.5, 4.0).all()
    assert df["Attendance_Percentage"].between(40, 100).all()
    assert df["State"].isin(US_STATES).all()
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, default=N_STUDENTS)
    parser.add_argument("--weeks", type=int, default=N_WEEKS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    if args.students < 1 or args.weeks < 1:
        parser.error("--students and --weeks must be positive integers")

    rng = np.random.default_rng(args.seed)
    profiles = generate_student_profiles(args.students, rng)
    dataset = generate_dataset(profiles, args.weeks, rng)
    dataset = add_target_and_validate(dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.out, index=False)

    print("Students:", args.students, "Weeks:", args.weeks)
    print("Target distribution:")
    print(dataset["Risk_Level"].value_counts())
    print("Missing values:", int(dataset.isnull().sum().sum()))
    print("Duplicate rows:", int(dataset.duplicated().sum()))
    print("Dataset columns:", dataset.columns.tolist())
    print("Saved dataset to:", args.out)


if __name__ == "__main__":
    main()
