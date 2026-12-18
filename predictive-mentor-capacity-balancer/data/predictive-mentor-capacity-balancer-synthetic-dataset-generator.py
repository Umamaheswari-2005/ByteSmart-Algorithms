"""
Predictive Mentor Capacity Balancer - synthetic MENTOR roster generator

The student data is real (OULAD). A mentor roster is not part of OULAD, so it is
generated here. In a real deployment this file is replaced by an export from HR /
timetable / mentoring-records systems; the generator exists only to demo and test
the allocation logic.

Every column is something an institution actually records:
  mentor_id, department, specialization, secondary_specialization,
  employment_type, experience_years, weekly_mentoring_hours,
  max_student_capacity, current_assigned_students

Formulas (all documented, none random-without-reason)
  weekly_mentoring_hours  ~ clipped Normal by employment type, rounded to 0.5 h
        full_time N(5.0, 1.0) in [2, 8]   part_time N(3.0, 0.8) in [1, 5]
        teaching_assistant N(4.0, 1.0) in [2, 6]
  max_student_capacity    = floor(weekly_mentoring_hours / HOURS_PER_STUDENT)
        HOURS_PER_STUDENT = 0.5  (one 30-minute check-in per student per week)
  experience_years        ~ clipped LogNormal (right-skewed like real staff), TAs 1-5
  specialization          = module, assigned in proportion to module enrolment
        (largest-remainder rounding so the mentor count per module is exact)
  secondary_specialization: 35 % of mentors are cross-trained in another module
        of the SAME faculty (STEM: CCC DDD EEE FFF, Social Sciences: AAA BBB GGG)
  current_assigned_students = round(max_student_capacity x Beta(2, 4))  (mean ~33 % busy)
  mentors needed per module = ceil(active_students x FLAG_RATE / (mean_capacity x TARGET_UTILISATION))

Run:
  python data/predictive-mentor-capacity-balancer-synthetic-dataset-generator.py
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATASET = HERE / "predictive-mentor-capacity-balancer-dataset.csv"
DEFAULT_OUTPUT = HERE / "predictive-mentor-capacity-balancer-mentor-dataset.csv"

HOURS_PER_STUDENT = 0.5
FLAG_RATE = 0.25            # expected share of enrolled students flagged for mentoring
TARGET_UTILISATION = 0.80   # a sensible institution does not staff at 100 % load
CROSS_TRAINED_SHARE = 0.35

FACULTY = {"AAA": "Social Sciences", "BBB": "Social Sciences", "GGG": "Social Sciences",
           "CCC": "STEM", "DDD": "STEM", "EEE": "STEM", "FFF": "STEM"}
EMPLOYMENT = {  # type: (probability, mean hours, std hours, min hours, max hours)
    "full_time": (0.55, 5.0, 1.0, 2.0, 8.0),
    "part_time": (0.30, 3.0, 0.8, 1.0, 5.0),
    "teaching_assistant": (0.15, 4.0, 1.0, 2.0, 6.0),
}


def module_demand(dataset_path: Path) -> pd.Series:
    """Enrolled students per module in the most recent presentation (mid-course snapshot)."""
    df = pd.read_csv(dataset_path, usecols=["code_module", "code_presentation", "snapshot_fraction"])
    latest = df["code_presentation"].max()
    cur = df[(df["code_presentation"] == latest) & (df["snapshot_fraction"] == 0.5)]
    return cur.groupby("code_module").size().sort_index()


def mentors_per_module(demand: pd.Series, mean_capacity: float) -> pd.Series:
    need = np.ceil(demand * FLAG_RATE / (mean_capacity * TARGET_UTILISATION))
    return need.astype(int)


def expected_mean_capacity() -> float:
    probs = np.array([v[0] for v in EMPLOYMENT.values()])
    hours = np.array([v[1] for v in EMPLOYMENT.values()])
    return float(np.floor(probs @ hours / HOURS_PER_STUDENT))


def generate_mentors(per_module: pd.Series, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for module, count in per_module.items():
        for _ in range(int(count)):
            etype = rng.choice(list(EMPLOYMENT), p=[v[0] for v in EMPLOYMENT.values()])
            _, mu, sd, lo, hi = EMPLOYMENT[etype]
            hours = float(np.clip(round(rng.normal(mu, sd) * 2) / 2, lo, hi))
            capacity = int(math.floor(hours / HOURS_PER_STUDENT))
            if etype == "teaching_assistant":
                experience = int(rng.integers(1, 6))
            elif etype == "full_time":
                experience = int(np.clip(round(rng.lognormal(math.log(8), 0.65)), 2, 35))
            else:
                experience = int(np.clip(round(rng.lognormal(math.log(5), 0.7)), 1, 30))
            same_faculty = [m for m in per_module.index if FACULTY[m] == FACULTY[module] and m != module]
            secondary = ""
            if same_faculty and rng.random() < CROSS_TRAINED_SHARE:
                secondary = str(rng.choice(same_faculty))
            busy = int(round(capacity * rng.beta(2, 4)))
            rows.append({
                "department": FACULTY[module],
                "specialization": module,
                "secondary_specialization": secondary,
                "employment_type": etype,
                "experience_years": experience,
                "weekly_mentoring_hours": hours,
                "max_student_capacity": capacity,
                "current_assigned_students": min(busy, capacity),
            })
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "mentor_id", [f"M{i:04d}" for i in range(1, len(df) + 1)])
    return df


def validate(mentors: pd.DataFrame, demand: pd.Series) -> None:
    assert mentors["mentor_id"].is_unique
    assert (mentors["max_student_capacity"] == np.floor(mentors["weekly_mentoring_hours"] / HOURS_PER_STUDENT)).all()
    assert (mentors["current_assigned_students"] <= mentors["max_student_capacity"]).all()
    assert (mentors["max_student_capacity"] >= 2).all()
    print("\nROSTER VALIDATION: capacity formula, caseload <= capacity, unique ids -> passed")
    print(f"  mentors={len(mentors)}  total capacity={mentors.max_student_capacity.sum()}  "
          f"already assigned={mentors.current_assigned_students.sum()}  "
          f"free slots={(mentors.max_student_capacity - mentors.current_assigned_students).sum()}")
    flagged = demand.sum() * FLAG_RATE
    print(f"  planning demand (enrolled {demand.sum():,} x flag rate {FLAG_RATE:.0%}) = {flagged:,.0f} students; "
          f"free slots cover {(mentors.max_student_capacity - mentors.current_assigned_students).sum() / flagged:.0%} of it")
    print("\n  mentors / enrolled students / students per mentor, by module:")
    t = pd.DataFrame({"mentors": mentors.groupby("specialization").size(), "enrolled": demand})
    t["students_per_mentor"] = (t["enrolled"] / t["mentors"]).round(1)
    print(t.to_string())
    print("\n  employment mix:", {str(k): float(v) for k, v in mentors["employment_type"].value_counts(normalize=True).round(2).items()})
    print("  capacity per mentor:", mentors["max_student_capacity"].describe().round(1)[["mean", "min", "max"]].to_dict())
    print("  experience years   :", mentors["experience_years"].describe().round(1)[["mean", "50%", "min", "max"]].to_dict())
    print(f"  cross-trained mentors: {(mentors.secondary_specialization != '').mean():.0%}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Generate the synthetic mentor roster")
    p.add_argument("--dataset", default=str(DATASET), help="student snapshot dataset (for module enrolment)")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    demand = module_demand(Path(a.dataset))
    per_module = mentors_per_module(demand, expected_mean_capacity())
    mentors = generate_mentors(per_module, a.seed)
    validate(mentors, demand)
    mentors.to_csv(a.output, index=False)
    print(f"\nWrote mentor roster: {a.output}")


if __name__ == "__main__":
    main()
