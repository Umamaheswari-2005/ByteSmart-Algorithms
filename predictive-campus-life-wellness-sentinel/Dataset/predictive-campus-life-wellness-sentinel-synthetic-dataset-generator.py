"""Realistic synthetic generator for US undergraduate weekly campus-signal data.

Usage (from project root):
    uv run python Dataset/predictive-campus-life-wellness-sentinel-synthetic-dataset-generator.py --students 3000 --seed 42 --out predictive-campus-life-wellness-sentinel-dataset.csv

Design (why this is NOT circular like a rank-formula label):
  * Every student has a HIDDEN weekly "distress" state d_t = baseline vulnerability + AR(1) noise
    + random life shocks + a worsening/improving drift + midterm/finals pressure.
  * Observable signals (LMS, attendance, card swipes, ...) are noisy, student-specific functions of d_t.
    Each student also has stable personal habits, so absolute levels are weak evidence and
    CHANGE vs the student's own recent weeks is the strong evidence - as in real data.
  * The label is the risk tier over the NEXT 4 WEEKS, drawn from the FUTURE hidden state
    (which contains unpredictable shocks) plus logistic noise. The label is never a function of the
    observed columns, so model accuracy here is an honest estimate, bounded by irreducible noise.
  * Real-world messiness: structural missingness (no meal plan, attendance not recorded, no exam this
    week, first-term freshmen without GPA), random export gaps, breaks (Thanksgiving / spring break).

Population targets (national US undergrad figures): ~1/3 first-generation, ~1/3 Pell-eligible,
mean GPA ~3.2 on a 4.0 scale, ~70%/19%/11% Low/Medium/High risk base rate.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


# Keep the generator self-contained: the original `model.schema` package is not
# part of this repository. These definitions match the columns emitted below.
HORIZON_WEEKS = 4
CLASS_STANDING = ("Freshman", "Sophomore", "Junior", "Senior")
TERM_SEASON = ("Fall", "Spring")
MAJOR_GROUP = (
    "Arts_Humanities", "Business", "Education", "Engineering",
    "Health", "Sciences", "Social_Sciences", "Other",
)
RESIDENCE_TYPE = ("On-campus", "Off-campus", "Commuter")
TARGET = "Risk_Tier"


@dataclass(frozen=True)
class NumericFeature:
    name: str
    kind: str


NUMERIC_FEATURES = (
    NumericFeature("Credit_Hours_Enrolled", "int"),
    NumericFeature("Cumulative_GPA", "float"),
    NumericFeature("LMS_Logins", "int"),
    NumericFeature("LMS_Active_Days", "int"),
    NumericFeature("Late_Night_LMS_Pct", "float"),
    NumericFeature("Assignment_On_Time_Rate", "float"),
    NumericFeature("Missing_Assignments_Count", "int"),
    NumericFeature("Avg_Assessment_Score_Pct", "float"),
    NumericFeature("Class_Attendance_Pct", "float"),
    NumericFeature("Campus_Days_Present", "int"),
    NumericFeature("Library_Visits", "int"),
    NumericFeature("Dining_Swipes", "int"),
    NumericFeature("Rec_Center_Visits", "int"),
    NumericFeature("Club_Org_Meetings", "int"),
    NumericFeature("Campus_Events_Attended", "int"),
    NumericFeature("Tutoring_Writing_Center_Visits", "int"),
    NumericFeature("Advisor_Meetings_Term_To_Date", "int"),
    NumericFeature("Early_Alerts_Term_To_Date", "int"),
    NumericFeature("Work_Hours_Per_Week", "float"),
    NumericFeature("Bursar_Hold", "bool"),
    NumericFeature("First_Gen", "bool"),
    NumericFeature("Pell_Eligible", "bool"),
)


def raw_columns() -> list[str]:
    return [
        "Student_ID", "Term", "Week", "Class_Standing", "Major_Group",
        "Residence_Type", *(feature.name for feature in NUMERIC_FEATURES), TARGET,
    ]

N_WEEKS = 15            # emitted weeks per term
LATENT_WEEKS = N_WEEKS + HORIZON_WEEKS
ROOT = Path(__file__).resolve().parents[1]
LABEL_QUANTILES = (0.70, 0.89)   # -> ~70% Low, 19% Medium, 11% High
LABEL_NOISE = 0.40      # outcome randomness: even a perfect observer of the future state cannot exceed AUC ~0.90
ACAD_YEAR = {"Fall": "Fall 2024", "Spring": "Spring 2025"}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _bump(t, centre, width):
    return np.exp(-0.5 * ((t - centre) / width) ** 2)


def _exam_pressure(t: int) -> float:
    return float(0.5 * _bump(t, 8, 1.4) + 0.85 * _bump(t, 14.5, 1.6))


def _profiles(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    ids = rng.choice(90_000_000, n, replace=False) + 10_000_000
    standing = rng.choice(CLASS_STANDING, n, p=[0.28, 0.24, 0.25, 0.23])
    season = rng.choice(TERM_SEASON, n, p=[0.60, 0.40])
    major = rng.choice(MAJOR_GROUP, n, p=[0.22, 0.19, 0.13, 0.13, 0.08, 0.07, 0.06, 0.12])
    first_gen = rng.random(n) < 0.32
    pell = rng.random(n) < (0.26 + 0.18 * first_gen)

    res_p = {"Freshman": [0.78, 0.07, 0.15], "Sophomore": [0.55, 0.28, 0.17],
             "Junior": [0.22, 0.52, 0.26], "Senior": [0.12, 0.60, 0.28]}
    residence = np.array([rng.choice(RESIDENCE_TYPE, p=res_p[s]) for s in standing])

    part_time = rng.random(n) < (0.07 + 0.08 * (residence == "Commuter") + 0.04 * pell)
    ft_credits = rng.choice([12, 13, 14, 15, 16, 17, 18], n, p=[0.10, 0.08, 0.14, 0.30, 0.20, 0.10, 0.08])
    pt_credits = rng.integers(3, 12, n)
    credits = np.where(part_time, pt_credits, ft_credits)

    ability = rng.normal(0, 1, n)
    work_flag = rng.random(n) < (0.38 + 0.14 * pell + 0.10 * (residence != "On-campus") + 0.05 * (standing == "Senior"))
    work_base = np.where(work_flag, np.clip(rng.normal(16, 7, n), 4, 38), 0.0)
    work_known = rng.random(n) < 0.45

    true_gpa = np.clip(3.18 + 0.52 * ability - 0.08 * (work_base > 20) + rng.normal(0, 0.26, n), 0.8, 4.0)

    v = (0.30 * first_gen + 0.24 * pell + 0.018 * np.clip(work_base - 12, 0, None)
         - 0.30 * ability + 0.22 * part_time + rng.normal(0, 0.62, n))
    v -= v.mean()

    return dict(ids=ids, standing=standing, season=season, major=major, first_gen=first_gen, pell=pell,
                residence=residence, credits=credits, ability=ability, work_base=work_base, work_known=work_known,
                true_gpa=true_gpa, v=v,
                meal_plan=(residence == "On-campus") & (rng.random(n) < 0.92),
                att_capture=rng.random(n) < 0.72,
                rec_tracked=rng.random(n) > 0.08)


def generate(n_students: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_students
    p = _profiles(rng, n)
    fresh_fall = (p["standing"] == "Freshman") & (p["season"] == "Fall")

    # stable personal habits (shared factor makes habits mildly correlated)
    g = rng.normal(size=n)
    def trait():
        return 0.4 * g + 0.9 * rng.normal(size=n)
    tr = {k: trait() for k in ["lms", "late", "att", "org", "lib", "din", "rec", "soc", "help"]}

    # drift: ~15% improving, ~62% stable, ~23% worsening
    kind = rng.choice([-1, 0, 1], n, p=[0.15, 0.62, 0.23])
    drift = kind * rng.uniform(0.02, 0.07, n)

    # ---------------- hidden distress path over LATENT_WEEKS
    ar = np.zeros(n); shock = np.zeros(n)
    hold = rng.random(n) < (0.05 + 0.04 * p["pell"])
    d_path = np.zeros((LATENT_WEEKS + 1, n)); hold_path = np.zeros((LATENT_WEEKS + 1, n))
    for t in range(1, LATENT_WEEKS + 1):
        ar = 0.80 * ar + rng.normal(0, 0.30, n)
        shock = 0.70 * shock + (rng.random(n) < 0.035) * rng.uniform(0.8, 1.8, n)
        hold = np.where(hold, rng.random(n) > 0.08, rng.random(n) < 0.005)
        adj = 0.30 * fresh_fall * _bump(t, 5, 4)         # fall-freshman adjustment period
        d_path[t] = (p["v"] + drift * (t - 1) + ar + shock + _exam_pressure(t) * 0.9 + adj + 0.30 * hold)
        hold_path[t] = hold

    # ---------------- weekly observable signals
    rows = []
    adv_cum = np.zeros(n); alert_cum = np.zeros(n)
    work_week_base = p["work_base"]
    base_days = np.select([p["residence"] == "On-campus", p["residence"] == "Off-campus"], [5.6, 4.4], 3.6)
    gpa_obs = np.where(fresh_fall, np.nan, np.round(p["true_gpa"], 2))

    for t in range(1, N_WEEKS + 1):
        d = d_path[t]
        ex = _exam_pressure(t)
        brk = ((p["season"] == "Fall") & (t == 13)) | ((p["season"] == "Spring") & (t == 9))
        cr = (p["credits"] - 15) / 3.0

        mu = np.exp(np.log(13.0) + 0.30 * tr["lms"] - 0.30 * d + 0.22 * ex + 0.08 * cr) * np.where(brk, 0.35, 1.0)
        size = 6.0
        logins = np.clip(rng.negative_binomial(size, size / (size + mu)), 0, 150)
        active = rng.binomial(7, _sig(1.0 + 0.45 * tr["lms"] - 0.40 * d - 1.5 * brk))
        active = np.minimum(active, logins)
        late = np.clip(rng.normal(7 + 3 * tr["late"] + 3.5 * d + 4 * ex, 3.5), 0, 70)
        late = np.where(logins == 0, np.nan, late)

        att = np.clip(rng.normal(89 + 4 * tr["att"] - 7 * d - 2 * (p["residence"] == "Commuter"), 5.5), 0, 100)
        att = np.where(p["att_capture"] & ~brk, att, np.nan)

        due = np.where(brk, 0, np.clip(1 + rng.poisson(np.clip(2.6 + 0.4 * cr + 0.5 * ex, 0.3, None)), 0, 14))
        on_time = rng.binomial(due, _sig(2.0 + 0.45 * tr["org"] - 0.85 * d))
        missing = rng.binomial(due - on_time, _sig(-0.4 + 0.9 * d))
        rate = np.where(due > 0, 100.0 * on_time / np.maximum(due, 1), np.nan)

        graded = (rng.random(n) < (0.35 + 0.40 * (ex > 0.4))) & ~brk
        score = np.clip(rng.normal(77 + 10 * (p["true_gpa"] - 3.2) - 4.5 * d, 8), 15, 100)
        score = np.where(graded, score, np.nan)

        lib = np.clip(rng.poisson(np.exp(np.log(1.8) + 0.45 * tr["lib"] - 0.12 * d + 0.45 * ex) * np.where(brk, 0.3, 1)), 0, 40)
        dining = np.clip(np.round(rng.normal((12.5 + 2.5 * tr["din"] - 2.0 * d) * np.where(brk, 0.25, 1), 2.2)), 0, 21)
        dining = np.where(p["meal_plan"], dining, np.nan)
        rec = np.clip(rng.poisson(np.exp(np.log(1.5) + 0.55 * tr["rec"] - 0.28 * d - 0.15 * ex) * np.where(brk, 0.5, 1)), 0, 14)
        rec = np.where(p["rec_tracked"], rec, np.nan)
        club = np.clip(rng.poisson(np.exp(np.log(0.9) + 0.50 * tr["soc"] - 0.25 * d) * np.where(brk, 0.2, 1)), 0, 10)
        events = np.clip(rng.poisson(np.exp(np.log(0.75) + 0.50 * tr["soc"] - 0.20 * d) * np.where(brk, 0.2, 1)), 0, 10)
        days = np.clip(np.round(rng.normal((base_days + 0.35 * tr["att"] - 0.35 * d) * np.where(brk, 0.3, 1), 0.9)), 0, 7)

        tutor = np.clip(rng.poisson(np.exp(-1.7 + 0.30 * d + 0.5 * tr["help"] + 0.25 * ex)), 0, 6)
        reg_bump = 0.08 * (10 <= t <= 12)
        adv_cum = np.minimum(adv_cum + (rng.random(n) < (0.045 + 0.035 * _sig(tr["help"]) + reg_bump)), 8)
        alert_p = np.where(t >= 3, 0.14 * _sig(1.7 * (d - 0.9)), 0.0)
        alert_cum = np.minimum(alert_cum + (rng.random(n) < alert_p), 6)

        work = np.clip(work_week_base + rng.normal(0, 2.5, n), 0, None) * np.where(brk, 0.6, 1.0)
        work = np.where(p["work_known"], np.round(work, 1), np.nan)

        # forward-looking latent score for the label (weeks t+1 ... t+4)
        fut = d_path[t + 1: t + 1 + HORIZON_WEEKS].mean(axis=0)
        label_score = 1.05 * fut + 0.45 * (3.2 - p["true_gpa"]) + rng.logistic(0, LABEL_NOISE, n)

        rows.append(pd.DataFrame({
            "Student_ID": ["S" + str(i) for i in p["ids"]],
            "Term": [ACAD_YEAR[s] for s in p["season"]],
            "Week": t,
            "Class_Standing": p["standing"], "Major_Group": p["major"], "Residence_Type": p["residence"],
            "Credit_Hours_Enrolled": p["credits"], "Cumulative_GPA": gpa_obs,
            "LMS_Logins": logins, "LMS_Active_Days": active, "Late_Night_LMS_Pct": np.round(late, 1),
            "Assignment_On_Time_Rate": np.round(rate, 1), "Missing_Assignments_Count": missing,
            "Avg_Assessment_Score_Pct": np.round(score, 1),
            "Class_Attendance_Pct": np.round(att, 1), "Campus_Days_Present": days,
            "Library_Visits": lib, "Dining_Swipes": dining, "Rec_Center_Visits": rec,
            "Club_Org_Meetings": club, "Campus_Events_Attended": events,
            "Tutoring_Writing_Center_Visits": tutor, "Advisor_Meetings_Term_To_Date": adv_cum,
            "Early_Alerts_Term_To_Date": alert_cum, "Work_Hours_Per_Week": work,
            "Bursar_Hold": hold_path[t],
            "First_Gen": p["first_gen"].astype(int), "Pell_Eligible": p["pell"].astype(int),
            "_label_score": label_score,
        }))

    df = pd.concat(rows, ignore_index=True)

    # label tiers from global quantiles of the noisy forward-looking score
    q1, q2 = np.quantile(df["_label_score"], LABEL_QUANTILES)
    df[TARGET] = np.select([df["_label_score"] <= q1, df["_label_score"] <= q2], ["Low", "Medium"], "High")
    df = df.drop(columns="_label_score")

    # random export gaps (sensor / ETL glitches) on weekly behavioural columns, ~2%
    for f in NUMERIC_FEATURES:
        if f.name in ("Credit_Hours_Enrolled", "Cumulative_GPA", "Bursar_Hold"):
            continue
        m = rng.random(len(df)) < 0.02
        df.loc[m, f.name] = np.nan

    # tidy dtypes (nullable ints keep the CSV clean)
    for f in NUMERIC_FEATURES:
        if f.kind in ("int", "bool"):
            df[f.name] = df[f.name].round().astype("Int64")
    df = df[raw_columns()].sort_values(["Student_ID", "Week"]).reset_index(drop=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "predictive-campus-life-wellness-sentinel-dataset.csv")
    a = ap.parse_args()
    df = generate(a.students, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"Wrote {a.out}  rows={len(df):,}  students={df.Student_ID.nunique():,}")
    print("Risk tiers:", df[TARGET].value_counts(normalize=True).round(3).to_dict())
    print("Missing % (top):", (df.isna().mean() * 100).round(1).sort_values(ascending=False).head(6).to_dict())


if __name__ == "__main__":
    main()
