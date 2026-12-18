"""
Synthetic dataset generator for the Faculty Burnout Risk classifier.

WHY SYNTHETIC?  No institution publishes faculty-level workload + burnout-survey
records (they are HR/FERPA/IRB protected).  This generator therefore simulates
what a university *would* be able to collect, using explicit, auditable formulas
instead of hidden random rules.

DESIGN (every step is a formula you can challenge):

1. OPERATIONAL FEATURES  (each one maps to a real system - see README table)
   Registrar      : sections, credit hours, contact hours, enrolments, course levels,
                    course preparations, new preparations, overload history
   HR             : appointment type, years of service, TA allocation
   LMS API        : instructor actions per week (gradebook, announcements, replies)
   Advising system: assigned undergraduate advisees
   Governance     : committee leadership roles
   Sponsored prog.: active funded grants (tenure-track only)

2. HIDDEN "TRUE" WEEKLY WORK HOURS  (not visible to the model)
   true_hours = contact + prep + grading/student contact + LMS + advising +
                committee + research + admin, scaled by person-specific efficiency,
                plus unobserved extra work (N(0, 4h)).
   The model only ever sees a *nominal* estimate built from observable columns,
   exactly as it would in production -> the model cannot "read the answer".

3. BURNOUT SURVEY SCORE (0-100, Copenhagen-Burnout-Inventory style) following the
   Job Demands-Resources model:
   score = base + demands (hours above capacity, chronic overload, student-contact
           load, pre-tenure pressure) - resources (seniority)
           + individual resilience / life stress (UNOBSERVED) + survey noise
   Risk class = cut-offs on the score (Low < 50 <= Medium < 70 <= High).
   Class prevalence is therefore an OUTPUT of the simulation, not forced.

4. MEASUREMENT REALISM: 3 % of LMS values are missing (faculty not using the LMS).

Run:  python faculty-burnout-risk-synthetic-dataset-generator.py [--n 3000] [--seed 42]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_N = 3000
DEFAULT_SEED = 42
OUTPUT_CSV = Path(__file__).resolve().parent / "faculty-burnout-risk-dataset.csv"

# Survey-score cut-offs (0-100 scale). Assumption: documented in README.
MEDIUM_CUTOFF = 50.0
HIGH_CUTOFF = 70.0
SCORE_BASE = 33.0  # intercept; tuned once so that prevalence is plausible

STAGE_PARAMS = {  # new-prep probability, advisee multiplier, committee lambda
    "Early Career": dict(p_new=0.30, adv=0.55, committee=0.12),
    "Mid Career": dict(p_new=0.13, adv=1.00, committee=0.65),
    "Senior Career": dict(p_new=0.09, adv=1.15, committee=1.25),
}


def career_stage(years: int) -> str:
    """HR rule: <=6 years Early, 7-15 Mid, >=16 Senior."""
    if years <= 6:
        return "Early Career"
    if years <= 15:
        return "Mid Career"
    return "Senior Career"


def _simulate_one(rng: np.random.Generator, idx: int) -> dict:
    tenure_track = rng.random() < 0.62
    appointment = "Tenure-Track" if tenure_track else "Teaching-Track"
    years = int(np.clip(rng.gamma(2.2, 5.5), 0, 40))
    stage = career_stage(years)
    sp = STAGE_PARAMS[stage]

    # ---- sections & overload ------------------------------------------------
    if tenure_track:
        n_sections = int(np.clip(round(rng.normal(2.6, 0.8)), 1, 4))
    else:
        n_sections = int(np.clip(round(rng.normal(4.0, 0.8)), 2, 6))
    overloaded_now = rng.random() < (0.10 if tenure_track else 0.22)
    if overloaded_now:
        n_sections = min(n_sections + 1, 7)

    window = min(6, 2 * years)  # semesters of history available (max rolling 6)
    if overloaded_now:
        window = max(window, 1)
    overload_hist = int(rng.binomial(window, 0.12 if tenure_track else 0.28))
    if overloaded_now:
        overload_hist = max(overload_hist, 1)

    # ---- section-level registrar data ----------------------------------------
    level_p = [0.35, 0.35, 0.30] if tenure_track else [0.65, 0.30, 0.05]
    levels, credits, contacts, enrolments, course_ids = [], [], [], [], []
    next_course = 0
    for s in range(n_sections):
        is_duplicate = s > 0 and rng.random() < 0.30  # another section of same course
        if is_duplicate:
            j = int(rng.integers(0, s))
            lvl, cid, cr = levels[j], course_ids[j], credits[j]
        else:
            lvl = str(rng.choice(["Intro", "Upper", "Graduate"], p=level_p))
            cid = next_course
            next_course += 1
            cr = int(rng.choice([1, 2, 3, 4], p=[0.03, 0.05, 0.77, 0.15]))
        has_lab = lvl != "Graduate" and rng.random() < 0.15
        contact = cr * 2 if has_lab else cr  # lab: ~2 contact hrs per credit
        if lvl == "Intro":
            enr = int(np.clip(rng.normal(48, 22), 12, 220))
        elif lvl == "Upper":
            enr = int(np.clip(rng.normal(25, 8), 8, 60))
        else:
            enr = int(np.clip(rng.normal(11, 4), 3, 25))
        levels.append(lvl)
        credits.append(cr)
        contacts.append(contact)
        enrolments.append(enr)
        course_ids.append(cid)

    credit_hours = int(sum(credits))
    contact_hours = int(sum(contacts))
    headcount = int(sum(enrolments))
    course_preps = len(set(course_ids))
    new_preps = int(rng.binomial(course_preps, sp["p_new"]))
    n_levels = len(set(levels))

    # ---- LMS (instructor actions per week) ------------------------------------
    lms_base = 20 + 10 * n_sections + 0.4 * headcount
    lms_true = float(lms_base * rng.lognormal(0, 0.28))

    # ---- advising, service, research, TA ----------------------------------------
    advisees = int(min(rng.poisson((11 if tenure_track else 16) * sp["adv"]), 55))
    committees = int(min(rng.poisson(sp["committee"] * (1.0 if tenure_track else 0.6)), 4))
    if tenure_track:
        grant_lam = {"Early Career": 0.3, "Mid Career": 1.0, "Senior Career": 0.9}[stage]
        grants = int(min(rng.poisson(grant_lam), 3))
    else:
        grants = int(rng.random() < 0.05)
    p_ta = float(np.clip(headcount / 260, 0.08, 0.85))
    if rng.random() < p_ta:
        ta_hours = 5 if headcount < 60 else (10 if headcount <= 150 else 20)
    else:
        ta_hours = 0

    # ---- HIDDEN true weekly hours (person-specific efficiency + unobserved work) --
    eff_t, eff_r = rng.lognormal(0, 0.12), rng.lognormal(0, 0.15)
    prep = (1.1 * contact_hours + 7.0 * new_preps + 1.5 * (course_preps - new_preps)) * eff_t
    grading = max(0.11 * headcount - 0.6 * ta_hours, 0.04 * headcount) * eff_t
    lms_h = 0.035 * lms_true
    advising = 0.22 * advisees
    committee = 3.2 * committees + (1.5 if tenure_track else 0.5)
    research = (13 + 4.5 * grants) * eff_r if tenure_track else 1.0
    admin = 4.0
    true_hours = max(
        contact_hours + prep + grading + lms_h + advising + committee + research + admin
        + rng.normal(0, 4),
        20.0,
    )

    # ---- burnout survey score (JD-R model) ---------------------------------------
    demand = (true_hours - 52.0) / 8.0
    student_load = float(np.clip((headcount / max(credit_hours, 1) - 12) / 6, -1, 2))
    pretenure = 1.0 if (tenure_track and years <= 6) else 0.0
    score = (
        SCORE_BASE
        + 9.0 * demand
        + 1.6 * overload_hist
        + 3.0 * student_load
        + 6.0 * pretenure
        - 0.20 * min(years, 25)
        + rng.normal(0, 8.0)  # unobserved resilience / life stress
        + rng.normal(0, 4.0)  # survey measurement noise
    )
    score = round(float(np.clip(score, 0, 100)), 1)  # label uses the stored (rounded) score
    risk = "High" if score >= HIGH_CUTOFF else ("Medium" if score >= MEDIUM_CUTOFF else "Low")

    lms_obs = np.nan if rng.random() < 0.03 else int(round(lms_true))
    return {
        "Faculty_ID": f"FAC{idx + 1:05d}",
        "Appointment_Type": appointment,
        "Years_of_Service": years,
        "Career_Stage": stage,
        "Sections_Taught": n_sections,
        "Credit_Hours_Taught": credit_hours,
        "Course_Contact_Hours": contact_hours,
        "Student_Headcount": headcount,
        "Distinct_Course_Levels": n_levels,
        "Course_Preparations": course_preps,
        "New_Course_Preparations": new_preps,
        "LMS_Instructor_Actions_Per_Week": lms_obs,
        "Assigned_Undergraduate_Advisees": advisees,
        "Committee_Leadership_Roles": committees,
        "Overload_Semesters_Last_6": overload_hist,
        "TA_Support_Hours_Per_Week": ta_hours,
        "Active_Funded_Grants": grants,
        "Burnout_Survey_Score": score,  # TARGET SOURCE - never a feature
        "Burnout_Risk": risk,
    }


def validate_dataset(df: pd.DataFrame) -> list:
    """Business-rule checks. Returns a list of violations (empty = valid)."""
    bad = []

    def chk(cond, msg):
        if not cond:
            bad.append(msg)

    chk(df["Faculty_ID"].is_unique, "Faculty_ID not unique")
    chk((df["Course_Contact_Hours"] >= df["Credit_Hours_Taught"]).all(), "contact < credit hours")
    chk((df["New_Course_Preparations"] <= df["Course_Preparations"]).all(), "new preps > preps")
    chk((df["Course_Preparations"] <= df["Sections_Taught"]).all(), "preps > sections")
    chk((df["Distinct_Course_Levels"] <= df["Course_Preparations"]).all(), "levels > preps")
    chk((df["Overload_Semesters_Last_6"] <= 6).all(), "overload > 6 semester window")
    chk(
        (df["Overload_Semesters_Last_6"] <= np.maximum(2 * df["Years_of_Service"], 1)).all(),
        "overload history longer than service",
    )
    chk((df["Student_Headcount"] > 0).all(), "headcount <= 0")
    chk(df["Burnout_Survey_Score"].between(0, 100).all(), "score out of 0-100")
    chk(df["Years_of_Service"].between(0, 45).all(), "years out of range")
    chk((df["Years_of_Service"].map(career_stage) == df["Career_Stage"]).all(), "career stage rule broken")
    expected = np.where(
        df["Burnout_Survey_Score"] >= HIGH_CUTOFF,
        "High",
        np.where(df["Burnout_Survey_Score"] >= MEDIUM_CUTOFF, "Medium", "Low"),
    )
    chk((expected == df["Burnout_Risk"]).all(), "risk label does not match cut-offs")
    return bad


def generate_dataset(n: int = DEFAULT_N, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame([_simulate_one(rng, i) for i in range(n)])


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the synthetic faculty burnout dataset")
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    df = generate_dataset(args.n, args.seed)
    problems = validate_dataset(df)
    if problems:
        raise SystemExit(f"Dataset validation FAILED: {problems}")
    df.to_csv(OUTPUT_CSV, index=False)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(f"Generated {len(df)} faculty records (seed={args.seed}) -> {OUTPUT_CSV.name}")
    print("Business-rule validation: PASSED\n")
    print("Risk prevalence % (emergent, not forced):")
    print((df["Burnout_Risk"].value_counts(normalize=True).reindex(["Low", "Medium", "High"]) * 100).round(1).to_string())
    print("\nAppointment x Career stage:")
    print(pd.crosstab(df["Appointment_Type"], df["Career_Stage"]).to_string())
    print("\nNumeric summary:")
    print(df.drop(columns=["Faculty_ID"]).describe().T[["mean", "std", "min", "50%", "max"]].round(1).to_string())
    print("\nMissing values:")
    print(df.isna().sum()[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
