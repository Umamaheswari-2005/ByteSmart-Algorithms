"""Synthetic student-term data for the Unified Persistence Correlator.

Design goals (each addresses a flaw in the first version of this project):

* **One outcome per student per term.** ``Persistence_Next_Term`` is drawn
  once for each student-term, not re-drawn every month.
* **Realistic base rate.** Roughly 85-88% of student-terms persist, with
  first-year and first-term students leaving more often.
* **No formula-derived columns.** The old ``Engagement_Risk_Score`` and
  ``Withdrawal_Hazard_Score`` columns were deterministic functions of other
  columns and were used as training targets. They are gone; only things an
  institution could actually observe are written.
* **Time-safe observations.** Each term has months 1-3 observed. The month-4
  state that partly determines the outcome is simulated but never written, so
  a model predicting at month 3 cannot see the future.
* **Messy, realistic inputs.** Survey and feedback responses are missing more
  often for disengaged students (missing-not-at-random), new students have no
  prior GPA, early-term assessment averages are often absent, and a small
  share of other fields is randomly missing.
* **Latent causes, noisy proxies.** Hidden traits (engagement, ability,
  financial stress, wellbeing) drive both the observed metrics and the
  outcome, and an unobserved life event adds irreducible noise. Predictive
  performance therefore lands in a plausible range instead of being trivially
  high or at chance.
* **Drift across terms.** Login volume drifts upward over time, so a
  time-based evaluation is meaningful.

Students enter in a cohort, are tracked term by term, and leave when the
outcome is 0. Graduation is not modelled, so year-4 students keep cycling.
``Gender`` and ``Department`` are written for fairness auditing only and must
not be used as model features.

Run from anywhere::

    python data/unified-persistence-correlator-synthetic-dataset-generator.py

The only file written is ``unified-persistence-correlator-dataset.csv`` next
to this script. This is simulated data; it demonstrates the pipeline and says
nothing about performance on real students.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SEED = 42
OUTPUT_FILE = Path(__file__).resolve().parent / "unified-persistence-correlator-dataset.csv"

TERMS = [
    ("2023-Fall", "2023-09-01"),
    ("2024-Spring", "2024-01-15"),
    ("2024-Fall", "2024-09-01"),
    ("2025-Spring", "2025-01-15"),
    ("2025-Fall", "2025-09-01"),
    ("2026-Spring", "2026-01-15"),
]
INITIAL_STUDENTS = 3600
NEW_STUDENTS_FALL = 1100
NEW_STUDENTS_SPRING = 250
OBSERVED_MONTHS = 3          # months written to the CSV
SIMULATED_MONTHS = 4         # month 4 only feeds the outcome
BASE_LOGIT = 3.05            # tuned for ~86% persistence overall

DEPARTMENTS = {
    # name: (population weight, retention offset on the logit scale)
    "Engineering": (0.30, -0.15),
    "Computer Science": (0.22, 0.05),
    "Business": (0.20, 0.10),
    "Arts & Humanities": (0.14, -0.05),
    "Life Sciences": (0.14, 0.10),
}
TRAIT_CORR = np.array([
    # engagement, ability, financial stress, wellbeing
    [1.00, 0.40, -0.15, 0.30],
    [0.40, 1.00, -0.10, 0.15],
    [-0.15, -0.10, 1.00, -0.30],
    [0.30, 0.15, -0.30, 1.00],
])


def sigmoid(x):
    """Return the logistic function of ``x``."""
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# Student creation and end-of-term updates
# ---------------------------------------------------------------------------

def create_students(n: int, rng: np.random.Generator, next_id: int, new_entrants: bool) -> pd.DataFrame:
    """Create ``n`` students with stable traits and static attributes.

    Parameters
    ----------
    n : int
        Number of students to create.
    rng : numpy.random.Generator
        Random generator.
    next_id : int
        First numeric student identifier to use.
    new_entrants : bool
        True for first-year students starting their first term (no GPA or
        failure history); False for the initial continuing population.

    Returns
    -------
    pandas.DataFrame
        One row per student with latent traits and static attributes.
    """
    traits = rng.multivariate_normal(np.zeros(4), TRAIT_CORR, size=n)
    dept_names = list(DEPARTMENTS)
    dept = rng.choice(dept_names, size=n, p=[DEPARTMENTS[d][0] for d in dept_names])
    tuition = np.clip(rng.normal(88000, 16000, n), 45000, 150000).round(-2)
    ability = traits[:, 1]
    # Merit scholarships favour high-ability students; need-based aid favours
    # financially stressed ones. About a third of students hold some aid.
    aid_prob = np.clip(0.14 + 0.10 * ability + 0.06 * traits[:, 2], 0.03, 0.7)
    has_aid = rng.random(n) < aid_prob
    scholarship_ratio = np.where(has_aid, rng.uniform(0.10, 0.60, n), 0.0)

    if new_entrants:
        study_year = np.ones(n, dtype=int)
        terms_enrolled = np.zeros(n, dtype=int)
        gpa = np.full(n, np.nan)
        failed = np.full(n, np.nan)
    else:
        study_year = rng.choice([1, 2, 3], size=n, p=[0.40, 0.33, 0.27])
        terms_enrolled = (study_year - 1) * 2 + rng.integers(0, 2, n)
        gpa = np.clip(6.4 + 1.0 * ability + 0.3 * traits[:, 0] + rng.normal(0, 0.45, n), 2.0, 10.0)
        failed = rng.poisson(np.clip(1.0 - 0.45 * (gpa - 6.4), 0.05, 4.0)).astype(float)
        # Students with no terms completed yet still have no history.
        first = terms_enrolled == 0
        gpa[first] = np.nan
        failed[first] = np.nan

    return pd.DataFrame({
        "Student_ID": [f"STU{i:05d}" for i in range(next_id, next_id + n)],
        "engagement": traits[:, 0],
        "ability": traits[:, 1],
        "fin_stress": traits[:, 2],
        "wellbeing": traits[:, 3],
        "Department": dept,
        "Gender": rng.choice(["Female", "Male", "Non-binary"], size=n, p=[0.48, 0.50, 0.02]),
        "Tuition_Fee": tuition,
        "scholarship_ratio": scholarship_ratio,
        "Study_Year": study_year,
        "terms_enrolled": terms_enrolled,
        "gpa": gpa,
        "failed": failed,
        "eng_dev": rng.normal(0, 0.35, n),   # persistent term-to-term deviation
    })


# ---------------------------------------------------------------------------
# One term of simulation
# ---------------------------------------------------------------------------

def simulate_term(students: pd.DataFrame, term_idx: int, term_name: str, term_start: str,
                  rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Simulate months 1-4 of one term for the active students.

    Parameters
    ----------
    students : pandas.DataFrame
        Active students at the start of the term.
    term_idx : int
        Zero-based term number (used for drift).
    term_name : str
        Label such as ``2024-Fall``.
    term_start : str
        ISO start date of the term.
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    tuple[pandas.DataFrame, numpy.ndarray, pandas.DataFrame]
        Monthly observation rows (months 1-3 only), the 0/1 persistence
        outcome per student, and the students frame with end-of-term state
        (GPA, failures, deviations) updated for survivors.
    """
    n = len(students)
    E, A = students["engagement"].to_numpy(), students["ability"].to_numpy()
    F, W = students["fin_stress"].to_numpy(), students["wellbeing"].to_numpy()
    tuition = students["Tuition_Fee"].to_numpy()
    sch_ratio = students["scholarship_ratio"].to_numpy()
    year = students["Study_Year"].to_numpy()
    first_term = students["terms_enrolled"].to_numpy() == 0
    dept_offset = students["Department"].map({k: v[1] for k, v in DEPARTMENTS.items()}).to_numpy()

    # Term-level hidden quantities.
    eng_dev = 0.5 * students["eng_dev"].to_numpy() + rng.normal(0, 0.30, n)
    life_event = rng.random(n) < 0.07              # never observed directly
    slope = rng.normal(-0.03, 0.14, n) - 0.30 * life_event   # monthly engagement drift
    distress = 0.5 * F - 0.4 * W + rng.normal(0, 0.25, n)
    credits = np.clip(np.round(20 + 1.2 * A - 0.8 * F + rng.normal(0, 2.3, n)), 12, 28)
    scholar_covered = sch_ratio > 0
    drift = 1 + 0.035 * term_idx                   # gradual rise in login volume

    start = pd.Timestamp(term_start)
    rows = []
    submitted = np.zeros(n)
    attended_sum = np.zeros(n)
    assess_sum = np.zeros(n)
    assess_n = np.zeros(n)
    support_cum = np.zeros(n)
    counsel_cum = np.zeros(n)
    eng_state = E + eng_dev
    last_outstanding_ratio = np.zeros(n)

    for month in range(1, SIMULATED_MONTHS + 1):
        eng_m = E + eng_dev + slope * (month - 1) + rng.normal(0, 0.18, n)
        eng_state = eng_m
        # Fee position drives the outcome even in month 4.
        pays_on_time = rng.random(n) < sigmoid(0.9 - 1.1 * F + 0.5 * scholar_covered)
        delay = np.where(pays_on_time, 0, np.clip(np.round(rng.gamma(2.0, 7.0, n) * (1 + 0.3 * F)), 1, 120))
        base_due = np.clip(0.52 - 0.13 * month, 0.0, 1.0)
        outstanding_ratio = np.clip(
            base_due * (1 + 0.6 * np.clip(F, -1, 3)) + 0.30 * (~pays_on_time) * sigmoid(F + 0.5)
            + rng.normal(0, 0.04, n), 0, 1.2)
        net_tuition = tuition * (1 - sch_ratio)
        outstanding_fee = (net_tuition * outstanding_ratio).round(0)
        last_outstanding_ratio = outstanding_ratio

        # Submissions, attendance, assessments accumulate through the term.
        p_submit = sigmoid(1.5 + 0.9 * eng_m + 0.35 * A)
        submitted += rng.binomial(4, p_submit)
        attended_sum += np.clip(72 + 11 * eng_m + 3 * A + rng.normal(0, 7, n), 15, 100)
        graded = rng.random(n) < (0.45 if month == 1 else 0.85 if month == 2 else 0.97)
        score = np.clip(62 + 9 * A + 4 * eng_m + rng.normal(0, 8, n), 0, 100)
        assess_sum += np.where(graded, score, 0)
        assess_n += graded
        support_cum += rng.poisson(0.22 * np.exp(0.35 * distress))
        counsel_cum += rng.poisson(0.07 * np.exp(0.55 * distress))

        if month > OBSERVED_MONTHS:
            continue

        logins = np.maximum(0, np.round(30 * np.exp(0.30 * eng_m) * drift * rng.lognormal(0, 0.18, n)))
        hours = np.clip(9 * np.exp(0.25 * eng_m) * rng.lognormal(0, 0.25, n), 0, 40)
        days_idle = np.minimum(60, np.round(rng.exponential(3.0 * np.exp(-0.5 * eng_m))))
        stress_val = np.clip(45 + 12 * distress + 5 * (-A) + rng.normal(0, 12, n), 0, 100)
        sentiment_val = np.clip(0.25 + 0.30 * W + 0.20 * eng_m + rng.normal(0, 0.35, n), -1, 1)
        # Non-response is more likely for disengaged students (MNAR).
        answered_survey = rng.random(n) < sigmoid(-0.7 + 0.5 * eng_m + 0.3 * W)
        answered_feedback = rng.random(n) < sigmoid(-0.9 + 0.4 * eng_m + 0.2 * W)

        frame = pd.DataFrame({
            "Student_ID": students["Student_ID"].to_numpy(),
            "Term": term_name,
            "Term_Index": term_idx + 1,
            "Month": month,
            "Observation_Date": (start + pd.DateOffset(months=month - 1, days=27)).date().isoformat(),
            "Department": students["Department"].to_numpy(),
            "Gender": students["Gender"].to_numpy(),
            "Study_Year": year,
            "Current_GPA": students["gpa"].to_numpy(),
            "Failed_Subject_Count": students["failed"].to_numpy(),
            "Credits_Enrolled": credits,
            "LMS_Login_Count": logins,
            "Weekly_Active_Hours": hours,
            "Assignment_Submission_Rate": submitted / (4 * month),
            "Lecture_Attendance_Rate": attended_sum / month,
            "Days_Since_Last_Login": days_idle,
            "Assessment_Average": np.where(assess_n > 0, assess_sum / np.maximum(assess_n, 1), np.nan),
            "Feedback_Sentiment_Score": np.where(answered_feedback, sentiment_val, np.nan),
            "Academic_Stress_Survey_Score": np.where(answered_survey, stress_val, np.nan),
            "Support_Request_Count": support_cum,
            "Counseling_Session_Count": counsel_cum,
            "Fee_Payment_Delay_Days": delay,
            "Tuition_Fee": tuition,
            "Scholarship_Amount": (tuition * sch_ratio).round(0),
            "Outstanding_Fee": outstanding_fee,
        })
        rows.append(frame)

    # ----- Outcome: drawn once, from the end-of-term latent state ----------
    logit = (
        BASE_LOGIT
        + 0.85 * (eng_state - E.mean())
        + 0.55 * A
        - 0.50 * F
        + 0.30 * W
        + dept_offset
        - 0.45 * (year == 1)
        - 0.35 * first_term
        - 1.40 * life_event
        - 1.30 * (last_outstanding_ratio > 0.35)
        + 0.45 * sch_ratio
        + 0.04 * np.minimum(support_cum, 5)           # help-seeking is a weak positive
        + rng.normal(0, 0.55, n)                      # everything we cannot observe
    )
    persist = (rng.random(n) < sigmoid(logit)).astype(int)

    # ----- End-of-term updates for survivors -------------------------------
    term_gpa = np.clip(6.3 + 1.0 * A + 0.5 * (eng_state - E) + 0.4 * E + rng.normal(0, 0.6, n), 0, 10)
    previous_gpa = students["gpa"].to_numpy()
    new_gpa = np.where(np.isnan(previous_gpa), term_gpa, 0.6 * previous_gpa + 0.4 * term_gpa)
    # Failures accumulate but are capped: students with many failures are normally dismissed or on probation.
    new_failed = np.minimum(8, np.nan_to_num(students["failed"].to_numpy())
                            + rng.poisson(np.clip(0.9 - 0.25 * (term_gpa - 6), 0.02, 3.0)))
    updated = students.copy()
    updated["gpa"], updated["failed"] = new_gpa, new_failed
    updated["eng_dev"] = eng_dev
    updated["terms_enrolled"] = updated["terms_enrolled"] + 1
    updated["Study_Year"] = np.minimum(4, updated["Study_Year"] + (updated["terms_enrolled"] % 2 == 0))
    return pd.concat(rows, ignore_index=True), persist, updated


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------

def generate_dataset() -> pd.DataFrame:
    """Simulate all terms, inject light random missingness, and save the CSV.

    Returns
    -------
    pandas.DataFrame
        The saved student-term-month records.
    """
    rng = np.random.default_rng(SEED)
    active = create_students(INITIAL_STUDENTS, rng, 1, new_entrants=False)
    next_id = INITIAL_STUDENTS + 1
    parts = []

    for term_idx, (term_name, term_start) in enumerate(TERMS):
        if term_idx > 0:
            n_new = NEW_STUDENTS_FALL if "Fall" in term_name else NEW_STUDENTS_SPRING
            active = pd.concat([active, create_students(n_new, rng, next_id, new_entrants=True)],
                               ignore_index=True)
            next_id += n_new
        rows, persist, updated = simulate_term(active, term_idx, term_name, term_start, rng)
        labels = pd.Series(persist, index=updated["Student_ID"].to_numpy())
        rows["Persistence_Next_Term"] = rows["Student_ID"].map(labels).astype(int)
        parts.append(rows)
        active = updated[persist == 1].reset_index(drop=True)

    data = pd.concat(parts, ignore_index=True)

    # Light random missingness on otherwise well-recorded fields.
    for column, rate in {"Weekly_Active_Hours": 0.02, "Lecture_Attendance_Rate": 0.03,
                         "Fee_Payment_Delay_Days": 0.015, "Days_Since_Last_Login": 0.02}.items():
        data.loc[rng.random(len(data)) < rate, column] = np.nan

    data = data.sort_values(["Student_ID", "Term_Index", "Month"]).reset_index(drop=True)
    float_cols = data.select_dtypes("float").columns
    data[float_cols] = data[float_cols].round(4)
    data.to_csv(OUTPUT_FILE, index=False)
    print_summary(data)
    return data


def print_summary(data: pd.DataFrame) -> None:
    """Print realism checks for the generated dataset.

    Parameters
    ----------
    data : pandas.DataFrame
        Generated student-term-month records.
    """
    snap = data[data["Month"] == OBSERVED_MONTHS]
    print("=" * 66)
    print("UNIFIED PERSISTENCE CORRELATOR - SYNTHETIC DATA")
    print("=" * 66)
    print(f"Rows: {len(data):,} | students: {data['Student_ID'].nunique():,} | "
          f"student-terms: {len(snap):,} | columns: {data.shape[1]}")
    print(f"Months written per term: 1-{OBSERVED_MONTHS} (month {SIMULATED_MONTHS} is never written)")
    print("\nStudent-terms and persistence rate by term:")
    print(snap.groupby("Term_Index").agg(term=("Term", "first"), student_terms=("Student_ID", "size"),
                                         persistence_rate=("Persistence_Next_Term", "mean")).round(3).to_string())
    print(f"\nOverall persistence rate: {snap['Persistence_Next_Term'].mean():.1%}")
    print("By study year:")
    print(snap.groupby("Study_Year")["Persistence_Next_Term"].agg(["size", "mean"]).round(3).to_string())
    consistent = data.groupby(["Student_ID", "Term_Index"])["Persistence_Next_Term"].nunique().max() == 1
    print(f"\nOne outcome per student-term: {consistent}")
    print("\nMissing share by column in raw month-3 rows (survey/feedback answers are\nper month; the feature builder carries the latest answer forward):")
    missing = snap.isna().mean().round(3)
    print(missing[missing > 0].to_string())
    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    generate_dataset()
