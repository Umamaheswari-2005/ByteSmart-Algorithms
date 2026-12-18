"""
motivation-and-engagement-scoring-dataset-preprocessing.py
==========================================================
Builds the training dataset from the REAL Open University Learning Analytics
Dataset (OULAD, Kuzilek et al. 2017, CC-BY 4.0). No synthetic data is used.

Design: point-in-time "risk-set" snapshots
------------------------------------------
For every course presentation, a snapshot is taken every 28 days
(day 14, 42, 70, ...). At each snapshot day T, every student who is STILL
ENROLLED is described using ONLY data an LMS would have at the end of day T.
The label asks: "Will this student withdraw within the next 28 days?"

    withdraw_next_28d = 1  if final_result == 'Withdrawn'
                            and T < date_unregistration <= T + 28
                        0  otherwise

Every feature is a count, time difference or ratio that can be computed in real
time from standard LMS / SIS records:
    * clickstream log      (student, resource, activity type, date, clicks)
    * submission log       (student, assessment, submitted date, score)
    * assessment schedule  (assessment, type, deadline, weight)
    * enrolment record     (registration date, previous attempts, credits)
No latent/psychological constructs (attention, motivation, interest ...) are
used as inputs. Demographic attributes are deliberately excluded (fairness).

Score-availability rule: a mark is only treated as known once the submission
is >= MARKING_LAG_DAYS old (the OU's TMA marking turnaround is ~10 working
days). Without this, the model would "see" grades before tutors return them.

Usage:
    python data/motivation-and-engagement-scoring-dataset-preprocessing.py
    python data/motivation-and-engagement-scoring-dataset-preprocessing.py --raw-dir /path/to/oulad_csvs

Without --raw-dir, the official OULAD R-package data (github.com/jakubkuzilek/oulad,
maintained by the dataset authors) is downloaded to the system temp directory.
"""

from __future__ import annotations

import argparse
import io
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent
DATASET_PATH = DATA_DIR / "motivation-and-engagement-scoring-dataset.csv"

OULAD_PACKAGE_URL = "https://codeload.github.com/jakubkuzilek/oulad/zip/refs/heads/master"
CACHE_DIR = Path(tempfile.gettempdir()) / "oulad_raw_cache"

FIRST_SNAPSHOT_DAY = 14       # first scoring day after course start
SNAPSHOT_STEP_DAYS = 28       # scoring cadence used to build the training set
HORIZON_DAYS = 28             # prediction horizon (label window)
WINDOW_DAYS = 14              # "recent" activity window
MARKING_LAG_DAYS = 14         # days before a submitted assessment's mark is known
RANDOM_STATE = 42

FORUM_TYPES = {"forumng", "oucollaborate", "ouwiki"}
QUIZ_TYPES = {"quiz", "externalquiz", "questionnaire"}

ID_COLUMNS = ["enrollment_id", "id_student", "code_module", "code_presentation"]
TARGET_COLUMN = "withdraw_next_28d"

# Model inputs (all measurable from LMS/SIS logs at time T)
FEATURE_COLUMNS = [
    # --- course context / enrolment record
    "snapshot_day", "course_progress", "registration_lead_days",
    "num_of_prev_attempts", "studied_credits",
    # --- clickstream volume & regularity
    "clicks_before_start", "clicks_last_14d", "clicks_prev_14d",
    "active_days_last_14d", "active_days_prev_14d", "distinct_resources_last_14d",
    "clicks_trend_log", "clicks_vs_cohort_log",
    "active_day_ratio_since_start", "weeks_active_last_4",
    "days_since_last_activity", "longest_inactive_streak",
    "forum_click_share_28d", "quiz_click_share_28d",
    # --- assessment behaviour
    "assessments_due", "assessments_submitted_due", "submission_rate",
    "missed_assessments", "late_submissions", "mean_submission_lead_days",
    "days_to_next_deadline", "next_deadline_weight",
    "graded_assessments", "avg_graded_score",
]

FEATURE_DICTIONARY = {
    "snapshot_day": "T = days since official course start (scoring day)",
    "course_progress": "T / course length (course length is set by the timetable)",
    "registration_lead_days": "course start - registration date (negative = registered late)",
    "num_of_prev_attempts": "previous attempts at this module (SIS record)",
    "studied_credits": "total credits the student is enrolled on (SIS record)",
    "clicks_before_start": "sum of clicks logged before day 0",
    "clicks_last_14d": "sum of clicks with T-14 < date <= T",
    "clicks_prev_14d": "sum of clicks with T-28 < date <= T-14",
    "active_days_last_14d": "distinct days with >=1 click in (T-14, T]",
    "active_days_prev_14d": "distinct days with >=1 click in (T-28, T-14]",
    "distinct_resources_last_14d": "distinct LMS resources (id_site) opened in (T-14, T]",
    "clicks_trend_log": "ln(1+clicks_last_14d) - ln(1+clicks_prev_14d)",
    "clicks_vs_cohort_log": "ln(1+clicks_last_14d) - ln(1+median clicks_last_14d of enrolled classmates at T)",
    "active_day_ratio_since_start": "active days in [0, T] / (T + 1)",
    "weeks_active_last_4": "number of the last four 7-day blocks with >=1 active day",
    "days_since_last_activity": "T - last click date (if never active: T - registration date)",
    "longest_inactive_streak": "longest run of consecutive days with no clicks in [0, T]",
    "forum_click_share_28d": "forum/collaboration clicks / all clicks in (T-28, T] (NaN if no clicks)",
    "quiz_click_share_28d": "quiz/questionnaire clicks / all clicks in (T-28, T] (NaN if no clicks)",
    "assessments_due": "non-exam assessments with deadline <= T",
    "assessments_submitted_due": "of those, submitted by T (or banked from a previous attempt)",
    "submission_rate": "assessments_submitted_due / assessments_due (NaN if nothing due)",
    "missed_assessments": "assessments_due - assessments_submitted_due",
    "late_submissions": "submissions made after their deadline, up to T",
    "mean_submission_lead_days": "mean(deadline - submitted date) over submissions up to T (+ = early)",
    "days_to_next_deadline": "next non-exam deadline after T minus T (NaN if none)",
    "next_deadline_weight": "weight (%) of that next assessment",
    "graded_assessments": f"submissions whose mark is known at T (submitted <= T-{MARKING_LAG_DAYS} or banked)",
    "avg_graded_score": "mean mark (0-100) of graded_assessments (NaN if none)",
}


# -----------------------------------------------------------------------------
# 1. RAW DATA LOADING
# -----------------------------------------------------------------------------
_CSV_FILES = {
    "assessments": "assessments.csv", "courses": "courses.csv",
    "studentAssessment": "studentAssessment.csv", "studentInfo": "studentInfo.csv",
    "studentRegistration": "studentRegistration.csv", "studentVle": "studentVle.csv",
    "vle": "vle.csv",
}
_RDA_FILES = {
    "assessments": ("assessment.rda", "assessment"), "courses": ("course.rda", "course"),
    "studentAssessment": ("student_assessment.rda", "student_assessment"),
    "studentInfo": ("student.rda", "student"),
    "studentRegistration": ("student_registration.rda", "student_registration"),
    "studentVle": ("student_vle.rda", "student_vle"), "vle": ("vle.rda", "vle"),
}


def _download_oulad_package() -> Path:
    data_dir = CACHE_DIR / "oulad-master" / "data"
    if (data_dir / "student_vle.rda").exists():
        return data_dir
    print(f"Downloading official OULAD data package -> {CACHE_DIR}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(OULAD_PACKAGE_URL, timeout=300) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(CACHE_DIR)
    return data_dir


def load_raw_oulad(raw_dir: str | None = None) -> dict[str, pd.DataFrame]:
    """Load the 7 OULAD tables from official CSVs (raw_dir) or the R data package."""
    tables: dict[str, pd.DataFrame] = {}
    if raw_dir:
        for key, fname in _CSV_FILES.items():
            tables[key] = pd.read_csv(Path(raw_dir) / fname, na_values=["?"])
    else:
        import pyreadr  # lazy import: only needed for the R-package route
        data_dir = _download_oulad_package()
        for key, (fname, obj) in _RDA_FILES.items():
            tables[key] = pyreadr.read_r(str(data_dir / fname))[obj]
    for key, df in tables.items():
        print(f"  loaded {key:<20} {df.shape[0]:>11,} rows x {df.shape[1]} cols")
    return tables


# -----------------------------------------------------------------------------
# 2. CLEANING / STANDARDISATION
# -----------------------------------------------------------------------------
def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace("?", np.nan) if s.dtype == object else s, errors="coerce")


def make_enrollment_id(module, presentation, student) -> pd.Series:
    return module.astype(str) + "_" + presentation.astype(str) + "_" + student.astype(str)


def clean_tables(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Type-cast, remove inconsistent records and build compact event tables."""
    key = ["code_module", "code_presentation"]

    courses = t["courses"].copy()
    for c in key:
        courses[c] = courses[c].astype(str)
    courses["module_presentation_length"] = _num(courses["module_presentation_length"]).astype(int)

    reg = t["studentRegistration"].copy()
    info = t["studentInfo"].copy()
    for df in (reg, info):
        for c in key:
            df[c] = df[c].astype(str)
    reg["date_registration"] = _num(reg["date_registration"])
    reg["date_unregistration"] = _num(reg["date_unregistration"])

    enr = reg.merge(
        info[key + ["id_student", "final_result", "num_of_prev_attempts", "studied_credits"]],
        on=key + ["id_student"], how="inner",
    ).merge(courses, on=key, how="left")

    n0 = len(enr)
    # Label-consistency filter: withdrawals without a date cannot be placed in time;
    # non-withdrawn students with an unregistration date are contradictory records.
    bad = ((enr["final_result"] == "Withdrawn") & enr["date_unregistration"].isna()) | (
        (enr["final_result"] != "Withdrawn") & enr["date_unregistration"].notna()
    )
    bad |= enr["date_registration"].isna()
    enr = enr.loc[~bad].reset_index(drop=True)
    print(f"  enrolments kept: {len(enr):,} / {n0:,} "
          f"(removed {n0 - len(enr)} with missing/contradictory dates)")
    enr["enrollment_id"] = make_enrollment_id(enr["code_module"], enr["code_presentation"], enr["id_student"])
    enr["eid"] = np.arange(len(enr), dtype=np.int32)
    enr["num_of_prev_attempts"] = _num(enr["num_of_prev_attempts"]).astype(int)
    enr["studied_credits"] = _num(enr["studied_credits"]).astype(int)

    # --- clickstream: compact numeric event table -----------------------------
    eid_map = enr.set_index(key + ["id_student"])["eid"]
    vle_meta = t["vle"][["id_site", "activity_type"]].copy()
    sv = t["studentVle"]
    sv_mod = sv["code_module"].astype(str).to_numpy()
    sv_pres = sv["code_presentation"].astype(str).to_numpy()
    idx = pd.MultiIndex.from_arrays([sv_mod, sv_pres, sv["id_student"].to_numpy()])
    eids = eid_map.reindex(idx).to_numpy()
    keep = ~np.isnan(eids)
    vle = pd.DataFrame({
        "eid": eids[keep].astype(np.int32),
        "date": _num(sv["date"]).to_numpy()[keep].astype(np.int16),
        "id_site": sv["id_site"].to_numpy()[keep].astype(np.int32),
        "clicks": _num(sv["sum_click"]).to_numpy()[keep].astype(np.int32),
    })
    atype = vle_meta.drop_duplicates("id_site").set_index("id_site")["activity_type"].astype(str)
    site_type = atype.reindex(vle["id_site"]).to_numpy()
    vle["is_forum"] = np.isin(site_type, list(FORUM_TYPES))
    vle["is_quiz"] = np.isin(site_type, list(QUIZ_TYPES))
    del sv, sv_mod, sv_pres, idx, eids

    # --- assessment schedule (non-exam with a published deadline) -------------
    a = t["assessments"].copy()
    for c in key:
        a[c] = a[c].astype(str)
    a["deadline"] = _num(a["date"])
    a["weight"] = _num(a["weight"])
    a = a[(a["assessment_type"].astype(str) != "Exam") & a["deadline"].notna()]
    assess = a[key + ["id_assessment", "deadline", "weight"]].reset_index(drop=True)

    # --- submissions ----------------------------------------------------------
    sa = t["studentAssessment"].copy()
    sa["date_submitted"] = _num(sa["date_submitted"])
    sa["score"] = _num(sa["score"])
    sa["is_banked"] = sa["is_banked"].astype(str).isin(["1", "True", "true"])
    sa = sa.merge(assess, on="id_assessment", how="inner")  # drops exams
    sa = sa.merge(enr[key + ["id_student", "eid"]], on=key + ["id_student"], how="inner")
    subs = sa[["eid", "id_assessment", "date_submitted", "is_banked", "score"]].reset_index(drop=True)

    return {"enrollments": enr, "vle": vle, "assessments": assess, "submissions": subs}


# -----------------------------------------------------------------------------
# 3. POINT-IN-TIME FEATURE BUILDER  (shared by batch pipeline AND the live API)
# -----------------------------------------------------------------------------
def build_snapshot_features(
    enrollments: pd.DataFrame,
    vle: pd.DataFrame,
    assessments: pd.DataFrame,
    submissions: pd.DataFrame,
    snapshot_days,
    require_horizon: bool = True,
    cohort_median_override: float | None = None,
) -> pd.DataFrame:
    """
    enrollments : eid, enrollment_id, id_student, code_module, code_presentation,
                  date_registration, date_unregistration, module_presentation_length,
                  num_of_prev_attempts, studied_credits, [final_result]
    vle         : eid, date, id_site, clicks, is_forum, is_quiz
    assessments : code_module, code_presentation, id_assessment, deadline, weight
    submissions : eid, id_assessment, date_submitted, is_banked, score
    Only events dated <= T are used for snapshot T (strict point-in-time).
    """
    key = ["code_module", "code_presentation"]
    v_eid = vle["eid"].to_numpy()
    v_date = vle["date"].to_numpy().astype(np.int32)
    v_site = vle["id_site"].to_numpy()
    v_clk = vle["clicks"].to_numpy().astype(np.int64)
    v_forum = vle["is_forum"].to_numpy()
    v_quiz = vle["is_quiz"].to_numpy()

    subs = submissions.merge(assessments[["id_assessment", "deadline", "weight"]], on="id_assessment", how="left")
    frames = []

    for T in snapshot_days:
        e = enrollments
        elig = (e["date_registration"] <= T) & (e["date_unregistration"].isna() | (e["date_unregistration"] > T))
        if require_horizon:
            elig &= (T + HORIZON_DAYS) <= e["module_presentation_length"]
        snap = e.loc[elig].copy()
        if snap.empty:
            continue
        snap["snapshot_day"] = T
        eid_index = pd.Index(snap["eid"].to_numpy())
        in_set = np.isin(v_eid, eid_index.to_numpy())
        m_T = in_set & (v_date <= T)

        def agg_sum(mask, values):
            return pd.Series(values[mask]).groupby(v_eid[mask]).sum().reindex(eid_index, fill_value=0).to_numpy()

        def agg_nunique(mask, values):
            return pd.Series(values[mask]).groupby(v_eid[mask]).nunique().reindex(eid_index, fill_value=0).to_numpy()

        m_last = m_T & (v_date > T - WINDOW_DAYS)
        m_prev = m_T & (v_date > T - 2 * WINDOW_DAYS) & (v_date <= T - WINDOW_DAYS)
        m_28 = m_T & (v_date > T - 28)
        m_pre = m_T & (v_date < 0)
        m_since0 = m_T & (v_date >= 0)

        snap["clicks_before_start"] = agg_sum(m_pre, v_clk)
        snap["clicks_last_14d"] = agg_sum(m_last, v_clk)
        snap["clicks_prev_14d"] = agg_sum(m_prev, v_clk)
        snap["active_days_last_14d"] = agg_nunique(m_last, v_date)
        snap["active_days_prev_14d"] = agg_nunique(m_prev, v_date)
        snap["distinct_resources_last_14d"] = agg_nunique(m_last, v_site)
        snap["active_days_since_start"] = agg_nunique(m_since0, v_date)
        snap["weeks_active_last_4"] = agg_nunique(m_28, (T - v_date) // 7)
        snap["forum_clicks_28d"] = agg_sum(m_28 & v_forum, v_clk)
        snap["quiz_clicks_28d"] = agg_sum(m_28 & v_quiz, v_clk)

        # recency and inactivity streaks (daily resolution)
        last_active = pd.Series(v_date[m_T]).groupby(v_eid[m_T]).max().reindex(eid_index)
        never = last_active.isna().to_numpy()
        snap["days_since_last_activity"] = np.where(
            never, T - snap["date_registration"].to_numpy(), T - last_active.to_numpy()
        )
        days = pd.DataFrame({"eid": v_eid[m_since0], "d": v_date[m_since0]}).drop_duplicates().sort_values(["eid", "d"])
        if len(days):
            inner_gap = (days.groupby("eid")["d"].diff() - 1).fillna(0).groupby(days["eid"]).max()
            first = days.groupby("eid")["d"].min()
            last = days.groupby("eid")["d"].max()
            streak = np.maximum(np.maximum(inner_gap, first - 0), T - last)
            streak = streak.reindex(eid_index).to_numpy()
        else:
            streak = np.full(len(eid_index), np.nan)
        snap["longest_inactive_streak"] = np.where(np.isnan(streak), T + 1, streak)

        # cohort-relative volume (median of enrolled classmates at the same day T)
        if cohort_median_override is not None:
            snap["cohort_median_clicks_14d"] = float(cohort_median_override)
        else:
            snap["cohort_median_clicks_14d"] = snap.groupby(key)["clicks_last_14d"].transform("median")

        # ---------------- assessments ----------------
        sch = assessments.merge(snap[key].drop_duplicates(), on=key)
        due = sch[sch["deadline"] <= T].groupby(key).size().rename("assessments_due")
        nxt = (sch[sch["deadline"] > T].sort_values("deadline").groupby(key)
               .first()[["deadline", "weight"]]
               .rename(columns={"deadline": "next_deadline", "weight": "next_deadline_weight"}))
        snap = snap.merge(due, on=key, how="left").merge(nxt, on=key, how="left")
        snap["assessments_due"] = snap["assessments_due"].fillna(0).astype(int)
        snap["days_to_next_deadline"] = snap["next_deadline"] - T

        s = subs[subs["eid"].isin(eid_index)]
        submitted = s["is_banked"] | (s["date_submitted"] <= T)
        st = s[submitted]
        sub_due = st[st["deadline"] <= T].groupby("eid").size()
        own = st[~st["is_banked"]]
        late = (own["date_submitted"] > own["deadline"]).groupby(own["eid"]).sum()
        lead = (own["deadline"] - own["date_submitted"]).groupby(own["eid"]).mean()
        known = s[(s["is_banked"] | (s["date_submitted"] <= T - MARKING_LAG_DAYS)) & s["score"].notna()]
        g_cnt = known.groupby("eid").size()
        g_avg = known.groupby("eid")["score"].mean()

        eids_snap = snap["eid"]
        snap["assessments_submitted_due"] = eids_snap.map(sub_due).fillna(0).astype(int).to_numpy()
        snap["late_submissions"] = eids_snap.map(late).fillna(0).astype(int).to_numpy()
        snap["mean_submission_lead_days"] = eids_snap.map(lead).to_numpy()
        snap["graded_assessments"] = eids_snap.map(g_cnt).fillna(0).astype(int).to_numpy()
        snap["avg_graded_score"] = eids_snap.map(g_avg).to_numpy()

        frames.append(snap)

    if not frames:
        return pd.DataFrame(columns=ID_COLUMNS + FEATURE_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    out = add_derived_features(out)

    if "final_result" in out.columns:
        unreg = out["date_unregistration"]
        out[TARGET_COLUMN] = (
            (out["final_result"] == "Withdrawn")
            & (unreg > out["snapshot_day"])
            & (unreg <= out["snapshot_day"] + HORIZON_DAYS)
        ).astype(int)
    return out


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic formulas on top of the raw counts (same code for train & serve)."""
    df = df.copy()
    df["course_progress"] = df["snapshot_day"] / df["module_presentation_length"]
    df["registration_lead_days"] = -df["date_registration"]
    df["clicks_trend_log"] = np.log1p(df["clicks_last_14d"]) - np.log1p(df["clicks_prev_14d"])
    df["clicks_vs_cohort_log"] = np.log1p(df["clicks_last_14d"]) - np.log1p(df["cohort_median_clicks_14d"])
    with np.errstate(invalid="ignore", divide="ignore"):
        df["submission_rate"] = np.where(
            df["assessments_due"] > 0, df["assessments_submitted_due"] / df["assessments_due"], np.nan
        )
    df["missed_assessments"] = df["assessments_due"] - df["assessments_submitted_due"]
    df["active_day_ratio_since_start"] = df["active_days_since_start"] / (df["snapshot_day"] + 1)
    clicks_28 = df["clicks_last_14d"] + df["clicks_prev_14d"]  # (T-28, T] = both 14-day windows
    with np.errstate(invalid="ignore", divide="ignore"):
        df["forum_click_share_28d"] = np.where(clicks_28 > 0, df["forum_clicks_28d"] / clicks_28, np.nan)
        df["quiz_click_share_28d"] = np.where(clicks_28 > 0, df["quiz_clicks_28d"] / clicks_28, np.nan)
    return df


# -----------------------------------------------------------------------------
# 4. VALIDATION / AUDITS (printed only)
# -----------------------------------------------------------------------------
def validate_dataset(df: pd.DataFrame) -> None:
    print("\nRange / logic checks")
    checks = {
        "active_days_last_14d in [0,14]": df["active_days_last_14d"].between(0, 14).all(),
        "active_days_prev_14d in [0,14]": df["active_days_prev_14d"].between(0, 14).all(),
        "weeks_active_last_4 in [0,4]": df["weeks_active_last_4"].between(0, 4).all(),
        "submitted_due <= due": (df["assessments_submitted_due"] <= df["assessments_due"]).all(),
        "submission_rate in [0,1] or NaN": df["submission_rate"].dropna().between(0, 1).all(),
        "active_day_ratio in [0,1]": df["active_day_ratio_since_start"].between(0, 1).all(),
        "click shares in [0,1] or NaN": all(df[c].dropna().between(0, 1).all() for c in ["forum_click_share_28d", "quiz_click_share_28d"]),
        "avg_graded_score in [0,100] or NaN": df["avg_graded_score"].dropna().between(0, 100).all(),
        "days_since_last_activity >= 0": (df["days_since_last_activity"] >= 0).all(),
        "no clicks => no active days": ((df["clicks_last_14d"] > 0) | (df["active_days_last_14d"] == 0)).all(),
        "one row per enrolment per snapshot": not df.duplicated(["enrollment_id", "snapshot_day"]).any(),
    }
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise AssertionError("Dataset validation failed")


def temporal_leakage_audit(clean: dict, snapshot_days, n_students: int = 300) -> None:
    """Rebuild features with all events after T deleted; results must be identical."""
    rng = np.random.default_rng(RANDOM_STATE)
    enr = clean["enrollments"]
    sample = enr.sample(n=min(n_students, len(enr)), random_state=RANDOM_STATE)
    eids = sample["eid"].to_numpy()
    vle = clean["vle"][clean["vle"]["eid"].isin(eids)]
    subs = clean["submissions"][clean["submissions"]["eid"].isin(eids)]
    T = int(rng.choice(list(snapshot_days)[1:4]))
    full = build_snapshot_features(sample, vle, clean["assessments"], subs, [T], cohort_median_override=50.0)
    trunc = build_snapshot_features(
        sample, vle[vle["date"] <= T], clean["assessments"],
        subs[subs["is_banked"] | (subs["date_submitted"] <= T)], [T], cohort_median_override=50.0,
    )
    a = full.set_index("eid")[FEATURE_COLUMNS].sort_index()
    b = trunc.set_index("eid")[FEATURE_COLUMNS].sort_index()
    same = np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
    print(f"  [{'PASS' if same else 'FAIL'}] temporal leakage audit at T={T}: features identical "
          f"after deleting all post-T events ({len(a)} snapshots)")
    if not same:
        raise AssertionError("Future information leaks into features")


# -----------------------------------------------------------------------------
# 5. MAIN
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=None, help="folder with the 7 official OULAD CSV files")
    args = parser.parse_args()

    print("=" * 80)
    print("1. LOADING RAW OULAD TABLES (real data, no synthetic records)")
    print("=" * 80)
    raw = load_raw_oulad(args.raw_dir)

    print("\n" + "=" * 80)
    print("2. CLEANING & STANDARDISING")
    print("=" * 80)
    clean = clean_tables(raw)
    del raw
    print(f"  clickstream events kept: {len(clean['vle']):,}")

    max_len = int(clean["enrollments"]["module_presentation_length"].max())
    snapshot_days = list(range(FIRST_SNAPSHOT_DAY, max_len - HORIZON_DAYS + 1, SNAPSHOT_STEP_DAYS))

    print("\n" + "=" * 80)
    print(f"3. BUILDING POINT-IN-TIME SNAPSHOTS at days {snapshot_days}")
    print("=" * 80)
    df = build_snapshot_features(
        clean["enrollments"], clean["vle"], clean["assessments"], clean["submissions"], snapshot_days
    )

    out = df[ID_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    float_cols = out.select_dtypes("float").columns
    out[float_cols] = out[float_cols].round(4)

    print("\n" + "=" * 80)
    print("4. VALIDATION")
    print("=" * 80)
    validate_dataset(out)
    temporal_leakage_audit(clean, snapshot_days)

    print("\nRows / positive rate by snapshot day")
    summary = out.groupby("snapshot_day")[TARGET_COLUMN].agg(rows="size", withdrawals="sum", rate="mean")
    summary["rate"] = (summary["rate"] * 100).round(2).astype(str) + "%"
    print(summary.to_string())
    print(f"\nTotal snapshots: {len(out):,} | enrolments: {out['enrollment_id'].nunique():,} | "
          f"positive rate: {out[TARGET_COLUMN].mean():.2%}")

    print("\nMissing values (NaN is meaningful: 'not applicable yet', handled natively by the model)")
    miss = out[FEATURE_COLUMNS].isna().mean().mul(100).round(2)
    print(miss[miss > 0].to_string())

    print("\nMean of key features by label")
    print(out.groupby(TARGET_COLUMN)[[
        "clicks_last_14d", "active_days_last_14d", "days_since_last_activity",
        "submission_rate", "missed_assessments", "avg_graded_score",
    ]].mean().round(2).T.to_string())

    out.to_csv(DATASET_PATH, index=False)
    print(f"\nSaved dataset -> {DATASET_PATH}  ({DATASET_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
