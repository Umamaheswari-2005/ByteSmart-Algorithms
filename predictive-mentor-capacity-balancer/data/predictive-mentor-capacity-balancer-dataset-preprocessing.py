"""
Predictive Mentor Capacity Balancer - dataset preprocessing (OULAD -> snapshot features)

Input : the Open University Learning Analytics Dataset (OULAD, real data, CC BY 4.0).
        Accepts either the raw files (studentInfo.csv, ...) or the previously cleaned
        files (studentInfo_cleaned.csv, ...). Cleaning is folded into this script.
Output: ONE row per (student, course presentation, snapshot day).

Design rules (these remove the leakage found in the original pipeline)
  1. A snapshot is taken at `fraction` x course length (default 25 %, 50 %, 75 %).
     Every feature uses ONLY events with date <= snapshot day.
  2. Only students STILL ENROLLED at the snapshot are scored. Students who already
     unregistered are excluded: their label is already known (the original dataset
     contained 7,992 such rows, all labelled "at risk" = pure label leakage).
  3. Assessment SCORES only count after a grading lag (default 7 days) because a
     score is not available the moment a student submits.
  4. No outcome-derived or presentation-identifying columns (final_result,
     historical failure rate, enrolment growth, module code) are model features.
  5. Protected / non-actionable demographics (gender, disability, region, IMD band,
     age band) are NOT features. Only data a college registrar / LMS holds is used.
  6. Missing values stay missing (NaN). "No graded score yet" is information,
     not a zero.

Run:
  python data/predictive-mentor-capacity-balancer-dataset-preprocessing.py --oulad-dir <folder with OULAD csv files>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "predictive-mentor-capacity-balancer-dataset.csv"

DEFAULT_FRACTIONS = (0.25, 0.50, 0.75)
GRADING_LAG_DAYS = 7          # a score becomes visible this many days after submission
PASS_MARK = 40.0              # OU pass mark; used for failing_score_share
UPCOMING_WINDOW_DAYS = 14
EDUCATION_LEVEL = {
    "No Formal quals": 0,
    "Lower Than A Level": 1,
    "A Level or Equivalent": 2,
    "HE Qualification": 3,
    "Post Graduate Qualification": 4,
}
FORUM_TYPES = {"forumng"}
QUIZ_TYPES = {"quiz", "externalquiz"}
CONTENT_TYPES = {"oucontent", "resource", "page", "subpage"}

ID_COLUMNS = ["id_student", "code_module", "code_presentation", "snapshot_day"]
TARGET = "is_at_risk"

# name -> (source system in a real deployment, how it is calculated)
FEATURE_CATALOG = {
    "course_progress": ("LMS calendar", "snapshot_day / course_length_days"),
    "num_of_prev_attempts": ("Registrar", "count of earlier attempts at this course"),
    "studied_credits": ("Registrar", "credits the student is enrolled in this term"),
    "highest_education_level": ("Admissions", "ordinal 0-4 of entry qualification"),
    "registration_lead_days": ("Registrar", "max(0, course_start - registration_date) in days"),
    "assessments_due": ("Course schedule", "# assessments with due_date <= snapshot_day"),
    "assessments_submitted": ("LMS gradebook", "# assessments submitted with submit_date <= snapshot_day"),
    "assessment_completion_rate": ("LMS gradebook", "submitted_of_due / assessments_due (NaN if none due)"),
    "weighted_completion_rate": ("LMS gradebook", "sum(weight of due & submitted) / sum(weight of due)"),
    "missed_assessments": ("LMS gradebook", "assessments_due - submitted_of_due"),
    "late_submission_rate": ("LMS gradebook", "# due assessments submitted after due_date / submitted_of_due"),
    "mean_submission_delay_days": ("LMS gradebook", "mean(submit_date - due_date) over due & submitted; <0 = early"),
    "upcoming_unsubmitted_14d": ("Course schedule + gradebook", "# assessments due in (day, day+14] not yet submitted"),
    "graded_assessments": ("LMS gradebook", "# submissions older than the grading lag with a score"),
    "avg_score": ("LMS gradebook", "mean(score) over graded submissions"),
    "latest_score": ("LMS gradebook", "score of the most recently submitted graded assessment"),
    "weighted_avg_score": ("LMS gradebook", "sum(score*weight)/sum(weight) over graded submissions"),
    "score_std": ("LMS gradebook", "population std-dev of graded scores"),
    "score_trend_per_30d": ("LMS gradebook", "30 * OLS slope of score on submit_date (needs >= 2 scores)"),
    "failing_score_share": ("LMS gradebook", "share of graded scores below 40"),
    "total_clicks": ("LMS click log", "sum(clicks) for date <= snapshot_day"),
    "prestart_clicks": ("LMS click log", "sum(clicks) for date < 0 (before course start)"),
    "active_days": ("LMS click log", "# distinct days >= 0 with clicks > 0"),
    "active_day_ratio": ("LMS click log", "active_days / (snapshot_day + 1)"),
    "clicks_per_active_day": ("LMS click log", "clicks on days >= 0 / active_days (0 if none)"),
    "last7_clicks": ("LMS click log", "clicks in [day-6, day]"),
    "last14_clicks": ("LMS click log", "clicks in [day-13, day]"),
    "prior14_clicks": ("LMS click log", "clicks in [day-27, day-14]"),
    "engagement_ratio_14d": ("LMS click log", "(last14_clicks + 1) / (prior14_clicks + 1)"),
    "days_since_last_activity": ("LMS click log", "snapshot_day - last day with clicks (= snapshot_day if never active)"),
    "longest_inactive_gap_days": ("LMS click log", "longest run of consecutive zero-click days in [0, day]"),
    "distinct_resources": ("LMS click log", "# distinct learning resources opened"),
    "distinct_activity_types": ("LMS click log", "# distinct activity types used (forum, quiz, content, ...)"),
    "forum_click_share": ("LMS click log", "forum clicks / total clicks"),
    "quiz_click_share": ("LMS click log", "quiz clicks / total clicks"),
    "content_click_share": ("LMS click log", "content/resource clicks / total clicks"),
    "clicks_percentile": ("LMS cohort", "percentile rank of total_clicks among enrolled peers on the same day"),
    "recent_clicks_percentile": ("LMS cohort", "percentile rank of last14_clicks among enrolled peers"),
    "score_vs_cohort_mean": ("Gradebook cohort", "avg_score - cohort mean avg_score on the same day"),
}
FEATURES = list(FEATURE_CATALOG)


# --------------------------------------------------------------------------
# Loading and cleaning (folds in the former clean_oulad.py)
# --------------------------------------------------------------------------
def _find(oulad_dir: Path, name: str) -> Path:
    for candidate in (f"{name}.csv", f"{name}_cleaned.csv"):
        path = oulad_dir / candidate
        if path.is_file():
            return path
    raise FileNotFoundError(f"{name}.csv (or {name}_cleaned.csv) not found in {oulad_dir}")


def load_tables(oulad_dir: Path) -> dict[str, pd.DataFrame]:
    """Read OULAD tables with compact dtypes."""
    d = Path(oulad_dir)
    t: dict[str, pd.DataFrame] = {}
    t["courses"] = pd.read_csv(_find(d, "courses"))
    t["student_info"] = pd.read_csv(_find(d, "studentInfo"))
    t["registration"] = pd.read_csv(_find(d, "studentRegistration"))
    t["assessments"] = pd.read_csv(_find(d, "assessments"))
    t["student_assessment"] = pd.read_csv(_find(d, "studentAssessment"))
    t["vle"] = pd.read_csv(_find(d, "vle"),
                           usecols=["id_site", "code_module", "code_presentation", "activity_type"])
    t["student_vle"] = pd.read_csv(
        _find(d, "studentVle"),
        usecols=["id_student", "code_module", "code_presentation", "id_site", "date", "sum_click"],
        dtype={"id_student": "int32", "id_site": "int32", "date": "int16", "sum_click": "int32",
               "code_module": "category", "code_presentation": "category"},
    )
    return t


def clean_tables(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Type coercion, de-duplication and range checks. Nothing is fabricated."""
    out = dict(t)
    key = ["id_student", "code_module", "code_presentation"]

    si = t["student_info"].copy()
    si["id_student"] = pd.to_numeric(si["id_student"], errors="coerce")
    si = si.dropna(subset=key + ["final_result"]).drop_duplicates(subset=key)
    si["id_student"] = si["id_student"].astype("int64")
    for c in ("num_of_prev_attempts", "studied_credits"):
        si[c] = pd.to_numeric(si[c], errors="coerce")
    out["student_info"] = si

    reg = t["registration"].copy()
    for c in ("date_registration", "date_unregistration"):
        reg[c] = pd.to_numeric(reg[c], errors="coerce")
    out["registration"] = reg.drop_duplicates(subset=key)

    sa = t["student_assessment"].copy()
    for c in ("date_submitted", "score", "is_banked"):
        sa[c] = pd.to_numeric(sa[c], errors="coerce")
    # banked = result carried over from a previous attempt, not work done this term
    sa = sa[(sa["is_banked"].fillna(0) == 0) & sa["date_submitted"].notna()].copy()
    sa.loc[~sa["score"].between(0, 100), "score"] = np.nan
    out["student_assessment"] = sa.drop_duplicates(subset=["id_assessment", "id_student"])

    a = t["assessments"].copy()
    for c in ("date", "weight"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
    out["assessments"] = a

    sv = t["student_vle"]
    sv = sv[sv["sum_click"] >= 0]
    # OULAD repeats (student, site, day) rows; their clicks are summed, not dropped
    out["student_vle"] = (
        sv.groupby(key + ["id_site", "date"], observed=True, as_index=False)["sum_click"].sum()
    )
    return out


# --------------------------------------------------------------------------
# Snapshot construction
# --------------------------------------------------------------------------
def _course_ids(df: pd.DataFrame, courses: pd.DataFrame) -> np.ndarray:
    """Vectorised (code_module, code_presentation) -> course_id lookup."""
    mods = pd.Categorical(df["code_module"].astype(str))
    pres = pd.Categorical(df["code_presentation"].astype(str))
    lut = np.full((len(mods.categories), len(pres.categories)), -1, dtype=np.int32)
    for m, p, cid in zip(courses.code_module, courses.code_presentation, courses.course_id):
        if m in mods.categories and p in pres.categories:
            lut[mods.categories.get_loc(m), pres.categories.get_loc(p)] = cid
    return lut[mods.codes, pres.codes]


def _prepare(t: dict[str, pd.DataFrame]) -> dict:
    """Integer ids for courses / enrolments so that all later work is vectorised."""
    courses = t["courses"].drop_duplicates(["code_module", "code_presentation"]).reset_index(drop=True)
    courses["course_id"] = np.arange(len(courses), dtype=np.int32)

    enr = t["student_info"].merge(t["registration"], on=["id_student", "code_module", "code_presentation"], how="left")
    enr = enr.merge(courses, on=["code_module", "code_presentation"], how="inner").reset_index(drop=True)
    enr["idx"] = np.arange(len(enr), dtype=np.int32)
    enr["highest_education_level"] = enr["highest_education"].map(EDUCATION_LEVEL)
    enr["registration_lead_days"] = (-enr["date_registration"]).clip(lower=0)
    enr[TARGET] = enr["final_result"].isin(["Fail", "Withdrawn"]).astype(int)

    asm = t["assessments"].merge(courses, on=["code_module", "code_presentation"], how="inner")
    asm = asm.rename(columns={"date": "due"})[["id_assessment", "course_id", "due", "weight"]]

    sub = t["student_assessment"].merge(asm, on="id_assessment", how="inner")
    sub = sub.merge(enr[["id_student", "course_id", "idx"]], on=["id_student", "course_id"], how="inner")

    vle_types = t["vle"].drop_duplicates(["id_site", "code_module", "code_presentation"])
    vle = t["student_vle"].merge(vle_types, on=["id_site", "code_module", "code_presentation"], how="left")
    vle["course_id"] = _course_ids(vle, courses)
    vle = vle.merge(enr[["id_student", "course_id", "idx"]], on=["id_student", "course_id"], how="inner")
    at = vle["activity_type"].astype("string")
    atype = np.select(
        [at.isin(FORUM_TYPES).to_numpy(), at.isin(QUIZ_TYPES).to_numpy(),
         at.isin(CONTENT_TYPES).to_numpy(), at.notna().to_numpy()],
        [1, 2, 3, 4], default=0).astype(np.int8)
    vle = pd.DataFrame({
        "idx": vle["idx"].to_numpy(np.int32),
        "site": pd.factorize(vle["id_site"])[0].astype(np.int32),
        "date": vle["date"].to_numpy(np.int16),
        "clicks": vle["sum_click"].to_numpy(np.int32),
        "atype": atype,
    })
    return {"courses": courses, "enr": enr, "asm": asm, "sub": sub, "vle": vle}


def _vle_features(vle: pd.DataFrame, pop: pd.DataFrame) -> pd.DataFrame:
    """Click-log features for every enrolment in `pop` (columns idx, cutoff)."""
    idxs = pop["idx"].to_numpy()
    cutoff = np.full(int(idxs.max()) + 1, -10**6, dtype=np.int64)
    cutoff[idxs] = pop["cutoff"].to_numpy()
    in_pop = np.zeros(len(cutoff), dtype=bool)
    in_pop[idxs] = True

    v_idx = vle["idx"].to_numpy()
    ok = in_pop[v_idx] & (vle["date"].to_numpy() <= cutoff[v_idx])
    s = vle.loc[ok]

    f = pd.DataFrame(index=idxs)
    f["total_clicks"] = s.groupby("idx")["clicks"].sum()
    f["prestart_clicks"] = s[s["date"] < 0].groupby("idx")["clicks"].sum()
    f["distinct_resources"] = s[["idx", "site"]].drop_duplicates().groupby("idx").size()
    f["distinct_activity_types"] = s[s["atype"] > 0][["idx", "atype"]].drop_duplicates().groupby("idx").size()
    for code, name in ((1, "forum"), (2, "quiz"), (3, "content")):
        f[f"{name}_clicks"] = s[s["atype"] == code].groupby("idx")["clicks"].sum()

    daily = s.groupby(["idx", "date"], as_index=False)["clicks"].sum()
    d_cut = cutoff[daily["idx"].to_numpy()]
    pos = daily[daily["clicks"] > 0]
    nonneg = pos[pos["date"] >= 0]
    f["active_days"] = nonneg.groupby("idx").size()
    f["clicks_nonneg"] = daily[daily["date"] >= 0].groupby("idx")["clicks"].sum()
    f["last_activity_day"] = pos.groupby("idx")["date"].max()
    f["last7_clicks"] = daily[daily["date"] >= d_cut - 6].groupby("idx")["clicks"].sum()
    f["last14_clicks"] = daily[daily["date"] >= d_cut - 13].groupby("idx")["clicks"].sum()
    prior = (daily["date"] >= d_cut - 27) & (daily["date"] <= d_cut - 14)
    f["prior14_clicks"] = daily[prior].groupby("idx")["clicks"].sum()

    # longest run of zero-click days in [0, cutoff]; sentinels at -1 and cutoff+1
    sent = pd.concat([
        pd.DataFrame({"idx": idxs, "date": -1}),
        pd.DataFrame({"idx": idxs, "date": pop["cutoff"].to_numpy() + 1}),
        nonneg[["idx", "date"]],
    ]).sort_values(["idx", "date"])
    gap = sent.groupby("idx")["date"].diff() - 1
    f["longest_inactive_gap_days"] = gap.groupby(sent["idx"]).max()

    zero_cols = ["total_clicks", "prestart_clicks", "distinct_resources", "distinct_activity_types",
                 "forum_clicks", "quiz_clicks", "content_clicks", "active_days", "clicks_nonneg",
                 "last7_clicks", "last14_clicks", "prior14_clicks"]
    f[zero_cols] = f[zero_cols].fillna(0)
    c = pop["cutoff"].to_numpy()
    f["days_since_last_activity"] = np.where(f["last_activity_day"].notna(), c - f["last_activity_day"], c)
    f["longest_inactive_gap_days"] = np.where(f["longest_inactive_gap_days"].isna(), c + 1, f["longest_inactive_gap_days"])
    f["active_day_ratio"] = f["active_days"] / (c + 1)
    f["clicks_per_active_day"] = np.where(
        f["active_days"] > 0, f["clicks_nonneg"] / f["active_days"].replace(0, np.nan), 0.0)
    f["engagement_ratio_14d"] = (f["last14_clicks"] + 1) / (f["prior14_clicks"] + 1)
    tot = f["total_clicks"].replace(0, np.nan)
    for name in ("forum", "quiz", "content"):
        f[f"{name}_click_share"] = (f[f"{name}_clicks"] / tot).fillna(0.0)
    f.index.name = "idx"
    return f.reset_index()


def _assessment_features(asm: pd.DataFrame, sub: pd.DataFrame, pop: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Gradebook features for every enrolment in `pop` (columns idx, course_id, cutoff)."""
    cut_course = pop.drop_duplicates("course_id").set_index("course_id")["cutoff"]
    a = asm.assign(cutoff=asm["course_id"].map(cut_course)).dropna(subset=["cutoff"])
    due = a[a["due"].notna() & (a["due"] <= a["cutoff"])]
    due_course = due.groupby("course_id").agg(assessments_due=("id_assessment", "nunique"),
                                              due_weight=("weight", "sum"))
    upc = a[a["due"].notna() & (a["due"] > a["cutoff"]) & (a["due"] <= a["cutoff"] + UPCOMING_WINDOW_DAYS)]
    upc_course = upc.groupby("course_id").size()

    s = sub.merge(pop[["idx", "cutoff"]], on="idx", how="inner")
    s = s[s["date_submitted"] <= s["cutoff"]]                       # visible at the snapshot
    out = pd.DataFrame(index=pop["idx"].to_numpy())
    out["assessments_submitted"] = s.groupby("idx")["id_assessment"].nunique()

    sd = s[s["due"].notna() & (s["due"] <= s["cutoff"])].copy()
    sd["delay"] = sd["date_submitted"] - sd["due"]
    sd["late"] = (sd["delay"] > 0).astype(int)
    sd["w"] = sd["weight"].fillna(0)
    g = sd.groupby("idx")
    out["submitted_of_due"] = g["id_assessment"].nunique()
    out["submitted_weight"] = g["w"].sum()
    out["late_n"] = g["late"].sum()
    out["mean_submission_delay_days"] = g["delay"].mean()

    su = s[s["due"].notna() & (s["due"] > s["cutoff"]) & (s["due"] <= s["cutoff"] + UPCOMING_WINDOW_DAYS)]
    out["upcoming_submitted"] = su.groupby("idx")["id_assessment"].nunique()

    gr = s[(s["date_submitted"] <= s["cutoff"] - lag) & s["score"].notna()].copy()
    gr["w"] = gr["weight"].fillna(0)
    gr["ws"] = gr["score"] * gr["w"]
    gr["x"] = gr["date_submitted"].astype(float)
    gr["x2"] = gr["x"] ** 2
    gr["xy"] = gr["x"] * gr["score"]
    gr["y2"] = gr["score"] ** 2
    gr["fail"] = (gr["score"] < PASS_MARK).astype(int)
    h = gr.groupby("idx").agg(n=("score", "size"), sy=("score", "sum"), y2=("y2", "sum"), sx=("x", "sum"),
                              x2=("x2", "sum"), xy=("xy", "sum"), sw=("w", "sum"), sws=("ws", "sum"),
                              fails=("fail", "sum"))
    latest = gr.sort_values("date_submitted").groupby("idx")["score"].last()
    mean = h["sy"] / h["n"]
    out["graded_assessments"] = h["n"]
    out["avg_score"] = mean
    out["latest_score"] = latest
    out["weighted_avg_score"] = (h["sws"] / h["sw"].replace(0, np.nan)).fillna(mean)
    out["score_std"] = np.sqrt((h["y2"] / h["n"] - mean ** 2).clip(lower=0))
    denom = h["n"] * h["x2"] - h["sx"] ** 2
    slope = (h["n"] * h["xy"] - h["sx"] * h["sy"]) / denom.replace(0, np.nan)
    out["score_trend_per_30d"] = slope.where(h["n"] >= 2) * 30
    out["failing_score_share"] = h["fails"] / h["n"]

    for col in ("graded_assessments", "assessments_submitted", "submitted_of_due",
                "submitted_weight", "late_n", "upcoming_submitted"):
        out[col] = out[col].fillna(0)
    course = pop["course_id"]
    n_due = course.map(due_course["assessments_due"]).fillna(0).to_numpy()
    due_w = course.map(due_course["due_weight"]).fillna(0).to_numpy()
    upcoming_total = course.map(upc_course).fillna(0).to_numpy()
    out["assessments_due"] = n_due
    sub_due = out["submitted_of_due"].to_numpy()
    out["assessment_completion_rate"] = np.where(n_due > 0, sub_due / np.where(n_due > 0, n_due, 1), np.nan)
    out["weighted_completion_rate"] = np.where(
        due_w > 0, out["submitted_weight"].to_numpy() / np.where(due_w > 0, due_w, 1), np.nan)
    out["missed_assessments"] = np.clip(n_due - sub_due, 0, None)
    out["late_submission_rate"] = np.where(
        sub_due > 0, out["late_n"].to_numpy() / np.where(sub_due > 0, sub_due, 1), np.nan)
    out["upcoming_unsubmitted_14d"] = np.clip(upcoming_total - out["upcoming_submitted"].to_numpy(), 0, None)
    out.index.name = "idx"
    return out.reset_index()


def build_snapshot(prep: dict, fraction: float, grading_lag: int = GRADING_LAG_DAYS) -> pd.DataFrame:
    enr = prep["enr"].copy()
    enr["cutoff"] = np.floor(enr["module_presentation_length"] * fraction).astype(int)
    registered = enr["date_registration"].isna() | (enr["date_registration"] <= enr["cutoff"])
    still_enrolled = enr["date_unregistration"].isna() | (enr["date_unregistration"] > enr["cutoff"])
    pop = enr[registered & still_enrolled].copy()          # rule 2: label not yet known

    feats = pop[["idx", "course_id", "cutoff"]]
    snap = pop.merge(_vle_features(prep["vle"], feats), on="idx").merge(
        _assessment_features(prep["asm"], prep["sub"], feats, grading_lag), on="idx")
    snap["snapshot_day"] = snap["cutoff"]
    snap["course_progress"] = (snap["cutoff"] / snap["module_presentation_length"]).round(4)

    # peer-relative features: computable on the same day from the enrolled cohort
    grp = snap.groupby("course_id")
    snap["clicks_percentile"] = grp["total_clicks"].rank(pct=True)
    snap["recent_clicks_percentile"] = grp["last14_clicks"].rank(pct=True)
    snap["score_vs_cohort_mean"] = snap["avg_score"] - grp["avg_score"].transform("mean")
    return snap[ID_COLUMNS + FEATURES + [TARGET]]


def build_dataset(tables: dict[str, pd.DataFrame], fractions=DEFAULT_FRACTIONS,
                  grading_lag: int = GRADING_LAG_DAYS, verbose: bool = True) -> pd.DataFrame:
    prep = _prepare(clean_tables(tables))
    frames = []
    for fr in fractions:
        part = build_snapshot(prep, fr, grading_lag)
        part.insert(4, "snapshot_fraction", fr)
        if verbose:
            print(f"  snapshot {fr:.2f}: {len(part):,} enrolled students, at-risk rate {part[TARGET].mean():.1%}")
        frames.append(part)
    return pd.concat(frames, ignore_index=True).round(4)


def validate(df: pd.DataFrame) -> None:
    print("\nDATASET VALIDATION")
    print(f"  rows={len(df):,} columns={df.shape[1]}  distinct students={df.id_student.nunique():,}")
    assert not df.duplicated(["id_student", "code_module", "code_presentation", "snapshot_fraction"]).any()
    assert df[TARGET].isin([0, 1]).all()
    assert df["course_progress"].between(0, 1).all()
    for col in ("assessment_completion_rate", "weighted_completion_rate", "late_submission_rate",
                "failing_score_share", "active_day_ratio", "clicks_percentile"):
        assert df[col].dropna().between(0, 1.0001).all(), col
    assert (df[["total_clicks", "active_days", "assessments_due", "missed_assessments"]] >= 0).all().all()
    print("  checks passed: unique keys, binary target, value ranges, non-negative counts")
    print("\n  at-risk rate by presentation (students still enrolled at the snapshot):")
    print(df.groupby("code_presentation")[TARGET].agg(["mean", "size"]).round(3).to_string())
    miss = df[FEATURES].isna().mean()
    print("\n  features with missing values (kept as NaN, not zero-filled):")
    print((miss[miss > 0] * 100).round(1).astype(str).add(" %").to_string())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Build the snapshot feature dataset from OULAD")
    p.add_argument("--oulad-dir", required=True, help="folder with the OULAD csv files")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p.add_argument("--fractions", type=float, nargs="+", default=list(DEFAULT_FRACTIONS))
    p.add_argument("--grading-lag-days", type=int, default=GRADING_LAG_DAYS)
    a = p.parse_args(argv)
    print("Loading OULAD tables ...")
    tables = load_tables(Path(a.oulad_dir))
    print("Building snapshot features ...")
    df = build_dataset(tables, a.fractions, a.grading_lag_days)
    validate(df)
    df.to_csv(a.output, index=False)
    print(f"\nWrote dataset: {a.output}")


if __name__ == "__main__":
    main()
