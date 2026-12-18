"""
motivation-and-engagement-scoring-train.py
==========================================
Trains the 28-day course-withdrawal early-warning model and defines the
transparent 5-dimension engagement score used by the API.

Validation design (mirrors real deployment)
-------------------------------------------
Out-of-time split by course presentation, so the model is always evaluated on
a LATER semester than it was trained on:
    train      : 2013B + 2013J presentations
    validation : 2014B   (model selection, probability calibration, thresholds)
    test       : 2014J   (touched once, final report)

Selection metric is PR-AUC (average precision), not accuracy: with a ~2.7 %
positive rate an "always stay" model is 97 % accurate and useless.

Outputs: model/motivation-and-engagement-scoring-model.pkl  (everything else is printed)
Run:     python model/motivation-and-engagement-scoring-train.py
"""

from __future__ import annotations

import importlib.util
import math
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "motivation-and-engagement-scoring-model.pkl"
PREP_PATH = ROOT / "data" / "motivation-and-engagement-scoring-dataset-preprocessing.py"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


prep = load_module(PREP_PATH, "mes_preprocessing")
FEATURES = prep.FEATURE_COLUMNS
TARGET = prep.TARGET_COLUMN
DATASET_PATH = prep.DATASET_PATH

TRAIN_PRESENTATIONS = ["2013B", "2013J"]
VAL_PRESENTATIONS = ["2014B"]
TEST_PRESENTATIONS = ["2014J"]
RANDOM_STATE = 42
MODERATE_RECALL_TARGET = 0.70  # "Moderate" tier catches >=70 % of validation withdrawals

# =============================================================================
# ENGAGEMENT SCORING (deterministic, explainable; shared with app.py)
# =============================================================================
ENGAGEMENT_WEIGHTS = {"activity": 0.25, "consistency": 0.25, "exploration": 0.10,
                      "persistence": 0.25, "recency": 0.15}
RECENCY_HALF_LIFE_DAYS = 7.0
TREND_THRESHOLD = math.log(1.5)  # >= +50 % or <= -33 % change in clicks


def build_reference_quantiles(df: pd.DataFrame) -> dict:
    """Training-set reference distributions so a single live student can be percentiled."""
    q = np.linspace(0, 1, 101)
    return {
        "clicks_vs_cohort_log": np.quantile(df["clicks_vs_cohort_log"], q).tolist(),
        "distinct_resources_last_14d": np.quantile(df["distinct_resources_last_14d"], q).tolist(),
    }


def _ecdf_score(value: float, ref: list[float]) -> float:
    """Percentile (0-100) of value inside the stored reference quantile grid."""
    ref_arr = np.asarray(ref)
    lo = np.searchsorted(ref_arr, value, side="left")
    hi = np.searchsorted(ref_arr, value, side="right")
    return float(np.clip((lo + hi) / 2 / (len(ref_arr) - 1) * 100, 0, 100))


def engagement_profile(row: dict, reference: dict) -> dict:
    """
    activity    = percentile of clicks_vs_cohort_log (volume relative to classmates)
    consistency = 100 * (0.5 * min(active_days_last_14d / 7, 1) + 0.5 * weeks_active_last_4 / 4)
    exploration = percentile of distinct_resources_last_14d
    persistence = 100 * submission_rate            (None when nothing is due yet)
    recency     = 100 * 0.5 ** (days_since_last_activity / 7)   (7-day half-life)
    overall     = weighted mean of available dimensions (weights re-normalised)
    """
    dims = {
        "activity": _ecdf_score(row["clicks_vs_cohort_log"], reference["clicks_vs_cohort_log"]),
        "consistency": 100 * (0.5 * min(row["active_days_last_14d"] / 7, 1) + 0.5 * row["weeks_active_last_4"] / 4),
        "exploration": _ecdf_score(row["distinct_resources_last_14d"], reference["distinct_resources_last_14d"]),
        "persistence": None if _isnan(row.get("submission_rate")) else 100 * row["submission_rate"],
        "recency": 100 * 0.5 ** (row["days_since_last_activity"] / RECENCY_HALF_LIFE_DAYS),
    }
    avail = {k: v for k, v in dims.items() if v is not None}
    wsum = sum(ENGAGEMENT_WEIGHTS[k] for k in avail)
    overall = sum(ENGAGEMENT_WEIGHTS[k] * v for k, v in avail.items()) / wsum
    level = "High engagement" if overall >= 65 else "Moderate engagement" if overall >= 40 else "Low engagement"
    return {
        "overall_engagement_score": round(overall, 1),
        "engagement_level": level,
        "sub_scores": {k: (None if v is None else round(v, 1)) for k, v in dims.items()},
        "trend_direction": trend_direction(row),
    }


def trend_direction(row: dict) -> str:
    if row["clicks_last_14d"] + row["clicks_prev_14d"] == 0:
        return "Inactive (no clicks in 28 days)"
    if row["clicks_trend_log"] >= TREND_THRESHOLD:
        return "Improving ↑"
    if row["clicks_trend_log"] <= -TREND_THRESHOLD:
        return "Declining ↓"
    return "Stable →"


def risk_tier(prob: float, thresholds: dict) -> str:
    if prob >= thresholds["high"]:
        return "High"
    if prob >= thresholds["moderate"]:
        return "Moderate"
    return "Low"


def advisor_guidance(row: dict) -> tuple[list[str], str]:
    """Evidence-based reasons (each cites a measured number) and one suggested action."""
    reasons, actions = [], []
    dsla = row["days_since_last_activity"]
    if dsla >= 14:
        reasons.append(f"No LMS activity for {int(dsla)} days.")
        actions.append("Contact the student directly (phone/email) to check for access or personal issues.")
    missed = row.get("missed_assessments", 0) or 0
    if missed >= 1:
        reasons.append(f"Missed {int(missed)} of {int(row['assessments_due'])} assessments due so far.")
        actions.append("Offer an extension or catch-up plan for the missed assessment(s).")
    if row["clicks_vs_cohort_log"] <= math.log(0.5):
        pct = (1 - math.exp(row["clicks_vs_cohort_log"])) * 100
        reasons.append(f"LMS activity in the last 14 days is ~{pct:.0f}% below the class median.")
        actions.append("Send a check-in pointing to this week's core materials.")
    if row["clicks_trend_log"] <= -TREND_THRESHOLD and row["clicks_prev_14d"] >= 10:
        reasons.append(f"Clicks dropped from {int(row['clicks_prev_14d'])} to {int(row['clicks_last_14d'])} "
                       "versus the previous 14 days.")
        actions.append("Send a short personal progress check-in.")
    score = row.get("avg_graded_score")
    if not _isnan(score) and score < 50:
        reasons.append(f"Average returned mark is {score:.0f}/100.")
        actions.append("Recommend tutor feedback session or study-skills support.")
    nd = row.get("days_to_next_deadline")
    if not _isnan(nd) and nd <= 7 and row["active_days_last_14d"] <= 2:
        reasons.append(f"Next assessment (weight {row.get('next_deadline_weight', 0):.0f}%) is due in "
                       f"{int(nd)} days with little recent activity.")
        actions.append("Remind the student of the upcoming deadline and available support.")
    if not reasons:
        return ["No measurable warning signs at this snapshot."], "No action needed; continue routine monitoring."
    return reasons, actions[0]


def _isnan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


# =============================================================================
# TRAINING HELPERS
# =============================================================================
def metrics(y, p) -> dict:
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p)}


def make_logreg() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=0.5)),
    ])


def make_hgb(**kw) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        early_stopping=False, random_state=RANDOM_STATE, l2_regularization=10.0, **kw
    )


def threshold_for_max_f1(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def threshold_for_recall(y, p, target: float) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(rec[:-1] >= target)[0]
    return float(thr[ok[-1]]) if len(ok) else float(thr[0])


def tier_report(name, y, p, thresholds):
    tiers = np.where(p >= thresholds["high"], "High", np.where(p >= thresholds["moderate"], "Moderate", "Low"))
    rep = pd.DataFrame({"tier": tiers, "y": y}).groupby("tier")["y"].agg(
        students="size", withdrawals="sum", withdrawal_rate="mean")
    rep["share_of_all_withdrawals"] = rep["withdrawals"] / max(y.sum(), 1)
    rep = rep.reindex(["High", "Moderate", "Low"]).fillna(0)
    print(f"\nRisk tiers on {name}")
    print(rep.to_string(formatters={"withdrawal_rate": "{:.1%}".format,
                                    "share_of_all_withdrawals": "{:.1%}".format}))


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    print("=" * 80)
    print("1. LOAD DATASET")
    print("=" * 80)
    df = pd.read_csv(DATASET_PATH)
    print(f"{len(df):,} snapshots | {df['enrollment_id'].nunique():,} enrolments | "
          f"positive rate {df[TARGET].mean():.2%}")

    tr = df[df["code_presentation"].isin(TRAIN_PRESENTATIONS)]
    va = df[df["code_presentation"].isin(VAL_PRESENTATIONS)]
    te = df[df["code_presentation"].isin(TEST_PRESENTATIONS)]
    print("\n" + "=" * 80)
    print("2. OUT-OF-TIME SPLIT (by course presentation)")
    print("=" * 80)
    for name, part, pres in [("train", tr, TRAIN_PRESENTATIONS), ("val", va, VAL_PRESENTATIONS),
                             ("test", te, TEST_PRESENTATIONS)]:
        print(f"  {name:<5} {','.join(pres):<12} rows={len(part):>7,}  positives={part[TARGET].sum():>5,} "
              f"({part[TARGET].mean():.2%})")
    shared = set(tr["id_student"]) & set(te["id_student"])
    print(f"  students appearing in both train and test (re-enrolments, realistic): {len(shared):,}")

    Xtr, ytr = tr[FEATURES], tr[TARGET].to_numpy()
    Xva, yva = va[FEATURES], va[TARGET].to_numpy()
    Xte, yte = te[FEATURES], te[TARGET].to_numpy()

    print("\n" + "=" * 80)
    print("3. MODEL COMPARISON (selected on validation PR-AUC)")
    print("=" * 80)
    base = "days_since_last_activity"
    print(f"  Rule baseline (rank by {base}):  val ROC-AUC={roc_auc_score(yva, Xva[base]):.4f} "
          f"PR-AUC={average_precision_score(yva, Xva[base]):.4f}   (prevalence {yva.mean():.4f})")

    candidates = {"LogisticRegression": make_logreg()}
    # Strongly regularised grid: positives are rare (~2.7 %), so large leaves,
    # L2 penalty and feature sub-sampling keep the train/validation gap small.
    for leaves in (7, 15):
        for min_leaf in (300, 500):
            for max_feat in (0.5, 1.0):
                candidates[f"HGB leaves={leaves} min_leaf={min_leaf} max_feat={max_feat}"] = make_hgb(
                    learning_rate=0.05, max_iter=200, max_leaf_nodes=leaves,
                    min_samples_leaf=min_leaf, max_features=max_feat)

    results, fitted = [], {}
    for name, model in candidates.items():
        model.fit(Xtr, ytr)
        m_tr = metrics(ytr, model.predict_proba(Xtr)[:, 1])
        m_va = metrics(yva, model.predict_proba(Xva)[:, 1])
        results.append({"model": name, "train_pr_auc": m_tr["pr_auc"], "val_pr_auc": m_va["pr_auc"],
                        "train_roc_auc": m_tr["roc_auc"], "val_roc_auc": m_va["roc_auc"],
                        "overfit_gap_pr_auc": m_tr["pr_auc"] - m_va["pr_auc"]})
        fitted[name] = model
        print(f"  {name:<42} train PR-AUC={m_tr['pr_auc']:.4f}  val PR-AUC={m_va['pr_auc']:.4f}  "
              f"val ROC-AUC={m_va['roc_auc']:.4f}")
    res = pd.DataFrame(results).sort_values("val_pr_auc", ascending=False)
    best_name = res.iloc[0]["model"]
    best = fitted[best_name]
    print(f"\n  Selected: {best_name}  (train-val PR-AUC gap {res.iloc[0]['overfit_gap_pr_auc']:.4f})")

    print("\n" + "=" * 80)
    print("4. PROBABILITY CALIBRATION (isotonic, fitted on validation)")
    print("=" * 80)
    raw_va = best.predict_proba(Xva)[:, 1]
    calibrated = CalibratedClassifierCV(FrozenEstimator(best), method="isotonic")
    calibrated.fit(Xva, yva)
    p_va = calibrated.predict_proba(Xva)[:, 1]
    print(f"  val Brier raw={brier_score_loss(yva, raw_va):.5f} -> calibrated={brier_score_loss(yva, p_va):.5f}")

    thresholds = {"high": threshold_for_max_f1(yva, p_va),
                  "moderate": threshold_for_recall(yva, p_va, MODERATE_RECALL_TARGET)}
    thresholds["moderate"] = min(thresholds["moderate"], thresholds["high"])
    print(f"  High-risk threshold (max F1 on val): {thresholds['high']:.4f}")
    print(f"  Moderate-risk threshold ({MODERATE_RECALL_TARGET:.0%} recall on val): {thresholds['moderate']:.4f}")

    print("\n" + "=" * 80)
    print("5. FINAL HOLD-OUT TEST (2014J, never used before)")
    print("=" * 80)
    p_te = calibrated.predict_proba(Xte)[:, 1]
    m_te = metrics(yte, p_te)
    prev = yte.mean()
    pred = (p_te >= thresholds["high"]).astype(int)
    top10 = p_te >= np.quantile(p_te, 0.90)
    print(f"  ROC-AUC          : {m_te['roc_auc']:.4f}")
    print(f"  PR-AUC           : {m_te['pr_auc']:.4f}   (random = prevalence {prev:.4f}, lift x{m_te['pr_auc'] / prev:.1f})")
    print(f"  Brier score      : {m_te['brier']:.5f}   (no-skill {prev * (1 - prev):.5f})")
    print(f"  Log-loss         : {log_loss(yte, np.clip(p_te, 1e-6, 1 - 1e-6)):.4f}")
    print(f"  @High threshold  : precision={precision_score(yte, pred, zero_division=0):.3f} "
          f"recall={recall_score(yte, pred):.3f} F1={f1_score(yte, pred):.3f} flagged={pred.mean():.2%}")
    print(f"  Top-10% riskiest : capture {yte[top10].sum() / yte.sum():.1%} of all withdrawals "
          f"(precision {yte[top10].mean():.1%})")
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    print(f"  Confusion @High  : TN={tn:,} FP={fp:,} FN={fn:,} TP={tp:,}")
    tier_report("test", yte, p_te, thresholds)

    print("\nCalibration on test (predicted vs observed by risk decile)")
    dec = pd.qcut(pd.Series(p_te).rank(method="first"), 10, labels=False)
    cal = pd.DataFrame({"decile": dec + 1, "p": p_te, "y": yte}).groupby("decile").agg(
        mean_predicted=("p", "mean"), observed_rate=("y", "mean"), n=("y", "size"))
    print(cal.to_string(formatters={"mean_predicted": "{:.3%}".format, "observed_rate": "{:.3%}".format}))

    print("\nTest ROC-AUC by snapshot day / module")
    by_day = te.assign(p=p_te).groupby("snapshot_day").apply(
        lambda g: pd.Series({"rows": len(g), "positives": g[TARGET].sum(),
                             "roc_auc": roc_auc_score(g[TARGET], g["p"]) if g[TARGET].nunique() > 1 else np.nan}),
        include_groups=False)
    print(by_day.round(4).to_string())
    by_mod = te.assign(p=p_te).groupby("code_module").apply(
        lambda g: pd.Series({"rows": len(g), "positives": g[TARGET].sum(),
                             "roc_auc": roc_auc_score(g[TARGET], g["p"]) if g[TARGET].nunique() > 1 else np.nan}),
        include_groups=False)
    print(by_mod.round(4).to_string())

    print("\nPermutation importance on test (drop in PR-AUC, 20k-row sample)")
    samp = te.sample(n=min(20000, len(te)), random_state=RANDOM_STATE)
    pi = permutation_importance(calibrated, samp[FEATURES], samp[TARGET], scoring="average_precision",
                                n_repeats=3, random_state=RANDOM_STATE)
    imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
    print(imp.head(15).round(4).to_string())

    print("\n" + "=" * 80)
    print("6. ENGAGEMENT SCORE SANITY CHECK")
    print("=" * 80)
    reference = build_reference_quantiles(tr)
    sample_te = te.sample(n=min(15000, len(te)), random_state=RANDOM_STATE)
    eng = np.array([engagement_profile(r, reference)["overall_engagement_score"]
                    for r in sample_te[FEATURES].to_dict("records")])
    print(f"  ROC-AUC of (100 - engagement score) for withdrawal on test sample: "
          f"{roc_auc_score(sample_te[TARGET], 100 - eng):.4f}")
    print("  (the rule-based score is meaningful but weaker than the ML risk; it is a descriptor, not a predictor)")

    cohort_ref = tr.assign(cm=np.expm1(np.log1p(tr["clicks_last_14d"]) - tr["clicks_vs_cohort_log"])) \
        .groupby("snapshot_day")["cm"].median().round(2).to_dict()

    bundle = {
        "model": calibrated,
        "model_name": best_name,
        "features": FEATURES,
        "target": TARGET,
        "horizon_days": prep.HORIZON_DAYS,
        "marking_lag_days": prep.MARKING_LAG_DAYS,
        "thresholds": thresholds,
        "train_prevalence": float(ytr.mean()),
        "engagement_reference": reference,
        "cohort_median_reference": {int(k): float(v) for k, v in cohort_ref.items()},
        "splits": {"train": TRAIN_PRESENTATIONS, "val": VAL_PRESENTATIONS, "test": TEST_PRESENTATIONS},
        "test_metrics": {k: round(float(v), 5) for k, v in m_te.items()},
        "sklearn_version": __import__("sklearn").__version__,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"\nSaved model bundle -> {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.2f} MB)")

    print("\n" + "=" * 80)
    print("7. EXAMPLE STUDENT PROFILE (highest-risk test snapshot)")
    print("=" * 80)
    i = int(np.argmax(p_te))
    row = te.iloc[i]
    prof = engagement_profile(row[FEATURES].to_dict(), reference)
    reasons, action = advisor_guidance(row[FEATURES].to_dict())
    print(f"  Enrolment            : {row['enrollment_id']}  (day {row['snapshot_day']})")
    print(f"  28-day withdrawal risk: {p_te[i]:.1%}  -> tier {risk_tier(p_te[i], thresholds)}")
    print(f"  Engagement score     : {prof['overall_engagement_score']} ({prof['engagement_level']})")
    print(f"  Sub-scores           : {prof['sub_scores']}")
    print(f"  Trend                : {prof['trend_direction']}")
    for r in reasons:
        print(f"  - {r}")
    print(f"  Suggested action     : {action}")
    print(f"  Actual outcome       : {'withdrew within 28 days' if row[TARGET] else 'did not withdraw within 28 days'}")


if __name__ == "__main__":
    main()
