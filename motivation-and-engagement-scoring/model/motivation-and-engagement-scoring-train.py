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
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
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
BOOTSTRAP_REPLICATES = int(os.environ.get("MES_BOOTSTRAP_REPLICATES", "200"))
if BOOTSTRAP_REPLICATES < 20:
    raise ValueError("MES_BOOTSTRAP_REPLICATES must be at least 20")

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


def expected_calibration_error(y, p, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total, ece = len(y), 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if mask.any():
            ece += mask.sum() / total * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def calibration_intercept_slope(y, p) -> dict:
    logits = np.log(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6) /
                    (1 - np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(logits, y)
    return {"intercept": float(model.intercept_[0]), "slope": float(model.coef_[0, 0])}


def evaluate_subgroups(y, p, groups, threshold: float, minimum_n: int = 100) -> dict:
    """Evaluate only supplied, approved group labels; suppress small groups."""
    if groups is None:
        return {"status": "NOT EVALUATED", "reason": "approved subgroup labels unavailable", "groups": {}}
    s = pd.Series(groups).reset_index(drop=True)
    y, p = np.asarray(y), np.asarray(p)
    if len(s) != len(y):
        raise ValueError("subgroup labels must align with evaluation observations")
    result = {}
    for value, idx in s.groupby(s).groups.items():
        idx = np.asarray(list(idx), dtype=int)
        key = str(value)
        if len(idx) < minimum_n or np.unique(y[idx]).size < 2:
            result[key] = {"status": "INSUFFICIENT EVIDENCE", "n": int(len(idx)),
                           "minimum_n": minimum_n}
            continue
        pred = p[idx] >= threshold
        tn, fp, fn, tp = confusion_matrix(y[idx], pred, labels=[0, 1]).ravel()
        result[key] = {"status": "EVALUATED", "n": int(len(idx)),
                       "roc_auc": float(roc_auc_score(y[idx], p[idx])),
                       "pr_auc": float(average_precision_score(y[idx], p[idx])),
                       "precision": float(precision_score(y[idx], pred, zero_division=0)),
                       "recall": float(recall_score(y[idx], pred, zero_division=0)),
                       "false_positive_rate": float(fp / max(fp + tn, 1)),
                       "false_negative_rate": float(fn / max(fn + tp, 1)),
                       "brier": float(brier_score_loss(y[idx], p[idx])),
                       "alert_rate": float(pred.mean())}
    return {"status": "EVALUATED WITH QUALIFICATIONS", "minimum_n": minimum_n, "groups": result}


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def refresh_checksums() -> None:
    paths = ["README.md", "pyproject.toml", "app.py", "model/motivation-and-engagement-scoring-model.pkl",
             "model/motivation-and-engagement-scoring-test.py", "model/motivation-and-engagement-scoring-train.py",
             "data/motivation-and-engagement-scoring-dataset.csv",
             "data/motivation-and-engagement-scoring-dataset-preprocessing.py", "data/intake-manifest.json",
             "data/evaluation-manifest.json", "uv.lock"]
    content = "".join(f"{hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()}  ./{rel}\n" for rel in paths)
    _atomic_bytes(ROOT / "sha256-checksums.txt", content.encode())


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
        observations="size", withdrawals="sum", withdrawal_rate="mean")
    rep["share_of_all_withdrawals"] = rep["withdrawals"] / max(y.sum(), 1)
    rep = rep.reindex(["High", "Moderate", "Low"]).fillna(0)
    print(f"\nRisk tiers on {name}")
    print(rep.to_string(formatters={"withdrawal_rate": "{:.1%}".format,
                                    "share_of_all_withdrawals": "{:.1%}".format}))


def _stable_bucket(student_id: int, seed: int = RANDOM_STATE) -> int:
    payload = f"{seed}:{int(student_id)}".encode()
    return int(hashlib.sha256(payload).hexdigest()[:8], 16) % 100


def student_level_partitions(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Chronological deterministic partitions with mutually exclusive students."""
    if not {"id_student", "code_presentation", TARGET}.issubset(df.columns):
        raise ValueError("partition input lacks student, presentation, or target columns")
    train_mask = df.code_presentation.isin(TRAIN_PRESENTATIONS)
    train_ids = set(df.loc[train_mask, "id_student"].astype(int))
    val_candidates = df[df.code_presentation.isin(VAL_PRESENTATIONS) & ~df.id_student.astype(int).isin(train_ids)]
    buckets = val_candidates.id_student.astype(int).map(_stable_bucket)
    model_ids = set(val_candidates.loc[buckets < 20, "id_student"].astype(int))
    calibration_ids = set(val_candidates.loc[(buckets >= 20) & (buckets < 40), "id_student"].astype(int))
    threshold_ids = set(val_candidates.loc[buckets >= 40, "id_student"].astype(int))
    excluded = train_ids | model_ids | calibration_ids | threshold_ids
    test_candidates = df[df.code_presentation.isin(TEST_PRESENTATIONS) & ~df.id_student.astype(int).isin(excluded)]
    parts = {
        "train": df[train_mask & df.id_student.astype(int).isin(train_ids)].copy(),
        "validation": val_candidates[val_candidates.id_student.astype(int).isin(model_ids)].copy(),
        "calibration": val_candidates[val_candidates.id_student.astype(int).isin(calibration_ids)].copy(),
        "threshold": val_candidates[val_candidates.id_student.astype(int).isin(threshold_ids)].copy(),
        "test": test_candidates.copy(),
    }
    names = list(parts)
    ids = {name: set(part.id_student.astype(int)) for name, part in parts.items()}
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            if ids[name] & ids[other]:
                raise AssertionError(f"student overlap between {name} and {other}")
    if any(part.empty or part[TARGET].nunique() != 2 for part in parts.values()):
        raise ValueError("student-level partition lacks rows or both target classes; suitable data is required")
    return parts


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

    parts = student_level_partitions(df)
    tr, va, cal, threshold, te = (parts[k] for k in
                                  ("train", "validation", "calibration", "threshold", "test"))
    print("\n" + "=" * 80)
    print("2. CHRONOLOGICAL STUDENT-LEVEL SPLIT")
    print("=" * 80)
    for name, part in parts.items():
        print(f"  {name:<11} rows={len(part):>7,} students={part.id_student.nunique():>6,} "
              f"positives={part[TARGET].sum():>5,} ({part[TARGET].mean():.2%})")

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
    print("4. PROBABILITY CALIBRATION (separate calibration students)")
    print("=" * 80)
    raw_va = best.predict_proba(Xva)[:, 1]
    calibrated = CalibratedClassifierCV(FrozenEstimator(best), method="isotonic")
    Xcal, ycal = cal[FEATURES], cal[TARGET].to_numpy()
    calibrated.fit(Xcal, ycal)
    p_cal = calibrated.predict_proba(Xcal)[:, 1]
    print(f"  calibration Brier raw={brier_score_loss(ycal, best.predict_proba(Xcal)[:, 1]):.5f} -> "
          f"calibrated={brier_score_loss(ycal, p_cal):.5f}")

    Xthreshold, ythreshold = threshold[FEATURES], threshold[TARGET].to_numpy()
    p_threshold = calibrated.predict_proba(Xthreshold)[:, 1]
    thresholds = {"high": threshold_for_max_f1(ythreshold, p_threshold),
                  "moderate": threshold_for_recall(ythreshold, p_threshold, MODERATE_RECALL_TARGET)}
    thresholds["moderate"] = min(thresholds["moderate"], thresholds["high"])
    print(f"  High-risk threshold (max F1 on threshold partition): {thresholds['high']:.4f}")
    print(f"  Moderate-risk threshold ({MODERATE_RECALL_TARGET:.0%} recall on threshold partition): {thresholds['moderate']:.4f}")

    print("\n" + "=" * 80)
    print("5. FINAL HOLD-OUT TEST (2014J, never used before)")
    print("=" * 80)
    inference_started = time.perf_counter()
    p_te = calibrated.predict_proba(Xte)[:, 1]
    model_inference_seconds = time.perf_counter() - inference_started
    m_te = metrics(yte, p_te)
    cluster_positions = te.groupby("id_student", sort=False).indices
    cluster_ids = np.asarray(list(cluster_positions.keys()))
    rng = np.random.default_rng(RANDOM_STATE)
    boot = {name: [] for name in ("roc_auc", "pr_auc", "brier")}
    test_pred = (p_te >= thresholds["high"]).astype(int)
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_ids = rng.choice(cluster_ids, size=len(cluster_ids), replace=True)
        positions = np.concatenate([cluster_positions[int(sid)] for sid in sampled_ids])
        by, bp = yte[positions], p_te[positions]
        if np.unique(by).size == 2:
            boot["roc_auc"].append(float(roc_auc_score(by, bp)))
            boot["pr_auc"].append(float(average_precision_score(by, bp)))
            boot["brier"].append(float(brier_score_loss(by, bp)))
            bpred = bp >= thresholds["high"]
            boot.setdefault("precision", []).append(float(precision_score(by, bpred, zero_division=0)))
            boot.setdefault("recall", []).append(float(recall_score(by, bpred, zero_division=0)))
            b_tn, b_fp, b_fn, b_tp = confusion_matrix(by, bpred, labels=[0, 1]).ravel()
            boot.setdefault("false_positive_rate", []).append(float(b_fp / max(b_fp + b_tn, 1)))
            boot.setdefault("false_negative_rate", []).append(float(b_fn / max(b_fn + b_tp, 1)))
            boot.setdefault("f1", []).append(float(f1_score(by, bpred, zero_division=0)))
    metric_ci = {name: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
                 for name, values in boot.items() if values}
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
    calibration_metrics = {"brier": float(m_te["brier"]),
                           "expected_calibration_error_10_equal_width_bins": expected_calibration_error(yte, p_te),
                           "intercept_slope": calibration_intercept_slope(yte, p_te),
                           "limitations": "calibration measures are computed on one historical held-out cohort"}
    print(f"  Confusion @High  : TN={tn:,} FP={fp:,} FN={fn:,} TP={tp:,}")
    tier_report("test", yte, p_te, thresholds)

    baseline_threshold = threshold_for_max_f1(ythreshold, threshold["days_since_last_activity"].to_numpy())
    baseline_score = te["days_since_last_activity"].to_numpy(dtype=float)
    baseline_pred = (baseline_score >= baseline_threshold).astype(int)
    btn, bfp, bfn, btp = confusion_matrix(yte, baseline_pred).ravel()
    baseline_report = {
        "name": "recent-inactivity rule",
        "rule": "flag if days_since_last_activity >= threshold; threshold selected on independent threshold students",
        "threshold_days": float(baseline_threshold),
        "roc_auc": float(roc_auc_score(yte, baseline_score)),
        "pr_auc": float(average_precision_score(yte, baseline_score)),
        "precision": float(precision_score(yte, baseline_pred, zero_division=0)),
        "recall": float(recall_score(yte, baseline_pred, zero_division=0)),
        "f1": float(f1_score(yte, baseline_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(btn), "fp": int(bfp), "fn": int(bfn), "tp": int(btp)},
        "coverage": 1.0, "abstention_rate": 0.0,
        "operational_complexity": "single threshold on days_since_last_activity",
        "latency_seconds_for_test_partition": None,
    }
    baseline_started = time.perf_counter()
    (baseline_score >= baseline_threshold).astype(int)
    baseline_report["latency_seconds_for_test_partition"] = time.perf_counter() - baseline_started
    print(f"\nInactivity baseline on identical test observations: threshold={baseline_threshold:.1f} days "
          f"ROC-AUC={baseline_report['roc_auc']:.4f} PR-AUC={baseline_report['pr_auc']:.4f} "
          f"precision={baseline_report['precision']:.3f} recall={baseline_report['recall']:.3f} "
          f"FP={bfp:,} FN={bfn:,}")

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

    print("\nPermutation importance on validation (drop in PR-AUC, 20k-row sample)")
    samp = va.sample(n=min(20000, len(va)), random_state=RANDOM_STATE)
    pi = permutation_importance(calibrated, samp[FEATURES], samp[TARGET], scoring="average_precision",
                                n_repeats=3, random_state=RANDOM_STATE)
    imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
    print(imp.head(15).round(4).to_string())

    print("\n" + "=" * 80)
    print("6. ENGAGEMENT SCORE SANITY CHECK")
    print("=" * 80)
    reference = build_reference_quantiles(tr)
    monitoring_reference = {}
    for feature in FEATURES:
        values = pd.to_numeric(tr[feature], errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        cuts = np.quantile(finite, np.linspace(0.1, 0.9, 9)).tolist() if len(finite) else []
        counts = np.bincount(np.searchsorted(cuts, finite, side="right"), minlength=10) if len(finite) else np.zeros(10)
        shares = (counts / max(int(counts.sum()), 1)).tolist()
        monitoring_reference[feature] = {"missing_rate": float((~np.isfinite(values)).mean()),
                                         "decile_cuts": cuts,
                                         "bin_shares": shares}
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
        "cohort_reference_version": "training-cohort-2013-v1",
        "cohort_reference_effective_through": "2013J",
        "splits": {name: {"presentations": sorted(part["code_presentation"].astype(str).unique().tolist()),
                          "students": sorted(part["id_student"].astype(int).unique().tolist()),
                          "rows": int(len(part)), "positive_rows": int(part[TARGET].sum())}
                   for name, part in parts.items()},
        "random_state": RANDOM_STATE,
        "model_version": "2.2.0-student-disjoint-abstention",
        "model_type": type(best).__name__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest(),
        "feature_schema_sha256": hashlib.sha256(json.dumps(FEATURES, separators=(",", ":")).encode()).hexdigest(),
        "calibration_method": "isotonic; fitted on calibration partition only",
        "minimum_history_days": 14,
        "abstention_policy": "abstain unless caller asserts complete history and supplies at least 14 contiguous days",
        "monitoring_reference": monitoring_reference,
        "threshold_selection": {"partition": "threshold", "high_method": "maximum F1",
                                "moderate_method": f"minimum threshold for {MODERATE_RECALL_TARGET:.0%} recall"},
        "test_metrics": {**{k: round(float(v), 5) for k, v in m_te.items()}, **calibration_metrics,
                         "prevalence": round(float(prev), 5),
                         "accuracy": round(float((pred == yte).mean()), 5),
                         "precision": round(float(precision_score(yte, pred, zero_division=0)), 5),
                         "recall": round(float(recall_score(yte, pred, zero_division=0)), 5),
                         "f1": round(float(f1_score(yte, pred, zero_division=0)), 5),
                         "false_positive_rate": round(float(fp / max(fp + tn, 1)), 5),
                         "false_negative_rate": round(float(fn / max(fn + tp, 1)), 5),
                         "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                         "coverage": 1.0, "abstention_rate": 0.0},
        "sklearn_version": __import__("sklearn").__version__,
    }
    fd, model_tmp = tempfile.mkstemp(prefix=f".{MODEL_PATH.name}.", suffix=".tmp", dir=MODEL_PATH.parent)
    os.close(fd)
    try:
        joblib.dump(bundle, model_tmp, compress=3)
        with open(model_tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(model_tmp, MODEL_PATH)
    finally:
        if os.path.exists(model_tmp):
            os.unlink(model_tmp)
    print(f"\nSaved model bundle -> {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.2f} MB)")

    manifest = {
        "model_version": bundle["model_version"], "random_state": RANDOM_STATE,
        "split_method": "chronological presentation cohorts with deterministic SHA-256 student buckets",
        "student_disjoint": True,
        "partitions": {name: {"presentations": info["presentations"], "student_ids": info["students"],
                              "rows": info["rows"], "positive_rows": info["positive_rows"]}
                       for name, info in bundle["splits"].items()},
        "test_evaluation": {"dataset": "student-disjoint 2014J first-seen cohort", "observations": int(len(te)),
                            "students": int(te.id_student.nunique()), "positive": int(yte.sum()),
                            "negative": int((1-yte).sum()), "threshold": thresholds["high"],
                            "metrics": bundle["test_metrics"],
                            "calibration": calibration_metrics,
                            "alert_volume": {"flagged_observations": int(pred.sum()),
                                             "flagged_fraction": float(pred.mean()),
                                             "threshold_selection_method": "max F1 on threshold partition"},
                            "model_inference_seconds_for_partition": model_inference_seconds,
                            "confidence_intervals": {"method": f"{BOOTSTRAP_REPLICATES} student-cluster bootstrap replicates; percentile 95% interval",
                                                     "metrics": metric_ci}},
        "approval_thresholds": None,
        "production_approval": False,
        "fairness": evaluate_subgroups(yte, p_te, None, thresholds["high"]),
        "baseline": baseline_report,
        "low_precision_context": {"observed_precision": float(precision_score(yte, pred, zero_division=0)),
                                  "test_prevalence": float(prev), "observed_alert_fraction": float(pred.mean()),
                                  "interpretation": "low prevalence and threshold-specific false positives limit alert precision; predictions are not confirmed outcomes"},
        "limitations": ["Source archive lineage and acquisition date cannot be independently verified.",
                        "Institution-approved acceptance and fairness thresholds were not supplied.",
                        "Metrics are research evaluation results, not production approval."],
    }
    _atomic_bytes(ROOT / "data" / "evaluation-manifest.json",
                  (json.dumps(manifest, indent=2) + "\n").encode())
    refresh_checksums()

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
