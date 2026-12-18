"""Train the Unified Persistence Correlator.

What the model does
-------------------
For each student-term it predicts the probability of continuing next term,
using only information available at the end of month 3. Four interpretable
logistic models (engagement, academic, financial, affect/support) each score
their own feature group; a meta logistic model then *correlates* those four
scores into one persistence estimate, and a Platt (sigmoid) calibration makes
the output a usable probability.

Gaps and leakage controls
-------------------------
* **Time-based evaluation.** Terms 1-4 train, term 5 calibrates and chooses
  the decision threshold, term 6 is an untouched future test set.
* **No label-derived inputs.** There are no formula-based risk scores as
  features or targets; the label is never used to build features.
* **Time-safe features.** Only months 1-3 are used; the trend is month 3 minus
  month 1; survey answers are carried forward, never backward.
* **Out-of-fold stacking.** The meta model is fitted on out-of-fold group
  scores (``GroupKFold`` by student), so it never sees scores produced by a
  model that was trained on the same row.
* **Preprocessing fitted on training rows only** (medians, means, scales).
* **Missing data handled explicitly**: median imputation plus missing-value
  indicators for GPA history, survey and feedback.
* **Proper metrics**: ROC AUC, PR AUC (for leavers), Brier score, calibration
  error, and a threshold chosen on validation data to favour recall (F2).
* **Sensitive attributes** (``Gender``, ``Department``) are never features.
* **Safe artifact.** The pickle holds only plain Python types (dicts, lists,
  floats, strings). ``app.py`` loads it with an unpickler that forbids every
  class and function, so loading it cannot execute code.

Run from anywhere (paths resolve relative to this file)::

    python model/unified-persistence-correlator-train.py

Only the model pickle is written; all results print to the terminal.
Results on synthetic data demonstrate the pipeline, not real-world accuracy.
"""

from __future__ import annotations

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "unified-persistence-correlator-dataset.csv"
DEFAULT_MODEL = ROOT / "model" / "unified-persistence-correlator-model.pkl"

PREDICTION_MONTH = 3
TRAIN_TERMS = (1, 2, 3, 4)
VALID_TERM = 5
TEST_TERM = 6
TARGET = "Persistence_Next_Term"
AUDIT_COLUMNS = ["Gender", "Department"]      # never used as features
MODEL_VERSION = "2.0"

# Fields an upstream system supplies (any may be missing).
RAW_FIELDS = [
    "Avg_Monthly_Logins", "Login_Trend", "Weekly_Active_Hours", "Assignment_Submission_Rate",
    "Lecture_Attendance_Rate", "Days_Since_Last_Login", "Current_GPA", "Failed_Subject_Count",
    "Assessment_Average", "Credits_Enrolled", "Study_Year", "Outstanding_Fee_Ratio",
    "Scholarship_Ratio", "Fee_Payment_Delay_Days", "Feedback_Sentiment_Score",
    "Academic_Stress_Survey_Score", "Support_Request_Count", "Counseling_Session_Count",
]
# Indicator name -> raw field whose absence it records.
MISSING_INDICATORS = {
    "Gpa_Missing": "Current_GPA",
    "Feedback_Missing": "Feedback_Sentiment_Score",
    "Survey_Missing": "Academic_Stress_Survey_Score",
}
FEATURE_GROUPS = {
    "engagement": ["Avg_Monthly_Logins", "Login_Trend", "Weekly_Active_Hours",
                   "Assignment_Submission_Rate", "Lecture_Attendance_Rate", "Days_Since_Last_Login"],
    "academic": ["Current_GPA", "Failed_Subject_Count", "Assessment_Average", "Credits_Enrolled",
                 "Study_Year", "Gpa_Missing"],
    "financial": ["Outstanding_Fee_Ratio", "Scholarship_Ratio", "Fee_Payment_Delay_Days"],
    "affect": ["Feedback_Sentiment_Score", "Academic_Stress_Survey_Score", "Support_Request_Count",
               "Counseling_Session_Count", "Feedback_Missing", "Survey_Missing"],
}
ALL_FEATURES = [c for cols in FEATURE_GROUPS.values() for c in cols]


# ---------------------------------------------------------------------------
# Time-safe feature construction
# ---------------------------------------------------------------------------

def add_missing_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Add 0/1 columns recording which source fields are missing.

    Parameters
    ----------
    frame : pandas.DataFrame
        Table containing the raw fields named in ``MISSING_INDICATORS``.

    Returns
    -------
    pandas.DataFrame
        The same table with indicator columns added.
    """
    for indicator, source in MISSING_INDICATORS.items():
        frame[indicator] = frame[source].isna().astype(float)
    return frame


def build_snapshots(raw: pd.DataFrame, month: int = PREDICTION_MONTH) -> pd.DataFrame:
    """Turn monthly rows into one leakage-free snapshot per student-term.

    Only months up to ``month`` are read. Student-terms missing any of those
    months are dropped. Survey and feedback answers are carried forward
    within a term (last observation carried forward), never backward.

    Parameters
    ----------
    raw : pandas.DataFrame
        Student-term-month records.
    month : int, default=3
        Prediction month; later months are discarded before any feature work.

    Returns
    -------
    pandas.DataFrame
        One row per student-term with ``RAW_FIELDS``, missing indicators,
        audit columns, term identifiers, and the target.
    """
    data = raw[raw["Month"] <= month].sort_values(["Student_ID", "Term_Index", "Month"]).copy()
    keys = ["Student_ID", "Term_Index"]
    complete = data.groupby(keys)["Month"].transform("nunique") == month
    data = data[complete].copy()
    for column in ("Feedback_Sentiment_Score", "Academic_Stress_Survey_Score"):
        data[column] = data.groupby(keys)[column].ffill()

    first = data[data["Month"] == 1].set_index(keys)
    last = data[data["Month"] == month].set_index(keys)
    means = data.groupby(keys)["LMS_Login_Count"].mean()

    snap = pd.DataFrame(index=last.index)
    snap["Avg_Monthly_Logins"] = means
    # Relative (log-ratio) trend so it is not dominated by a student's login level.
    snap["Login_Trend"] = np.log1p(last["LMS_Login_Count"]) - np.log1p(first["LMS_Login_Count"])
    # Outstanding balance as a share of what the student actually owes (tuition minus scholarship).
    net_payable = (last["Tuition_Fee"] - last["Scholarship_Amount"]).clip(lower=1)
    snap["Outstanding_Fee_Ratio"] = last["Outstanding_Fee"] / net_payable
    snap["Scholarship_Ratio"] = last["Scholarship_Amount"] / last["Tuition_Fee"]
    for column in ("Weekly_Active_Hours", "Assignment_Submission_Rate", "Lecture_Attendance_Rate",
                   "Days_Since_Last_Login", "Current_GPA", "Failed_Subject_Count", "Assessment_Average",
                   "Credits_Enrolled", "Study_Year", "Fee_Payment_Delay_Days", "Feedback_Sentiment_Score",
                   "Academic_Stress_Survey_Score", "Support_Request_Count", "Counseling_Session_Count"):
        snap[column] = last[column]
    snap = add_missing_indicators(snap)
    for column in AUDIT_COLUMNS + ["Term"]:
        snap[column] = last[column]
    snap[TARGET] = last[TARGET].astype(int)
    return snap.reset_index()


def split_by_term(snaps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split snapshots into train, validation and test by calendar term.

    Parameters
    ----------
    snaps : pandas.DataFrame
        Output of :func:`build_snapshots`.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]
        Training terms, the calibration/threshold term, and the future test
        term, in chronological order.
    """
    train = snaps[snaps["Term_Index"].isin(TRAIN_TERMS)].reset_index(drop=True)
    valid = snaps[snaps["Term_Index"] == VALID_TERM].reset_index(drop=True)
    test = snaps[snaps["Term_Index"] == TEST_TERM].reset_index(drop=True)
    if train.empty or valid.empty or test.empty:
        raise ValueError("Dataset must contain all train, validation and test terms")
    return train, valid, test


# ---------------------------------------------------------------------------
# Group models, stacking, calibration
# ---------------------------------------------------------------------------

def sigmoid(z):
    """Return the numerically bounded logistic function of ``z``."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit_group_model(x: np.ndarray, y: np.ndarray, features: list[str], c: float = 0.5) -> dict:
    """Fit median-impute, standardize, then logistic regression for one group.

    All statistics come from the rows passed in (the training rows).

    Parameters
    ----------
    x : numpy.ndarray
        Feature matrix that may contain NaN.
    y : numpy.ndarray
        Binary labels (1 = persists).
    features : list[str]
        Column names, in matrix order.
    c : float, default=0.5
        Inverse L2 regularization strength.

    Returns
    -------
    dict
        Plain-Python model: medians, mean, scale, coefficients, intercept.
    """
    medians = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    filled = np.where(np.isnan(x), medians, x)
    mean, scale = filled.mean(axis=0), filled.std(axis=0)
    scale[scale == 0] = 1.0
    clf = LogisticRegression(C=c, max_iter=2000).fit((filled - mean) / scale, y)
    return {"features": list(features), "medians": medians.tolist(), "mean": mean.tolist(),
            "scale": scale.tolist(), "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}


def group_logit(model: dict, x: np.ndarray) -> np.ndarray:
    """Return the log-odds of persistence from one fitted group model.

    Parameters
    ----------
    model : dict
        Output of :func:`fit_group_model`.
    x : numpy.ndarray
        Feature matrix that may contain NaN.

    Returns
    -------
    numpy.ndarray
        One logit per row.
    """
    filled = np.where(np.isnan(x), np.asarray(model["medians"]), x)
    scaled = (filled - np.asarray(model["mean"])) / np.asarray(model["scale"])
    return scaled @ np.asarray(model["coef"]) + model["intercept"]


def group_matrix(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Extract a float matrix for ``features`` from ``frame``.

    Parameters
    ----------
    frame : pandas.DataFrame
        Snapshot table.
    features : list[str]
        Columns to extract.

    Returns
    -------
    numpy.ndarray
        Float matrix with NaN for missing values.
    """
    return frame[features].to_numpy(dtype=float)


def stack_scores(groups: dict, frame: pd.DataFrame) -> np.ndarray:
    """Score every group on ``frame`` and return the logit matrix.

    Parameters
    ----------
    groups : dict
        Fitted group models keyed by group name.
    frame : pandas.DataFrame
        Snapshot table.

    Returns
    -------
    numpy.ndarray
        Matrix with one logit column per group, in ``groups`` order.
    """
    return np.column_stack([group_logit(model, group_matrix(frame, model["features"]))
                            for model in groups.values()])


def fit_stack(train: pd.DataFrame, seed: int = 42, folds: int = 5) -> dict:
    """Fit group models and a meta model using out-of-fold group scores.

    Parameters
    ----------
    train : pandas.DataFrame
        Training snapshots (several terms; students may repeat).
    seed : int, default=42
        Reserved for reproducibility of any future randomized step.
    folds : int, default=5
        Number of student-grouped folds for out-of-fold scoring.

    Returns
    -------
    dict
        ``{"groups": ..., "meta": ...}`` with plain-Python parameters.
    """
    y = train[TARGET].to_numpy(dtype=int)
    oof = np.zeros((len(train), len(FEATURE_GROUPS)))
    for fit_idx, hold_idx in GroupKFold(n_splits=folds).split(train, y, groups=train["Student_ID"]):
        for col, features in enumerate(FEATURE_GROUPS.values()):
            model = fit_group_model(group_matrix(train.iloc[fit_idx], features), y[fit_idx], features)
            oof[hold_idx, col] = group_logit(model, group_matrix(train.iloc[hold_idx], features))
    meta = LogisticRegression(C=1.0, max_iter=2000).fit(oof, y)
    groups = {name: fit_group_model(group_matrix(train, features), y, features)
              for name, features in FEATURE_GROUPS.items()}
    return {"groups": groups, "meta": {"coef": meta.coef_[0].tolist(), "intercept": float(meta.intercept_[0])}}


def meta_logit(stack: dict, frame: pd.DataFrame) -> np.ndarray:
    """Combine group scores with the meta model into one raw logit.

    Parameters
    ----------
    stack : dict
        Output of :func:`fit_stack`.
    frame : pandas.DataFrame
        Snapshot table.

    Returns
    -------
    numpy.ndarray
        Uncalibrated log-odds of persistence per row.
    """
    return stack_scores(stack["groups"], frame) @ np.asarray(stack["meta"]["coef"]) + stack["meta"]["intercept"]


def fit_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit sigmoid calibration ``p = sigmoid(a * logit + b)``.

    Parameters
    ----------
    logits : numpy.ndarray
        Raw meta logits from data not used to fit the stack.
    y : numpy.ndarray
        Binary labels aligned with ``logits``.

    Returns
    -------
    tuple[float, float]
        Slope ``a`` and intercept ``b``.
    """
    clf = LogisticRegression(C=1e6, max_iter=2000).fit(logits.reshape(-1, 1), y)
    return float(clf.coef_[0][0]), float(clf.intercept_[0])


def predict_probability(stack: dict, calibration: tuple[float, float], frame: pd.DataFrame) -> np.ndarray:
    """Return calibrated persistence probabilities.

    Parameters
    ----------
    stack : dict
        Output of :func:`fit_stack`.
    calibration : tuple[float, float]
        Platt slope and intercept.
    frame : pandas.DataFrame
        Snapshot table.

    Returns
    -------
    numpy.ndarray
        Probability of persisting for each row.
    """
    return sigmoid(calibration[0] * meta_logit(stack, frame) + calibration[1])


# ---------------------------------------------------------------------------
# Metrics and threshold selection
# ---------------------------------------------------------------------------

def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Return equal-width expected calibration error.

    Parameters
    ----------
    y : numpy.ndarray
        Binary labels.
    p : numpy.ndarray
        Predicted probabilities.
    bins : int, default=10
        Number of probability bins.

    Returns
    -------
    float
        Weighted mean absolute gap between confidence and observed rate.
    """
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def leaver_metrics(y: np.ndarray, p: np.ndarray, risk_threshold: float) -> dict[str, float]:
    """Compute discrimination, calibration and thresholded metrics.

    The positive class here is *leaving* (label 0), because that is the
    outcome the early-warning system tries to catch.

    Parameters
    ----------
    y : numpy.ndarray
        Persistence labels (1 = persists).
    p : numpy.ndarray
        Predicted probability of persisting.
    risk_threshold : float
        Flag a student when ``1 - p`` is at least this value.

    Returns
    -------
    dict[str, float]
        ROC AUC, PR AUC, Brier, log loss, ECE, precision, recall, F2 and
        flagged share.
    """
    leave, risk = 1 - y, 1 - p
    flagged = risk >= risk_threshold
    tp = float(np.sum(flagged & (leave == 1)))
    precision = tp / max(flagged.sum(), 1)
    recall = tp / max(leave.sum(), 1)
    f2 = 5 * precision * recall / max(4 * precision + recall, 1e-12)
    return {"roc_auc": float(roc_auc_score(leave, risk)), "pr_auc": float(average_precision_score(leave, risk)),
            "brier": float(brier_score_loss(leave, risk)), "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
            "ece": expected_calibration_error(y, p), "precision": precision, "recall": recall,
            "f2": f2, "flagged_share": float(flagged.mean())}


def choose_risk_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Pick the risk threshold that maximizes F2 for leavers on validation data.

    Parameters
    ----------
    y : numpy.ndarray
        Validation persistence labels.
    p : numpy.ndarray
        Calibrated persistence probabilities.

    Returns
    -------
    float
        Risk threshold in ``1 - p`` units.
    """
    best_threshold, best_f2 = 0.5, -1.0
    for threshold in np.arange(0.05, 0.60, 0.01):
        f2 = leaver_metrics(y, p, float(threshold))["f2"]
        if f2 > best_f2:
            best_threshold, best_f2 = float(threshold), f2
    return round(best_threshold, 2)


def to_plain(value):
    """Recursively convert NumPy scalars and arrays to plain Python types.

    The model pickle must contain only dicts, lists, floats, ints, bools and
    strings so the API can load it without importing any class.

    Parameters
    ----------
    value : object
        Nested structure that may contain NumPy values.

    Returns
    -------
    object
        The same structure using only built-in types.
    """
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def print_metrics(title: str, metrics: dict[str, float]) -> None:
    """Print a metric dictionary on one block.

    Parameters
    ----------
    title : str
        Heading text.
    metrics : dict[str, float]
        Metric names and values.
    """
    print(f"{title}")
    print("  " + " | ".join(f"{k}={v:.3f}" for k, v in metrics.items()))


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Build snapshots, fit the stack, calibrate, evaluate, and save the model.

    Raises
    ------
    SystemExit
        If the dataset path is invalid.
    ValueError
        If required columns or terms are missing.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Dataset not found: {args.data}. Run the generator first.")

    raw = pd.read_csv(args.data)
    snaps = build_snapshots(raw)
    train, valid, test = split_by_term(snaps)
    print(f"Snapshots (month {PREDICTION_MONTH}): train={len(train):,} (terms {list(TRAIN_TERMS)}), "
          f"validation={len(valid):,} (term {VALID_TERM}), test={len(test):,} (term {TEST_TERM})")
    print(f"Persistence rate: train={train[TARGET].mean():.1%}, validation={valid[TARGET].mean():.1%}, "
          f"test={test[TARGET].mean():.1%}")

    stack = fit_stack(train, seed=args.seed)
    valid_logit = meta_logit(stack, valid)
    calibration = fit_platt(valid_logit, valid[TARGET].to_numpy())
    p_valid = predict_probability(stack, calibration, valid)
    risk_threshold = choose_risk_threshold(valid[TARGET].to_numpy(), p_valid)

    valid_metrics = leaver_metrics(valid[TARGET].to_numpy(), p_valid, risk_threshold)
    p_test = predict_probability(stack, calibration, test)
    test_metrics = leaver_metrics(test[TARGET].to_numpy(), p_test, risk_threshold)
    base = 1 - train[TARGET].mean()
    print(f"\nRisk threshold chosen on validation (max F2 for leavers): {risk_threshold:.2f}")
    print_metrics("Validation (term used for calibration/threshold):", valid_metrics)
    print_metrics("TEST (future term, never used for fitting or tuning):", test_metrics)
    print(f"  Reference: constant-base-rate Brier = {base * (1 - base):.3f}, leaver base rate = {1 - test[TARGET].mean():.1%}")
    print("\nMeta-model weights on group logits (positive = pushes toward persisting):")
    for name, weight in zip(stack["groups"], stack["meta"]["coef"]):
        print(f"  {name:<11} {weight:+.3f}")

    bounds = {c: [float(train[c].min()), float(train[c].max())] for c in RAW_FIELDS}
    artifact = {
        "version": MODEL_VERSION,
        "prediction_month": PREDICTION_MONTH,
        "raw_fields": RAW_FIELDS,
        "missing_indicators": MISSING_INDICATORS,
        "groups": stack["groups"],
        "meta": stack["meta"],
        "calibration": {"slope": calibration[0], "intercept": calibration[1]},
        "risk_threshold": risk_threshold,
        "feature_bounds": bounds,
        "trained_terms": sorted(train["Term"].unique().tolist()),
        "metrics": {"validation": valid_metrics, "test": test_metrics},
        "notes": "Trained on synthetic data. Scores support human review; they are not decisions.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        pickle.dump(to_plain(artifact), handle)
    print(f"\nModel saved to: {args.output}")


if __name__ == "__main__":
    main()
