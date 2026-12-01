"""Train the wellness-risk model.

    uv run python Models/predictive-campus-life-wellness-sentinel-train.py
    uv run python Models/predictive-campus-life-wellness-sentinel-train.py --data path/to/college_export.csv

Pipeline: ordinal-encode categoricals -> HistGradientBoosting (native NaN handling, so missing
real-world data is fine) -> isotonic probability calibration -> tuned alert thresholds.
Splits are by STUDENT (never by row) into train 70% / validation 15% / test 15%.
The test split is untouched until the final report.
"""
from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

# Keep this training entry point self-contained. The referenced `model` package
# was never included in the project, so define the shared columns and helpers here.
CLASSES = ("Low", "Medium", "High")
TARGET = "Risk_Tier"
CATEGORIES = {
    "Class_Standing": ("Freshman", "Sophomore", "Junior", "Senior"),
    "Major_Group": (
        "Arts_Humanities", "Business", "Education", "Engineering",
        "Health", "Sciences", "Social_Sciences", "Other",
    ),
    "Residence_Type": ("On-campus", "Off-campus", "Commuter"),
}
HORIZON_WEEKS = 4


@dataclass(frozen=True)
class NumericFeature:
    name: str


NUMERIC_FEATURES = tuple(NumericFeature(name) for name in (
    "Credit_Hours_Enrolled", "Cumulative_GPA", "LMS_Logins", "LMS_Active_Days",
    "Late_Night_LMS_Pct", "Assignment_On_Time_Rate", "Missing_Assignments_Count",
    "Avg_Assessment_Score_Pct", "Class_Attendance_Pct", "Campus_Days_Present",
    "Library_Visits", "Dining_Swipes", "Rec_Center_Visits", "Club_Org_Meetings",
    "Campus_Events_Attended", "Tutoring_Writing_Center_Visits",
    "Advisor_Meetings_Term_To_Date", "Early_Alerts_Term_To_Date",
    "Work_Hours_Per_Week", "Bursar_Hold",
))
HISTORY_COLUMNS = ("History_Weeks_Available", "Weeks_Observed_In_Term")


def model_columns() -> list[str]:
    return [*CATEGORIES, *(feature.name for feature in NUMERIC_FEATURES), *HISTORY_COLUMNS]


def prepare_model_frame(raw: pd.DataFrame, drop_history_frac: float = 0.0,
                        seed: int = 42) -> pd.DataFrame:
    frame = raw.copy().sort_values(["Student_ID", "Week"]).reset_index(drop=True)
    counts = frame.groupby("Student_ID").cumcount()
    frame["History_Weeks_Available"] = counts.astype(float)
    frame["Weeks_Observed_In_Term"] = (counts + 1).astype(float)
    if drop_history_frac:
        rng = np.random.default_rng(seed)
        dropped = rng.random(len(frame)) < drop_history_frac
        frame.loc[dropped, list(HISTORY_COLUMNS)] = 0.0
    return frame


def model_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    columns = model_columns()
    result = frame.reindex(columns=columns).copy()
    for column in CATEGORIES:
        result[column] = result[column].astype(object).where(result[column].notna(), np.nan)
    for column in [feature.name for feature in NUMERIC_FEATURES] + list(HISTORY_COLUMNS):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def tune_thresholds(model, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    probabilities = model.predict_proba(X)
    class_index = {label: i for i, label in enumerate(model.classes_)}
    high_probability = probabilities[:, class_index["High"]]
    elevated_probability = high_probability + probabilities[:, class_index["Medium"]]
    truth = np.asarray(y)
    high_cutoff = float(np.quantile(high_probability[truth == "High"], 0.25)) if np.any(truth == "High") else 0.5
    elevated_cutoff = float(np.quantile(elevated_probability[truth != "Low"], 0.25)) if np.any(truth != "Low") else 0.5
    return {"high": high_cutoff, "elevated": elevated_cutoff}


def evaluate(model, X: pd.DataFrame, y: pd.Series, thresholds: dict[str, float]) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                                 precision_score, recall_score, roc_auc_score)

    probabilities = model.predict_proba(X)
    classes = list(model.classes_)
    high_probability = probabilities[:, classes.index("High")]
    elevated_probability = high_probability + probabilities[:, classes.index("Medium")]
    predictions = np.where(high_probability >= thresholds["high"], "High",
                           np.where(elevated_probability >= thresholds["elevated"], "Medium", "Low"))
    truth = np.asarray(y)
    try:
        macro_auc = float(roc_auc_score(truth, probabilities, labels=classes, multi_class="ovr", average="macro"))
    except ValueError:
        macro_auc = float("nan")
    high_truth = truth == "High"
    try:
        high_auc = float(roc_auc_score(high_truth, high_probability))
    except ValueError:
        high_auc = float("nan")
    top_count = max(1, int(np.ceil(0.10 * len(truth))))
    top_indices = np.argsort(high_probability)[-top_count:]
    return {
        "macro_roc_auc": macro_auc,
        "macro_f1": float(f1_score(truth, predictions, labels=CLASSES, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "accuracy": float(accuracy_score(truth, predictions)),
        "high_recall": float(recall_score(high_truth, predictions == "High", zero_division=0)),
        "high_precision": float(precision_score(high_truth, predictions == "High", zero_division=0)),
        "high_roc_auc": high_auc,
        "capture_top10pct_high": float(high_truth[top_indices].sum() / max(1, high_truth.sum())),
    }


class S:
    CLASSES = CLASSES
    TARGET = TARGET
    CATEGORIES = CATEGORIES
    NUMERIC_FEATURES = NUMERIC_FEATURES
    HORIZON_WEEKS = HORIZON_WEEKS

    @staticmethod
    def model_columns() -> list[str]:
        return model_columns()

    @staticmethod
    def derived_names() -> list[str]:
        return []

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "Models" / "predictive-campus-life-wellness-sentinel-model.pkl"
METRICS_PATH = ROOT / "Models" / "metrics.json"
SEED = 42


def build_pipeline(max_iter: int) -> Pipeline:
    cat_cols = list(CATEGORIES)
    num_cols = [c for c in model_columns() if c not in cat_cols]
    enc = OrdinalEncoder(
        categories=[CATEGORIES[c] for c in cat_cols],
        handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan,
    )
    pre = ColumnTransformer([("cat", enc, cat_cols), ("num", "passthrough", num_cols)], verbose_feature_names_out=False)
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=max_iter, max_leaf_nodes=15, min_samples_leaf=80,
        l2_regularization=2.0, categorical_features=[True] * len(cat_cols) + [False] * len(num_cols),
        early_stopping=False, random_state=SEED,
    )
    return Pipeline([("prep", pre), ("clf", clf)])


def split_students(ids: np.ndarray, seed: int = SEED):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.unique(ids))
    n = len(ids)
    return ids[: int(0.70 * n)], ids[int(0.70 * n): int(0.85 * n)], ids[int(0.85 * n):]


def pick_iterations(Xtr, ytr, Xva, yva, cap: int = 500) -> int:
    """Choose boosting rounds by validation log-loss (rows of one student are correlated, so we do not
    use sklearn's internal random early-stopping split)."""
    pipe = build_pipeline(cap).fit(Xtr, ytr)
    prep = pipe.named_steps["prep"].transform(Xva)
    losses = [log_loss(yva, p, labels=pipe.classes_) for p in pipe.named_steps["clf"].staged_predict_proba(prep)]
    return int(np.argmin(losses)) + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "predictive-campus-life-wellness-sentinel-dataset.csv")
    ap.add_argument("--out", type=Path, default=MODEL_PATH)
    a = ap.parse_args()

    raw = pd.read_csv(a.data)
    missing = [c for c in ["Student_ID", "Week", S.TARGET] if c not in raw.columns]
    if missing:
        raise SystemExit(f"Dataset is missing required columns: {missing}")
    if "Term" not in raw:
        raw["Term"] = "unknown"
    bad = set(raw[S.TARGET].dropna().unique()) - set(S.CLASSES)
    if bad:
        raise SystemExit(f"Unexpected labels {bad}; expected {S.CLASSES}")
    raw = raw.dropna(subset=[S.TARGET])
    print(f"Loaded {len(raw):,} rows / {raw.Student_ID.nunique():,} students from {a.data.name}")

    # features are computed on ALL data once (they only look backwards in time) then rows are split by student
    full = prepare_model_frame(raw)
    tr_ids, va_ids, te_ids = split_students(full["Student_ID"].to_numpy())
    train_f, val_f, test_f = (full[full.Student_ID.isin(i)] for i in (tr_ids, va_ids, te_ids))

    # augmentation: 25% of TRAIN rows lose their history so the model also serves single-snapshot requests
    train_aug = prepare_model_frame(raw[raw.Student_ID.isin(tr_ids)], drop_history_frac=0.25, seed=SEED)
    Xtr, ytr = model_matrix(train_aug), train_aug[S.TARGET]
    Xva, yva = model_matrix(val_f), val_f[S.TARGET]

    n_iter = pick_iterations(Xtr, ytr, Xva, yva)
    print(f"Boosting rounds chosen on validation log-loss: {n_iter}")
    pipe = build_pipeline(n_iter).fit(Xtr, ytr)

    calibrated = CalibratedClassifierCV(FrozenEstimator(pipe), method="isotonic").fit(Xva, yva)
    thresholds = tune_thresholds(calibrated, Xva, yva)
    print("Alert thresholds:", thresholds)

    metrics = {"test_with_history": evaluate(calibrated, model_matrix(test_f), test_f[S.TARGET], thresholds),
               "test_no_history": None}
    nohist = test_f.copy()
    nohist[S.derived_names()] = np.nan
    nohist[["History_Weeks_Available", "Weeks_Observed_In_Term"]] = 0.0
    metrics["test_no_history"] = evaluate(calibrated, model_matrix(nohist), nohist[S.TARGET], thresholds)

    bundle = {
        "model": calibrated,
        "classes": S.CLASSES,
        "columns": S.model_columns(),
        "thresholds": thresholds,
        "reference_stats": {  # for human-readable risk indicators in API responses
            f.name: {"median": float(np.nanmedian(train_f[f.name])), "std": float(np.nanstd(train_f[f.name]) or 1.0)}
            for f in S.NUMERIC_FEATURES},
        "metrics": metrics,
        "metadata": {
            "model_name": "campus-wellness-sentinel",
            "version": "2.0.0",
            "algorithm": "HistGradientBoostingClassifier + isotonic calibration",
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sklearn_version": sklearn.__version__,
            "training_data": a.data.name,
            "n_students": int(raw.Student_ID.nunique()), "n_rows": int(len(raw)),
            "split": {"train_students": len(tr_ids), "val_students": len(va_ids), "test_students": len(te_ids)},
            "test_student_ids": [str(i) for i in te_ids],
            "label": f"{S.TARGET}: risk tier over the next {S.HORIZON_WEEKS} weeks",
            "boosting_rounds": n_iter,
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model -> {a.out}  ({a.out.stat().st_size/1e6:.1f} MB)\nSaved metrics -> {METRICS_PATH}\n")
    m = metrics["test_with_history"]
    print("HOLD-OUT TEST (unseen students, with history):")
    print(json.dumps({k: m[k] for k in ["macro_roc_auc", "macro_f1", "balanced_accuracy", "accuracy",
                                         "high_recall", "high_precision", "high_roc_auc", "capture_top10pct_high"]}, indent=2))
    print("HOLD-OUT TEST (single snapshot, no history): macro AUC =", metrics["test_no_history"]["macro_roc_auc"])


if __name__ == "__main__":
    main()
