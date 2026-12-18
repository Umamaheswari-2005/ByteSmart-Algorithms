"""Fit calibrated relevance tiers from independent expert judgments only."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss


def fit_calibration(path: Path, holdout_column="split", target_strong_precision=0.9):
    data = pd.read_csv(path)
    required = {"alignment_score", "relevance", holdout_column, "annotator_id", "query_id"}
    if missing := required - set(data.columns):
        raise ValueError(f"Calibration judgments missing columns: {sorted(missing)}")
    if "data_source" in data and data["data_source"].astype(str).str.contains("synthetic|fabricated", case=False).any():
        raise ValueError("Synthetic/fabricated data cannot calibrate recommendation confidence")
    train = data[data[holdout_column].astype(str).eq("calibration")].copy()
    holdout = data[data[holdout_column].astype(str).eq("holdout")].copy()
    if train.empty or holdout.empty:
        raise ValueError("Independent calibration and holdout partitions are both required")
    y_train = pd.to_numeric(train.relevance, errors="raise").ge(1).astype(int)
    y_holdout = pd.to_numeric(holdout.relevance, errors="raise").ge(1).astype(int)
    if y_train.nunique() != 2 or y_holdout.nunique() != 2:
        raise ValueError("Both partitions must contain relevant and non-relevant examples")
    x_train = pd.to_numeric(train.alignment_score, errors="raise")
    x_holdout = pd.to_numeric(holdout.alignment_score, errors="raise")
    if not x_train.between(0, 1).all() or not x_holdout.between(0, 1).all():
        raise ValueError("Alignment scores must be within [0, 1]")
    estimator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    estimator.fit(x_train, y_train)
    train_probabilities = estimator.predict(x_train)
    probabilities = estimator.predict(x_holdout)
    candidates = sorted(set([0.0, 1.0, *map(float, train_probabilities)]))
    best_f1 = None
    strong_thresholds = []
    for threshold in candidates:
        predicted = train_probabilities >= threshold
        tp = int(((predicted == 1) & (y_train.to_numpy() == 1)).sum())
        fp = int(((predicted == 1) & (y_train.to_numpy() == 0)).sum())
        fn = int(((predicted == 0) & (y_train.to_numpy() == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        candidate = (f1, threshold, precision, recall)
        if best_f1 is None or candidate[0] > best_f1[0]:
            best_f1 = candidate
        if precision >= target_strong_precision:
            strong_thresholds.append(threshold)
    if not strong_thresholds:
        strong_threshold = None
    else:
        strong_threshold = min(strong_thresholds)
    no_match_threshold = float(best_f1[1])
    holdout_predictions = probabilities >= no_match_threshold
    holdout_tp = int(((holdout_predictions == 1) & (y_holdout.to_numpy() == 1)).sum())
    holdout_fp = int(((holdout_predictions == 1) & (y_holdout.to_numpy() == 0)).sum())
    holdout_fn = int(((holdout_predictions == 0) & (y_holdout.to_numpy() == 1)).sum())
    holdout_precision = holdout_tp / (holdout_tp + holdout_fp) if holdout_tp + holdout_fp else 0.0
    holdout_recall = holdout_tp / (holdout_tp + holdout_fn) if holdout_tp + holdout_fn else 0.0
    holdout_f1 = 2 * holdout_precision * holdout_recall / (holdout_precision + holdout_recall) if holdout_precision + holdout_recall else 0.0
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "judgments_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "calibration_rows": int(len(train)), "holdout_rows": int(len(holdout)),
        "annotator_count": int(data.annotator_id.nunique()), "query_count": int(data.query_id.nunique()),
        "isotonic_x_thresholds": [float(value) for value in estimator.X_thresholds_],
        "isotonic_y_thresholds": [float(value) for value in estimator.y_thresholds_],
        "no_match_relevance_probability_threshold": no_match_threshold,
        "strong_match_relevance_probability_threshold": strong_threshold,
        "strong_match_target_precision": target_strong_precision,
        "strong_match_threshold_available": strong_threshold is not None,
        "holdout_precision": float(holdout_precision), "holdout_recall": float(holdout_recall), "holdout_f1": float(holdout_f1),
        "holdout_brier_score": float(brier_score_loss(y_holdout, probabilities)),
        "holdout_log_loss": float(log_loss(y_holdout, probabilities, labels=[0, 1])),
        "calibrated_confidence_status": "holdout_measured",
        "tiers": {"strong_match": "calibrated relevance probability >= train-fitted strong threshold, when available", "weak_match": "no-match threshold <= calibrated relevance probability < strong threshold", "no_suitable_match": "calibrated relevance probability < train-fitted threshold", "insufficient_information": "input validation/feature extraction reports inadequate profile"},
        "note": "Thresholds are fit only on the calibration partition and evaluated on holdout. These estimate expert relevance, not partnership success; domain approval remains required.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("judgments", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = fit_calibration(args.judgments)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
