"""Re-evaluate the checked-in model on its deterministic student-held-out partition.

This script does not fit or replace a model. It reconstructs held-out rows from the existing
cleaned dataset and reports historical next-topic prediction only.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support, recall_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app as core
from model.evaluation_tools import expected_calibration_error

TRAIN_PATH = ROOT / "model" / "explainable-learning-path-train.py"
DATA_PATH = ROOT / "data" / "explainable-learning-path-dataset.csv"


def main():
    spec = importlib.util.spec_from_file_location("elp_train_pipeline", TRAIN_PATH)
    train = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError("Could not load the existing training pipeline module")
    spec.loader.exec_module(train)
    bundle = core.load_bundle()
    data = pd.read_csv(DATA_PATH, low_memory=False)
    entries = train.build_entries(data)
    users = np.random.default_rng(train.SEED).permutation(entries["user_id"].unique())
    n_users = len(users)
    train_users = set(users[:int(.70 * n_users)])
    valid_users = set(users[int(.70 * n_users):int(.85 * n_users)])
    test_users = set(users[int(.85 * n_users):])
    samples, nums, skls, ctxs = train.build_samples(entries, bundle["bkt"], bundle["skill_index"])
    test_mask = samples.user_id.isin(test_users).to_numpy()
    test_indices = np.flatnonzero(test_mask)
    test = samples.loc[test_mask].reset_index(drop=True)
    train_rows = samples[samples.user_id.isin(train_users)]
    validation_rows = samples[samples.user_id.isin(valid_users)]
    train_class_counts = train_rows.next_skill_id.value_counts().to_dict()
    validation_class_counts = validation_rows.next_skill_id.value_counts().to_dict()
    test_class_counts = test.next_skill_id.value_counts().to_dict()
    classes = list(map(int, bundle["classes"]))
    class_position = {skill: pos for pos, skill in enumerate(classes)}
    y_all = test["next_skill_id"].map(class_position).fillna(-1).astype(int).to_numpy()
    known = y_all >= 0
    if not known.any():
        raise RuntimeError("No held-out rows target a model class")
    test_rows = test[core.FEATURE_COLUMNS]
    tab = core.tabular_proba(bundle, test_rows.to_dict(orient="records"))
    # build_samples returns arrays row-aligned with the generated DataFrame.
    nums_test, skls_test, ctxs_test = nums[test_indices], skls[test_indices], ctxs[test_indices]
    seq = core.sequence_proba(bundle, nums_test, skls_test, ctxs_test)
    weight = float(bundle["ensemble_weight"])
    probs = weight * seq + (1 - weight) * tab
    cur_ids = test["cur_skill_id"].astype(int).to_numpy()
    for row, skill_id in enumerate(cur_ids):
        if skill_id in class_position:
            probs[row, class_position[skill_id]] = 0.0
    row_sums = probs.sum(axis=1, keepdims=True)
    valid_rows = row_sums[:, 0] > 0
    probs[valid_rows] /= row_sums[valid_rows]
    eval_probs, y = probs[known & valid_rows], y_all[known & valid_rows]
    pred = eval_probs.argmax(axis=1)
    predicted_counts = pd.Series([classes[i] for i in pred]).value_counts().to_dict()
    labels = np.arange(len(classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=labels, zero_division=0)
    top_conf = eval_probs.max(axis=1)
    hits = pred == y
    threshold = float(__import__("os").getenv("ELP_MIN_CONFIDENCE", "0.05"))
    top3_hits_known = sum(int(y[i] in np.argsort(-eval_probs[i])[:3]) for i in range(len(y)))
    top5_hits_known = sum(int(y[i] in np.argsort(-eval_probs[i])[:5]) for i in range(len(y)))
    all_confidence = probs[valid_rows].max(axis=1)
    all_abstained = all_confidence < threshold
    strict_top1 = int(hits.sum()) / len(test)
    result = {
        "application_version": core.APP_VERSION,
        "model_version": json.loads((ROOT / "model" / "model-manifest.json").read_text())["model_version"],
        "evaluation_method": "Deterministic 70/15/15 user-disjoint split (seed from existing training pipeline); current checked-in model, no retraining.",
        "target_semantics": "Historical next-topic prediction, not pedagogical suitability.",
        "split": {"total_students": n_users, "train_students": len(train_users),
                  "validation_students": len(valid_users), "test_students": len(test_users),
                  "student_overlap": len(train_users & valid_users) + len(train_users & test_users) + len(valid_users & test_users),
                  "test_rows": len(test), "known_class_rows": int(known.sum()),
                  "target_class_coverage": float(known.mean()), "unique_test_target_classes": int(test.loc[known, "next_skill_id"].nunique()),
                  "model_classes": len(classes)},
        "class_distribution": {"train_target_counts": {str(k): int(v) for k, v in train_class_counts.items()},
                               "validation_target_counts": {str(k): int(v) for k, v in validation_class_counts.items()},
                               "test_target_counts": {str(k): int(v) for k, v in test_class_counts.items()}},
        "metrics": {
            "top1_accuracy": strict_top1,
            "top1_accuracy_on_supported_target_rows": float(accuracy_score(y, pred)),
            "top3_accuracy": top3_hits_known / len(test),
            "top3_accuracy_on_supported_target_rows": top3_hits_known / len(y),
            "top5_accuracy": top5_hits_known / len(test),
            "top5_accuracy_on_supported_target_rows": top5_hits_known / len(y),
            "macro_precision": float(precision_recall_fscore_support(y, pred, average="macro", zero_division=0)[0]),
            "weighted_precision": float(precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)[0]),
            "macro_recall": float(recall_score(y, pred, average="macro", zero_division=0)),
            "weighted_recall": float(recall_score(y, pred, average="weighted", zero_division=0)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
            "multiclass_log_loss": float(log_loss(y, eval_probs, labels=labels)),
            "top1_confidence_ece": expected_calibration_error(hits.astype(float), top_conf),
            "confidence_abstention_threshold": threshold,
            "simulated_abstention_rate": float(np.mean(all_abstained)),
            "prediction_coverage_after_abstention": float(np.mean(~all_abstained)),
            "correct_prediction_coverage": float(strict_top1),
            "precision_at_top1_supported_target_rows": float(precision_recall_fscore_support(y, pred, average="micro", zero_division=0)[0]),
            "recall_at_top1_supported_target_rows": float(recall_score(y, pred, average="micro", zero_division=0)),
        },
        "per_class": {str(classes[i]): {"support": int(support[i]), "precision": float(precision[i]),
                                         "recall": float(recall[i]), "f1": float(f1[i]),
                                         "train_target_count": int(train_class_counts.get(classes[i], 0)),
                                         "validation_target_count": int(validation_class_counts.get(classes[i], 0)),
                                         "test_target_count": int(test_class_counts.get(classes[i], 0)),
                                         "predicted_count": int(predicted_counts.get(classes[i], 0))}
                      for i in labels},
        "confusion_matrix_labels_skill_ids": classes,
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "baseline_metrics_from_model_metadata": bundle.get("metrics", {}),
        "bkt_response_prediction": {"auc": bundle.get("metrics", {}).get("bkt_auc"),
                                    "rmse": bundle.get("metrics", {}).get("bkt_rmse"),
                                    "ece": "not stored for the existing model"},
        "caveats": ["No expert suitability labels or independent mastery assessment labels are available.",
                    "Unseen-class performance comes from the existing stored class-held-out stress evaluation.",
                    "This report does not measure educational benefit or institutional fairness."],
    }
    out = ROOT / "MODEL_EVALUATION_REPORT.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out.name}: {result['metrics']['top1_accuracy']:.4f} strict top-1 on {len(test)} test rows "
          f"({len(y)} model-class-supported targets)")


if __name__ == "__main__":
    main()
