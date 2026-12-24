r"""
Contextual Medium Fatigue Compensator - Model Testing (CatBoost)

Commands:
    python model/test.py

What this code does:
    1. Loads Contextual-Medium-Fatigue-Compensator-model.pkl from the folder of this script.
    2. Loads ../data/Contextual-Medium-Fatigue-Compensator-synthetic-dataset.csv and keeps only
       the rows of the held-out TEST students (never used for training or threshold tuning).
    3. Checks that no test student appears in the training student list.
    4. Evaluates the fatigue classifier: ROC-AUC, PR-AUC, accuracy, precision, recall, F1,
       confusion matrix, and the fatigue-label rate vs predicted rate for each current medium.
    5. Evaluates the medium recommender: accuracy and macro-F1.
    6. Prints a few sample predictions (actual label vs predicted probability and action).
"""

import pickle  # loads the saved model bundle
import hashlib
import hmac
import json
import sys  # lets the script stop with a clear message
from pathlib import Path  # builds file paths that work on Windows and Linux

import numpy as np  # numbers and arrays
import pandas as pd  # tables (DataFrames)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from feature_contract import FEATURE_SCHEMA_VERSION
from sklearn.metrics import (  # evaluation metrics
    accuracy_score,  # share of correct predictions
    average_precision_score,  # PR-AUC
    brier_score_loss,
    classification_report,  # precision / recall / F1 per class
    confusion_matrix,  # counts of right and wrong predictions
    f1_score,  # F1 score
    roc_auc_score,  # ROC-AUC
)

MODEL_DIR = Path(__file__).resolve().parent  # folder of this script (model/)
DATA_FILE = MODEL_DIR.parent / "data" / "contextual-medium-fatigue-compensator-synthetic-dataset.csv"  # dataset path
MODEL_FILE = MODEL_DIR / "contextual-medium-fatigue-compensator-model.pkl"  # saved model path
MANIFEST_FILE = MODEL_FILE.with_suffix(".manifest.json")
TRUSTED_MODEL_SHA256 = "8a2adc4a2e91c5d70be079351561550c708bc299d650b056bdfe1a2e68a71e48"
FATIGUE_TARGET = "medium_fatigue_label"  # target 1: fatigue yes/no
MEDIUM_TARGET = "recommended_medium"  # target 2: best medium


def expected_calibration_error(y_true, probability, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        upper = probability < edges[index + 1] if index < bins - 1 else probability <= edges[index + 1]
        mask = (probability >= edges[index]) & upper
        if mask.any():
            error += mask.sum() / len(y_true) * abs(float(y_true[mask].mean()) - float(probability[mask].mean()))
    return float(error)


def reliability_bins(y_true, probability, bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for index in range(bins):
        upper = probability < edges[index + 1] if index < bins - 1 else probability <= edges[index + 1]
        mask = (probability >= edges[index]) & upper
        if mask.any():
            rows.append({"low": edges[index], "high": edges[index + 1], "count": int(mask.sum()),
                         "mean_score": float(probability[mask].mean()), "observed_rate": float(y_true[mask].mean())})
    return pd.DataFrame(rows)


def cluster_bootstrap_intervals(frame: pd.DataFrame, probability: np.ndarray, threshold: float, n_bootstrap: int = 500) -> dict:
    grouped = {student: group.index.to_numpy() for student, group in frame.groupby("student_id", sort=False)}
    students = np.asarray(list(grouped))
    rng = np.random.default_rng(20261224)
    values = {name: [] for name in ("roc_auc", "pr_auc", "f1")}
    y_all = frame[FATIGUE_TARGET].to_numpy()
    for _ in range(n_bootstrap):
        selected = rng.choice(students, size=len(students), replace=True)
        rows = np.concatenate([grouped[student] for student in selected])
        y_sample, p_sample = y_all[rows], probability[rows]
        if np.unique(y_sample).size < 2:
            continue
        values["roc_auc"].append(roc_auc_score(y_sample, p_sample))
        values["pr_auc"].append(average_precision_score(y_sample, p_sample))
        values["f1"].append(f1_score(y_sample, p_sample >= threshold, zero_division=0))
    return {name: tuple(np.percentile(scores, [2.5, 97.5])) for name, scores in values.items() if scores}


def main() -> None:  # entry point of the script
    if not MODEL_FILE.exists():  # model missing
        sys.exit("Model file not found. Train first:\n"  # stop with instructions
                 "  python model/train.py")  # command
    if not DATA_FILE.exists():  # dataset missing
        sys.exit("Dataset not found. Run the generator first.")  # stop

    digest = hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()
    if not hmac.compare_digest(digest, TRUSTED_MODEL_SHA256):
        sys.exit("Model artifact digest mismatch; refusing pickle deserialization.")
    if not MANIFEST_FILE.exists():
        sys.exit("Release manifest is missing; refusing model evaluation.")
    try:
        manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        sys.exit("Release manifest is invalid; refusing model evaluation.")
    if (manifest.get("artifact_sha256") != digest
            or manifest.get("feature_schema_version") != FEATURE_SCHEMA_VERSION):
        sys.exit("Release manifest does not match the pinned artifact and feature schema.")
    with open(MODEL_FILE, "rb") as f:  # open only the pinned artifact
        bundle = pickle.load(f)  # load models, threshold and metadata
    if (manifest.get("model_version") != bundle.get("model_version")
            or manifest.get("threshold") != bundle.get("threshold")):
        sys.exit("Release manifest is inconsistent with the model bundle.")

    df = pd.read_csv(DATA_FILE)  # load the dataset
    test_ids = set(bundle["test_student_ids"])
    train_ids = set(bundle["train_student_ids"])
    validation_ids = set(bundle.get("validation_student_ids", []))
    if not validation_ids:
        sys.exit("Validation learner IDs are absent; retrain with the current pipeline.")
    if test_ids & train_ids or test_ids & validation_ids or train_ids & validation_ids:
        sys.exit("Leakage: learner IDs overlap across train, validation, and test partitions.")
    test_df = df[df["student_id"].isin(test_ids)].reset_index(drop=True)  # keep only test students
    if test_df.empty:  # nothing found
        sys.exit("No test rows found. Was the dataset regenerated after training? Re-run the train script.")  # stop

    features = bundle["feature_columns"]  # input columns in training order
    threshold = bundle["threshold"]  # decision threshold saved during training
    if not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        sys.exit("Invalid saved fatigue threshold.")
    if set(bundle.get("medium_classes", [])) != {"video", "text", "audio", "interactive"}:
        sys.exit("Invalid recommender class vocabulary.")
    rec_classes = getattr(bundle["recommender_model"], "classes_", None)
    if rec_classes is not None and list(rec_classes) != list(bundle["medium_classes"]):
        sys.exit("Recommender model class order does not match bundle metadata.")
    fatigue_classes = getattr(bundle["fatigue_model"], "classes_", None)
    if fatigue_classes is not None and list(fatigue_classes) != [0, 1]:
        sys.exit("Fatigue model class order is invalid.")
    X = test_df[features]  # model inputs (CatBoost reads the text columns directly)

    # ---------------- fatigue classifier ----------------
    y = test_df[FATIGUE_TARGET].to_numpy()  # actual fatigue labels
    prob = bundle["fatigue_model"].predict_proba(X)[:, 1]  # predicted fatigue probabilities
    if prob.shape != (len(test_df),) or not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        sys.exit("Invalid fatigue model output on the held-out test data.")
    rec_prob = bundle["recommender_model"].predict_proba(X)
    expected_classes = list(bundle["medium_classes"])
    if (rec_prob.shape != (len(test_df), len(expected_classes)) or not np.isfinite(rec_prob).all()
            or (rec_prob < 0).any() or (rec_prob > 1).any()
            or not np.allclose(rec_prob.sum(axis=1), 1.0, atol=1e-5, rtol=1e-5)):
        sys.exit("Invalid recommender model output on the held-out test data.")
    pred = (prob >= threshold).astype(int)  # probabilities -> 0/1 predictions

    print("Evidence class: SYNTHETIC_SIMULATION_ONLY — NOT REAL-WORLD VALIDATION")
    print(f"Selected model candidate: {bundle.get('model_type', 'unknown')}")
    print(f"Test rows: {len(test_df)} | test students: {test_df['student_id'].nunique()} "  # test set size
          f"| fatigue rate: {y.mean() * 100:.1f}% | threshold: {threshold}")  # class balance and threshold
    print("\nFatigue classifier (held-out students)")  # section title
    print(f"  ROC-AUC  : {roc_auc_score(y, prob):.3f}")  # ranking quality
    print(f"  PR-AUC   : {average_precision_score(y, prob):.3f}  (no-skill level = {y.mean():.3f})")  # PR quality
    print(f"  Brier    : {brier_score_loss(y, prob):.3f}")
    print(f"  ECE      : {expected_calibration_error(y, prob):.3f} (10 equal-width bins)")
    print(f"  Accuracy : {accuracy_score(y, pred):.3f}")  # overall accuracy
    print(f"  F1       : {f1_score(y, pred):.3f}")  # F1 score
    print("\nConfusion matrix (rows = actual, columns = predicted):")  # section title
    print(pd.DataFrame(confusion_matrix(y, pred), index=["actual 0", "actual 1"],  # matrix as a table
                       columns=["pred 0", "pred 1"]).to_string())  # print it
    print("\n" + classification_report(y, pred, target_names=["no fatigue", "fatigue"], digits=3))  # per-class report

    by_medium = (  # fatigue rate and predicted rate for every current medium
        test_df.assign(pred=pred, prob=prob)  # add predictions to the table
        .groupby("current_medium")  # group by medium
        .agg(rows=(FATIGUE_TARGET, "size"), actual_rate=(FATIGUE_TARGET, "mean"),  # counts and actual rate
             predicted_rate=("pred", "mean"), mean_probability=("prob", "mean"))  # predicted rate and mean probability
        .round(3)  # three decimals
    )
    print("By current medium:")  # section title
    print(by_medium.to_string())  # print the table
    print("\nReliability bins (synthetic test labels):")
    print(reliability_bins(y, prob).to_string(index=False))
    print("\nLearner-cluster bootstrap 95% percentile intervals (500 resamples):")
    for metric, (lower, upper) in cluster_bootstrap_intervals(test_df, prob, threshold).items():
        print(f"  {metric:<12}[{lower:.3f}, {upper:.3f}]")

    # ---------------- medium recommender ----------------
    m_true = test_df[MEDIUM_TARGET].to_numpy()  # actual recommended mediums
    m_pred = np.asarray(expected_classes)[np.argmax(rec_prob, axis=1)]
    print("\nMedium recommender (held-out students)")  # section title
    print(f"  Accuracy : {accuracy_score(m_true, m_pred):.3f}  (4 classes; random guess = 0.250)")  # accuracy
    print(f"  Macro-F1 : {f1_score(m_true, m_pred, average='macro'):.3f}")  # macro F1
    for baseline_name, baseline_prediction in (
        ("current-medium/no-change", test_df["current_medium"].to_numpy()),
        ("learner-preference", test_df["student_medium_preference"].to_numpy()),
    ):
        print(f"  {baseline_name:<28}accuracy {accuracy_score(m_true, baseline_prediction):.3f} | "
              f"macro-F1 {f1_score(m_true, baseline_prediction, average='macro', zero_division=0):.3f}")

    # ---------------- sample predictions ----------------
    sample = test_df.sample(8, random_state=1)  # eight random test sessions
    idx = sample.index.to_numpy()  # their row positions
    out = pd.DataFrame({  # small results table
        "current_medium": sample["current_medium"].to_numpy(),  # medium used
        "time_of_day": sample["local_time_of_day"].to_numpy(),  # time of day
        "actual_fatigue": y[idx],  # actual label
        "fatigue_probability": prob[idx].round(3),  # predicted probability
        "action": np.where(pred[idx] == 1, "fatigue_threshold_met_needs_availability_check", "no_supported_signal"),
    })
    print("\nSample predictions:")  # section title
    print(out.to_string(index=False))  # print the table


if __name__ == "__main__":  # run main() only when executed directly
    main()  # start testing
