r"""
Contextual Medium Fatigue Compensator - Model Training (CatBoost)

Commands:
    python model/train.py

What this code does:
    1. Reads ../data/Contextual-Medium-Fatigue-Compensator-synthetic-dataset.csv.
    2. Splits the data BY STUDENT (70% train / 15% validation / 15% test) so the same student
       never appears in two splits. The train and test student ids are saved for the test script.
    3. Drops identifiers, the timestamp, behaviour_fatigue_proxy, student_population and the
       two targets from the inputs. CatBoost reads the categorical columns directly (no one-hot).
    4. Trains a Logistic Regression baseline and compares it with CatBoost on the validation set.
    5. Trains the main CatBoost fatigue classifier (target: medium_fatigue_label) with early stopping.
    6. Picks the decision threshold that gives the best F1 on the validation set.
    7. Trains a second CatBoost multiclass model that ranks the four mediums
       (target: recommended_medium) so an alternative format can be suggested.
    8. Saves everything in ONE pickle file next to this script:
       Contextual-Medium-Fatigue-Compensator-model.pkl
"""

import hashlib
import json
import pickle  # saves the trained models in pickle format
import platform
import subprocess
import sys  # lets the script stop with a clear message
from datetime import datetime, timezone  # time stamp of the training run
from pathlib import Path  # builds file paths that work on Windows and Linux

import catboost  # used only to store its version number
import numpy as np  # numbers and arrays
import pandas as pd  # tables (DataFrames)
import sklearn  # used only to store its version number
from catboost import CatBoostClassifier, Pool  # the model and its data container
from sklearn.compose import ColumnTransformer  # applies different steps to different columns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (  # evaluation metrics
    accuracy_score,  # share of correct predictions
    average_precision_score,  # PR-AUC
    f1_score,  # balance of precision and recall
    precision_score,  # how many predicted fatigue cases are real
    recall_score,  # how many real fatigue cases are found
    roc_auc_score,  # ROC-AUC
)
from sklearn.pipeline import Pipeline  # chains preprocessing and a model
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # encoding and scaling for the baseline

MODEL_DIR = Path(__file__).resolve().parent  # folder of this script (model/)
DATA_FILE = MODEL_DIR.parent / "data" / "contextual-medium-fatigue-compensator-synthetic-dataset.csv"  # dataset path
MODEL_FILE = MODEL_DIR / "contextual-medium-fatigue-compensator-model.pkl"  # where the model is saved
sys.path.insert(0, str(MODEL_DIR.parent))
from feature_contract import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, NUMERIC_COLUMNS, FEATURE_SCHEMA_VERSION, canonical_feature_frame

ALGORITHM_NAME = "Contextual Medium Fatigue Compensator"  # name shown by the API
SEED = 42  # fixed seed so results can be repeated
TEST_FRACTION = 0.15  # share of students used for the final test
VAL_FRACTION = 0.15  # share of students used for validation

MEDIA = ["video", "text", "audio", "interactive"]  # the four learning mediums

CATEGORICAL = CATEGORICAL_COLUMNS
NUMERIC = NUMERIC_COLUMNS
FEATURES = FEATURE_COLUMNS
FATIGUE_TARGET = "medium_fatigue_label"  # target 1: fatigue yes/no
MEDIUM_TARGET = "recommended_medium"  # target 2: best medium


def load_dataset() -> pd.DataFrame:  # reads and checks the dataset
    if not DATA_FILE.exists():  # dataset missing
        sys.exit(  # stop with instructions
            f"Dataset not found: {DATA_FILE}\n"  # which file is missing
            "Run the generator first:\n"  # what to do
            "  uv run python data/Contextual-Medium-Fatigue-Compensator-synthetic-dataset-generator.py"  # command
        )
    df = pd.read_csv(DATA_FILE)  # load the CSV
    needed = FEATURES + [FATIGUE_TARGET, MEDIUM_TARGET, "student_id"]  # columns this script needs
    missing = [c for c in needed if c not in df.columns]  # which ones are absent
    if missing:  # something is absent
        sys.exit(f"Dataset is missing columns: {missing}. Re-run the generator.")  # stop
    if df.duplicated(subset=["student_id", "session_timestamp"]).any():
        sys.exit("Dataset contains duplicate learner/timestamp rows; resolve conflicts before training.")
    try:
        canonical_feature_frame(df[FEATURES])
    except ValueError as exc:
        sys.exit(f"Dataset violates the shared feature contract: {exc}")
    if not set(df[FATIGUE_TARGET].unique()).issubset({0, 1}):
        sys.exit("Fatigue target must contain only 0/1 values.")
    if not set(df[MEDIUM_TARGET].unique()).issubset(set(MEDIA)):
        sys.exit("Recommendation target has an unsupported medium.")
    return df  # return the table


def split_by_student(df: pd.DataFrame):  # splits students (not rows) into train / validation / test
    ids = np.array(sorted(df["student_id"].unique()))  # all student ids in a fixed order
    np.random.default_rng(SEED).shuffle(ids)  # shuffle with the fixed seed
    n_test = int(round(len(ids) * TEST_FRACTION))  # number of test students
    n_val = int(round(len(ids) * VAL_FRACTION))  # number of validation students
    test_ids = ids[:n_test].tolist()  # first block -> test
    val_ids = ids[n_test:n_test + n_val].tolist()  # second block -> validation
    train_ids = ids[n_test + n_val:].tolist()  # remaining students -> training
    return (  # return the two tables used here plus the id lists
        df[df["student_id"].isin(train_ids)],  # training rows
        df[df["student_id"].isin(val_ids)],  # validation rows
        train_ids,  # training student ids
        val_ids,  # validation student ids
        test_ids,  # test student ids
    )


def binary_metrics(y_true, prob, threshold: float) -> dict:  # computes metrics for the fatigue classifier
    pred = (prob >= threshold).astype(int)  # probability -> 0/1 using the threshold
    return {  # dictionary of metrics
        "roc_auc": float(roc_auc_score(y_true, prob)),  # ranking quality
        "pr_auc": float(average_precision_score(y_true, prob)),  # precision-recall quality
        "accuracy": float(accuracy_score(y_true, pred)),  # overall accuracy
        "precision": float(precision_score(y_true, pred, zero_division=0)),  # precision
        "recall": float(recall_score(y_true, pred, zero_division=0)),  # recall
        "f1": float(f1_score(y_true, pred, zero_division=0)),  # F1 score
    }


def best_threshold(y_true, prob) -> float:  # finds the threshold with the best F1
    grid = np.arange(0.05, 0.96, 0.01)  # candidate thresholds
    scores = [f1_score(y_true, (prob >= t).astype(int), zero_division=0) for t in grid]  # F1 for each
    return float(round(grid[int(np.argmax(scores))], 2))  # threshold with the highest F1


def main() -> None:  # entry point of the script
    df = load_dataset()  # load the data
    commit_result = subprocess.run(
        ["git", "-C", str(MODEL_DIR.parent), "rev-parse", "HEAD"],
        capture_output=True, text=True, timeout=5, check=False,
    )
    source_commit = commit_result.stdout.strip() if commit_result.returncode == 0 else "unavailable"
    dirty_result = subprocess.run(
        ["git", "-C", str(MODEL_DIR.parent), "status", "--porcelain"],
        capture_output=True, text=True, timeout=5, check=False,
    )
    source_tree_dirty = bool(dirty_result.stdout.strip()) if dirty_result.returncode == 0 else None
    train_df, val_df, train_ids, val_ids, test_ids = split_by_student(df)  # split by student
    print(f"Rows: {len(df)} | train {len(train_df)} | val {len(val_df)} | "  # row counts
          f"test {len(df) - len(train_df) - len(val_df)}")  # test rows = the rest
    print(f"Fatigue rate (train): {train_df[FATIGUE_TARGET].mean() * 100:.1f}%")  # class balance

    X_train, X_val = train_df[FEATURES], val_df[FEATURES]  # model inputs
    y_train, y_val = train_df[FATIGUE_TARGET].to_numpy(), val_df[FATIGUE_TARGET].to_numpy()  # fatigue targets

    # ---------------- Logistic Regression baseline ----------------
    baseline_models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=10, n_jobs=-1, random_state=SEED),
    }
    baseline_results = {}
    for name, estimator in baseline_models.items():
        candidate = Pipeline([
            ("prep", ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                ("num", StandardScaler(), NUMERIC),
            ])),
            ("clf", estimator),
        ])
        candidate.fit(X_train, y_train)
        candidate_prob = candidate.predict_proba(X_val)[:, 1]
        candidate_threshold = best_threshold(y_val, candidate_prob)
        baseline_results[name] = {
            "model": candidate,
            "probability": candidate_prob,
            "threshold": candidate_threshold,
            "metrics": binary_metrics(y_val, candidate_prob, candidate_threshold),
        }

    # ---------------- CatBoost fatigue classifier ----------------
    train_pool = Pool(X_train, y_train, cat_features=CATEGORICAL)  # training data with categorical columns marked
    val_pool = Pool(X_val, y_val, cat_features=CATEGORICAL)  # validation data for early stopping
    fatigue_model = CatBoostClassifier(  # gradient boosting on decision trees
        loss_function="Logloss",  # binary classification loss
        eval_metric="AUC",  # metric watched for early stopping
        iterations=1500,  # maximum number of trees
        learning_rate=0.05,  # step size
        depth=6,  # tree depth
        l2_leaf_reg=5,  # regularisation strength
        od_type="Iter",  # stop when no improvement ...
        od_wait=60,  # ... for 60 iterations
        random_seed=SEED,  # repeatable training
        thread_count=-1,  # use all CPU cores
        allow_writing_files=False,  # do not create a catboost_info folder
        verbose=False,  # no per-iteration output
    )
    fatigue_model.fit(train_pool, eval_set=val_pool, use_best_model=True)  # train and keep the best iteration

    val_prob = fatigue_model.predict_proba(X_val)[:, 1]  # CatBoost fatigue probabilities on validation
    catboost_threshold = best_threshold(y_val, val_prob)
    cb_metrics = binary_metrics(y_val, val_prob, catboost_threshold)

    # ---------------- CatBoost medium recommender (4 classes) ----------------
    m_train = train_df[MEDIUM_TARGET].to_numpy()  # training labels (medium names)
    m_val = val_df[MEDIUM_TARGET].to_numpy()  # validation labels (medium names)
    rec_train_pool = Pool(X_train, m_train, cat_features=CATEGORICAL)  # training data
    rec_val_pool = Pool(X_val, m_val, cat_features=CATEGORICAL)  # validation data
    recommender = CatBoostClassifier(  # multiclass model
        loss_function="MultiClass",  # 4-class loss
        iterations=1200,  # maximum number of trees
        learning_rate=0.06,  # step size
        depth=6,  # tree depth
        l2_leaf_reg=5,  # regularisation strength
        od_type="Iter",  # early stopping type
        od_wait=60,  # patience
        random_seed=SEED,  # repeatable training
        thread_count=-1,  # use all CPU cores
        allow_writing_files=False,  # do not create a catboost_info folder
        verbose=False,  # no per-iteration output
    )
    recommender.fit(rec_train_pool, eval_set=rec_val_pool, use_best_model=True)  # train with early stopping
    m_pred = np.asarray(recommender.predict(X_val)).ravel()  # predicted medium names
    rec_metrics = {  # recommender validation metrics
        "accuracy": float(accuracy_score(m_val, m_pred)),  # share of correct recommendations
        "macro_f1": float(f1_score(m_val, m_pred, average="macro")),  # F1 averaged over the four mediums
    }

    # Fill values for sessions that had no quiz (median per medium, from training rows that had a quiz).
    quizzed = train_df[train_df["quiz_available"] == 1]  # training rows with a real quiz
    quiz_fill_values = {  # used by the API when a request has no quiz data
        medium: {  # one entry per medium
            "recent_quiz_accuracy": float(quizzed.loc[quizzed["current_medium"] == medium, "recent_quiz_accuracy"].median()),  # median accuracy
            "response_time_seconds": float(quizzed.loc[quizzed["current_medium"] == medium, "response_time_seconds"].median()),  # median answer time
        }
        for medium in MEDIA  # loop over the four mediums
    }

    # ---------------- Report ----------------
    print("\nValidation results (fatigue label):")  # section title
    print(f"  {'model':<22}{'ROC-AUC':>9}{'PR-AUC':>9}{'F1':>8}{'Recall':>9}{'Prec.':>8}")  # table header
    for name, result in baseline_results.items():
        m = result["metrics"]
        print(f"  {name:<22}{m['roc_auc']:>9.3f}{m['pr_auc']:>9.3f}{m['f1']:>8.3f}{m['recall']:>9.3f}{m['precision']:>8.3f}")
    for name, m in [("CatBoost", cb_metrics)]:
        print(f"  {name:<22}{m['roc_auc']:>9.3f}{m['pr_auc']:>9.3f}{m['f1']:>8.3f}"  # metrics part 1
              f"{m['recall']:>9.3f}{m['precision']:>8.3f}")  # metrics part 2
    selected_name, selected = max(
        [(name, result) for name, result in baseline_results.items()] + [("CatBoost", {
            "model": fatigue_model, "probability": val_prob, "threshold": catboost_threshold, "metrics": cb_metrics,
        })],
        key=lambda item: (item[1]["metrics"]["f1"], item[1]["metrics"]["roc_auc"], item[0] == "Logistic Regression"),
    )
    fatigue_model = selected["model"]
    threshold = selected["threshold"]
    selected_metrics = selected["metrics"]
    print(f"  Selected synthetic-development candidate: {selected_name} (not independently validated)")
    print(f"  Decision threshold (best validation F1): {threshold}")  # chosen threshold
    if hasattr(fatigue_model, "get_best_iteration"):
        print(f"  Selected CatBoost trees after early stopping: {fatigue_model.get_best_iteration() + 1}")
    else:
        print("  Selected model does not use boosting iterations.")
    print(f"\nValidation results (recommended medium): accuracy {rec_metrics['accuracy']:.3f} | "  # recommender accuracy
          f"macro-F1 {rec_metrics['macro_f1']:.3f}")  # recommender macro-F1

    if hasattr(fatigue_model, "get_feature_importance"):
        importances = fatigue_model.get_feature_importance()
        names = fatigue_model.feature_names_
        print("\nTop fatigue features (CatBoost importance):")
        for i in np.argsort(importances)[::-1][:12]:
            print(f"  {names[i]:<40}{importances[i]:.2f}")
    else:
        print("\nSelected candidate is a baseline pipeline; CatBoost feature importance is not applicable.")

    # ---------------- Save ----------------
    bundle = {  # everything the test script and the API need
        "algorithm_name": ALGORITHM_NAME,  # algorithm name
        "model_type": selected_name,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # training time (UTC)
        "model_version": f"cmfc-synthetic-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "fatigue_model": fatigue_model,  # binary fatigue classifier
        "recommender_model": recommender,  # medium recommender
        "medium_classes": [str(c) for c in recommender.classes_],  # class order of the recommender output
        "threshold": threshold,  # decision threshold
        "feature_columns": FEATURES,  # exact input column order
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "dataset_sha256": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
        "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_commit": source_commit,
        "source_tree_dirty": source_tree_dirty,
        "dependency_lock_sha256": hashlib.sha256((MODEL_DIR.parent / "uv.lock").read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "random_seed": SEED,
        "split_id_digests": {
            "train": hashlib.sha256(json.dumps(sorted(train_ids)).encode()).hexdigest(),
            "validation": hashlib.sha256(json.dumps(sorted(val_ids)).encode()).hexdigest(),
            "test": hashlib.sha256(json.dumps(sorted(test_ids)).encode()).hexdigest(),
        },
        "categorical_columns": CATEGORICAL,  # text columns
        "numeric_columns": NUMERIC,  # numeric columns
        "quiz_fill_values": quiz_fill_values,  # fill values for missing quiz data
        "train_student_ids": train_ids,  # students used for training
        "validation_student_ids": val_ids,
        "test_student_ids": test_ids,  # held-out students for the test script
        "validation_metrics": {
            "evidence_class": "SYNTHETIC_SIMULATION_ONLY — NOT REAL-WORLD VALIDATION",
            "selected_model": selected_name,
            "fatigue": selected_metrics,
            "fatigue_candidates": {name: result["metrics"] for name, result in baseline_results.items()} | {"CatBoost": cb_metrics},
            "recommender": rec_metrics,
        },
        "library_versions": {  # versions used for training
            "scikit-learn": sklearn.__version__, "catboost": catboost.__version__,  # libraries
            "pandas": pd.__version__, "numpy": np.__version__,  # libraries
        },
    }
    with open(MODEL_FILE, "wb") as f:  # open the pickle file for writing
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)  # write the bundle
    manifest = {
        "algorithm": ALGORITHM_NAME,
        "model_version": bundle["model_version"],
        "artifact_sha256": hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest(),
        "dataset_sha256": bundle["dataset_sha256"],
        "training_script_sha256": bundle["training_script_sha256"],
        "source_commit": bundle["source_commit"],
        "source_tree_dirty": bundle["source_tree_dirty"],
        "dependency_lock_sha256": bundle["dependency_lock_sha256"],
        "library_versions": bundle["library_versions"],
        "split_id_digests": bundle["split_id_digests"],
        "evaluation_results": bundle["validation_metrics"],
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "model_type": selected_name,
        "threshold": threshold,
        "random_seed": SEED,
        "trained_at": bundle["trained_at"],
        "python_version": bundle["python_version"],
        "evidence_class": "SYNTHETIC_SIMULATION_ONLY — NOT REAL-WORLD VALIDATION",
        "signature_status": "UNSIGNED — managed signing key and release approval required",
    }
    manifest_file = MODEL_FILE.with_suffix(".manifest.json")
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Release metadata (unsigned): {manifest_file}")
    print(f"\nModel saved: {MODEL_FILE}")  # confirm location
    print("Next: python model/test.py")  # next step


if __name__ == "__main__":  # run main() only when executed directly
    main()  # start training
