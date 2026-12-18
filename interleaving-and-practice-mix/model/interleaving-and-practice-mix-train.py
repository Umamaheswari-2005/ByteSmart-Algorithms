"""Train and evaluate a leakage-aware question-correctness classifier.

The training workflow joins student, question, topic, session, and interaction
records, then constructs historical features using only answers and timestamps
that precede the current attempt. It divides data into training, validation,
and test sets by student, so the same learner does not appear in multiple
partitions. Hyperparameter and decision-threshold selection use validation
students; held-out test students are reserved for the final evaluation.

The model pipeline imputes and scales numeric inputs, imputes and one-hot
encodes categorical inputs, and trains an XGBoost binary classifier. Tuning
and evaluation results are printed in the terminal. Only the final model
pickle and its JSON metadata are saved under ``model/``.

Inputs are ``data/students.csv``, ``data/questions.csv``, ``data/topics.csv``,
``data/practice_sessions.csv``, and ``data/student_interactions.csv``. Exam
results are intentionally not used. Run from the project root with
``python train_models_improved.py`` after installing the dependencies declared
by the project.
"""

import json
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    classification_report,
)
from sklearn.model_selection import GroupShuffleSplit, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

NUMERIC_FEATURES = [
    "grade_level", "difficulty_level", "estimated_solving_time_sec", "marks_allocated",
    "attempt_number", "subtopic_previous_attempts", "subtopic_prior_accuracy",
    "subtopic_recent_accuracy_5", "subject_previous_attempts", "subject_prior_accuracy",
    "subject_recent_accuracy_5", "subtopic_prior_avg_response_ms",
    "days_since_subtopic_practice", "student_previous_attempts", "student_prior_accuracy",
]
CATEGORICAL_FEATURES = [
    "educational_tier", "institution_type", "subject_id", "topic_id", "subtopic_id", "question_type"
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Resolve paths from this script's location, not the shell's current directory.
# This works whether the script is launched from the project root or model/.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42
TEST_SIZE = 0.15          # Held-out students; never used for tuning
VALIDATION_SIZE = 0.15    # Held-out students from the remaining pool
N_TUNING_TRIALS = 18

os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Dataset Assembly and Leakage-Aware Features
# ---------------------------------------------------------------------------
def read_csv(name):
    """Load a CSV from ``DATA_DIR`` or raise if the dataset is missing."""
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {path}. Put the generated CSV files inside '{DATA_DIR}/'."
        )
    return pd.read_csv(path)


def build_training_frame():
    """Join source datasets and derive features available before each answer.

    Returns model inputs, binary targets, student group labels, and the numeric
    and categorical feature-name lists.
    """
    print("Loading project datasets...")
    students = read_csv("students.csv")
    questions = read_csv("questions.csv")
    topics = read_csv("topics.csv")
    sessions = read_csv("practice_sessions.csv")
    interactions = read_csv("student_interactions.csv")

    # Join only attributes that exist before the answer is submitted.
    df = interactions.merge(students, on="student_id", how="left")
    df = df.merge(questions, on="question_id", how="left")
    df = df.merge(
        sessions[["session_id", "student_id", "session_start_timestamp"]],
        on=["session_id", "student_id"],
        how="left",
        validate="many_to_one",
    )
    topic_columns = [
        c for c in ["subtopic_id", "subject_id", "topic_id"]
        if c in topics.columns
    ]
    topic_lookup = topics[topic_columns].drop_duplicates("subtopic_id")
    df = df.merge(topic_lookup, on="subtopic_id", how="left", validate="many_to_one")

    df["interaction_timestamp"] = pd.to_datetime(
        df["interaction_timestamp"], errors="coerce"
    )
    df["session_start_timestamp"] = pd.to_datetime(
        df["session_start_timestamp"], errors="coerce"
    )
    df = df.dropna(
        subset=["student_id", "interaction_timestamp", "is_correct", "subtopic_id"]
    ).copy()
    df["is_correct"] = df["is_correct"].astype(int)

    # Stable ordering makes every historical feature strictly prior to this row.
    df = df.sort_values(
        ["student_id", "interaction_timestamp", "interaction_id"]
    ).reset_index(drop=True)

    print(f"Merged interactions: {len(df):,}")

    # Historical features: shift(1) prevents the current answer entering its
    # own predictors. Grouping is per student, so held-out students cannot
    # contribute history to training students.
    subtopic_keys = ["student_id", "subtopic_id"]
    subject_keys = ["student_id", "subject_id"]

    subtopic_correct = df.groupby(subtopic_keys, sort=False)["is_correct"]
    subject_correct = df.groupby(subject_keys, sort=False)["is_correct"]

    df["subtopic_previous_attempts"] = subtopic_correct.cumcount()
    df["subtopic_prior_accuracy"] = subtopic_correct.transform(
        lambda s: s.shift(1).expanding().mean()
    )
    df["subtopic_recent_accuracy_5"] = subtopic_correct.transform(
        lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
    )

    df["subject_previous_attempts"] = subject_correct.cumcount()
    df["subject_prior_accuracy"] = subject_correct.transform(
        lambda s: s.shift(1).expanding().mean()
    )
    df["subject_recent_accuracy_5"] = subject_correct.transform(
        lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
    )

    response_group = df.groupby(subtopic_keys, sort=False)["response_time_ms"]
    df["subtopic_prior_avg_response_ms"] = response_group.transform(
        lambda s: s.shift(1).expanding().mean()
    )
    previous_time = df.groupby(subtopic_keys, sort=False)[
        "interaction_timestamp"
    ].shift(1)
    df["days_since_subtopic_practice"] = (
        (df["interaction_timestamp"] - previous_time).dt.total_seconds() / 86400
    )

    # Student's previous overall performance, still based only on past answers.
    overall_group = df.groupby("student_id", sort=False)["is_correct"]
    df["student_previous_attempts"] = overall_group.cumcount()
    df["student_prior_accuracy"] = overall_group.transform(
        lambda s: s.shift(1).expanding().mean()
    )

    # These are known at question-selection time or before the answer:
    # profile fields, question-bank metadata, and historical interaction data.
    numeric_features = NUMERIC_FEATURES
    categorical_features = CATEGORICAL_FEATURES

    # Keep only fields present in the supplied data. Missing optional metadata
    # is handled by the imputers below.
    for col in numeric_features:
        if col not in df.columns:
            df[col] = np.nan
    for col in categorical_features:
        if col not in df.columns:
            df[col] = np.nan

    feature_columns = numeric_features + categorical_features
    X = df[feature_columns].copy()
    y = df["is_correct"].astype(int)
    groups = df["student_id"].astype(str)

    # Remove invalid labels, if any.
    valid = y.isin([0, 1])
    return X.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True), \
        groups.loc[valid].reset_index(drop=True), numeric_features, categorical_features


def split_by_student(X, y, groups):
    """Create train, validation, and test partitions with disjoint students."""
    # First reserve the final test students.
    first = GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    train_val_idx, test_idx = next(first.split(X, y, groups))

    X_train_val, y_train_val = X.iloc[train_val_idx], y.iloc[train_val_idx]
    groups_train_val = groups.iloc[train_val_idx]

    # Then reserve validation students from the remaining students.
    relative_val_size = VALIDATION_SIZE / (1.0 - TEST_SIZE)
    second = GroupShuffleSplit(
        n_splits=1, test_size=relative_val_size, random_state=RANDOM_STATE + 1
    )
    train_rel, val_rel = next(
        second.split(X_train_val, y_train_val, groups_train_val)
    )

    train_idx = np.asarray(train_val_idx)[train_rel]
    val_idx = np.asarray(train_val_idx)[val_rel]

    return train_idx, val_idx, np.asarray(test_idx)


# ---------------------------------------------------------------------------
# Preprocessing and Model Evaluation
# ---------------------------------------------------------------------------
def make_pipeline(numeric_features, categorical_features, params):
    """Build preprocessing and XGBoost steps for the selected feature columns."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ])

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **params,
    )
    return Pipeline([("preprocessor", prep), ("model", model)])


def metric_row(name, y_true, probabilities, threshold):
    """Calculate classification and probability metrics at a threshold."""
    predictions = (probabilities >= threshold).astype(int)
    return {
        "Model": name,
        "Threshold": float(threshold),
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1_Score": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "Brier_Score": brier_score_loss(y_true, probabilities),
    }


# ---------------------------------------------------------------------------
# Tuning, Final Evaluation, and Artifact Export
# ---------------------------------------------------------------------------
def main():
    """Tune on validation students, evaluate once, and save the final model."""
    X, y, groups, numeric_features, categorical_features = build_training_frame()
    train_idx, val_idx, test_idx = split_by_student(X, y, groups)

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    train_students = set(groups.iloc[train_idx])
    val_students = set(groups.iloc[val_idx])
    test_students = set(groups.iloc[test_idx])
    assert train_students.isdisjoint(val_students)
    assert train_students.isdisjoint(test_students)
    assert val_students.isdisjoint(test_students)

    print("\nStudent-level split")
    print(f"Train: {len(X_train):,} rows / {len(train_students):,} students")
    print(f"Validation: {len(X_val):,} rows / {len(val_students):,} students")
    print(f"Test: {len(X_test):,} rows / {len(test_students):,} students")
    print("\nTuning XGBoost on validation students only...")

    # Search model capacity and regularization. These do not add data fields;
    # they tune how the model learns from practically available inputs.
    search_space = {
        "n_estimators": [300, 500, 700, 900],
        "max_depth": [2, 3, 4, 5],
        "learning_rate": [0.015, 0.025, 0.04, 0.06],
        "min_child_weight": [2, 4, 6, 8],
        "subsample": [0.75, 0.85, 0.95],
        "colsample_bytree": [0.75, 0.85, 0.95],
        "reg_alpha": [0.0, 0.05, 0.2, 0.5],
        "reg_lambda": [1.0, 2.0, 4.0, 6.0],
        "gamma": [0.0, 0.05, 0.15],
    }
    candidates = list(ParameterSampler(
        search_space, n_iter=N_TUNING_TRIALS, random_state=RANDOM_STATE
    ))

    tuning_rows = []
    best_pipeline = None
    best_params = None
    best_val_accuracy = -1.0
    best_val_auc = -1.0

    for trial, params in enumerate(candidates, start=1):
        pipeline = make_pipeline(numeric_features, categorical_features, params)
        pipeline.fit(X_train, y_train)
        val_prob = pipeline.predict_proba(X_val)[:, 1]

        # Select threshold using validation data only. Test set remains untouched.
        thresholds = np.arange(0.30, 0.701, 0.01)
        threshold_scores = [
            (accuracy_score(y_val, (val_prob >= t).astype(int)), t)
            for t in thresholds
        ]
        val_accuracy, best_threshold = max(threshold_scores, key=lambda x: x[0])
        val_auc = roc_auc_score(y_val, val_prob)

        tuning_rows.append({
            "trial": trial,
            "validation_accuracy": val_accuracy,
            "validation_roc_auc": val_auc,
            "threshold": best_threshold,
            **params,
        })
        print(
            f"Trial {trial:02d}/{N_TUNING_TRIALS} | "
            f"val accuracy={val_accuracy:.4f} | val ROC-AUC={val_auc:.4f} | "
            f"threshold={best_threshold:.2f}"
        )

        # Accuracy is the primary objective requested. ROC-AUC breaks ties.
        if (val_accuracy > best_val_accuracy) or (
            np.isclose(val_accuracy, best_val_accuracy) and val_auc > best_val_auc
        ):
            best_val_accuracy = val_accuracy
            best_val_auc = val_auc
            best_pipeline = pipeline
            best_params = params
            selected_threshold = best_threshold

    # Refit the selected configuration on train + validation students.
    # The test students have not participated in fitting or tuning.
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)
    final_pipeline = make_pipeline(
        numeric_features, categorical_features, best_params
    )
    final_pipeline.fit(X_train_val, y_train_val)

    test_prob = final_pipeline.predict_proba(X_test)[:, 1]
    final_metrics = metric_row(
        "Tuned XGBoost", y_test, test_prob, selected_threshold
    )

    # Also report the conventional 0.50 threshold for transparent comparison.
    default_metrics = metric_row("Tuned XGBoost (threshold 0.50)", y_test, test_prob, 0.50)
    comparison = pd.DataFrame([final_metrics, default_metrics])

    # Save only the trained model and its metadata. All results remain in the
    # terminal; no CSV, chart, or other training-output files are created.
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(
        MODEL_DIR, "interleaving-and-practice-mix-model.pkl"
    )
    joblib.dump(final_pipeline, model_path)

    info = {
        "best_model": "XGBoost",
        "selection_metric": "validation_accuracy",
        "validation_accuracy": float(best_val_accuracy),
        "validation_roc_auc": float(best_val_auc),
        "decision_threshold": float(selected_threshold),
        "test_metrics": final_metrics,
        "features_numeric": numeric_features,
        "features_categorical": categorical_features,
        "target": "is_correct",
        "split_method": "GroupShuffleSplit by student",
        "exam_percentage_used": False,
        "future_session_statistics_used": False,
        "best_parameters": best_params,
        "train_students": len(train_students),
        "validation_students": len(val_students),
        "test_students": len(test_students),
    }
    metadata_path = os.path.join(
        MODEL_DIR, "interleaving-and-practice-mix-metadata.json"
    )
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4)

    print("\nTUNING RESULTS (terminal only)")
    print(pd.DataFrame(tuning_rows).to_string(index=False))

    print("\nTHRESHOLD COMPARISON (terminal only)")
    print(comparison.to_string(index=False))

    print("\n" + "=" * 65)
    print("FINAL HELD-OUT TEST RESULTS")
    print("=" * 65)
    for key, value in final_metrics.items():
        if isinstance(value, float):
            print(f"{key:>12}: {value:.4f}")
        else:
            print(f"{key:>12}: {value}")

    test_predictions = (test_prob >= selected_threshold).astype(int)
    print("\nClassification report (held-out students):")
    print(classification_report(y_test, test_predictions, zero_division=0))

    print(f"\nSaved model pickle: {model_path}")
    print(f"Saved model metadata: {metadata_path}")
    print("No training result or output files were saved.")
    print(
        "\nImportant: compare this held-out test accuracy with your previous "
        "0.7666 only if both runs used the same generated dataset and equivalent "
        "student-level test populations. A result below 85% is still valid; "
        "do not change the split or add unavailable information to inflate it."
    )




# ==================== MERGED: bkt_mastery.py ====================
"""Estimate learner mastery for each practiced curriculum subtopic.

Purpose
-------
This module implements Bayesian Knowledge Tracing (BKT) to turn each learner's
ordered correct/incorrect answers into a probability of mastery for the
associated curriculum subtopic. It is an offline data-processing and model-fit
script: it reads the project's CSV datasets, estimates shared BKT parameters,
applies those parameters to valid interaction sequences, and writes analysis
tables and fit metadata. It does not expose a web service or save a reusable
trained estimator.

Processing workflow
-------------------
The script loads student interactions, question-to-subtopic mappings, and
subtopic curriculum metadata from ``data/``. It validates required columns,
joins the metadata, converts timestamps and answers to usable values, discards
rows missing a student ID, subtopic ID, valid timestamp, or binary answer, and
sorts the remaining rows by student, subtopic, timestamp, and interaction
identifier.

Responses are grouped into separate sequences for each student and subtopic.
When at least ten unique students are available, a group-based split reserves
students from parameter fitting; otherwise all available students are used
for fitting. A single set of initial-mastery, learning, guessing, and slipping
probabilities is estimated from the selected sequences with SciPy's optimizer.
The configured defaults are used when there are fewer than ten training
sequences or the optimizer returns a non-finite objective value. The resulting
parameters are then applied to every valid interaction, including interactions
from held-out students. For each answer, the script records mastery before the
answer and updates it using the response evidence followed by the modeled
learning transition.

Inputs
------
The expected input files are:

* ``data/student_interactions.csv``: interaction, student, question, answer,
  timestamp, and session fields.
* ``data/questions.csv``: question identifiers and their ``subtopic_id``.
* ``data/topics.csv``: subtopic identifiers and their subject, topic, and
  display-name metadata.

These files are read with pandas. The interaction table must contain the
columns validated in :func:`prepare_data`; topic metadata must include
``subtopic_id``, ``subject_id``, ``topic_id``, and ``subtopic_name``.

Outputs
-------
The script creates ``data/outputs/bkt/`` if needed and writes:

* ``interaction_mastery.csv``: one row per valid response, including mastery
  immediately before and after that response.
* ``student_subtopic_mastery.csv``: each student's latest recorded mastery
  estimate and its ``Needs Support``, ``Developing``, or ``Mastered`` band for
  each practiced subtopic.
* ``subtopic_mastery_summary.csv``: student counts and aggregate mastery
  statistics and band counts for each subtopic.
* ``bkt_parameters.json``: parameter values, fitting status, training and
  held-out counts, processed interaction count, and mastery-band definitions.

Execution and interpretation
----------------------------
Run from the project root with ``python bkt_mastery.py``. The implementation
uses NumPy and pandas for calculations and data preparation, SciPy for
parameter optimization, and scikit-learn's ``GroupShuffleSplit`` to keep
students grouped during the fitting split. These outputs are probabilistic
indicators derived from recorded answers, not verified measures of a learner's
actual knowledge. The module also suppresses Python warnings for the duration
of its process.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths and Default Model Parameters
# ---------------------------------------------------------------------------
bkt_DATA_DIR = str(PROJECT_DIR / "data")
bkt_OUTPUT_DIR = str(PROJECT_DIR / "data" / "outputs")
bkt_RANDOM_STATE = 42

bkt_DEFAULT_PARAMS = {
    "p_init": 0.30,
    "p_learn": 0.15,
    "p_guess": 0.20,
    "p_slip": 0.10,
}


# ---------------------------------------------------------------------------
# Interaction Preparation and Parameter Estimation
# ---------------------------------------------------------------------------
def bkt_load_csv(filename):
    """Read a project dataset from ``DATA_DIR``.

    Raises
    ------
    FileNotFoundError
        If the requested CSV does not exist.
    """
    path = os.path.join(bkt_DATA_DIR, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Cannot find {path}. Put the generated CSV files inside '{bkt_DATA_DIR}/'."
        )
    return pd.read_csv(path)


def bkt_prepare_data():
    """Join curriculum metadata to valid, ordered student interactions.

    Returns the cleaned interaction frame and per-student/subtopic response
    sequences used for parameter fitting.
    """
    interactions = bkt_load_csv("student_interactions.csv")
    questions = bkt_load_csv("questions.csv")
    topics = bkt_load_csv("topics.csv")

    required = {
        "interaction_id", "session_id", "student_id", "question_id",
        "is_correct", "interaction_timestamp"
    }
    missing = required - set(interactions.columns)
    if missing:
        raise ValueError(f"student_interactions.csv missing columns: {sorted(missing)}")

    df = interactions.merge(
        questions[["question_id", "subtopic_id"]].drop_duplicates("question_id"),
        on="question_id", how="left", validate="many_to_one"
    )
    topic_cols = ["subtopic_id", "subject_id", "topic_id", "subtopic_name"]
    absent = set(topic_cols) - set(topics.columns)
    if absent:
        raise ValueError(f"topics.csv missing columns: {sorted(absent)}")
    df = df.merge(
        topics[topic_cols].drop_duplicates("subtopic_id"),
        on="subtopic_id", how="left", validate="many_to_one"
    )

    df["interaction_timestamp"] = pd.to_datetime(
        df["interaction_timestamp"], errors="coerce"
    )
    df["is_correct"] = pd.to_numeric(df["is_correct"], errors="coerce")
    df = df.dropna(
        subset=["student_id", "subtopic_id", "interaction_timestamp", "is_correct"]
    ).copy()
    df = df[df["is_correct"].isin([0, 1])].copy()
    df["is_correct"] = df["is_correct"].astype(int)
    df["student_id"] = df["student_id"].astype(str)
    df = df.sort_values(
        ["student_id", "subtopic_id", "interaction_timestamp", "interaction_id"]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid interaction rows found after joining questions and topics.")

    sequences = []
    for (student, subtopic), group in df.groupby(
        ["student_id", "subtopic_id"], sort=False
    ):
        observations = group["is_correct"].astype(int).tolist()
        if observations:
            sequences.append({
                "student_id": student,
                "subtopic_id": str(subtopic),
                "observations": observations,
            })
    return df, sequences


def bkt_decode_parameters(raw):
    """Map unconstrained optimizer values into valid BKT probabilities."""
    sigmoid = 1.0 / (1.0 + np.exp(-raw))
    return {
        "p_init": float(0.01 + 0.98 * sigmoid[0]),
        "p_learn": float(0.001 + 0.799 * sigmoid[1]),
        "p_guess": float(0.001 + 0.489 * sigmoid[2]),
        "p_slip": float(0.001 + 0.489 * sigmoid[3]),
    }


def bkt_log_likelihood(sequences, params):
    """Calculate the log likelihood of response sequences under BKT params."""
    p_init = params["p_init"]
    p_learn = params["p_learn"]
    p_guess = params["p_guess"]
    p_slip = params["p_slip"]
    total = 0.0
    eps = 1e-12

    for observations in sequences:
        p_known = p_init
        for answer in observations:
            if answer == 1:
                p_observation = (
                    p_known * (1.0 - p_slip) + (1.0 - p_known) * p_guess
                )
                posterior = (
                    p_known * (1.0 - p_slip)
                ) / max(p_observation, eps)
            else:
                p_observation = (
                    p_known * p_slip + (1.0 - p_known) * (1.0 - p_guess)
                )
                posterior = (
                    p_known * p_slip
                ) / max(p_observation, eps)

            total += np.log(max(p_observation, eps))
            p_known = posterior + (1.0 - posterior) * p_learn

    return total


def bkt_fit_parameters(training_sequences):
    """Fit shared BKT parameters, falling back to defaults when needed.

    Returns the parameter mapping and a string describing how it was obtained.
    """
    print("Fitting shared BKT parameters...")
    if len(training_sequences) < 10:
        print("Too few sequences; using standard starting parameters.")
        return bkt_DEFAULT_PARAMS.copy(), "defaults_due_to_insufficient_sequences"

    initial = np.array([-0.85, -1.75, -1.40, -2.20])

    def objective(raw):
        """Minimize the regularized negative log likelihood."""
        params = bkt_decode_parameters(raw)
        return -bkt_log_likelihood(training_sequences, params) + (
            0.02 * np.sum((raw - initial) ** 2)
        )

    result = minimize(
        objective, initial, method="L-BFGS-B", options={"maxiter": 500}
    )
    if not np.isfinite(result.fun):
        print("Optimization failed; using standard starting parameters.")
        return bkt_DEFAULT_PARAMS.copy(), "defaults_due_to_optimization_failure"

    params = bkt_decode_parameters(result.x)
    return params, "fitted_on_training_students"


# ---------------------------------------------------------------------------
# Mastery Updates and Output Tables
# ---------------------------------------------------------------------------
def bkt_update_mastery(prior, answer, params):
    """Update a learner's mastery estimate after one binary response."""
    if answer == 1:
        likelihood_known = 1.0 - params["p_slip"]
        likelihood_unknown = params["p_guess"]
    else:
        likelihood_known = params["p_slip"]
        likelihood_unknown = 1.0 - params["p_guess"]

    numerator = prior * likelihood_known
    denominator = numerator + (1.0 - prior) * likelihood_unknown
    posterior = numerator / denominator if denominator > 0 else prior

    # Learning transition after the observed response.
    return float(np.clip(
        posterior + (1.0 - posterior) * params["p_learn"], 0.0, 1.0
    ))


def bkt_create_mastery_outputs(df, params):
    """Build per-interaction, latest-state, and subtopic-summary frames."""
    rows = []
    for (student, subtopic), group in df.groupby(
        ["student_id", "subtopic_id"], sort=False
    ):
        group = group.sort_values(
            ["interaction_timestamp", "interaction_id"]
        )
        mastery = params["p_init"]

        for row in group.itertuples(index=False):
            before = mastery
            mastery = bkt_update_mastery(mastery, int(row.is_correct), params)
            rows.append({
                "interaction_id": row.interaction_id,
                "session_id": row.session_id,
                "student_id": str(row.student_id),
                "question_id": row.question_id,
                "subtopic_id": str(row.subtopic_id),
                "subject_id": row.subject_id,
                "topic_id": row.topic_id,
                "subtopic_name": row.subtopic_name,
                "interaction_timestamp": row.interaction_timestamp,
                "is_correct": int(row.is_correct),
                "mastery_before": round(before, 6),
                "mastery_after": round(mastery, 6),
            })

    history = pd.DataFrame(rows)
    latest = (
        history.sort_values(["interaction_timestamp", "interaction_id"])
        .groupby(["student_id", "subtopic_id"], as_index=False)
        .tail(1).copy()
    )
    latest = latest.rename(columns={
        "mastery_after": "mastery_probability",
        "interaction_timestamp": "last_practice_timestamp",
    })
    latest["mastery_level"] = pd.cut(
        latest["mastery_probability"],
        bins=[-0.001, 0.40, 0.70, 1.001],
        labels=["Needs Support", "Developing", "Mastered"],
    ).astype(str)

    summary = latest.groupby(
        ["subject_id", "topic_id", "subtopic_id", "subtopic_name"],
        dropna=False
    ).agg(
        students_practiced=("student_id", "nunique"),
        average_mastery=("mastery_probability", "mean"),
        median_mastery=("mastery_probability", "median"),
        needs_support_count=(
            "mastery_level", lambda x: (x == "Needs Support").sum()
        ),
        developing_count=(
            "mastery_level", lambda x: (x == "Developing").sum()
        ),
        mastered_count=("mastery_level", lambda x: (x == "Mastered").sum()),
    ).reset_index()

    summary["average_mastery"] = summary["average_mastery"].round(4)
    summary["median_mastery"] = summary["median_mastery"].round(4)
    return history, latest, summary


# ---------------------------------------------------------------------------
# Command-Line Workflow
# ---------------------------------------------------------------------------
def bkt_main():
    """Fit BKT parameters and display mastery results in the terminal only."""
    df, sequences = bkt_prepare_data()

    # Fit shared parameters on training students only.
    if df["student_id"].nunique() >= 10:
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=0.20, random_state=bkt_RANDOM_STATE
        )
        _, heldout_rows = next(
            splitter.split(np.zeros((len(df), 1)), groups=df["student_id"])
        )
        heldout_students = set(df.iloc[heldout_rows]["student_id"])
        training_students = set(df["student_id"]) - heldout_students
        training_sequences = [
            s["observations"] for s in sequences
            if s["student_id"] in training_students
        ]
    else:
        heldout_students = set()
        training_students = set(df["student_id"])
        training_sequences = [s["observations"] for s in sequences]

    params, fit_status = bkt_fit_parameters(training_sequences)
    history, latest, summary = bkt_create_mastery_outputs(df, params)

    metadata = {
        "algorithm": "Bayesian Knowledge Tracing",
        "parameter_fit_status": fit_status,
        "parameters": params,
        "training_student_count": len(training_students),
        "heldout_student_count": len(heldout_students),
        "training_sequence_count": len(training_sequences),
        "interaction_count": len(history),
        "mastery_bands": {
            "Needs Support": "mastery_probability <= 0.40",
            "Developing": "0.40 < mastery_probability <= 0.70",
            "Mastered": "mastery_probability > 0.70",
        },
        "note": (
            "Mastery is a probabilistic estimate, not a verified measure of "
            "actual knowledge. It updates after each recorded answer."
        ),
    }
    print("\nBKT completed.")
    print(f"Interactions processed: {len(history):,}")
    print(f"Student-subtopic states: {len(latest):,}")
    print(f"Subtopics summarized: {len(summary):,}")
    print("\nMastery distribution:")
    print(latest["mastery_level"].value_counts().to_string())
    print("\nSample student-subtopic mastery:")
    print(latest.head(10).to_string(index=False))
    print("\nBKT results were displayed only; no files were saved.")



# ==================== MERGED: build_knowledge_graph.py ====================
"""Build and validate a graph of subjects, topics, subtopics, and questions.

The script reads the curriculum CSV files, checks required columns and
references, and creates a directed graph with ``contains`` and
``prerequisite_of`` relationships. It records problems such as duplicate
identifiers, invalid attributes, unresolved prerequisites, self-prerequisites,
and prerequisite cycles instead of silently treating the input as complete.
Helper functions expose graph lookups for curriculum relationships.

The curriculum graph intentionally does not contain learner-specific state.
Optional Bayesian Knowledge Tracing (BKT) results are loaded from a separate
CSV and queried by ``get_student_mastery`` without mutating the graph.

By default, the script reads ``data/subjects.csv``, ``data/topics.csv``, and
``data/questions.csv``. It optionally reads the BKT mastery file at
``data/outputs/bkt/student_subtopic_mastery.csv`` and writes graph JSON/CSV
exports, a summary, and validation findings under
``data/outputs/knowledge_graph/``. The data, BKT, and output directories can
be overridden with command-line options. Run with
``uv run python build_knowledge_graph.py`` from the project directory.
"""


import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


knowledge_graph_PROJECT_DIR = Path(__file__).resolve().parents[1]
knowledge_graph_DEFAULT_DATA_DIR = knowledge_graph_PROJECT_DIR / "data"
knowledge_graph_DEFAULT_BKT_DIR = knowledge_graph_PROJECT_DIR / "data" / "outputs"
knowledge_graph_DEFAULT_OUTPUT_DIR = knowledge_graph_PROJECT_DIR / "data" / "outputs"

knowledge_graph_SUBJECT_COLUMNS = ["subject_id", "subject_name", "educational_tier"]
knowledge_graph_TOPIC_COLUMNS = [
    "subject_id",
    "topic_id",
    "topic_name",
    "subtopic_id",
    "subtopic_name",
    "grade_level",
    "prerequisite_topic_ids",
]
knowledge_graph_QUESTION_COLUMNS = [
    "question_id",
    "subtopic_id",
    "question_text",
    "question_type",
    "difficulty_level",
    "concept_tag",
    "estimated_solving_time_sec",
    "marks_allocated",
]
knowledge_graph_MASTERY_COLUMNS = [
    "student_id",
    "subtopic_id",
    "mastery_probability",
    "mastery_level",
    "last_practice_timestamp",
]


def knowledge_graph__blank_validation() -> dict[str, list[dict[str, Any]]]:
    """Create the empty report buckets used while validating graph inputs."""
    return {
        "missing_subject_references": [],
        "missing_topic_references": [],
        "missing_subtopic_references": [],
        "questions_without_valid_subtopics": [],
        "unresolved_prerequisites": [],
        "prerequisite_cycles": [],
        "self_prerequisites": [],
        "duplicate_identifiers": [],
        "invalid_attributes": [],
    }


def knowledge_graph__read_csv(path: Path, required_columns: list[str]) -> pd.DataFrame:
    """Read a CSV as strings and ensure that its required headers are present.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not name a file.
    ValueError
        If parsing fails or required columns are absent.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file not found: {path}")
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read CSV file {path}: {exc}") from exc
    missing_columns = sorted(set(required_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(
            f"{path} is missing required columns: {', '.join(missing_columns)}"
        )
    return frame


def knowledge_graph_load_and_validate_csvs(
    data_dir: str | Path = knowledge_graph_DEFAULT_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load subjects, topics, and questions from the curriculum data folder."""
    data_dir = Path(data_dir)
    subjects = knowledge_graph__read_csv(data_dir / "subjects.csv", knowledge_graph_SUBJECT_COLUMNS)
    topics = knowledge_graph__read_csv(data_dir / "topics.csv", knowledge_graph_TOPIC_COLUMNS)
    questions = knowledge_graph__read_csv(data_dir / "questions.csv", knowledge_graph_QUESTION_COLUMNS)
    return subjects, topics, questions


def knowledge_graph__text(value: Any) -> str:
    """Convert a CSV value to stripped text, treating ``None`` as empty."""
    if value is None:
        return ""
    return str(value).strip()


def knowledge_graph__number(
    value: Any,
    *,
    source_id: str,
    attribute: str,
    validation: dict[str, list[dict[str, Any]]],
    integer: bool = False,
) -> int | float | None:
    """Parse and validate a finite numeric attribute for graph construction.

    Invalid or missing values are recorded in ``validation`` and return
    ``None``. Integral values are returned as integers when requested.
    """
    raw = knowledge_graph__text(value)
    if not raw:
        validation["invalid_attributes"].append({
            "source_id": source_id,
            "attribute": attribute,
            "value": raw,
            "reason": "missing_numeric_value",
        })
        return None
    try:
        number = float(raw)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        validation["invalid_attributes"].append({
            "source_id": source_id,
            "attribute": attribute,
            "value": raw,
            "reason": "not_a_finite_number",
        })
        return None
    return int(number) if integer and number.is_integer() else number


def knowledge_graph__attributes_agree(rows: pd.DataFrame, columns: list[str]) -> bool:
    """Return whether each selected column has at most one normalized value."""
    return all(
        rows[column].map(knowledge_graph__text).nunique(dropna=False) <= 1
        for column in columns
        if column in rows.columns
    )


def knowledge_graph__add_node(
    graph: nx.DiGraph,
    node_id: str,
    attributes: dict[str, Any],
) -> None:
    """Add a node only if its identifier is not already present."""
    if node_id not in graph:
        graph.add_node(node_id, **attributes)


def knowledge_graph_create_subject_nodes(
    graph: nx.DiGraph,
    subjects: pd.DataFrame,
    validation: dict[str, list[dict[str, Any]]],
) -> dict[str, str]:
    """Create one graph node per subject and return source-ID mappings."""
    subject_nodes: dict[str, str] = {}
    for subject_id, rows in subjects.groupby("subject_id", sort=True):
        subject_id = knowledge_graph__text(subject_id)
        if not subject_id:
            validation["missing_subject_references"].append({
                "source": "subjects.csv",
                "row_count": len(rows),
                "reason": "empty_subject_id",
            })
            continue
        if len(rows) > 1:
            validation["duplicate_identifiers"].append({
                "node_type": "subject",
                "source_id": subject_id,
                "row_count": len(rows),
            })
        row = rows.iloc[0]
        node_id = f"SUBJECT:{subject_id}"
        knowledge_graph__add_node(graph, node_id, {
            "node_type": "subject",
            "source_id": subject_id,
            "label": knowledge_graph__text(row["subject_name"]) or subject_id,
            "subject_id": subject_id,
            "subject_name": knowledge_graph__text(row["subject_name"]),
            "educational_tier": knowledge_graph__text(row["educational_tier"]),
        })
        subject_nodes[subject_id] = node_id
    return subject_nodes


def knowledge_graph_create_topic_nodes(
    graph: nx.DiGraph,
    topics: pd.DataFrame,
    subject_nodes: dict[str, str],
    validation: dict[str, list[dict[str, Any]]],
) -> dict[str, str]:
    """Create topic nodes and connect resolvable subjects to their topics."""
    topic_nodes: dict[str, str] = {}
    for topic_id, rows in topics.groupby("topic_id", sort=True):
        topic_id = knowledge_graph__text(topic_id)
        if not topic_id:
            validation["missing_topic_references"].append({
                "source": "topics.csv",
                "row_count": len(rows),
                "reason": "empty_topic_id",
            })
            continue
        if not knowledge_graph__attributes_agree(rows, ["subject_id", "topic_name"]):
            validation["invalid_attributes"].append({
                "source_id": topic_id,
                "node_type": "topic",
                "reason": "conflicting_topic_attributes",
            })
        row = rows.iloc[0]
        subject_id = knowledge_graph__text(row["subject_id"])
        node_id = f"TOPIC:{topic_id}"
        grade_levels = sorted({
            grade
            for value in rows["grade_level"]
            if (grade := knowledge_graph__number(
                value,
                source_id=topic_id,
                attribute="grade_level",
                validation=validation,
                integer=True,
            )) is not None
        })
        topic_grade_level: int | float | list[int | float] | None
        if len(grade_levels) == 1:
            topic_grade_level = grade_levels[0]
        elif grade_levels:
            topic_grade_level = grade_levels
        else:
            topic_grade_level = None
        knowledge_graph__add_node(graph, node_id, {
            "node_type": "topic",
            "source_id": topic_id,
            "label": knowledge_graph__text(row["topic_name"]) or topic_id,
            "topic_id": topic_id,
            "topic_name": knowledge_graph__text(row["topic_name"]),
            "subject_id": subject_id,
            "grade_level": topic_grade_level,
        })
        if len(grade_levels) > 1:
            graph.nodes[node_id]["grade_levels"] = grade_levels
        topic_nodes[topic_id] = node_id
        if not subject_id or subject_id not in subject_nodes:
            validation["missing_subject_references"].append({
                "topic_id": topic_id,
                "subject_id": subject_id or None,
            })
        else:
            graph.add_edge(
                subject_nodes[subject_id],
                node_id,
                relation="contains_topic",
            )
    return topic_nodes


def knowledge_graph_create_subtopic_nodes(
    graph: nx.DiGraph,
    topics: pd.DataFrame,
    topic_nodes: dict[str, str],
    validation: dict[str, list[dict[str, Any]]],
) -> dict[str, str]:
    """Create subtopic nodes and connect resolvable parent topics."""
    subtopic_nodes: dict[str, str] = {}
    for subtopic_id, rows in topics.groupby("subtopic_id", sort=True):
        subtopic_id = knowledge_graph__text(subtopic_id)
        if not subtopic_id:
            validation["missing_subtopic_references"].append({
                "source": "topics.csv",
                "row_count": len(rows),
                "reason": "empty_subtopic_id",
            })
            continue
        if len(rows) > 1:
            validation["duplicate_identifiers"].append({
                "node_type": "subtopic",
                "source_id": subtopic_id,
                "row_count": len(rows),
            })
        if not knowledge_graph__attributes_agree(
            rows,
            ["topic_id", "subject_id", "subtopic_name", "grade_level"],
        ):
            validation["invalid_attributes"].append({
                "source_id": subtopic_id,
                "node_type": "subtopic",
                "reason": "conflicting_subtopic_attributes",
            })
        row = rows.iloc[0]
        topic_id = knowledge_graph__text(row["topic_id"])
        node_id = f"SUBTOPIC:{subtopic_id}"
        knowledge_graph__add_node(graph, node_id, {
            "node_type": "subtopic",
            "source_id": subtopic_id,
            "label": knowledge_graph__text(row["subtopic_name"]) or subtopic_id,
            "subtopic_id": subtopic_id,
            "subtopic_name": knowledge_graph__text(row["subtopic_name"]),
            "topic_id": topic_id,
            "subject_id": knowledge_graph__text(row["subject_id"]),
            "grade_level": knowledge_graph__number(
                row["grade_level"],
                source_id=subtopic_id,
                attribute="grade_level",
                validation=validation,
                integer=True,
            ),
        })
        subtopic_nodes[subtopic_id] = node_id
        if not topic_id or topic_id not in topic_nodes:
            validation["missing_topic_references"].append({
                "subtopic_id": subtopic_id,
                "topic_id": topic_id or None,
            })
        else:
            graph.add_edge(
                topic_nodes[topic_id],
                node_id,
                relation="contains_subtopic",
            )
    return subtopic_nodes


def knowledge_graph_create_question_nodes(
    graph: nx.DiGraph,
    questions: pd.DataFrame,
    subtopic_nodes: dict[str, str],
    validation: dict[str, list[dict[str, Any]]],
) -> None:
    """Create question nodes and connect them to valid subtopic nodes."""
    for question_id, rows in questions.groupby("question_id", sort=True):
        question_id = knowledge_graph__text(question_id)
        if not question_id:
            validation["invalid_attributes"].append({
                "source": "questions.csv",
                "reason": "empty_question_id",
                "row_count": len(rows),
            })
            continue
        if len(rows) > 1:
            validation["duplicate_identifiers"].append({
                "node_type": "question",
                "source_id": question_id,
                "row_count": len(rows),
            })
        row = rows.iloc[0]
        subtopic_id = knowledge_graph__text(row["subtopic_id"])
        node_id = f"QUESTION:{question_id}"
        knowledge_graph__add_node(graph, node_id, {
            "node_type": "question",
            "source_id": question_id,
            "label": knowledge_graph__text(row["question_text"]) or question_id,
            "question_id": question_id,
            "question_text": knowledge_graph__text(row["question_text"]),
            "question_type": knowledge_graph__text(row["question_type"]),
            "difficulty_level": knowledge_graph__number(
                row["difficulty_level"],
                source_id=question_id,
                attribute="difficulty_level",
                validation=validation,
            ),
            "concept_tag": knowledge_graph__text(row["concept_tag"]),
            "estimated_solving_time_sec": knowledge_graph__number(
                row["estimated_solving_time_sec"],
                source_id=question_id,
                attribute="estimated_solving_time_sec",
                validation=validation,
            ),
            "marks_allocated": knowledge_graph__number(
                row["marks_allocated"],
                source_id=question_id,
                attribute="marks_allocated",
                validation=validation,
            ),
            "subtopic_id": subtopic_id,
        })
        if not subtopic_id or subtopic_id not in subtopic_nodes:
            validation["questions_without_valid_subtopics"].append({
                "question_id": question_id,
                "subtopic_id": subtopic_id or None,
            })
            if subtopic_id:
                validation["missing_subtopic_references"].append({
                    "question_id": question_id,
                    "subtopic_id": subtopic_id,
                })
        else:
            graph.add_edge(
                subtopic_nodes[subtopic_id],
                node_id,
                relation="contains_question",
            )


def knowledge_graph__parse_prerequisite_ids(raw_value: Any) -> tuple[list[str], str | None]:
    """Decode a prerequisite cell as a JSON list of string or integer IDs."""
    raw = knowledge_graph__text(raw_value)
    if not raw:
        return [], None
    try:
        values = json.loads(raw)
    except json.JSONDecodeError as exc:
        return [], f"invalid_json: {exc.msg}"
    if not isinstance(values, list):
        return [], "prerequisite value is not a JSON list"
    ids = []
    for value in values:
        if not isinstance(value, (str, int)):
            return [], f"prerequisite ID must be a string or integer: {value!r}"
        prerequisite_id = knowledge_graph__text(value)
        if prerequisite_id:
            ids.append(prerequisite_id)
    return ids, None


def knowledge_graph_create_prerequisite_relationships(
    graph: nx.DiGraph,
    topics: pd.DataFrame,
    topic_nodes: dict[str, str],
    subtopic_nodes: dict[str, str],
    validation: dict[str, list[dict[str, Any]]],
) -> None:
    """Add prerequisite edges and record malformed or unresolved references."""
    seen: set[tuple[str, str]] = set()
    for row in topics.to_dict("records"):
        topic_id = knowledge_graph__text(row["topic_id"])
        subtopic_id = knowledge_graph__text(row["subtopic_id"])
        prerequisites, parse_error = knowledge_graph__parse_prerequisite_ids(
            row["prerequisite_topic_ids"]
        )
        if parse_error:
            validation["unresolved_prerequisites"].append({
                "dependent_topic_id": topic_id or None,
                "dependent_subtopic_id": subtopic_id or None,
                "raw_value": knowledge_graph__text(row["prerequisite_topic_ids"]),
                "reason": parse_error,
            })
            continue
        for prerequisite_id in prerequisites:
            if prerequisite_id in topic_nodes:
                source = topic_nodes[prerequisite_id]
                target = topic_nodes.get(topic_id)
                target_type = "topic"
            elif prerequisite_id in subtopic_nodes:
                source = subtopic_nodes[prerequisite_id]
                target = subtopic_nodes.get(subtopic_id)
                target_type = "subtopic"
            else:
                validation["unresolved_prerequisites"].append({
                    "prerequisite_id": prerequisite_id,
                    "dependent_topic_id": topic_id or None,
                    "dependent_subtopic_id": subtopic_id or None,
                    "reason": "prerequisite ID does not match a known topic or subtopic",
                })
                continue
            if target is None:
                validation["unresolved_prerequisites"].append({
                    "prerequisite_id": prerequisite_id,
                    "dependent_topic_id": topic_id or None,
                    "dependent_subtopic_id": subtopic_id or None,
                    "reason": f"dependent {target_type} does not resolve",
                })
                continue
            if source == target:
                validation["self_prerequisites"].append({
                    "prerequisite_id": prerequisite_id,
                    "dependent_id": topic_id if target_type == "topic" else subtopic_id,
                    "node_type": target_type,
                })
                continue
            edge = (source, target)
            if edge not in seen:
                graph.add_edge(source, target, relation="prerequisite_of")
                seen.add(edge)


def knowledge_graph_check_missing_references(
    validation: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Return all reference-validation findings collected during construction."""
    return validation


def knowledge_graph_detect_prerequisite_cycles(
    graph: nx.DiGraph,
    validation: dict[str, list[dict[str, Any]]] | None = None,
) -> list[list[str]]:
    """Find prerequisite cycles and optionally store normalized cycle reports."""
    prerequisite_graph = nx.DiGraph()
    for source, target, attributes in graph.edges(data=True):
        if attributes.get("relation") == "prerequisite_of":
            prerequisite_graph.add_edge(source, target)

    cycles = []
    for cycle in nx.simple_cycles(prerequisite_graph):
        if cycle:
            smallest_index = min(range(len(cycle)), key=cycle.__getitem__)
            normalized = cycle[smallest_index:] + cycle[:smallest_index]
            cycles.append(normalized)
    cycles.sort()
    if validation is not None:
        validation["prerequisite_cycles"] = [
            {
                "node_ids": cycle,
                "source_ids": [
                    graph.nodes[node_id]["source_id"] for node_id in cycle
                ],
            }
            for cycle in cycles
        ]
    return cycles


def knowledge_graph__resolve_node_id(graph: nx.DiGraph, identifier: str) -> str | None:
    """Resolve a graph ID or a unique source ID to its graph node ID."""
    identifier = knowledge_graph__text(identifier)
    if identifier in graph:
        return identifier
    matches = [
        node_id
        for node_id, attributes in graph.nodes(data=True)
        if attributes.get("source_id") == identifier
    ]
    return matches[0] if len(matches) == 1 else None


def knowledge_graph__related_nodes(
    graph: nx.DiGraph,
    identifier: str,
    *,
    direction: str,
    relation: str | None = None,
) -> list[dict[str, Any]]:
    """Return sorted adjacent node records filtered by direction and relation."""
    node_id = knowledge_graph__resolve_node_id(graph, identifier)
    if node_id is None:
        return []
    adjacent = (
        graph.successors(node_id)
        if direction == "out"
        else graph.predecessors(node_id)
    )
    result = []
    for other_id in adjacent:
        attributes = graph.nodes[other_id]
        edge = (
            graph[node_id][other_id]
            if direction == "out"
            else graph[other_id][node_id]
        )
        if relation is None or edge.get("relation") == relation:
            result.append({"node_id": other_id, **attributes})
    return sorted(result, key=lambda item: (item.get("label", ""), item["node_id"]))


def knowledge_graph_get_subjects(graph: nx.DiGraph) -> list[dict[str, Any]]:
    """Return all subject nodes in stable label order."""
    return sorted(
        (
            {"node_id": node_id, **attributes}
            for node_id, attributes in graph.nodes(data=True)
            if attributes.get("node_type") == "subject"
        ),
        key=lambda item: (item.get("label", ""), item["node_id"]),
    )


def knowledge_graph_get_topics_for_subject(
    graph: nx.DiGraph,
    subject_id: str,
) -> list[dict[str, Any]]:
    """Return topics linked to the requested subject."""
    return knowledge_graph__related_nodes(
        graph, subject_id, direction="out", relation="contains_topic"
    )


def knowledge_graph_get_subtopics_for_topic(
    graph: nx.DiGraph,
    topic_id: str,
) -> list[dict[str, Any]]:
    """Return subtopics linked to the requested topic."""
    return knowledge_graph__related_nodes(
        graph, topic_id, direction="out", relation="contains_subtopic"
    )


def knowledge_graph_get_questions_for_subtopic(
    graph: nx.DiGraph,
    subtopic_id: str,
) -> list[dict[str, Any]]:
    """Return questions linked to the requested subtopic."""
    return knowledge_graph__related_nodes(
        graph, subtopic_id, direction="out", relation="contains_question"
    )


def knowledge_graph_get_prerequisites(
    graph: nx.DiGraph,
    concept_id: str,
) -> list[dict[str, Any]]:
    """Return concepts that are prerequisites of the requested concept."""
    return knowledge_graph__related_nodes(
        graph, concept_id, direction="in", relation="prerequisite_of"
    )


def knowledge_graph_get_dependent_concepts(
    graph: nx.DiGraph,
    concept_id: str,
) -> list[dict[str, Any]]:
    """Return concepts that depend on the requested concept."""
    return knowledge_graph__related_nodes(
        graph, concept_id, direction="out", relation="prerequisite_of"
    )


def knowledge_graph_load_student_mastery(
    path: str | Path = knowledge_graph_DEFAULT_BKT_DIR / "student_subtopic_mastery.csv",
) -> pd.DataFrame | None:
    """Load optional BKT results; return None if that output is not available."""
    path = Path(path)
    if not path.is_file():
        print(f"BKT mastery file not found; mastery lookup is unavailable: {path}")
        return None
    mastery = knowledge_graph__read_csv(path, knowledge_graph_MASTERY_COLUMNS)
    mastery["mastery_probability"] = pd.to_numeric(
        mastery["mastery_probability"], errors="coerce"
    )
    mastery["last_practice_timestamp"] = pd.to_datetime(
        mastery["last_practice_timestamp"], errors="coerce"
    )
    return mastery


def knowledge_graph_get_student_mastery(
    student_id: str,
    subtopic_id: str | None = None,
    mastery_data: pd.DataFrame | None = None,
) -> list[dict[str, Any]] | dict[str, Any] | None:
    """Return BKT mastery records without mutating the curriculum graph."""
    if mastery_data is None:
        mastery_data = knowledge_graph_load_student_mastery()
    if mastery_data is None:
        return None
    records = mastery_data.loc[
        mastery_data["student_id"].map(knowledge_graph__text) == knowledge_graph__text(student_id)
    ]
    if subtopic_id is not None:
        records = records.loc[
            records["subtopic_id"].map(knowledge_graph__text) == knowledge_graph__text(subtopic_id)
        ]
        if records.empty:
            return None
        return (
            records.sort_values("last_practice_timestamp", kind="mergesort")
            .iloc[-1]
            .to_dict()
        )
    latest_records = (
        records.sort_values("last_practice_timestamp", kind="mergesort")
        .drop_duplicates("subtopic_id", keep="last")
    )
    return latest_records.to_dict("records")


def knowledge_graph__json_safe(value: Any) -> Any:
    """Convert nested values and non-finite floats to JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): knowledge_graph__json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [knowledge_graph__json_safe(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def knowledge_graph_export_graph_and_reports(
    graph: nx.DiGraph,
    validation: dict[str, list[dict[str, Any]]],
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build graph reports in memory without writing output files."""
    nodes = [
        {"node_id": node_id, **attributes}
        for node_id, attributes in sorted(graph.nodes(data=True))
    ]
    edges = [
        {
            "source_node": source,
            "target_node": target,
            "relation": attributes["relation"],
        }
        for source, target, attributes in sorted(
            graph.edges(data=True),
            key=lambda edge: (edge[0], edge[1], edge[2].get("relation", "")),
        )
    ]
    prerequisite_edges = sum(
        edge["relation"] == "prerequisite_of" for edge in edges
    )
    node_counts = {
        node_type: sum(
            attributes.get("node_type") == node_type
            for _, attributes in graph.nodes(data=True)
        )
        for node_type in ("subject", "topic", "subtopic", "question")
    }
    summary = {
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "subject_count": node_counts["subject"],
        "topic_count": node_counts["topic"],
        "subtopic_count": node_counts["subtopic"],
        "question_count": node_counts["question"],
        "prerequisite_relationship_count": prerequisite_edges,
        "unresolved_prerequisite_count": len(
            validation["unresolved_prerequisites"]
        ),
        "cycle_count": len(validation["prerequisite_cycles"]),
    }
    return {"nodes": nodes, "edges": edges, "summary": summary, "validation": validation}


def knowledge_graph_build_knowledge_graph(
    data_dir: str | Path = knowledge_graph_DEFAULT_DATA_DIR,
) -> tuple[nx.DiGraph, dict[str, list[dict[str, Any]]]]:
    """Build the curriculum graph and collect structural validation findings."""
    subjects, topics, questions = knowledge_graph_load_and_validate_csvs(data_dir)
    graph = nx.DiGraph()
    validation = knowledge_graph__blank_validation()

    print("Creating subject nodes...")
    subject_nodes = knowledge_graph_create_subject_nodes(graph, subjects, validation)
    print("Creating topic and subtopic nodes...")
    topic_nodes = knowledge_graph_create_topic_nodes(graph, topics, subject_nodes, validation)
    subtopic_nodes = knowledge_graph_create_subtopic_nodes(
        graph, topics, topic_nodes, validation
    )
    print("Creating question nodes...")
    knowledge_graph_create_question_nodes(graph, questions, subtopic_nodes, validation)
    print("Resolving prerequisite relationships...")
    knowledge_graph_create_prerequisite_relationships(
        graph, topics, topic_nodes, subtopic_nodes, validation
    )
    knowledge_graph_detect_prerequisite_cycles(graph, validation)
    return graph, knowledge_graph_check_missing_references(validation)


def knowledge_graph_main() -> None:
    """Parse paths, build and export the graph, and report optional BKT data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=knowledge_graph_DEFAULT_DATA_DIR)
    args = parser.parse_args()

    graph, validation = knowledge_graph_build_knowledge_graph(args.data_dir)
    reports = knowledge_graph_export_graph_and_reports(graph, validation)
    print(
        f"Graph built: {graph.number_of_nodes():,} nodes, "
        f"{graph.number_of_edges():,} edges."
    )
    print(
        f"Prerequisite cycles: {len(validation['prerequisite_cycles'])}; "
        f"unresolved prerequisites: {len(validation['unresolved_prerequisites'])}."
    )
    print("\nGraph summary:")
    print(pd.Series(reports["summary"]).to_string())
    print("\nGraph data and validation were kept in memory; no files were saved.")




# ==================== MERGED: difficulty_engine.py ====================

"""Recommend question difficulty levels using mastery and attempt history.

The engine loads the question bank, student interactions, student profiles,
curriculum topics, and the latest BKT mastery records. It validates required
columns, maps text or normalized numeric difficulty values to three difficulty
bands, removes invalid response labels, and builds student/subtopic/subject
history summaries. For each eligible learner and subtopic, it selects
unattempted questions and assigns a target difficulty from the learner's
mastery level.

When the optional trained correctness model is available and its expected
features can be constructed, predicted answer probabilities contribute to the
question ranking. If the model or compatible features are unavailable, the
engine retains its BKT-and-difficulty-based selection. Recommendations are
limited per student and subtopic, then written with a difficulty summary to
``data/outputs/difficulty_engine/``.

Required inputs are ``data/questions.csv``,
``data/student_interactions.csv``, ``data/topics.csv``, ``data/students.csv``,
and ``data/outputs/bkt/student_subtopic_mastery.csv``. The correctness model
at ``model/interleaving-and-practice-mix-model.pkl`` is optional.
Run with ``python difficulty_engine.py``; ``--student-id`` limits processing
to one learner and ``--top-n`` sets the per-subtopic recommendation limit.
"""

import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

difficulty_ROOT = Path(__file__).resolve().parents[1]

difficulty_DATA_DIR = difficulty_ROOT / "data"
difficulty_MODEL_DIR = difficulty_ROOT / "model" / "artifacts"
difficulty_BKT_DIR = difficulty_ROOT / "data" / "outputs"

difficulty_QUESTIONS_FILE = difficulty_DATA_DIR / "questions.csv"
difficulty_INTERACTIONS_FILE = difficulty_DATA_DIR / "student_interactions.csv"
difficulty_TOPICS_FILE = difficulty_DATA_DIR / "topics.csv"
difficulty_STUDENTS_FILE = difficulty_DATA_DIR / "students.csv"
difficulty_MASTERY_FILE = difficulty_BKT_DIR / "student_subtopic_mastery.csv"

difficulty_CORRECTNESS_MODEL_FILE = (
    difficulty_ROOT / "model" / "interleaving-and-practice-mix-model.pkl"
)

difficulty_OUTPUT_DIR = difficulty_ROOT / "data" / "outputs"

# ---------------------------------------------------------
# DIFFICULTY CONFIGURATION
# ---------------------------------------------------------

difficulty_DIFFICULTY_MAP = {
    "easy": 1,
    "beginner": 1,
    "low": 1,
    "medium": 2,
    "moderate": 2,
    "intermediate": 2,
    "hard": 3,
    "difficult": 3,
    "advanced": 3,
}

difficulty_DIFFICULTY_LABELS = {
    1: "Easy",
    2: "Medium",
    3: "Hard",
}


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

def difficulty_load_data():
    """Load required project CSVs and validate columns used by this engine.

    The topic lookup is merged into questions so each question has its
    subject/topic identifiers for history and recommendation features.
    """

    required_files = [
        difficulty_QUESTIONS_FILE,
        difficulty_INTERACTIONS_FILE,
        difficulty_TOPICS_FILE,
        difficulty_STUDENTS_FILE,
        difficulty_MASTERY_FILE,
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    questions = pd.read_csv(difficulty_QUESTIONS_FILE)
    interactions = pd.read_csv(difficulty_INTERACTIONS_FILE)
    topics = pd.read_csv(difficulty_TOPICS_FILE)
    students = pd.read_csv(difficulty_STUDENTS_FILE)
    mastery = pd.read_csv(difficulty_MASTERY_FILE)

    required_question_columns = {
        "question_id",
        "subtopic_id",
        "difficulty_level",
    }

    required_interaction_columns = {
        "student_id",
        "question_id",
        "is_correct",
    }

    required_mastery_columns = {
        "student_id",
        "subtopic_id",
        "mastery_probability",
    }
    required_topic_columns = {
        "subtopic_id",
        "subject_id",
        "topic_id",
    }
    required_student_columns = {
        "student_id",
        "grade_level",
        "educational_tier",
        "institution_type",
    }

    for column in required_question_columns:
        if column not in questions.columns:
            raise ValueError(
                f"Missing questions.csv column: {column}"
            )

    for column in required_interaction_columns:
        if column not in interactions.columns:
            raise ValueError(
                f"Missing student_interactions.csv column: {column}"
            )

    for column in required_mastery_columns:
        if column not in mastery.columns:
            raise ValueError(
                f"Missing BKT mastery column: {column}"
            )

    for column in required_topic_columns:
        if column not in topics.columns:
            raise ValueError(
                f"Missing topics.csv column: {column}"
            )

    for column in required_student_columns:
        if column not in students.columns:
            raise ValueError(
                f"Missing students.csv column: {column}"
            )

    topic_lookup = topics[
        ["subtopic_id", "subject_id", "topic_id"]
    ].drop_duplicates("subtopic_id")
    questions = questions.merge(
        topic_lookup,
        on="subtopic_id",
        how="left",
        validate="many_to_one",
    )

    missing_subject = questions["subject_id"].isna()
    if missing_subject.any():
        missing_ids = questions.loc[missing_subject, "subtopic_id"].unique()
        raise ValueError(
            "Questions reference subtopics missing from topics.csv: "
            f"{missing_ids[:10].tolist()}"
        )

    return questions, interactions, mastery, students


# ---------------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------------

def difficulty_preprocess_data(questions, interactions, mastery):
    """Normalize difficulty, response, and mastery values for processing.

    Unknown difficulty labels raise ``ValueError``; non-binary interaction
    labels and incomplete mastery rows are excluded.
    """

    questions = questions.copy()
    interactions = interactions.copy()
    mastery = mastery.copy()

    difficulty_text = questions["difficulty_level"].astype(str).str.strip().str.lower()
    difficulty_numeric = difficulty_text.map(difficulty_DIFFICULTY_MAP)
    normalized_values = pd.to_numeric(difficulty_text, errors="coerce")

    normalized_mask = (
        difficulty_numeric.isna()
        & normalized_values.between(0, 1, inclusive="both")
    )
    difficulty_numeric.loc[normalized_mask] = pd.cut(
        normalized_values.loc[normalized_mask],
        bins=[-np.inf, 1 / 3, 2 / 3, np.inf],
        labels=[1, 2, 3],
    ).astype(float)

    questions["difficulty_numeric"] = difficulty_numeric

    if questions["difficulty_numeric"].isna().any():
        unknown = questions.loc[
            questions["difficulty_numeric"].isna(),
            "difficulty_level"
        ].unique()

        raise ValueError(
            "Unknown question difficulty labels: "
            f"{unknown.tolist()}. Use Easy/Medium/Hard labels or numeric "
            "values between 0 and 1."
        )

    interactions["is_correct"] = pd.to_numeric(
        interactions["is_correct"],
        errors="coerce"
    )

    interactions = interactions[
        interactions["is_correct"].isin([0, 1])
    ].copy()

    mastery["mastery_probability"] = pd.to_numeric(
        mastery["mastery_probability"],
        errors="coerce"
    ).clip(0, 1)

    mastery = mastery.dropna(
        subset=["student_id", "subtopic_id", "mastery_probability"]
    )

    return questions, interactions, mastery


# ---------------------------------------------------------
# STUDENT PERFORMANCE HISTORY
# ---------------------------------------------------------

def difficulty_calculate_student_history(interactions, questions):
    """Aggregate observed history by student, subtopic, subject, and question.

    The returned dictionary contains separate data frames for those four
    grouping levels, including accuracy and attempt-count measures.
    """
    interaction_columns = [
        "interaction_id",
        "student_id",
        "question_id",
        "is_correct",
        "response_time_ms",
        "interaction_timestamp",
    ]
    history = interactions[
        [column for column in interaction_columns if column in interactions]
    ].merge(
        questions[["question_id", "subtopic_id", "subject_id"]],
        on="question_id",
        how="left",
        validate="many_to_one",
    )
    history["interaction_timestamp"] = pd.to_datetime(
        history["interaction_timestamp"], errors="coerce"
    )
    if "response_time_ms" in history:
        history["response_time_ms"] = pd.to_numeric(
            history["response_time_ms"], errors="coerce"
        )
    history = history.sort_values(
        ["interaction_timestamp", "interaction_id"], kind="mergesort"
    )

    def summarize(keys, prefix):
        """Aggregate attempt count, overall accuracy, and the latest five rows."""
        grouped = history.groupby(keys, sort=False, dropna=False)
        summary = grouped["is_correct"].agg(["count", "mean"]).reset_index()
        summary = summary.rename(columns={
            "count": f"{prefix}_previous_attempts",
            "mean": f"{prefix}_prior_accuracy",
        })
        recent = (
            history.groupby(keys, sort=False, dropna=False, group_keys=False)
            .tail(5)
            .groupby(keys, sort=False, dropna=False)["is_correct"]
            .mean()
            .rename(f"{prefix}_recent_accuracy_5")
            .reset_index()
        )
        summary = summary.merge(recent, on=keys, how="left", validate="one_to_one")
        return summary

    subtopic_history = summarize(
        ["student_id", "subtopic_id"], "subtopic"
    )
    response_time = (
        history.groupby(["student_id", "subtopic_id"], sort=False)[
            "response_time_ms"
        ]
        .mean()
        .reset_index(name="subtopic_prior_avg_response_ms")
    )
    last_practice = (
        history.groupby(["student_id", "subtopic_id"], sort=False)[
            "interaction_timestamp"
        ]
        .max()
        .reset_index()
    )
    subtopic_history = subtopic_history.merge(
        response_time,
        on=["student_id", "subtopic_id"],
        how="left",
        validate="one_to_one",
    ).merge(
        last_practice,
        on=["student_id", "subtopic_id"],
        how="left",
        validate="one_to_one",
    )
    subtopic_history["days_since_subtopic_practice"] = (
        pd.Timestamp.now() - subtopic_history["interaction_timestamp"]
    ).dt.total_seconds() / 86400
    subtopic_history = subtopic_history.drop(columns="interaction_timestamp")

    subject_history = summarize(
        ["student_id", "subject_id"], "subject"
    )
    student_history = (
        history.groupby("student_id", sort=False)["is_correct"]
        .agg(
            student_previous_attempts="count",
            student_prior_accuracy="mean",
        )
        .reset_index()
    )
    question_attempts = (
        history.groupby(["student_id", "question_id"], sort=False)
        .size()
        .reset_index(name="previous_question_attempts")
    )
    return {
        "subtopic": subtopic_history,
        "subject": subject_history,
        "student": student_history,
        "question": question_attempts,
    }


# ---------------------------------------------------------
# LOAD CORRECTNESS MODEL
# ---------------------------------------------------------

def difficulty_load_correctness_model():
    """Load the optional correctness model, or report its absence/failure."""

    if not difficulty_CORRECTNESS_MODEL_FILE.exists():
        print(
            "Correctness model not found. "
            "Using BKT-based difficulty selection."
        )
        return None

    try:
        model = joblib.load(difficulty_CORRECTNESS_MODEL_FILE)

        print("Correctness prediction model loaded.")
        return model

    except Exception as error:
        print(f"Could not load correctness model: {error}")
        return None


# ---------------------------------------------------------
# BUILD MODEL FEATURES
# ---------------------------------------------------------

def difficulty_build_model_features(
    model,
    candidate_data,
    student_history,
    students,
):
    """
    Construct features only when they match the trained model's
    recorded feature names.

    If the model expects unknown features, the engine falls back
    to BKT-based selection rather than inventing feature values.
    """

    if not hasattr(model, "feature_names_in_"):
        return None

    feature_names = list(model.feature_names_in_)

    feature_data = candidate_data.merge(
        students[
            ["student_id", "grade_level", "educational_tier", "institution_type"]
        ].drop_duplicates("student_id"),
        on="student_id",
        how="left",
        validate="many_to_one",
    )
    feature_data = feature_data.merge(
        student_history["subtopic"],
        on=["student_id", "subtopic_id"],
        how="left",
        validate="many_to_one",
    ).merge(
        student_history["subject"],
        on=["student_id", "subject_id"],
        how="left",
        validate="many_to_one",
    ).merge(
        student_history["student"],
        on="student_id",
        how="left",
        validate="many_to_one",
    ).merge(
        student_history["question"],
        on=["student_id", "question_id"],
        how="left",
        validate="many_to_one",
    )
    feature_data["attempt_number"] = (
        feature_data["previous_question_attempts"].fillna(0) + 1
    )
    feature_data["difficulty_level"] = pd.to_numeric(
        feature_data["difficulty_level"], errors="coerce"
    )
    feature_data["estimated_solving_time_sec"] = pd.to_numeric(
        feature_data["estimated_solving_time_sec"], errors="coerce"
    )
    feature_data["marks_allocated"] = pd.to_numeric(
        feature_data["marks_allocated"], errors="coerce"
    )

    missing = [name for name in feature_names if name not in feature_data]
    if missing:
        return None, missing

    return feature_data[feature_names], []


# ---------------------------------------------------------
# PREDICT QUESTION CORRECTNESS
# ---------------------------------------------------------

def difficulty_predict_correctness(model, candidate_data, student_history, students):
    """Attach model probabilities when compatible inputs are available.

    If no model is supplied, required features are unavailable, or inference
    fails, the candidate rows retain missing predictions for BKT fallback.
    """

    candidate_data = candidate_data.copy()
    candidate_data["predicted_correctness"] = np.nan

    if model is None:
        return candidate_data

    X = difficulty_build_model_features(
        model,
        candidate_data,
        student_history,
        students,
    )

    if isinstance(X, tuple):
        features, missing = X
        if features is None:
            print(
                "Correctness model features unavailable "
                f"({', '.join(missing)}); using BKT-based selection."
            )
            return candidate_data
        X = features

    if X is None:
        return candidate_data

    try:

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(X)

            classes = list(model.classes_)

            if 1 not in classes:
                return candidate_data

            positive_index = classes.index(1)

            candidate_data["predicted_correctness"] = (
                probabilities[:, positive_index]
            )

        else:

            candidate_data["predicted_correctness"] = (
                model.predict(X)
            )

    except Exception as error:

        print(
            "Correctness prediction failed. "
            f"Using BKT-based selection. Details: {error}"
        )

    return candidate_data


# ---------------------------------------------------------
# SELECT TARGET DIFFICULTY
# ---------------------------------------------------------

def difficulty_determine_target_difficulty(mastery_probability):
    """Map a mastery probability to a difficulty band and mastery label."""

    if mastery_probability < 0.40:
        return 1, "Needs Support"

    elif mastery_probability < 0.75:
        return 2, "Developing"

    else:
        return 3, "Mastered"


# ---------------------------------------------------------
# GENERATE RECOMMENDATIONS
# ---------------------------------------------------------

def difficulty_generate_recommendations(
    questions,
    interactions,
    mastery,
    students,
    student_id=None,
    top_n=10
):
    """Select unattempted questions for each eligible student and subtopic.

    Recommendations are ordered by their difficulty-fit score and limited to
    ``top_n`` rows per student/subtopic.
    """

    student_history = difficulty_calculate_student_history(interactions, questions)

    if "last_practice_timestamp" in mastery.columns:
        mastery = mastery.copy()
        mastery["last_practice_timestamp"] = pd.to_datetime(
            mastery["last_practice_timestamp"], errors="coerce"
        )
        mastery = (
            mastery.sort_values("last_practice_timestamp", kind="mergesort")
            .drop_duplicates(["student_id", "subtopic_id"], keep="last")
        )

    if student_id is not None:

        mastery = mastery[
            mastery["student_id"].astype(str) == str(student_id)
        ].copy()

        if mastery.empty:
            raise ValueError(
                f"No BKT mastery records found for student {student_id}"
            )

    model = difficulty_load_correctness_model()

    recommendations = []

    for _, mastery_row in mastery.iterrows():

        current_student = mastery_row["student_id"]
        subtopic_id = mastery_row["subtopic_id"]

        mastery_probability = float(
            mastery_row["mastery_probability"]
        )

        target_difficulty, mastery_level = (
            difficulty_determine_target_difficulty(mastery_probability)
        )

        candidate_questions = questions[
            questions["subtopic_id"].astype(str)
            == str(subtopic_id)
        ].copy()

        if candidate_questions.empty:
            continue

        # Exclude questions already attempted by this student.
        attempted_ids = interactions.loc[
            interactions["student_id"].astype(str)
            == str(current_student),
            "question_id"
        ].astype(str).unique()

        candidate_questions = candidate_questions[
            ~candidate_questions["question_id"].astype(str)
            .isin(attempted_ids)
        ].copy()

        if candidate_questions.empty:
            continue

        candidate_questions["student_id"] = current_student

        candidate_questions["mastery_probability"] = (
            mastery_probability
        )

        candidate_questions["target_difficulty"] = (
            target_difficulty
        )

        candidate_questions["mastery_level"] = mastery_level

        candidate_questions = difficulty_predict_correctness(
            model,
            candidate_questions,
            student_history,
            students,
        )

        candidate_questions["difficulty_distance"] = (
            candidate_questions["difficulty_numeric"]
            - target_difficulty
        ).abs()

        # Prefer questions predicted to be challenging but achievable.
        candidate_questions["selection_score"] = (
            1 - (
                candidate_questions["difficulty_distance"] / 2
            )
        )

        has_prediction = (
            candidate_questions["predicted_correctness"].notna()
        )

        candidate_questions.loc[
            has_prediction,
            "selection_score"
        ] = (
            0.50 * candidate_questions.loc[
                has_prediction, "selection_score"
            ]
            +
            0.50 * (
                1 - (
                    candidate_questions.loc[
                        has_prediction,
                        "predicted_correctness"
                    ] - 0.70
                ).abs()
            )
        )

        candidate_questions["recommendation_reason"] = (
            "Selected based on BKT mastery and question difficulty"
        )

        candidate_questions.loc[
            has_prediction,
            "recommendation_reason"
        ] = (
            "Selected using BKT mastery, question difficulty "
            "and predicted correctness"
        )

        recommendations.append(candidate_questions)

    if not recommendations:
        return pd.DataFrame()

    result = pd.concat(
        recommendations,
        ignore_index=True
    )

    result = result.sort_values(
        by=[
            "student_id",
            "subtopic_id",
            "selection_score",
        ],
        ascending=[True, True, False]
    )

    # Select up to top_n questions for each student-subtopic.
    result = (
        result.groupby(
            ["student_id", "subtopic_id"],
            group_keys=False
        )
        .head(top_n)
        .copy()
    )

    result["recommended_difficulty"] = (
        result["difficulty_numeric"]
        .map(difficulty_DIFFICULTY_LABELS)
    )

    output_columns = [
        "student_id",
        "subtopic_id",
        "question_id",
        "question_text",
        "difficulty_level",
        "recommended_difficulty",
        "mastery_probability",
        "mastery_level",
        "target_difficulty",
        "predicted_correctness",
        "selection_score",
        "recommendation_reason",
    ]

    # Include optional question metadata when available.
    optional_columns = [
        "question_type",
        "concept_tag",
        "estimated_solving_time_sec",
        "marks_allocated",
    ]

    output_columns.extend([
        column for column in optional_columns
        if column in result.columns
    ])

    output_columns = [
        column for column in output_columns
        if column in result.columns
    ]

    return result[output_columns]


# ---------------------------------------------------------
# CREATE SUMMARY
# ---------------------------------------------------------

def difficulty_create_summary(recommendations):
    """Count recommended questions by student and recommended difficulty."""

    if recommendations.empty:
        return pd.DataFrame()

    summary = (
        recommendations.groupby(
            ["student_id", "recommended_difficulty"]
        )
        .size()
        .reset_index(name="recommended_question_count")
    )

    return summary


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def difficulty_main():
    """Run the adaptive difficulty workflow and write recommendation reports."""

    parser = argparse.ArgumentParser(
        description="Adaptive Question Difficulty Engine"
    )

    parser.add_argument(
        "--student-id",
        type=str,
        default=None,
        help="Generate recommendations for one student"
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Maximum questions per student-subtopic"
    )

    args = parser.parse_args()

    print("\n========================================")
    print(" ADAPTIVE DIFFICULTY ENGINE")
    print("========================================\n")

    print("Loading datasets...")

    questions, interactions, mastery, students = difficulty_load_data()

    print(f"Questions loaded: {len(questions):,}")
    print(f"Interactions loaded: {len(interactions):,}")
    print(f"BKT mastery records: {len(mastery):,}")

    print("\nPreprocessing data...")

    questions, interactions, mastery = difficulty_preprocess_data(
        questions,
        interactions,
        mastery
    )

    print("\nGenerating adaptive difficulty recommendations...")

    recommendations = difficulty_generate_recommendations(
        questions=questions,
        interactions=interactions,
        mastery=mastery,
        students=students,
        student_id=args.student_id,
        top_n=args.top_n
    )

    summary = difficulty_create_summary(recommendations)

    print("\n========================================")
    print(" DIFFICULTY ENGINE COMPLETED")
    print("========================================")

    print(
        f"\nRecommended questions: {len(recommendations):,}"
    )

    print("\nDifficulty summary:")
    print(summary.to_string(index=False))

    if not recommendations.empty:

        print("\nRecommended difficulty distribution:")

        print(
            recommendations[
                "recommended_difficulty"
            ].value_counts()
        )

        print("\nSample recommendations:")

        print(
            recommendations.head(10).to_string(index=False)
        )

    else:

        print(
            "\nNo recommendations generated. "
            "Check that BKT subtopic IDs match question subtopic IDs "
            "and that eligible unattempted questions exist."
        )




# ==================== MERGED: interleaving_scheduler.py ====================

"""Create personalized, interleaved question sequences for practice sessions.

The scheduler combines curriculum topic metadata, BKT mastery probabilities,
and questions previously selected by the difficulty engine. It joins those
records into a per-student question pool, then ranks candidate questions using
mastery weakness and how often the associated topic and subtopic have already
appeared in the sequence. It avoids repeating question IDs and prefers a
different subtopic and topic from the preceding selection whenever alternatives
are available.

For each learner, the selected questions are assigned a sequence order and a
selection reason. A session summary reports question counts, topic/subtopic
coverage and switches, interleaving entropy, average mastery, and average
weakness priority. The CSV outputs are written to
``data/outputs/interleaving_scheduler/``.

Inputs are ``data/topics.csv``,
``data/outputs/bkt/student_subtopic_mastery.csv``, and
``data/outputs/difficulty_engine/question_recommendations.csv``. Run with
``python interleaving_scheduler.py``; ``--student-id`` selects one learner and
``--questions`` controls the requested number of questions per session.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


scheduler_ROOT = Path(__file__).resolve().parents[1]

scheduler_DATA_DIR = scheduler_ROOT / "data"
scheduler_MODEL_DIR = scheduler_ROOT / "model" / "artifacts"

scheduler_TOPICS_FILE = scheduler_DATA_DIR / "topics.csv"
scheduler_MASTERY_FILE = scheduler_ROOT / "data" / "outputs" / "student_subtopic_mastery.csv"

scheduler_RECOMMENDATIONS_FILE = scheduler_ROOT / "data" / "outputs" / "question_recommendations.csv"

scheduler_OUTPUT_DIR = scheduler_ROOT / "data" / "outputs"


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

def scheduler_load_data():
    """Load topic, BKT mastery, and question recommendation CSVs.

    Raises ``FileNotFoundError`` for missing inputs and ``ValueError`` when a
    required column is absent.
    """

    required_files = [
        scheduler_TOPICS_FILE,
        scheduler_MASTERY_FILE,
        scheduler_RECOMMENDATIONS_FILE,
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    topics = pd.read_csv(scheduler_TOPICS_FILE)
    mastery = pd.read_csv(scheduler_MASTERY_FILE)
    recommendations = pd.read_csv(scheduler_RECOMMENDATIONS_FILE)

    required_topic_columns = {
        "topic_id",
        "subtopic_id",
        "topic_name",
        "subtopic_name",
    }

    required_mastery_columns = {
        "student_id",
        "subtopic_id",
        "mastery_probability",
    }

    required_recommendation_columns = {
        "student_id",
        "subtopic_id",
        "question_id",
    }

    for column in required_topic_columns:
        if column not in topics.columns:
            raise ValueError(
                f"Missing topics.csv column: {column}"
            )

    for column in required_mastery_columns:
        if column not in mastery.columns:
            raise ValueError(
                f"Missing BKT column: {column}"
            )

    for column in required_recommendation_columns:
        if column not in recommendations.columns:
            raise ValueError(
                f"Missing recommendation column: {column}"
            )

    return topics, mastery, recommendations


# ---------------------------------------------------------
# PREPROCESS DATA
# ---------------------------------------------------------

def scheduler_preprocess_data(topics, mastery, recommendations):
    """Normalize identifiers and mastery scores and deduplicate questions."""

    topics = topics.copy()
    mastery = mastery.copy()
    recommendations = recommendations.copy()

    for dataframe in [topics, mastery, recommendations]:

        for column in [
            "student_id",
            "subtopic_id",
            "question_id",
        ]:

            if column in dataframe.columns:
                dataframe[column] = (
                    dataframe[column].astype(str)
                )

    mastery["mastery_probability"] = pd.to_numeric(
        mastery["mastery_probability"],
        errors="coerce"
    ).clip(0, 1)

    recommendations = recommendations.drop_duplicates(
        subset=["student_id", "question_id"]
    )

    return topics, mastery, recommendations


# ---------------------------------------------------------
# PREPARE QUESTION POOL
# ---------------------------------------------------------

def scheduler_prepare_question_pool(
    topics,
    mastery,
    recommendations
):
    """Combine recommended questions with curriculum and mastery metadata."""

    topic_columns = [
        "subtopic_id",
        "topic_id",
        "topic_name",
        "subtopic_name",
    ]

    # Include subject metadata when available.
    if "subject_id" in topics.columns:
        topic_columns.append("subject_id")

    if "subject_name" in topics.columns:
        topic_columns.append("subject_name")

    topic_mapping = topics[
        topic_columns
    ].drop_duplicates(
        subset=["subtopic_id"]
    )

    pool = recommendations.merge(
        topic_mapping,
        on="subtopic_id",
        how="left"
    )

    pool = pool.merge(
        mastery[
            [
                "student_id",
                "subtopic_id",
                "mastery_probability",
            ]
        ],
        on=["student_id", "subtopic_id"],
        how="left",
        suffixes=("", "_bkt")
    )

    # Prefer the mastery value from BKT.
    if "mastery_probability_bkt" in pool.columns:
        pool["mastery_probability"] = (
            pool["mastery_probability_bkt"]
        )
        pool.drop(
            columns=["mastery_probability_bkt"],
            inplace=True
        )

    pool["mastery_probability"] = (
        pool["mastery_probability"].fillna(0.5)
    )

    pool["weakness_priority"] = (
        1 - pool["mastery_probability"]
    )

    pool = pool.dropna(
        subset=["topic_id", "subtopic_id"]
    )

    return pool


# ---------------------------------------------------------
# SELECT INTERLEAVED QUESTIONS
# ---------------------------------------------------------

def scheduler_create_interleaved_sequence(
    student_questions,
    questions_per_session
):
    """Select a prioritized sequence without repeating question IDs.

    Selection favors low-mastery concepts and topics/subtopics receiving less
    practice, while preferring not to repeat the previous subtopic or topic.
    """

    available = student_questions.copy()

    selected = []

    used_questions = set()
    subtopic_counts = {}
    topic_counts = {}

    previous_subtopic = None
    previous_topic = None

    for sequence_number in range(
        1,
        questions_per_session + 1
    ):

        candidates = available[
            ~available["question_id"].isin(used_questions)
        ].copy()

        if candidates.empty:
            break

        candidates["subtopic_count"] = (
            candidates["subtopic_id"]
            .map(subtopic_counts)
            .fillna(0)
        )

        candidates["topic_count"] = (
            candidates["topic_id"]
            .map(topic_counts)
            .fillna(0)
        )

        # Prefer weak concepts that have received less practice.
        candidates["selection_score"] = (
            0.55 * candidates["weakness_priority"]
            +
            0.25 / (1 + candidates["subtopic_count"])
            +
            0.20 / (1 + candidates["topic_count"])
        )

        # Avoid immediately repeating the same subtopic.
        different_subtopic = candidates[
            candidates["subtopic_id"] != previous_subtopic
        ]

        if not different_subtopic.empty:
            candidates = different_subtopic

        # Prefer changing topics when possible.
        different_topic = candidates[
            candidates["topic_id"] != previous_topic
        ]

        if not different_topic.empty:
            candidates = different_topic

        candidates = candidates.sort_values(
            by=[
                "selection_score",
                "weakness_priority",
            ],
            ascending=False
        )

        chosen = candidates.iloc[0].copy()

        chosen["sequence_order"] = sequence_number

        if previous_subtopic is None:
            reason = "Initial question selected by mastery priority"

        elif chosen["subtopic_id"] != previous_subtopic:
            reason = "Interleaved with a different subtopic"

        else:
            reason = "No alternative subtopic available"

        chosen["selection_reason"] = reason

        selected.append(chosen)

        used_questions.add(chosen["question_id"])

        subtopic = chosen["subtopic_id"]
        topic = chosen["topic_id"]

        subtopic_counts[subtopic] = (
            subtopic_counts.get(subtopic, 0) + 1
        )

        topic_counts[topic] = (
            topic_counts.get(topic, 0) + 1
        )

        previous_subtopic = subtopic
        previous_topic = topic

    if not selected:
        return pd.DataFrame()

    return pd.DataFrame(selected)


# ---------------------------------------------------------
# GENERATE ALL STUDENT SESSIONS
# ---------------------------------------------------------

def scheduler_generate_sessions(
    pool,
    questions_per_session,
    student_id=None
):
    """Generate a practice sequence per student, optionally for one student."""

    if student_id is not None:

        pool = pool[
            pool["student_id"].astype(str)
            == str(student_id)
        ].copy()

        if pool.empty:
            raise ValueError(
                f"No recommended questions found for {student_id}"
            )

    all_sessions = []

    students = sorted(pool["student_id"].unique())

    for student in students:

        student_questions = pool[
            pool["student_id"] == student
        ].copy()

        sequence = scheduler_create_interleaved_sequence(
            student_questions,
            questions_per_session
        )

        if sequence.empty:
            continue

        session_id = f"SESSION_{student}"

        sequence.insert(
            0,
            "session_id",
            session_id
        )

        sequence.insert(
            1,
            "student_id",
            student
        )

        all_sessions.append(sequence)

    if not all_sessions:
        return pd.DataFrame()

    return pd.concat(
        all_sessions,
        ignore_index=True
    )


# ---------------------------------------------------------
# CALCULATE SESSION METRICS
# ---------------------------------------------------------

def scheduler_calculate_entropy(sequence):
    """Calculate Shannon entropy over the sequence's subtopic distribution."""

    counts = sequence["subtopic_id"].value_counts()

    probabilities = counts / counts.sum()

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return float(entropy)


def scheduler_create_session_summary(sequences):
    """Summarize topic switching, mastery, priority, and sequence per session."""

    if sequences.empty:
        return pd.DataFrame()

    summaries = []

    for session_id, group in sequences.groupby("session_id"):

        group = group.sort_values("sequence_order")

        subtopic_sequence = (
            group["subtopic_id"].tolist()
        )

        topic_sequence = (
            group["topic_id"].tolist()
        )

        subtopic_switches = sum(
            subtopic_sequence[i] != subtopic_sequence[i - 1]
            for i in range(1, len(subtopic_sequence))
        )

        topic_switches = sum(
            topic_sequence[i] != topic_sequence[i - 1]
            for i in range(1, len(topic_sequence))
        )

        summaries.append({

            "session_id": session_id,

            "student_id": group["student_id"].iloc[0],

            "total_questions": len(group),

            "unique_topics": group["topic_id"].nunique(),

            "unique_subtopics": group["subtopic_id"].nunique(),

            "topic_switch_count": topic_switches,

            "subtopic_switch_count": subtopic_switches,

            "interleaving_entropy": scheduler_calculate_entropy(group),

            "average_mastery": (
                group["mastery_probability"].mean()
            ),

            "average_weakness_priority": (
                group["weakness_priority"].mean()
            ),

            "question_sequence": ",".join(
                group["question_id"].astype(str)
            ),

            "subtopic_sequence": ",".join(
                group["subtopic_id"].astype(str)
            ),

        })

    return pd.DataFrame(summaries)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def scheduler_main():
    """Run scheduling, persist sequences and summaries, and print examples."""

    parser = argparse.ArgumentParser(
        description="Personalized Interleaving Scheduler"
    )

    parser.add_argument(
        "--student-id",
        type=str,
        default=None
    )

    parser.add_argument(
        "--questions",
        type=int,
        default=10,
        help="Number of questions per practice session"
    )

    args = parser.parse_args()

    if args.questions < 1:
        raise ValueError(
            "Number of questions must be at least 1."
        )

    print("\n========================================")
    print(" PERSONALIZED INTERLEAVING SCHEDULER")
    print("========================================")

    print("\nLoading datasets...")

    topics, mastery, recommendations = scheduler_load_data()

    print(f"Topics records: {len(topics):,}")
    print(f"Mastery records: {len(mastery):,}")
    print(f"Recommended questions: {len(recommendations):,}")

    print("\nPreprocessing...")

    topics, mastery, recommendations = scheduler_preprocess_data(
        topics,
        mastery,
        recommendations
    )

    print("\nPreparing question pool...")

    pool = scheduler_prepare_question_pool(
        topics,
        mastery,
        recommendations
    )

    print(f"Eligible question records: {len(pool):,}")

    print("\nGenerating interleaved sessions...")

    sequences = scheduler_generate_sessions(
        pool=pool,
        questions_per_session=args.questions,
        student_id=args.student_id
    )

    summary = scheduler_create_session_summary(sequences)

    print("\n========================================")
    print(" INTERLEAVING SCHEDULER COMPLETED")
    print("========================================")

    print(f"\nGenerated sessions: {len(summary):,}")
    print(f"Questions scheduled: {len(sequences):,}")


    if not summary.empty:

        print("\nSession summary:")

        print(
            summary.head(10).to_string(index=False)
        )

        print("\nSample practice sequence:")

        display_columns = [
            "student_id",
            "sequence_order",
            "question_id",
            "subtopic_id",
            "topic_id",
            "mastery_probability",
            "selection_reason",
        ]

        print(
            sequences[
                [
                    col for col in display_columns
                    if col in sequences.columns
                ]
            ].head(15).to_string(index=False)
        )

    else:

        print(
            "\nNo sessions generated. Check that question "
            "recommendations match the topic and mastery IDs."
        )




def analyze_feature_importance(model_path=None, output_dir=None):
    """Display ranked feature importance in the terminal without saving files."""
    project_root = Path(__file__).resolve().parents[1]
    model_path = model_path or str(
        project_root / "model" / "interleaving-and-practice-mix-model.pkl"
    )
    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "coef_"):
        coefficients = estimator.coef_[0]
        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Coefficient": coefficients,
            "Importance": abs(coefficients),
        })
        importance_df["Influence"] = importance_df["Coefficient"].apply(
            lambda x: "Positive" if x > 0 else "Negative" if x < 0 else "Neutral"
        )
    elif hasattr(estimator, "feature_importances_"):
        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Coefficient": None,
            "Importance": estimator.feature_importances_,
            "Influence": "Tree importance",
        })
    else:
        raise ValueError("This model does not support feature importance extraction.")

    importance_df = importance_df.sort_values(
        "Importance", ascending=False
    ).reset_index(drop=True)
    total = importance_df["Importance"].sum()
    importance_df["Importance_Percentage"] = (
        importance_df["Importance"] / total * 100 if total else 0
    )
    importance_df.insert(0, "Rank", range(1, len(importance_df) + 1))

    print("\nTOP 20 FEATURE IMPORTANCE (terminal only)")
    print(importance_df.head(20).to_string(index=False))
    print("\nFeature importance was displayed only; no files were saved.")
    return importance_df


if __name__ == "__main__":
    main()
