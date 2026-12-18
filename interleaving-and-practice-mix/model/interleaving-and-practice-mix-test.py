
"""
Standalone model tests for Interleaving and Practice Mix.

Run from the project root:
    python model/test.py

What it does:
    * Loads the saved XGBoost model pickle and metadata directly.
    * Recreates the original student-level data split.
    * Evaluates predictions using held-out test students.
    * Checks model loading, predictions, probabilities and metadata.
    * Measures model loading time, memory, prediction latency
      and throughput.
    * Displays all evaluation results in the terminal.

No evaluation result files are created.
"""

from __future__ import annotations

import io
import json
import os
import statistics
import sys
import time
import tracemalloc
import unittest

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    classification_report,
)


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parent
DATA_DIR = PROJECT_DIR / "data"

MODEL_PATH = (
    MODEL_DIR / "interleaving-and-practice-mix-model.pkl"
)

METADATA_PATH = (
    MODEL_DIR / "interleaving-and-practice-mix-metadata.json"
)

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

LOAD_ITERATIONS = 10
WARMUP_CALLS = 50
PREDICTION_ITERATIONS = 500

ROWS = []
PERFORMANCE = {}


# --------------------------------------------------
# FEATURE DEFINITIONS
# --------------------------------------------------

NUMERIC_FEATURES = [
    "grade_level",
    "difficulty_level",
    "estimated_solving_time_sec",
    "marks_allocated",
    "attempt_number",
    "subtopic_previous_attempts",
    "subtopic_prior_accuracy",
    "subtopic_recent_accuracy_5",
    "subject_previous_attempts",
    "subject_prior_accuracy",
    "subject_recent_accuracy_5",
    "subtopic_prior_avg_response_ms",
    "days_since_subtopic_practice",
    "student_previous_attempts",
    "student_prior_accuracy",
]

CATEGORICAL_FEATURES = [
    "educational_tier",
    "institution_type",
    "subject_id",
    "topic_id",
    "subtopic_id",
    "question_type",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------
# LOAD MODEL AND METADATA
# --------------------------------------------------

def load_model():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model pickle not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"Model metadata not found: {METADATA_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    return model, metadata


# --------------------------------------------------
# DATASET LOADING
# --------------------------------------------------

def read_csv(filename):

    path = DATA_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Required dataset not found: {path}"
        )

    return pd.read_csv(path)


# --------------------------------------------------
# RECONSTRUCT TRAINING FEATURES
# --------------------------------------------------

def build_evaluation_frame():

    print("\nLoading project datasets...")

    students = read_csv("students.csv")
    questions = read_csv("questions.csv")
    topics = read_csv("topics.csv")
    sessions = read_csv("practice_sessions.csv")
    interactions = read_csv("student_interactions.csv")

    # Join student information.
    df = interactions.merge(
        students,
        on="student_id",
        how="left"
    )

    # Join question information.
    df = df.merge(
        questions,
        on="question_id",
        how="left"
    )

    # Join session timestamps.
    df = df.merge(
        sessions[
            [
                "session_id",
                "student_id",
                "session_start_timestamp",
            ]
        ],
        on=["session_id", "student_id"],
        how="left",
        validate="many_to_one",
    )

    # Join topic information.
    topic_columns = [
        column
        for column in [
            "subtopic_id",
            "subject_id",
            "topic_id",
        ]
        if column in topics.columns
    ]

    topic_lookup = topics[
        topic_columns
    ].drop_duplicates("subtopic_id")

    df = df.merge(
        topic_lookup,
        on="subtopic_id",
        how="left",
        validate="many_to_one",
    )

    # Convert timestamps.
    df["interaction_timestamp"] = pd.to_datetime(
        df["interaction_timestamp"],
        errors="coerce",
    )

    df["session_start_timestamp"] = pd.to_datetime(
        df["session_start_timestamp"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "student_id",
            "interaction_timestamp",
            "is_correct",
            "subtopic_id",
        ]
    ).copy()

    df["is_correct"] = df["is_correct"].astype(int)

    # Order interactions chronologically.
    df = df.sort_values(
        [
            "student_id",
            "interaction_timestamp",
            "interaction_id",
        ]
    ).reset_index(drop=True)

    # ----------------------------------------------
    # Subtopic historical features
    # ----------------------------------------------

    subtopic_keys = [
        "student_id",
        "subtopic_id",
    ]

    subject_keys = [
        "student_id",
        "subject_id",
    ]

    subtopic_correct = df.groupby(
        subtopic_keys,
        sort=False
    )["is_correct"]

    subject_correct = df.groupby(
        subject_keys,
        sort=False
    )["is_correct"]

    df["subtopic_previous_attempts"] = (
        subtopic_correct.cumcount()
    )

    df["subtopic_prior_accuracy"] = (
        subtopic_correct.transform(
            lambda s: s.shift(1).expanding().mean()
        )
    )

    df["subtopic_recent_accuracy_5"] = (
        subtopic_correct.transform(
            lambda s: s.shift(1).rolling(
                window=5,
                min_periods=1,
            ).mean()
        )
    )

    # ----------------------------------------------
    # Subject historical features
    # ----------------------------------------------

    df["subject_previous_attempts"] = (
        subject_correct.cumcount()
    )

    df["subject_prior_accuracy"] = (
        subject_correct.transform(
            lambda s: s.shift(1).expanding().mean()
        )
    )

    df["subject_recent_accuracy_5"] = (
        subject_correct.transform(
            lambda s: s.shift(1).rolling(
                window=5,
                min_periods=1,
            ).mean()
        )
    )

    # ----------------------------------------------
    # Previous response time
    # ----------------------------------------------

    response_group = df.groupby(
        subtopic_keys,
        sort=False,
    )["response_time_ms"]

    df["subtopic_prior_avg_response_ms"] = (
        response_group.transform(
            lambda s: s.shift(1).expanding().mean()
        )
    )

    previous_time = df.groupby(
        subtopic_keys,
        sort=False,
    )["interaction_timestamp"].shift(1)

    df["days_since_subtopic_practice"] = (
        (
            df["interaction_timestamp"] - previous_time
        ).dt.total_seconds() / 86400
    )

    # ----------------------------------------------
    # Overall student historical features
    # ----------------------------------------------

    overall_group = df.groupby(
        "student_id",
        sort=False,
    )["is_correct"]

    df["student_previous_attempts"] = (
        overall_group.cumcount()
    )

    df["student_prior_accuracy"] = (
        overall_group.transform(
            lambda s: s.shift(1).expanding().mean()
        )
    )

    # Ensure all expected features exist.
    for column in NUMERIC_FEATURES:
        if column not in df.columns:
            df[column] = np.nan

    for column in CATEGORICAL_FEATURES:
        if column not in df.columns:
            df[column] = np.nan

    df = df[
        df["is_correct"].isin([0, 1])
    ].copy()

    return df.reset_index(drop=True)


# --------------------------------------------------
# RECREATE ORIGINAL STUDENT-LEVEL SPLIT
# --------------------------------------------------

def split_by_student(df):

    X = df[FEATURE_COLUMNS].copy()

    y = df["is_correct"].astype(int)

    groups = df["student_id"].astype(str)

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_val_idx, test_idx = next(
        first_split.split(X, y, groups)
    )

    X_train_val = X.iloc[train_val_idx]
    y_train_val = y.iloc[train_val_idx]

    groups_train_val = groups.iloc[train_val_idx]

    relative_val_size = (
        VALIDATION_SIZE / (1.0 - TEST_SIZE)
    )

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_val_size,
        random_state=RANDOM_STATE + 1,
    )

    train_rel, val_rel = next(
        second_split.split(
            X_train_val,
            y_train_val,
            groups_train_val,
        )
    )

    train_idx = np.asarray(
        train_val_idx
    )[train_rel]

    val_idx = np.asarray(
        train_val_idx
    )[val_rel]

    return (
        X.iloc[test_idx].reset_index(drop=True),
        y.iloc[test_idx].reset_index(drop=True),
        groups.iloc[test_idx].reset_index(drop=True),
        len(set(groups.iloc[train_idx])),
        len(set(groups.iloc[val_idx])),
        len(set(groups.iloc[test_idx])),
    )


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def percentile(values, p):

    ordered = sorted(values)

    index = max(
        0,
        int(len(ordered) * p) - 1,
    )

    return round(ordered[index], 3)


def short(value, limit=300):

    text = json.dumps(
        value,
        ensure_ascii=False,
        default=str,
    )

    if len(text) <= limit:
        return text

    return text[:limit] + "..."


# --------------------------------------------------
# BASE TEST CLASS
# --------------------------------------------------

class ModelTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        print("\nPreparing model evaluation...")

        cls.model, cls.metadata = load_model()

        cls.df = build_evaluation_frame()

        (
            cls.X_test,
            cls.y_test,
            cls.test_groups,
            cls.train_student_count,
            cls.validation_student_count,
            cls.test_student_count,
        ) = split_by_student(cls.df)

        cls.feature_columns = (
            cls.metadata["features_numeric"]
            + cls.metadata["features_categorical"]
        )

        cls.X_test = cls.X_test[
            cls.feature_columns
        ].copy()

        cls.threshold = float(
            cls.metadata["decision_threshold"]
        )

        if cls.X_test.empty:
            raise ValueError(
                "No held-out test records are available."
            )

        if cls.y_test.nunique() != 2:
            raise ValueError(
                "Held-out test data must contain both "
                "correct and incorrect labels."
            )

        if (
            cls.test_student_count
            != cls.metadata["test_students"]
        ):
            raise ValueError(
                "The current dataset does not match the "
                "student-level test split recorded in metadata. "
                "Use the same original CSV datasets used during training."
            )

        cls.probabilities = (
            cls.model.predict_proba(cls.X_test)[:, 1]
        )

        cls.predictions = (
            cls.probabilities >= cls.threshold
        ).astype(int)

        cls.metrics = {
            "accuracy": accuracy_score(
                cls.y_test,
                cls.predictions,
            ),
            "precision": precision_score(
                cls.y_test,
                cls.predictions,
                zero_division=0,
            ),
            "recall": recall_score(
                cls.y_test,
                cls.predictions,
                zero_division=0,
            ),
            "f1_score": f1_score(
                cls.y_test,
                cls.predictions,
                zero_division=0,
            ),
            "roc_auc": roc_auc_score(
                cls.y_test,
                cls.probabilities,
            ),
            "brier_score": brier_score_loss(
                cls.y_test,
                cls.probabilities,
            ),
        }

        cls.confusion = confusion_matrix(
            cls.y_test,
            cls.predictions,
            labels=[0, 1],
        )


# --------------------------------------------------
# MODEL AND METADATA TESTS
# --------------------------------------------------

class ModelFileTests(ModelTests):

    def test_01_model_pickle_exists(self):

        self.case_input = str(MODEL_PATH)

        self.expected = "Saved model pickle exists."

        self.observed = MODEL_PATH.exists()

        self.assertTrue(MODEL_PATH.is_file())

    def test_02_metadata_exists(self):

        self.case_input = str(METADATA_PATH)

        self.expected = "Model metadata JSON exists."

        self.observed = METADATA_PATH.exists()

        self.assertTrue(METADATA_PATH.is_file())

    def test_03_model_is_xgboost_pipeline(self):

        self.case_input = "Loaded saved model object"

        self.expected = (
            "Model supports predict_proba and contains "
            "the trained preprocessing pipeline."
        )

        self.observed = {
            "model_type": type(self.model).__name__,
            "has_predict_proba": hasattr(
                self.model,
                "predict_proba",
            ),
        }

        self.assertTrue(
            hasattr(self.model, "predict_proba")
        )

        self.assertTrue(
            hasattr(self.model, "named_steps")
        )

        self.assertIn(
            "preprocessor",
            self.model.named_steps,
        )

        self.assertIn(
            "model",
            self.model.named_steps,
        )

    def test_04_metadata_features(self):

        self.case_input = self.feature_columns

        self.expected = (
            "Metadata contains the expected numeric and "
            "categorical model features."
        )

        self.observed = {
            "feature_count": len(self.feature_columns),
            "target": self.metadata.get("target"),
        }

        self.assertEqual(
            self.metadata["target"],
            "is_correct",
        )

        self.assertEqual(
            self.feature_columns,
            FEATURE_COLUMNS,
        )

    def test_05_metadata_threshold(self):

        self.case_input = self.threshold

        self.expected = (
            "Decision threshold is between 0 and 1."
        )

        self.observed = self.threshold

        self.assertGreaterEqual(
            self.threshold,
            0.0,
        )

        self.assertLessEqual(
            self.threshold,
            1.0,
        )


# --------------------------------------------------
# DATA AND FEATURE TESTS
# --------------------------------------------------

class DatasetTests(ModelTests):

    def test_06_evaluation_data_available(self):

        self.case_input = "Reconstructed held-out test data"

        self.expected = (
            "Evaluation data contains records and valid binary labels."
        )

        self.observed = {
            "rows": len(self.X_test),
            "students": self.test_student_count,
            "correct": int(
                (self.y_test == 1).sum()
            ),
            "incorrect": int(
                (self.y_test == 0).sum()
            ),
        }

        self.assertGreater(
            len(self.X_test),
            0,
        )

        self.assertTrue(
            self.y_test.isin([0, 1]).all()
        )

    def test_07_no_missing_feature_columns(self):

        self.case_input = self.feature_columns

        self.expected = (
            "All required model feature columns are available."
        )

        missing = [
            column
            for column in self.feature_columns
            if column not in self.X_test.columns
        ]

        self.observed = missing

        self.assertEqual(
            missing,
            [],
        )

    def test_08_student_split_counts(self):

        self.case_input = "Original GroupShuffleSplit configuration"

        self.expected = (
            "Recreated train, validation and test student counts "
            "match the saved metadata."
        )

        self.observed = {
            "train_students": self.train_student_count,
            "validation_students": self.validation_student_count,
            "test_students": self.test_student_count,
        }

        self.assertEqual(
            self.train_student_count,
            self.metadata["train_students"],
        )

        self.assertEqual(
            self.validation_student_count,
            self.metadata["validation_students"],
        )

        self.assertEqual(
            self.test_student_count,
            self.metadata["test_students"],
        )


# --------------------------------------------------
# PREDICTION AND PERFORMANCE TESTS
# --------------------------------------------------

class PredictionTests(ModelTests):

    def test_09_predictions_are_generated(self):

        self.case_input = len(self.X_test)

        self.expected = (
            "Model generates one prediction for every test record."
        )

        self.observed = len(self.predictions)

        self.assertEqual(
            len(self.predictions),
            len(self.X_test),
        )

    def test_10_probabilities_are_valid(self):

        self.case_input = "Predicted correctness probabilities"

        self.expected = (
            "Every predicted probability is between 0 and 1."
        )

        self.observed = {
            "minimum": float(
                np.min(self.probabilities)
            ),
            "maximum": float(
                np.max(self.probabilities)
            ),
        }

        self.assertTrue(
            np.isfinite(self.probabilities).all()
        )

        self.assertTrue(
            (
                (self.probabilities >= 0)
                & (self.probabilities <= 1)
            ).all()
        )

    def test_11_predictions_are_binary(self):

        self.case_input = self.predictions[:10].tolist()

        self.expected = (
            "Predictions contain only 0 and 1."
        )

        self.observed = np.unique(
            self.predictions
        ).tolist()

        self.assertTrue(
            set(np.unique(self.predictions)).issubset(
                {0, 1}
            )
        )

    def test_12_threshold_is_applied_correctly(self):

        self.case_input = {
            "threshold": self.threshold,
            "sample_probabilities": (
                self.probabilities[:5].tolist()
            ),
        }

        self.expected = (
            "Prediction is 1 when probability >= threshold; "
            "otherwise prediction is 0."
        )

        expected_predictions = (
            self.probabilities >= self.threshold
        ).astype(int)

        self.observed = (
            expected_predictions[:5].tolist()
        )

        np.testing.assert_array_equal(
            self.predictions,
            expected_predictions,
        )

    def test_13_model_predictions_are_repeatable(self):

        self.case_input = "Same held-out evaluation payload twice"

        self.expected = (
            "The saved model returns the same predictions."
        )

        repeated = (
            self.model.predict_proba(
                self.X_test
            )[:, 1]
        )

        self.observed = bool(
            np.allclose(
                self.probabilities,
                repeated,
            )
        )

        np.testing.assert_allclose(
            self.probabilities,
            repeated,
        )

    def test_14_performance_metrics_are_valid(self):

        self.case_input = "Held-out test students"

        self.expected = (
            "Classification and probability metrics are "
            "calculated within valid ranges."
        )

        self.observed = self.metrics

        for key in [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
        ]:
            self.assertGreaterEqual(
                self.metrics[key],
                0.0,
            )

            self.assertLessEqual(
                self.metrics[key],
                1.0,
            )

        self.assertGreaterEqual(
            self.metrics["brier_score"],
            0.0,
        )

        self.assertLessEqual(
            self.metrics["brier_score"],
            1.0,
        )

    def test_15_confusion_matrix_shape(self):

        self.case_input = "Actual vs predicted correctness"

        self.expected = (
            "Confusion matrix has two classes: 0 and 1."
        )

        self.observed = self.confusion.tolist()

        self.assertEqual(
            self.confusion.shape,
            (2, 2),
        )

        self.assertEqual(
            int(self.confusion.sum()),
            len(self.y_test),
        )


# --------------------------------------------------
# MODEL PERFORMANCE AND SPEED TESTS
# --------------------------------------------------

class PerformanceTests(ModelTests):

    def test_16_pickle_size_and_load_time(self):

        self.case_input = (
            f"{LOAD_ITERATIONS} model loading attempts"
        )

        self.expected = (
            "Reports pickle size, median load time, "
            "maximum load time and peak Python memory."
        )

        times = []

        for _ in range(LOAD_ITERATIONS):

            start = time.perf_counter()

            joblib.load(MODEL_PATH)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            times.append(elapsed)

        tracemalloc.start()

        joblib.load(MODEL_PATH)

        _, peak_memory = (
            tracemalloc.get_traced_memory()
        )

        tracemalloc.stop()

        PERFORMANCE["model_file_kb"] = round(
            os.path.getsize(MODEL_PATH) / 1024,
            2,
        )

        PERFORMANCE["load_time_ms"] = {
            "median": round(
                statistics.median(times),
                2,
            ),
            "maximum": round(
                max(times),
                2,
            ),
        }

        PERFORMANCE["peak_python_memory_mb"] = round(
            peak_memory / 1024 / 1024,
            2,
        )

        self.observed = PERFORMANCE.copy()

        self.assertGreater(
            PERFORMANCE["model_file_kb"],
            0,
        )

    def test_17_prediction_latency_and_throughput(self):

        self.case_input = {
            "warmup_calls": WARMUP_CALLS,
            "measured_calls": PREDICTION_ITERATIONS,
        }

        self.expected = (
            "Reports prediction latency percentiles and "
            "single-thread throughput."
        )

        # Use a fixed test payload.
        payload = self.X_test.iloc[[0]].copy()

        # Warm-up calls.
        for _ in range(WARMUP_CALLS):

            self.model.predict_proba(payload)

        times = []

        start = time.perf_counter()

        for _ in range(PREDICTION_ITERATIONS):

            call_start = time.perf_counter()

            self.model.predict_proba(payload)

            elapsed = (
                time.perf_counter() - call_start
            ) * 1000

            times.append(elapsed)

        total_time = (
            time.perf_counter() - start
        )

        report = {
            "median_ms": round(
                statistics.median(times),
                3,
            ),
            "p95_ms": percentile(times, 0.95),
            "p99_ms": percentile(times, 0.99),
            "maximum_ms": round(
                max(times),
                3,
            ),
            "calls_per_second": round(
                PREDICTION_ITERATIONS / total_time,
                2,
            ),
        }

        PERFORMANCE["prediction_latency"] = report

        self.observed = report

        self.assertTrue(
            all(np.isfinite(times))
        )


# --------------------------------------------------
# TEST RESULT REPORTING
# --------------------------------------------------

class RecordingResult(unittest.TextTestResult):

    def _record(self, test, status):

        ROWS.append({
            "name": test.id().split(".")[-1],
            "input": getattr(
                test,
                "case_input",
                None,
            ),
            "expected": getattr(
                test,
                "expected",
                "",
            ),
            "observed": getattr(
                test,
                "observed",
                None,
            ),
            "status": status,
        })

    def addSuccess(self, test):

        super().addSuccess(test)

        self._record(
            test,
            "PASS",
        )

    def addFailure(self, test, err):

        super().addFailure(test, err)

        self._record(
            test,
            "FAIL",
        )

    def addError(self, test, err):

        super().addError(test, err)

        self._record(
            test,
            "ERROR",
        )


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    try:

        # Check the saved model before running tests.
        model, metadata = load_model()

        print("=" * 75)
        print("INTERLEAVING AND PRACTICE MIX")
        print("MODEL TESTING")
        print("=" * 75)

        print("\nSaved model loaded successfully.")

        print(
            f"Model: {MODEL_PATH.name}"
        )

        print(
            f"Decision threshold: "
            f"{metadata['decision_threshold']:.4f}"
        )

    except Exception as exc:

        sys.exit(
            f"\nERROR: Could not load the saved model.\n{exc}"
        )

    suite = unittest.defaultTestLoader.loadTestsFromModule(
        sys.modules["__main__"]
    )

    result = unittest.TextTestRunner(
        resultclass=RecordingResult,
        verbosity=0,
        stream=io.StringIO(),
    ).run(suite)

    print("\n" + "=" * 75)
    print("INDIVIDUAL TEST RESULTS")
    print("=" * 75)

    for row in sorted(
        ROWS,
        key=lambda item: item["name"],
    ):

        print(
            f"\n[{row['status']}] {row['name']}"
        )

        print(
            f"   Input    : {short(row['input'])}"
        )

        print(
            f"   Expected : {row['expected']}"
        )

        print(
            f"   Observed : {short(row['observed'])}"
        )

    passed = sum(
        row["status"] == "PASS"
        for row in ROWS
    )

    failed = sum(
        row["status"] == "FAIL"
        for row in ROWS
    )

    errors = sum(
        row["status"] == "ERROR"
        for row in ROWS
    )

    print("\n" + "=" * 75)
    print("FINAL MODEL EVALUATION")
    print("=" * 75)

    print(
        f"\nTests passed : {passed}/{result.testsRun}"
    )

    print(
        f"Tests failed : {failed}"
    )

    print(
        f"Test errors  : {errors}"
    )

    if result.wasSuccessful():

        # Display held-out model metrics.
        metrics = PredictionTests.metrics

        print("\nHELD-OUT TEST PERFORMANCE")
        print("-" * 50)

        print(f"Accuracy     : {metrics['accuracy']:.4f}")
        print(f"Precision    : {metrics['precision']:.4f}")
        print(f"Recall       : {metrics['recall']:.4f}")
        print(f"F1 Score     : {metrics['f1_score']:.4f}")
        print(f"ROC-AUC      : {metrics['roc_auc']:.4f}")
        print(f"Brier Score  : {metrics['brier_score']:.4f}")

        print("\nCONFUSION MATRIX")
        print("-" * 50)
        print("Rows = Actual labels")
        print("Columns = Predicted labels")

        print(PredictionTests.confusion)

        print("\nCLASSIFICATION REPORT")
        print("-" * 50)

        print(
            classification_report(
                PredictionTests.y_test,
                PredictionTests.predictions,
                labels=[0, 1],
                target_names=["Incorrect", "Correct"],
                zero_division=0,
            )
        )

    if PERFORMANCE:

        print("\nMODEL PERFORMANCE")
        print("-" * 50)

        print(
            json.dumps(
                PERFORMANCE,
                indent=4,
            )
        )

    for _, traceback in (
        result.failures + result.errors
    ):

        print("\nTEST FAILURE DETAILS")
        print(traceback)

    print("\n" + "=" * 75)

    if result.wasSuccessful():

        print("ALL MODEL TESTS COMPLETED SUCCESSFULLY.")

    else:

        print("SOME MODEL TESTS FAILED.")

    print(
        "No evaluation result files were saved."
    )

    print("=" * 75)

    raise SystemExit(
        0 if result.wasSuccessful() else 1
    )

