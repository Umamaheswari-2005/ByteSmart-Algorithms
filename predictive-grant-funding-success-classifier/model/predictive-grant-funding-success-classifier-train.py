"""Train a Random Forest on the campus-wellness dataset.

Converted from the user-provided Colab training code. This pipeline predicts
Risk_Level from weekly campus-wellness records. Its output is deliberately
separate from the grant-funding model loaded by app/app.py.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
TARGET_COLUMN = "Risk_Level"
DROP_COLUMNS = ["Student_ID", "Week"]
DEFAULT_DATA_PATH = ROOT / "data" / "Predictive-Campus-Life-Wellness-Sentinel-dataset.csv"
DEFAULT_MODEL_PATH = ROOT / "model" / "predictive-campus-life-wellness-sentinel-model-pipeline.pkl"
SEED = 42


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH,
                        help="Campus-wellness CSV (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH,
                        help="Output path for the fitted pickle pipeline")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--test-size", type=float, default=0.20)
    return parser.parse_args()


def load_data(data_path: Path) -> pd.DataFrame:
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. Generate it first with "
            "data/predictive-grant-funding-success-classifier-synthetic-dataset-generator.py."
        )
    df = pd.read_csv(data_path)
    required = {"Student_ID", "Week", TARGET_COLUMN}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty.")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column {TARGET_COLUMN!r} contains missing values.")
    if df["Student_ID"].nunique() < 2:
        raise ValueError("At least two distinct students are required for a student-level split.")
    return df


def preprocess_data(df: pd.DataFrame, seed: int, test_size: float) -> dict:
    X = df.drop(columns=[TARGET_COLUMN, *[c for c in DROP_COLUMNS if c in df.columns]])
    y = df[TARGET_COLUMN].astype(str)
    if y.nunique() < 2:
        raise ValueError("Risk_Level must contain at least two classes.")

    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numerical_features),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical_features),
        ],
        remainder="drop",
    )

    train_students, test_students = train_test_split(
        df["Student_ID"].drop_duplicates().to_numpy(),
        test_size=test_size,
        random_state=seed,
    )
    train_mask = df["Student_ID"].isin(train_students)
    test_mask = df["Student_ID"].isin(test_students)
    return {
        "X_train": X.loc[train_mask],
        "X_test": X.loc[test_mask],
        "y_train": y.loc[train_mask],
        "y_test": y.loc[test_mask],
        "preprocessor": preprocessor,
        "categorical_features": categorical_features,
        "numerical_features": numerical_features,
    }


def train_and_evaluate(processed_data: dict, seed: int) -> Pipeline:
    pipeline = Pipeline([
        ("preprocessor", processed_data["preprocessor"]),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1,
        )),
    ])
    pipeline.fit(processed_data["X_train"], processed_data["y_train"])
    predictions = pipeline.predict(processed_data["X_test"])
    y_test = processed_data["y_test"]

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision (weighted): {precision_score(y_test, predictions, average='weighted', zero_division=0):.4f}")
    print(f"Recall (weighted): {recall_score(y_test, predictions, average='weighted', zero_division=0):.4f}")
    print(f"F1-score (weighted): {f1_score(y_test, predictions, average='weighted', zero_division=0):.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    classes = pipeline.named_steps["classifier"].classes_
    print("Confusion matrix (class order shown below):")
    print("Classes:", list(classes))
    print(confusion_matrix(y_test, predictions, labels=classes))
    return pipeline


def main() -> None:
    args = parse_arguments()
    if not 0 < args.test_size < 1:
        raise SystemExit("--test-size must be between 0 and 1")

    df = load_data(args.data)
    processed = preprocess_data(df, args.seed, args.test_size)
    print("Loaded dataset:", args.data)
    print("Dataset shape:", df.shape)
    print("Features:", processed["X_train"].shape[1])
    print("Categorical features:", processed["categorical_features"])
    print("Numerical features:", processed["numerical_features"])
    print("Training records:", len(processed["X_train"]), "| Testing records:", len(processed["X_test"]))

    pipeline = train_and_evaluate(processed, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as model_file:
        pickle.dump(pipeline, model_file, protocol=pickle.HIGHEST_PROTOCOL)
    # Confirm the serialized artifact can be reopened.
    with args.out.open("rb") as model_file:
        pickle.load(model_file)
    print("Saved campus-wellness pipeline to:", args.out)


if __name__ == "__main__":
    main()
