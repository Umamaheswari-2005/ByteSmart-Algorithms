"""
Trains the Strategic Financial Aid Yield Optimizer XGBoost pipeline and
saves it to model/yield_model_pipeline.pkl.

Colab-free version of XGBoost_train_modified.ipynb (Notebook 2). The
preprocessing, model configuration (n_estimators, max_depth, learning_rate,
subsample, colsample_bytree), and evaluation are unchanged from the notebook
- only the Colab file-upload widget was replaced with a plain local CSV read,
and the plotting cells were dropped since there's no notebook to render them
in (the printed metrics are kept).

The ENTIRE fitted pipeline (preprocessing + classifier) is pickled directly
-- not wrapped in a dict -- so `pipeline.feature_names_in_` is available
after loading. app/app.py and test_cases rely on that attribute to know
which model-ready columns to build and in what order.

Usage:
    python scripts/generate_dataset.py   # only needed once, to create the CSVs
    python scripts/train_model.py
"""
import os
import pickle

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from xgboost import XGBClassifier

RANDOM_STATE = 42

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, "data", "strategic-financial-aid-yield-dataset-model-ready.csv")
MODEL_PATH = os.path.join(ROOT_DIR, "model", "strategic-financial-aid-yield-model-pipeline.pkl")
HOLDOUT_PATH = os.path.join(ROOT_DIR, "data", "yield_test_holdout.csv")

TARGET_COL = "enrolled"


def main():
    df = pd.read_csv(DATA_PATH)
    print("Loaded model-ready dataset:", df.shape)
    print("Target distribution:")
    print(df[TARGET_COL].value_counts())
    print("Missing values in sat_act_percentile:", df["sat_act_percentile"].isna().sum())

    # The dataset has already been processed by build_model_ready_dataset()
    # in scripts/generate_dataset.py:
    #   - institutional_tier has been converted to numeric values.
    #   - urban_centric_locale has already been one-hot encoded.
    # So no additional categorical encoding is needed in this training step.
    # XGBoost can use the remaining numeric/binary columns directly and
    # natively handles the NaNs present in sat_act_percentile.
    numerical_features = [c for c in df.columns if c != TARGET_COL]
    print("Number of features:", len(numerical_features))

    X = df[numerical_features]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print("Train shape:", X_train.shape, "| Test shape:", X_test.shape)
    print("Train enrollment rate:", round(y_train.mean(), 3))
    print("Test enrollment rate:", round(y_test.mean(), 3))

    preprocessor = ColumnTransformer(
        transformers=[("num", "passthrough", numerical_features)],
        remainder="drop",
    )

    xgb_classifier = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", xgb_classifier),
    ])

    pipeline.fit(X_train, y_train)
    print("Training complete.")

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=["Declined (0)", "Enrolled (1)"]))

    # --- Serialize the entire fitted pipeline -------------------------------
    # (preprocessing + model, so app/app.py can feed it raw, already
    # model-ready rows and get a prediction back without reimplementing any
    # encoding logic at inference time - same reasoning as Notebook 2.)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"\nSaved trained pipeline to {MODEL_PATH}")
    print("Expected input columns (pipeline.feature_names_in_):")
    print(list(pipeline.feature_names_in_))

    # Save the held-out test split too, for reference/audit.
    holdout_df = X_test.copy()
    holdout_df[TARGET_COL] = y_test.values
    holdout_df.to_csv(HOLDOUT_PATH, index=False)
    print(f"Held-out test set saved -> {HOLDOUT_PATH}")


if __name__ == "__main__":
    main()
