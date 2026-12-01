"""
TEST SCRIPT (run from the main folder, after the train script)
    uv run python model/Psychometric-Item-Response-Assessment-Evaluator-test.py

What it does:
  1. Loads the trained model bundle.
  2. Predicts five outputs for held-out items.
  3. Evaluates regression and classification performance.
  4. Displays true-versus-predicted examples and feature importance.
"""

# ------------------------------------------------------------------ imports
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

# ------------------------------------------------------------------ path configuration
MODEL_DIR = Path(__file__).resolve().parent
MODEL_PKL = MODEL_DIR / "psychometric-item-response-assessment-evaluator-model.pkl"


# ------------------------------------------------------------------ helper functions
def safe_correlation(y_true, y_pred):
    """Calculate correlation safely when values are constant or insufficient."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if (
        len(y_true) < 2
        or np.std(y_true) == 0
        or np.std(y_pred) == 0
    ):
        return np.nan

    return float(np.corrcoef(y_true, y_pred)[0, 1])


def print_regression_metrics(test, preds):
    """Display metrics for difficulty, discrimination, and guessing."""
    print(
        "\n=== 1. Item Difficulty / "
        "2. Discrimination / 3. Guessing (regression) ==="
    )

    rows = []

    for name in ("difficulty_b", "discrimination_a", "guessing_c"):
        y_true = test[name]
        y_pred = preds[name]

        rows.append(
            {
                "target": name,
                "MAE": mean_absolute_error(y_true, y_pred),
                "R2": r2_score(y_true, y_pred),
                "correlation": safe_correlation(y_true, y_pred),
            }
        )

    print(
        pd.DataFrame(rows).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )


def print_flawed_metrics(test, preds, models, X, threshold):
    """Evaluate binary classification of flawed assessment items."""
    print(
        f"\n=== 4. Assessment Quality Audit: "
        f"flawed-item detection (cut-off {threshold:.2f}) ==="
    )

    y_true = test["flawed"].astype(int)
    y_pred = preds["flawed"].astype(int)

    row = {
        "flawed_items_in_test": int(y_true.sum()),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
    }

    probabilities = models["flawed"].predict_proba(X)
    classes = list(models["flawed"].classes_)

    if y_true.nunique() == 2 and 1 in classes:
        positive_index = classes.index(1)
        row["roc_auc"] = roc_auc_score(
            y_true,
            probabilities[:, positive_index],
        )

    print(
        pd.DataFrame([row]).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )


def print_validity_metrics(test, preds):
    """Evaluate the three-class item validity classifier."""
    print(
        "\n=== 5. Item Validity Report "
        "(Valid / Questionable / Invalid) ==="
    )

    labels = ["Valid", "Questionable", "Invalid"]
    y_true = test["validity"]
    y_pred = preds["validity"]

    print(
        f"Accuracy: {accuracy_score(y_true, y_pred):.3f} | "
        f"Macro-F1: "
        f"{f1_score(y_true, y_pred, average='macro', zero_division=0):.3f}"
    )

    cm = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels),
        index=[f"true_{label}" for label in labels],
        columns=[f"pred_{label}" for label in labels],
    )

    print("\nConfusion matrix:")
    print(cm.to_string())


def print_sample_predictions(test, preds):
    """Display a sample of held-out true and predicted values."""
    print("\n=== Sample held-out items: true vs predicted ===")

    sample = pd.DataFrame(
        {
            "b_true": test["difficulty_b"],
            "b_pred": preds["difficulty_b"],
            "a_true": test["discrimination_a"],
            "a_pred": preds["discrimination_a"],
            "c_true": test["guessing_c"],
            "c_pred": preds["guessing_c"],
            "flawed_true": test["flawed"],
            "flawed_pred": preds["flawed"],
            "validity_true": test["validity"],
            "validity_pred": preds["validity"],
        },
        index=test.index,
    ).head(10)

    print(sample.to_string(float_format=lambda value: f"{value:.2f}"))


def print_feature_importance(models, features):
    """Display the five most important features for difficulty prediction."""
    print("\n=== Top 5 Features for the Difficulty Model ===")

    model = models["difficulty_b"].named_steps["model"]

    importance = pd.Series(
        model.feature_importances_,
        index=features,
    ).sort_values(ascending=False)

    print(
        importance.head(5).to_string(
            float_format=lambda value: f"{value:.3f}"
        )
    )


# ------------------------------------------------------------------ main
def main():
    if not MODEL_PKL.exists():
        raise FileNotFoundError(
            f"{MODEL_PKL} not found. Run the train script first."
        )

    with open(MODEL_PKL, "rb") as file:
        bundle = pickle.load(file)

    models = bundle["models"]
    features = bundle["features"]
    targets = bundle["targets"]
    test = bundle["test_data"]
    threshold = bundle["flawed_threshold"]

    if test.empty:
        raise ValueError(
            "The saved test dataset is empty. Run the training script again."
        )

    missing_features = [
        feature for feature in features if feature not in test.columns
    ]

    missing_targets = [
        target for target in targets if target not in test.columns
    ]

    if missing_features or missing_targets:
        raise ValueError(
            f"Missing test columns. Features: {missing_features}; "
            f"Targets: {missing_targets}"
        )

    X = test[features]

    print(
        f"Model trained at: {bundle['trained_at']}\n"
        f"Test items: {len(test)}\n"
        f"Algorithm: {bundle.get('algorithm', 'Not specified')}\n"
    )

    # Predict all five targets.
    preds = {
        name: models[name].predict(X)
        for name in targets
    }

    # Apply the threshold selected during training.
    flawed_model = models["flawed"]
    flawed_classes = list(flawed_model.classes_)

    if 1 in flawed_classes:
        positive_index = flawed_classes.index(1)
        flawed_probabilities = flawed_model.predict_proba(X)[
            :, positive_index
        ]
        preds["flawed"] = (
            flawed_probabilities >= threshold
        ).astype(int)
    else:
        preds["flawed"] = np.zeros(len(X), dtype=int)

    print_regression_metrics(test, preds)
    print_flawed_metrics(
        test, preds, models, X, threshold
    )
    print_validity_metrics(test, preds)
    print_sample_predictions(test, preds)
    print_feature_importance(models, features)


if __name__ == "__main__":
    main()
