# ============================================================
# Converted from Google Colab / Jupyter Notebook via LLM
# Original file : Alumni-Donor-Propensity-Forecaster-train.ipynb
# LLM model     : openai/gpt-oss-120b
# Pipeline Step 1: Colab to Local
# ============================================================

"""
Standardized Pipeline Implementation
"""
import argparse
from datetime import date, datetime, timezone
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

# ---------------------------------------------------------------
# Original imports (preserved, placed after install calls)
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix,
    brier_score_loss, log_loss,
)
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "Alumni-Donor-Propensity-Forecaster-synthetic-dataset.csv"
DEFAULT_MODEL_PATH = ROOT / "model" / "Alumni-Donor-Propensity-Forecaster-model_pipeline.pkl"


def reconcile_donation_transactions(transactions, cutoff_date):
    """Reconcile a canonical transaction ledger before feature aggregation.

    Source adapters must map institution fields to this contract. Transaction IDs
    are required; canonical IDs deduplicate cross-source copies. Conflicting copies
    fail closed. Refund rows reference the original transaction and use positive
    refund amounts. Pledges are excluded until a completed gift/installment exists.
    """
    required = {"alumni_id", "transaction_id", "transaction_date", "amount", "status", "transaction_type", "source_system"}
    missing = sorted(required - set(transactions.columns))
    if missing:
        raise ValueError(f"Transaction input missing required columns: {missing}")
    rows = transactions.copy()
    rows["transaction_date"] = pd.to_datetime(rows["transaction_date"], errors="raise").dt.date
    if (pd.to_numeric(rows["amount"], errors="raise") < 0).any():
        raise ValueError("Transaction amounts must be non-negative; refund rows use positive amounts")
    rows["amount"] = pd.to_numeric(rows["amount"], errors="raise")
    rows = rows[rows["transaction_date"] <= cutoff_date].copy()
    rows["_identity"] = rows.get("canonical_transaction_id", pd.Series(index=rows.index, dtype="object"))
    rows["_identity"] = rows["_identity"].where(rows["_identity"].notna() & (rows["_identity"].astype(str).str.strip() != ""), rows["source_system"].astype(str) + ":" + rows["transaction_id"].astype(str))
    comparable = [c for c in required if c not in {"source_system", "transaction_id"}] + [c for c in ("original_transaction_id", "transaction_type", "status", "amount", "alumni_id", "transaction_date") if c in rows]
    for _, group in rows.groupby("_identity", dropna=False):
        if len(group[comparable].drop_duplicates()) > 1:
            raise ValueError("Conflicting records share a canonical transaction identifier")
    rows = rows.drop_duplicates("_identity", keep="first")
    refunds = rows[rows["status"].astype(str).str.casefold().isin({"refund", "refunded", "reversal"})]
    gifts = rows[rows["status"].astype(str).str.casefold().isin({"completed", "settled"}) & rows["transaction_type"].astype(str).str.casefold().isin({"gift", "recurring_installment"})]
    refund_by_original = refunds.groupby("original_transaction_id")["amount"].sum().to_dict() if "original_transaction_id" in refunds else {}
    net_rows = []
    for row in gifts.to_dict(orient="records"):
        original = str(row["transaction_id"])
        if pd.notna(row.get("canonical_transaction_id")):
            original_canonical = str(row["canonical_transaction_id"])
        else:
            original_canonical = original
        refund = float(refund_by_original.get(original, refund_by_original.get(original_canonical, 0.0)))
        net = float(row["amount"]) - refund
        if net < -1e-9:
            raise ValueError("Refund total exceeds the original completed gift")
        if net > 0:
            net_rows.append({"alumni_id": row["alumni_id"], "net_amount": net})
    if not net_rows:
        return pd.DataFrame(columns=["alumni_id", "previous_donations", "total_donation_amount", "donation_frequency"])
    return pd.DataFrame(net_rows).groupby("alumni_id", as_index=False).agg(
        previous_donations=("net_amount", "size"),
        total_donation_amount=("net_amount", "sum"),
        donation_frequency=("net_amount", "size"),
    )

# ---------------------------------------------------------------
# Cell 8 – Colab file‑upload (removed, replaced by local discovery)
# from google.colab import files  # removed for local execution

# ---------------------------------------------------------------
# ---------------------------------------------------------------
# STAGE 0 - ARGUMENTS / CONFIGURATION
def parse_arguments():
    parser = argparse.ArgumentParser(description="Train the alumni donor propensity model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--reference-date", type=date.fromisoformat, default=date(2026, 12, 31))
    args = parser.parse_args()
    return vars(args)


# ---------------------------------------------------------------
# STAGE 1 - INPUT
def load_data(config):
    """
    Loads the synthetic alumni donor dataset from a local CSV file.
    Performs column validation and prints basic dataset information.
    """
    file_name = Path(config["data"]).expanduser().resolve()
    if not file_name.is_file():
        raise FileNotFoundError(f"Dataset not found at {file_name}. Run the dataset generator first.")
    print(f"Loading dataset from {file_name}")
    data = pd.read_csv(file_name)

    required_columns = {
        "alumni_id", "graduation_year", "age", "events_attended",
        "emails_received", "emails_opened", "newsletter_clicks",
        "volunteer_events", "previous_donations", "total_donation_amount",
        "donation_frequency", "days_since_last_donation", "career_level",
        "industry", "days_since_last_interaction", "donated_next_12_months"
    }
    missing_columns = sorted(required_columns - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    if "donation_history_status" not in data:
        data["donation_history_status"] = np.select(
            [data["previous_donations"].isna(), data["previous_donations"] == 0],
            ["incomplete", "verified_zero"], default="complete")
    allowed_columns = required_columns | {"donation_history_status"}
    unexpected = sorted(set(data.columns) - allowed_columns)
    if unexpected:
        raise ValueError(f"Dataset contains unsupported columns: {unexpected}")

    validate_alumni_dataset(data, config["reference_date"])

    print("\nDataset loaded successfully!")
    print("File name:", file_name)
    print("Dataset shape:", data.shape)
    print("Column names:", data.columns.tolist())
    return data


def validate_alumni_dataset(data, reference_date):
    """Fail closed on schema and business-rule errors while preserving explicit missingness."""
    allowed_status = {"complete", "verified_zero", "incomplete", "unavailable", "new_alumnus"}
    if data["alumni_id"].isna().any() or data["alumni_id"].duplicated().any():
        raise ValueError("alumni_id must be present and unique in the training dataset")
    if not set(data["donation_history_status"].dropna()).issubset(allowed_status) or data["donation_history_status"].isna().any():
        raise ValueError("donation_history_status contains missing or unsupported values")
    if not set(data["donated_next_12_months"].dropna().unique()).issubset({0, 1}) or data["donated_next_12_months"].isna().any():
        raise ValueError("donated_next_12_months must contain only observed binary development labels")
    numeric = ["graduation_year", "age", "events_attended", "emails_received", "emails_opened", "newsletter_clicks", "volunteer_events", "previous_donations", "total_donation_amount", "donation_frequency", "days_since_last_donation", "days_since_last_interaction"]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if np.isinf(data[column].dropna()).any():
            raise ValueError(f"{column} contains a non-finite value")
    if data["graduation_year"].isna().any() or (data["graduation_year"] > reference_date.year).any():
        raise ValueError("graduation_year is missing or after the prediction reference year")
    if data["age"].isna().any() or (~data["age"].between(18, 100)).any():
        raise ValueError("age must be present and between 18 and 100")
    nonnegative = [c for c in numeric if c not in {"graduation_year", "age"}]
    for column in nonnegative:
        if (data[column].dropna() < 0).any():
            raise ValueError(f"{column} cannot be negative")
    email_known = data["emails_opened"].notna() & data["emails_received"].notna()
    if (data.loc[email_known, "emails_opened"] > data.loc[email_known, "emails_received"]).any():
        raise ValueError("emails_opened cannot exceed emails_received")
    donation_known = data["donation_frequency"].notna() & data["previous_donations"].notna()
    if (data.loc[donation_known, "donation_frequency"] > data.loc[donation_known, "previous_donations"]).any():
        raise ValueError("donation_frequency cannot exceed previous_donations")
    zero = data["donation_history_status"] == "verified_zero"
    donation_columns = ["previous_donations", "total_donation_amount", "donation_frequency"]
    if data.loc[zero, donation_columns].isna().any().any() or (data.loc[zero, donation_columns] != 0).any().any():
        raise ValueError("verified_zero rows must contain verified zero donation fields")
    return data


# ---------------------------------------------------------------
# STAGE 2 - PREPROCESSING / FEATURE ENGINEERING
REFERENCE_YEAR = 2026


def engineer_features(frame, reference_year=REFERENCE_YEAR):
    frame = frame.copy()
    numeric_inputs = ["graduation_year", "age", "events_attended", "emails_received", "emails_opened", "newsletter_clicks", "volunteer_events", "previous_donations", "total_donation_amount", "donation_frequency", "days_since_last_donation", "days_since_last_interaction"]
    for column in numeric_inputs:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "donation_history_status" not in frame:
        frame["donation_history_status"] = "complete"
    frame["donation_history_known"] = frame["donation_history_status"].isin(["complete", "verified_zero"]).astype(int)
    frame["years_since_graduation"] = reference_year - frame["graduation_year"]

    rate_missing = frame["emails_received"].isna() | frame["emails_opened"].isna()
    frame["email_open_rate"] = np.where(rate_missing, np.nan, np.where(
        frame["emails_received"] > 0,
        frame["emails_opened"] / frame["emails_received"], 0.0)).clip(0, 1)

    donation_average_missing = frame["previous_donations"].isna() | frame["total_donation_amount"].isna()
    frame["average_donation_amount"] = np.where(donation_average_missing, np.nan, np.where(
        frame["previous_donations"] > 0,
        frame["total_donation_amount"] / frame["previous_donations"], 0.0))
    frame["donation_recency_score"] = 1 / (1 + frame["days_since_last_donation"])
    frame["event_engagement"] = (frame["events_attended"] / 10).clip(0, 1)
    frame["newsletter_engagement"] = (frame["newsletter_clicks"] / 15).clip(0, 1)
    frame["volunteer_engagement"] = (frame["volunteer_events"] / 5).clip(0, 1)
    frame["interaction_recency"] = (
        1 - frame["days_since_last_interaction"] / 500
    ).clip(0, 1)
    frame["engagement_score"] = (
        0.30 * frame["event_engagement"]
        + 0.30 * frame["email_open_rate"]
        + 0.15 * frame["newsletter_engagement"]
        + 0.15 * frame["volunteer_engagement"]
        + 0.10 * frame["interaction_recency"]
    ) * 100
    return frame


def preprocess_data(raw_data, config):
    """
    Performs feature engineering, splits data, and builds the preprocessing pipeline.
    Returns a dictionary with all artifacts needed by later stages.
    """
    # Feature engineering
    data = engineer_features(raw_data, reference_year=config["reference_date"].year)

    # Separate features and target
    X = data.drop(columns=["alumni_id", "donated_next_12_months"])
    y = data["donated_next_12_months"]

    print("Features shape (X):", X.shape)
    print("Target shape (y):", y.shape)

    # Identify numeric and categorical columns
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()

    print("Numerical Features:")
    print(numeric_features)
    print("\nCategorical Features:")
    print(categorical_features)

    # Train‑test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    print("Training samples:", X_train.shape[0])
    print("Testing samples:", X_test.shape[0])
    print("Evaluation evidence: synthetic development data only; not real-world validation.")

    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), numeric_features),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
        ]
    )
    print("✅ Preprocessing pipeline created successfully!")

    processed_data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "preprocessor": preprocessor,
    }
    return processed_data


# ---------------------------------------------------------------
# STAGE 3 - INITIALIZATION / SETUP
def initialize(config, processed_data):
    """
    Trains all four classification models and selects the logistic regression
    model for downstream inference.
    Returns a state dictionary containing the trained pipelines and the
    selected model.
    """
    X_train = processed_data["X_train"]
    y_train = processed_data["y_train"]
    preprocessor = processed_data["preprocessor"]

    # Logistic Regression pipeline
    logistic_model = Pipeline(
        [
            ("preprocessor", clone(preprocessor)),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    logistic_model.fit(X_train, y_train)
    print("✅ Logistic Regression trained successfully!")

    # Random Forest pipeline
    rf_model = Pipeline(
        [
            ("preprocessor", clone(preprocessor)),
            ("model", RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced",
            )),
        ]
    )
    rf_model.fit(X_train, y_train)
    print("✅ Random Forest trained successfully!")

    # XGBoost pipeline
    xgb_model = Pipeline(
        [
            ("preprocessor", clone(preprocessor)),
            ("model", XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                random_state=42,
                eval_metric="logloss",
            )),
        ]
    )
    xgb_model.fit(X_train, y_train)
    print("✅ XGBoost trained successfully!")

    # CatBoost pipeline
    cat_model = Pipeline(
        [
            ("preprocessor", clone(preprocessor)),
            ("model", CatBoostClassifier(
                iterations=300,
                depth=6,
                learning_rate=0.05,
                verbose=False,
                random_seed=42,
            )),
        ]
    )
    cat_model.fit(X_train, y_train)
    print("✅ CatBoost trained successfully!")

    # Select logistic regression for inference (interpretability priority)
    selected_model = logistic_model

    state = {
        "logistic_model": logistic_model,
        "rf_model": rf_model,
        "xgb_model": xgb_model,
        "cat_model": cat_model,
        "selected_model": selected_model,
        "X_test": processed_data["X_test"],
    }
    return state


# ---------------------------------------------------------------
# Helper: model evaluation (preserved from original notebook)
def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate binary classification, including minority‑class and ranking metrics."""
    try:
        y_pred = model.predict(X_test)
        y_prob = positive_probability(model, X_test)
    except AttributeError:
        if not (hasattr(model, "named_steps") and isinstance(model.named_steps.get("model"), CatBoostClassifier)):
            raise
        transformed_test = model.named_steps["preprocessor"].transform(X_test)
        estimator = model.named_steps["model"]
        y_pred = np.asarray(estimator.predict(transformed_test)).reshape(-1)
        y_prob = positive_probability(estimator, transformed_test)

    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob),
        "Brier score (synthetic only)": brier_score_loss(y_test, y_prob),
        "Log loss (synthetic only)": log_loss(y_test, y_prob, labels=[0, 1]),
        "False Positive Rate": fp / (fp + tn) if fp + tn else 0.0,
        "False Negative Rate": fn / (fn + tp) if fn + tp else 0.0,
        "Predicted Positive Rate": float(np.mean(y_pred == 1)),
    }

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)
    for metric, value in metrics.items():
        if metric != "Model":
            print(f"{metric:22s}: {value:.4f}")
    print("\nConfusion Matrix (rows=true labels [0,1], columns=predicted [0,1]):")
    print(matrix)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=[0, 1], zero_division=0))
    return metrics


def positive_probability(estimator, features, positive_label=1):
    """Return P(positive_label), independent of estimator class ordering."""
    classes = list(estimator.classes_)
    if positive_label not in classes:
        raise ValueError(f"Positive class {positive_label!r} is absent from model.classes_.")
    return np.asarray(estimator.predict_proba(features))[:, classes.index(positive_label)]


class PriorDonationRule:
    """Transparent technical baseline: prior gift present -> positive score."""
    classes_ = np.asarray([0, 1])

    def predict_proba(self, frame):
        donated = frame["previous_donations"].fillna(0).to_numpy() > 0
        probability = np.where(donated, 0.75, 0.25)
        return np.column_stack([1 - probability, probability])

    def predict(self, frame):
        return (self.predict_proba(frame)[:, 1] >= 0.5).astype(int)


def engagement_weight_sensitivity(frame, delta=0.05):
    """Measure ranking sensitivity without changing documented business weights."""
    columns = {"events": "event_engagement", "email_open_rate": "email_open_rate",
               "newsletter": "newsletter_engagement", "volunteer": "volunteer_engagement",
               "interaction_recency": "interaction_recency"}
    weights = {"events": 0.30, "email_open_rate": 0.30, "newsletter": 0.15,
               "volunteer": 0.15, "interaction_recency": 0.10}
    values = pd.DataFrame({key: pd.to_numeric(frame[col], errors="coerce").fillna(pd.to_numeric(frame[col], errors="coerce").median()) for key, col in columns.items()})
    base = values.mul(pd.Series(weights)).sum(axis=1)
    base_top = set(base.nlargest(max(1, int(np.ceil(len(base) * 0.10)))).index)
    results = {}
    for key, old_weight in weights.items():
        other_total = 1 - old_weight
        for direction in (-1, 1):
            new_weight = float(np.clip(old_weight + direction * delta, 0, 1))
            changed = dict(weights)
            changed[key] = new_weight
            scale = (1 - new_weight) / other_total
            for other in weights:
                if other != key:
                    changed[other] = weights[other] * scale
            candidate = values.mul(pd.Series(changed)).sum(axis=1)
            candidate_top = set(candidate.nlargest(max(1, int(np.ceil(len(candidate) * 0.10)))).index)
            name = f"{key}_{'plus' if direction > 0 else 'minus'}_{delta:.2f}"
            results[name] = {"spearman_rank_correlation": float(base.corr(candidate, method="spearman")),
                             "top_decile_overlap": len(base_top & candidate_top) / len(base_top)}
    return {"evidence_type": "synthetic development split only", "weights_sum": sum(weights.values()), "perturbation": delta, "results": results}


# ---------------------------------------------------------------
# STAGE 4 - CORE EXECUTION
def execute(state, processed_data, config):
    """
    Evaluates all trained models, aggregates results, and prepares sample
    predictions for the output stage.
    """
    X_test = processed_data["X_test"]
    X_train = processed_data["X_train"]
    y_test = processed_data["y_test"]

    results = []
    results.append(evaluate_model(state["logistic_model"], X_test, y_test, "Logistic Regression"))
    results.append(evaluate_model(state["rf_model"], X_test, y_test, "Random Forest"))
    results.append(evaluate_model(state["xgb_model"], X_test, y_test, "XGBoost"))
    results.append(evaluate_model(state["cat_model"], X_test, y_test, "CatBoost"))

    prior = DummyClassifier(strategy="prior").fit(np.zeros((len(processed_data["y_train"]), 1)), processed_data["y_train"])
    results.append(evaluate_model(prior, np.zeros((len(y_test), 1)), y_test, "Prevalence-only baseline"))
    history = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", LogisticRegression(max_iter=1000, random_state=42))])
    history.fit(X_train[["previous_donations"]], processed_data["y_train"])
    results.append(evaluate_model(history, X_test[["previous_donations"]], y_test, "Prior-donation-only Logistic Regression"))
    results.append(evaluate_model(PriorDonationRule(), X_test[["previous_donations"]], y_test, "Transparent prior-donation rule"))

    results_df = pd.DataFrame(results).sort_values(
        by=["Balanced Accuracy", "PR-AUC"], ascending=False
    ).reset_index(drop=True)
    print("\nSynthetic-only model/baseline comparison (sorted by balanced accuracy, then PR-AUC):")
    print(results_df)
    sensitivity = engagement_weight_sensitivity(X_test)
    print("Engagement weight sensitivity (synthetic only):", sensitivity)

    # Sample inference using the selected model
    sample_alumni_data = X_test.iloc[:5]
    sample_probabilities = positive_probability(state["selected_model"], sample_alumni_data)

    exec_output = {
        "results_df": results_df,
        "engagement_sensitivity": sensitivity,
        "sample_alumni_data": sample_alumni_data,
        "sample_probabilities": sample_probabilities,
    }
    return exec_output


# ---------------------------------------------------------------
# STAGE 5 - VALIDATION / EVALUATION
def evaluate(state, results, processed_data, config):
    """
    No additional evaluation beyond what is performed in ``execute``.
    """
    return {"status": "measured_synthetic_development_only",
            "metrics": results["results_df"].to_dict(orient="records"),
            "engagement_weight_sensitivity": results["engagement_sensitivity"],
            "calibration": "not fitted; no independent institutional outcome data",
            "temporal_or_entity_holdout": "not available in synthetic dataset"}


# ---------------------------------------------------------------
# STAGE 6 - OUTPUT / PERSISTENCE
def generate_output(state, results, evaluation, config):
    """
    Saves the selected model pipeline to disk and prints a short inference
    example. All console output mirrors the original notebook.
    """
    model_path = Path(config["out"]).expanduser().resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(state["selected_model"], model_path)
    artifact_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    dataset_path = Path(config["data"]).expanduser().resolve()
    dataset_bytes = dataset_path.read_bytes()
    dataset_hash = hashlib.sha256(dataset_bytes).hexdigest()
    training_data = pd.read_csv(dataset_path)
    run_manifest = {
        "model_version": "1.0.0-synthetic-development", "dataset_file": dataset_path.name,
        "dataset_source": "synthetic development data; not observed institutional outcomes",
        "dataset_rows": int(len(training_data)),
        "dataset_generated_file_timestamp_utc": datetime.fromtimestamp(dataset_path.stat().st_mtime, timezone.utc).isoformat(),
        "target_positive_rate": float(training_data["donated_next_12_months"].mean()),
        "missing_value_rates": {name: float(value) for name, value in training_data.isna().mean().to_dict().items()},
        "dataset_sha256": dataset_hash, "model_sha256": artifact_hash,
        "python_version": platform.python_version(), "training_algorithm": "LogisticRegression",
        "hyperparameters": {"max_iter": 1000, "random_state": 42},
        "candidate_hyperparameters": {
            "LogisticRegression": {"max_iter": 1000, "random_state": 42},
            "RandomForest": {"n_estimators": 200, "random_state": 42, "class_weight": "balanced"},
            "XGBoost": {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05, "random_state": 42},
            "CatBoost": {"iterations": 300, "depth": 6, "learning_rate": 0.05, "random_seed": 42},
        },
        "random_seed": 42, "decision_threshold": 0.5, "score_category_thresholds": {"medium": 50, "high": 80},
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reference_date": str(config["reference_date"]),
        "split": "random stratified 80/20; synthetic development only; not prospective validation",
        "split_seed": 42,
        "calibration": "not fitted; independent outcomes unavailable",
        "feature_configuration": {"engagement_weights": {"events": 0.30, "email_open_rate": 0.30, "newsletter": 0.15, "volunteer": 0.15, "interaction_recency": 0.10}, "positive_label": 1},
        "evaluation_type": evaluation.get("status"), "evaluation_metrics": evaluation.get("metrics", []),
        "library_versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "xgboost", "catboost", "fastapi")},
        "dependency_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    }
    try:
        run_manifest["source_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        run_manifest["source_worktree_state"] = "modified; deployment must identify the reviewed source tree"
    except (OSError, subprocess.CalledProcessError):
        run_manifest["source_commit"] = "unavailable"
    model_path.with_suffix(model_path.suffix + ".run.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
    tracked = ["pyproject.toml", "app.py", "model/alumni-donor-propensity-forecaster-train.py", "model/alumni-donor-propensity-forecaster-test.py", "model/Alumni-Donor-Propensity-Forecaster-model_pipeline.pkl", "model/Alumni-Donor-Propensity-Forecaster-model_pipeline.pkl.run.json", "README.md", "uv.lock", "data/alumni-donor-propensity-forecaster-synthetic-dataset-generator.py", "data/Alumni-Donor-Propensity-Forecaster-synthetic-dataset.csv"]
    checksum_lines = [f"{hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}  ./{name}" for name in tracked]
    (ROOT / "sha256-checksums.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    print("Model pipeline saved successfully!")
    print("File saved at:", model_path)

    file_exists = model_path.exists()
    print(f"File exists: {file_exists}")
    if file_exists:
        file_size_bytes = model_path.stat().st_size
        file_size_kb = round(file_size_bytes / 1024, 2)
        print(f"File size: {file_size_kb} KB")
    else:
        print("File not found.")

    # ----------------------------------------------------------------
    # Inference example (original Cell 32)
    print("--- Synthetic Development Score Example ---")
    sample_alumni_data = results["sample_alumni_data"]
    sample_probabilities = results["sample_probabilities"]

    print("\nSample uncalibrated synthetic-model scores (not real-world donation probabilities):")
    for i, probability in enumerate(sample_probabilities):
        propensity_score = round(float(probability) * 100, 2)
        if propensity_score >= 80:
            category, interpretation = "High", "Unvalidated high score band"
        elif propensity_score >= 50:
            category, interpretation = "Medium", "Unvalidated medium score band"
        else:
            category, interpretation = "Low", "Unvalidated low score band"
        print(f"Alumni {i + 1}: {propensity_score}% (Category: {category} - {interpretation})")

    print("\nImportant: synthetic-only uncalibrated output; not a validated donor likelihood.")
    # ----------------------------------------------------------------
    # Cell 38 – download (colab specific) – removed for local execution
    # from google.colab import files  # removed
    # files.download(model_path)      # removed

    return {"model_path": model_path, "evaluation": evaluation}


# ---------------------------------------------------------------
# STAGE 7 - ORCHESTRATION
def main():
    config = parse_arguments()
    raw_data = load_data(config)
    processed_data = preprocess_data(raw_data, config)
    state = initialize(config, processed_data)
    results = execute(state, processed_data, config)
    evaluation = evaluate(state, results, processed_data, config)
    output = generate_output(state, results, evaluation, config)
    return output


if __name__ == "__main__":
    main()
