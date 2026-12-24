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
import hmac
import importlib.metadata
import json
import platform
import os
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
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
MIN_AGE = int(os.environ.get("MIN_AGE", "18"))
MAX_AGE = int(os.environ.get("MAX_AGE", "100"))
MIN_GRADUATION_YEAR = int(os.environ.get("MIN_GRADUATION_YEAR", "1980"))
DEFAULT_ENGAGEMENT_WEIGHTS = {"events": 0.30, "email_open_rate": 0.30, "newsletter": 0.15, "volunteer": 0.15, "interaction_recency": 0.10}


def configured_engagement_weights():
    raw = os.environ.get("ENGAGEMENT_WEIGHTS_JSON")
    weights = json.loads(raw) if raw else DEFAULT_ENGAGEMENT_WEIGHTS.copy()
    if set(weights) != set(DEFAULT_ENGAGEMENT_WEIGHTS) or any(not np.isfinite(float(value)) or float(value) < 0 for value in weights.values()) or not np.isclose(sum(float(value) for value in weights.values()), 1.0):
        raise ValueError("ENGAGEMENT_WEIGHTS_JSON must define the five documented weights, all nonnegative and summing to 1")
    return {name: float(value) for name, value in weights.items()}


def configured_event_mapping():
    raw = os.environ.get("DONATION_EVENT_MAPPING_JSON")
    mapping = json.loads(raw) if raw else {
        "completed_statuses": ["completed", "settled"],
        "refund_statuses": ["refund", "refunded", "reversal"],
        "excluded_statuses": ["pledged", "cancelled", "canceled", "pending"],
        "eligible_gift_types": ["gift", "recurring_installment"],
        "excluded_types": ["pledge"],
        "refund_types": ["refund", "reversal"],
    }
    required = {"completed_statuses", "refund_statuses", "excluded_statuses", "eligible_gift_types", "excluded_types", "refund_types"}
    if not isinstance(mapping, dict) or set(mapping) != required or any(not isinstance(v, (list, set, tuple)) or not v for v in mapping.values()):
        raise ValueError("DONATION_EVENT_MAPPING_JSON must define all six nonempty event/status lists")
    return mapping


def reconcile_donation_transactions(transactions, cutoff_date, event_mapping=None):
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
    event_mapping = event_mapping or configured_event_mapping()
    event_mapping = {name: {str(value).casefold() for value in values} for name, values in event_mapping.items()}
    known_statuses = event_mapping["completed_statuses"] | event_mapping["refund_statuses"] | event_mapping["excluded_statuses"]
    known_types = event_mapping["eligible_gift_types"] | event_mapping["excluded_types"] | event_mapping["refund_types"]
    observed_statuses = set(rows["status"].astype(str).str.casefold())
    observed_types = set(rows["transaction_type"].astype(str).str.casefold())
    if observed_statuses - known_statuses or observed_types - known_types:
        raise ValueError("Unmapped transaction status or type; configure the institutional event mapping")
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
    duplicate_ids = rows.loc[rows.duplicated("_identity", keep="first"), "_identity"].astype(str).tolist()
    rows = rows.drop_duplicates("_identity", keep="first")
    refunds = rows[rows["status"].astype(str).str.casefold().isin(event_mapping["refund_statuses"])]
    gifts = rows[rows["status"].astype(str).str.casefold().isin(event_mapping["completed_statuses"]) & rows["transaction_type"].astype(str).str.casefold().isin(event_mapping["eligible_gift_types"])]
    refund_by_original = refunds.groupby("original_transaction_id")["amount"].sum().to_dict() if "original_transaction_id" in refunds else {}
    net_rows = []
    fully_refunded = []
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
        else:
            fully_refunded.append({"transaction_id": original, "reason": "refunds fully offset completed gift"})
    excluded_rows = [{"transaction_id": row["transaction_id"], "reason": f"excluded status/type: {row['status']}/{row['transaction_type']}"} for row in rows.loc[~rows.index.isin(gifts.index) & ~rows.index.isin(refunds.index)].to_dict("records")]
    audit = {"duplicate_canonical_ids_removed": duplicate_ids,
             "excluded_rows": excluded_rows,
             "refund_rows": [{"transaction_id": row["transaction_id"], "reason": "refund/reversal applied to original gift"} for row in refunds.to_dict("records")],
             "fully_refunded_gifts": fully_refunded,
             "ambiguous_conflicts": "none; conflicting canonical records raise ValueError"}
    if not net_rows:
        result = pd.DataFrame(columns=["alumni_id", "previous_donations", "total_donation_amount", "donation_frequency"])
        result.attrs["reconciliation_audit"] = audit
        return result
    result = pd.DataFrame(net_rows).groupby("alumni_id", as_index=False).agg(
        previous_donations=("net_amount", "size"),
        total_donation_amount=("net_amount", "sum"),
        donation_frequency=("net_amount", "size"),
    )
    result.attrs["reconciliation_audit"] = audit
    return result


def build_12_month_outcomes(alumni_ids, transactions, prediction_cutoff, data_through_date, event_mapping=None):
    """Build labels only for fully observed 12-month post-cutoff windows.

    The function uses the canonical ledger adapter contract above. A record is
    excluded (target NA/status incomplete) unless the source extract covers the
    complete future window. Prediction-time features must be built separately
    from transactions on or before ``prediction_cutoff``.
    """
    cutoff = pd.Timestamp(prediction_cutoff).date()
    window_end = (pd.Timestamp(cutoff) + pd.DateOffset(years=1)).date()
    observed_through = pd.Timestamp(data_through_date).date()
    ids = pd.Series(list(alumni_ids), name="alumni_id")
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("alumni_ids must be present and unique")
    if observed_through < window_end:
        return pd.DataFrame({"alumni_id": ids, "donated_next_12_months": pd.Series([pd.NA] * len(ids), dtype="Int64"), "outcome_status": "incomplete_window"})
    tx = transactions.copy()
    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"], errors="raise").dt.date
    in_window = tx[(tx["transaction_date"] > cutoff) & (tx["transaction_date"] <= window_end)]
    gifts = reconcile_donation_transactions(in_window, window_end, event_mapping=event_mapping)
    donating = set(gifts.loc[gifts["previous_donations"] > 0, "alumni_id"])
    return pd.DataFrame({"alumni_id": ids, "donated_next_12_months": [int(a in donating) for a in ids], "outcome_status": "complete_12_month_window"})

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
    parser.add_argument("--data-source", choices=("synthetic", "institutional"), default="synthetic")
    parser.add_argument("--source-system")
    parser.add_argument("--extraction-timestamp", help="Timezone-aware ISO-8601 timestamp required for institutional input")
    parser.add_argument("--schema-version", default="canonical-v1")
    parser.add_argument("--top-k", type=int, default=0, help="Optional top-K validation shortlist")
    parser.add_argument("--top-n-percent", type=float, default=0.0, help="Optional top-N percent validation shortlist")
    args = parser.parse_args()
    if args.top_k < 0 or not 0 <= args.top_n_percent <= 100 or (args.top_k and args.top_n_percent):
        parser.error("choose one nonnegative --top-k or --top-n-percent in [0, 100]")
    return vars(args)


# ---------------------------------------------------------------
# STAGE 1 - INPUT
def load_data(config):
    """
    Loads the synthetic alumni donor dataset from a local CSV file.
    Performs column validation and prints basic dataset information.
    """
    file_name = Path(config["data"]).expanduser().resolve()
    source = config.get("data_source", "synthetic")
    if source == "institutional":
        if not config.get("source_system") or not config.get("extraction_timestamp"):
            raise ValueError("Institutional input requires --source-system and timezone-aware --extraction-timestamp")
        try:
            extracted = datetime.fromisoformat(config["extraction_timestamp"].replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            raise ValueError("Institutional extraction timestamp must be ISO-8601") from exc
        if extracted.tzinfo is None or extracted.utcoffset() is None:
            raise ValueError("Institutional extraction timestamp must include a timezone")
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
    institutional_columns = {"prediction_cutoff", "features_observed_through", "outcome_window_end", "outcome_status"}
    if source == "institutional":
        required_columns |= institutional_columns | {"donation_history_status"}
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
    if source == "institutional":
        cutoffs = pd.to_datetime(data["prediction_cutoff"], errors="raise").dt.date
        features_through = pd.to_datetime(data["features_observed_through"], errors="raise").dt.date
        outcome_ends = pd.to_datetime(data["outcome_window_end"], errors="raise").dt.date
        expected_ends = [(pd.Timestamp(cutoff) + pd.DateOffset(years=1)).date() for cutoff in cutoffs]
        if (features_through > cutoffs).any():
            raise ValueError("Institutional feature snapshots must not extend beyond prediction_cutoff")
        if list(outcome_ends) != expected_ends or not data["outcome_status"].eq("complete_12_month_window").all():
            raise ValueError("Institutional labels require complete, exact 12-month outcome windows")
        data["prediction_cutoff"] = cutoffs
        data["features_observed_through"] = features_through
        data["outcome_window_end"] = outcome_ends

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
    if data["graduation_year"].isna().any() or (data["graduation_year"] < MIN_GRADUATION_YEAR).any() or (data["graduation_year"] > reference_date.year).any():
        raise ValueError("graduation_year is missing or after the prediction reference year")
    if data["age"].isna().any() or (~data["age"].between(MIN_AGE, MAX_AGE)).any():
        raise ValueError(f"age must be present and between {MIN_AGE} and {MAX_AGE}")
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
    if "prediction_cutoff" in frame:
        row_reference_year = pd.to_datetime(frame["prediction_cutoff"], errors="raise").dt.year
        frame["years_since_graduation"] = row_reference_year - frame["graduation_year"]
    else:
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
    weights = configured_engagement_weights()
    frame["engagement_score"] = (weights["events"] * frame["event_engagement"]
        + weights["email_open_rate"] * frame["email_open_rate"]
        + weights["newsletter"] * frame["newsletter_engagement"]
        + weights["volunteer"] * frame["volunteer_engagement"]
        + weights["interaction_recency"] * frame["interaction_recency"]) * 100
    return frame


def temporal_entity_split(data):
    """Non-overlapping chronological windows and alumnus cohorts; fails if periods are insufficient."""
    if not {"alumni_id", "prediction_cutoff"}.issubset(data.columns):
        raise ValueError("Temporal/entity evaluation requires alumni_id and prediction_cutoff")
    cutoffs = pd.to_datetime(data["prediction_cutoff"], errors="raise").dt.date
    periods = sorted(set(cutoffs))
    if len(periods) < 3:
        raise ValueError("Temporal evaluation requires at least three distinct prediction cutoffs")
    boundary_1 = periods[max(0, int(np.floor(len(periods) * 0.60)) - 1)]
    boundary_2 = periods[max(1, int(np.floor(len(periods) * 0.80)) - 1)]
    if boundary_1 >= boundary_2:
        raise ValueError("Temporal evaluation could not form three non-overlapping periods")
    ids = sorted(data["alumni_id"].astype(str).unique(), key=lambda value: hashlib.sha256(value.encode()).hexdigest())
    if len(ids) < 10:
        raise ValueError("Entity-separated evaluation requires at least ten distinct alumni")
    first = max(1, int(len(ids) * 0.60))
    second = max(first + 1, int(len(ids) * 0.80))
    train_ids, validation_ids, test_ids = set(ids[:first]), set(ids[first:second]), set(ids[second:])
    id_values = data["alumni_id"].astype(str)
    train_mask = id_values.isin(train_ids) & (cutoffs <= boundary_1)
    validation_mask = id_values.isin(validation_ids) & (cutoffs > boundary_1) & (cutoffs <= boundary_2)
    test_mask = id_values.isin(test_ids) & (cutoffs > boundary_2)
    indices = [np.flatnonzero(mask.to_numpy()) for mask in (train_mask, validation_mask, test_mask)]
    if any(len(index) == 0 for index in indices):
        raise ValueError("Temporal/entity split produced an empty partition; more representative periods and alumni are required")
    id_sets = [set(id_values.iloc[index]) for index in indices]
    if any(id_sets[i] & id_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise AssertionError("Alumni entity crossed temporal evaluation partitions")
    date_ranges = [(min(cutoffs.iloc[idx]), max(cutoffs.iloc[idx])) for idx in indices]
    if not (date_ranges[0][1] < date_ranges[1][0] <= date_ranges[1][1] < date_ranges[2][0]):
        raise AssertionError("Temporal evaluation partitions overlap in time")
    return (*indices, {"type": "chronological_and_entity_separated", "cutoff_ranges": [[str(a), str(b)] for a, b in date_ranges], "entity_counts": [len(group) for group in id_sets]})


def preprocess_data(raw_data, config):
    """
    Performs feature engineering, splits data, and builds the preprocessing pipeline.
    Returns a dictionary with all artifacts needed by later stages.
    """
    # Feature engineering
    data = engineer_features(raw_data, reference_year=config["reference_date"].year)

    # Separate features and target
    X = data.drop(columns=["alumni_id", "donated_next_12_months", "prediction_cutoff", "features_observed_through", "outcome_window_end", "outcome_status"], errors="ignore")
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

    if {"prediction_cutoff", "alumni_id"}.issubset(data.columns):
        train_idx, validation_idx, test_idx, split_metadata = temporal_entity_split(data)
        X_train, X_validation, X_test = X.iloc[train_idx], X.iloc[validation_idx], X.iloc[test_idx]
        y_train, y_validation, y_test = y.iloc[train_idx], y.iloc[validation_idx], y.iloc[test_idx]
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
        X_validation, y_validation = None, None
        split_metadata = {"type": "random_stratified_synthetic_development", "seed": 42}
    print("Training samples:", X_train.shape[0])
    print("Validation samples:", "internal training-only split for diagnostics" if X_validation is None else X_validation.shape[0])
    print("Testing samples:", X_test.shape[0])
    print("Evaluation evidence: synthetic development data only; not real-world validation." if config.get("data_source", "synthetic") == "synthetic" else "Evaluation evidence: institutional development split; temporal approval is not established.")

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
        "X_validation": X_validation,
        "y_train": y_train,
        "y_validation": y_validation,
        "y_test": y_test,
        "split_metadata": split_metadata,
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
        "X_train": X_train,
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
        "Brier score": brier_score_loss(y_test, y_prob),
        "Log loss": log_loss(y_test, y_prob, labels=[0, 1]),
        "False Positive Rate": fp / (fp + tn) if fp + tn else 0.0,
        "False Negative Rate": fn / (fn + tp) if fn + tp else 0.0,
        "Predicted Positive Rate": float(np.mean(y_pred == 1)),
    }
    for pct, values in top_k_metrics(y_test, y_prob).items():
        metrics[f"Precision@{pct}"] = values["precision_at_k"]
        metrics[f"Recall@{pct}"] = values["recall_at_k"]
        metrics[f"Lift@{pct}"] = values["lift_at_k"]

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


def top_k_metrics(y_true, probabilities, fractions=(0.05, 0.10, 0.20)):
    truth = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    prevalence = float(np.mean(truth))
    results = {}
    for fraction in fractions:
        k = max(1, int(np.ceil(len(truth) * fraction)))
        top_idx = np.argsort(probabilities)[-k:]
        hits = int(truth[top_idx].sum())
        pct = int(fraction * 100)
        precision = hits / k
        results[f"{pct}%"] = {"k": k, "precision_at_k": precision,
                              "recall_at_k": hits / int(np.sum(truth)) if np.sum(truth) else 0.0,
                              "lift_at_k": precision / prevalence if prevalence else 0.0}
    return results


def configured_operating_point(y_true, probabilities, top_k=0, top_n_percent=0.0):
    truth, probs = np.asarray(y_true), np.asarray(probabilities)
    count = min(len(truth), top_k if top_k else int(np.ceil(len(truth) * top_n_percent / 100)))
    if count <= 0:
        return {"status": "not_configured"}
    chosen = np.argsort(probs)[-count:]
    hits = int(truth[chosen].sum())
    positives = int(truth.sum())
    precision = hits / count
    return {"status": "validation_only; no threshold or outreach authorization", "k": count,
            "precision_at_k": precision, "recall_at_k": hits / positives if positives else 0.0,
            "lift_at_k": precision / float(truth.mean()) if truth.mean() else 0.0}


def bootstrap_metric_intervals(y_true, probabilities, n_bootstrap=500, seed=42):
    truth, probs = np.asarray(y_true), np.asarray(probabilities)
    rng = np.random.default_rng(seed)
    samples = {"roc_auc": [], "pr_auc": [], **{f"recall_at_{pct}%": [] for pct in (5, 10, 20)}, **{f"lift_at_{pct}%": [] for pct in (5, 10, 20)}}
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(truth), len(truth))
        sampled = truth[indices]
        if len(np.unique(sampled)) < 2:
            continue
        sampled_probs = probs[indices]
        samples["roc_auc"].append(roc_auc_score(sampled, sampled_probs))
        samples["pr_auc"].append(average_precision_score(sampled, sampled_probs))
        ranking = top_k_metrics(sampled, sampled_probs)
        for pct in (5, 10, 20):
            samples[f"recall_at_{pct}%"].append(ranking[f"{pct}%"]["recall_at_k"])
            samples[f"lift_at_{pct}%"].append(ranking[f"{pct}%"]["lift_at_k"])
    return {metric: {"lower_95": float(np.percentile(values, 2.5)), "upper_95": float(np.percentile(values, 97.5)), "valid_bootstrap_samples": len(values)} for metric, values in samples.items() if values}


def repeated_seed_stability(X_train, y_train, preprocessor, seeds=(13, 23, 43, 53, 73)):
    results = []
    for seed in seeds:
        X_fit, X_valid, y_fit, y_valid = train_test_split(X_train, y_train, test_size=0.25, random_state=seed, stratify=y_train)
        candidate = Pipeline([("preprocessor", clone(preprocessor)), ("model", LogisticRegression(max_iter=1000, random_state=seed))])
        candidate.fit(X_fit, y_fit)
        probabilities = positive_probability(candidate, X_valid)
        ranked = top_k_metrics(y_valid, probabilities)
        results.append({"seed": seed, "roc_auc": float(roc_auc_score(y_valid, probabilities)), "pr_auc": float(average_precision_score(y_valid, probabilities)), "recall_at_10%": ranked["10%"]["recall_at_k"], "lift_at_10%": ranked["10%"]["lift_at_k"]})
    summary = {metric: {"mean": float(np.mean([row[metric] for row in results])), "std": float(np.std([row[metric] for row in results], ddof=1))} for metric in ("roc_auc", "pr_auc", "recall_at_10%", "lift_at_10%")}
    return {"evidence_type": "synthetic development split stability; internal only", "seed_results": results, "summary": summary}


def subgroup_fairness_metrics(y_true, probabilities, groups, threshold=0.5, minimum_group_size=50, approved=False):
    """Evaluate explicitly supplied groups only after caller confirms approval; small groups are suppressed."""
    if not approved:
        raise PermissionError("Subgroup evaluation requires approved group data and methodology")
    frame = pd.DataFrame({"target": np.asarray(y_true), "probability": np.asarray(probabilities), "group": pd.Series(groups).reset_index(drop=True)})
    output, suppressed = {}, []
    for name, subset in frame.groupby("group", dropna=False):
        if len(subset) < minimum_group_size:
            suppressed.append({"group": str(name), "count": int(len(subset)), "reason": "below minimum group size"})
            continue
        predicted = (subset["probability"].to_numpy() >= threshold).astype(int)
        target = subset["target"].to_numpy()
        output[str(name)] = {"n": len(subset), "selection_rate": float(np.mean(predicted)),
                             "recall": float(recall_score(target, predicted, zero_division=0)),
                             "precision": float(precision_score(target, predicted, zero_division=0)),
                             "brier_score": float(brier_score_loss(target, subset["probability"]))}
    return {"approved_data_claim": bool(approved), "threshold": threshold, "minimum_group_size": minimum_group_size, "groups": output, "suppressed_groups": suppressed}


class PriorDonationRule:
    """Transparent technical baseline: prior gift present -> positive score."""
    classes_ = np.asarray([0, 1])

    def predict_proba(self, frame):
        donated = frame["previous_donations"].fillna(0).to_numpy() > 0
        probability = np.where(donated, 0.75, 0.25)
        return np.column_stack([1 - probability, probability])

    def predict(self, frame):
        return (self.predict_proba(frame)[:, 1] >= 0.5).astype(int)


class UniformRandomBaseline:
    """Deterministic random ranking baseline for reproducible comparison."""
    classes_ = np.asarray([0, 1])

    def __init__(self, seed=42):
        self.seed = seed

    def predict_proba(self, frame):
        positive = np.random.default_rng(self.seed).random(len(frame))
        return np.column_stack([1 - positive, positive])

    def predict(self, frame):
        return (self.predict_proba(frame)[:, 1] >= 0.5).astype(int)


def low_recall_validation_analysis(X_train, y_train, preprocessor, evidence_type="synthetic development data", top_k=0, top_n_percent=0.0):
    """Diagnose recall/class-weight trade-offs on a validation split only.

    This analysis never uses ``X_test`` and does not select a production threshold.
    The default threshold remains 0.5 until stakeholders define acceptable utility.
    """
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train, y_train, test_size=0.25, random_state=43, stratify=y_train)
    rows = []
    models = {}
    for label, class_weight in (("LogisticRegression", None), ("LogisticRegression_class_weight_balanced", "balanced")):
        candidate = Pipeline([("preprocessor", clone(preprocessor)),
                              ("model", LogisticRegression(max_iter=1000, random_state=42, class_weight=class_weight))])
        candidate.fit(X_fit, y_fit)
        probabilities = positive_probability(candidate, X_validation)
        reliability_frame = pd.DataFrame({"probability": probabilities, "observed": np.asarray(y_validation)})
        reliability_frame["probability_bin"] = pd.cut(reliability_frame["probability"], bins=np.linspace(0, 1, 11), include_lowest=True)
        reliability_table = reliability_frame.groupby("probability_bin", observed=False).agg(records=("observed", "size"), mean_predicted=("probability", "mean"), observed_rate=("observed", "mean")).fillna(0).reset_index().astype({"probability_bin": str}).to_dict("records")
        models[label] = {"roc_auc": float(roc_auc_score(y_validation, probabilities)),
                         "pr_auc": float(average_precision_score(y_validation, probabilities)),
                         "brier_score_synthetic_only": float(brier_score_loss(y_validation, probabilities)),
                         "reliability_table_validation_only": reliability_table,
                         "top_k_metrics": top_k_metrics(y_validation, probabilities),
                         "configured_operating_point": configured_operating_point(y_validation, probabilities, top_k, top_n_percent),
                         "thresholds": []}
        for threshold in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60):
            predicted = (probabilities >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_validation, predicted, labels=[0, 1]).ravel()
            models[label]["thresholds"].append({"threshold": threshold,
                "precision": float(precision_score(y_validation, predicted, zero_division=0)),
                "recall": float(recall_score(y_validation, predicted, zero_division=0)),
                "f1": float(f1_score(y_validation, predicted, zero_division=0)),
                "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
                "predicted_positive_rate": float(np.mean(predicted == 1))})
    return {"evidence_type": f"{evidence_type} validation split inside training data; not independent evidence",
            "validation_fraction_of_training_data": 0.25, "validation_seed": 43,
            "threshold_selection": "not selected; default remains 0.5 pending approved operational precision/recall criteria",
            "models": models}


def calibration_diagnostic(X_train, y_train, preprocessor, evidence_type="synthetic development data"):
    """Fit Platt scaling on one training-only partition and evaluate on another."""
    X_fit, X_remainder, y_fit, y_remainder = train_test_split(X_train, y_train, test_size=0.40, random_state=47, stratify=y_train)
    X_cal, X_eval, y_cal, y_eval = train_test_split(X_remainder, y_remainder, test_size=0.50, random_state=48, stratify=y_remainder)
    base = Pipeline([("preprocessor", clone(preprocessor)), ("model", LogisticRegression(max_iter=1000, random_state=42))])
    base.fit(X_fit, y_fit)
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid").fit(X_cal, y_cal)
    p_before = positive_probability(base, X_eval)
    p_after = positive_probability(calibrated, X_eval)
    def reliability(probabilities):
        frame = pd.DataFrame({"probability": probabilities, "observed": np.asarray(y_eval)})
        frame["bin"] = pd.cut(frame["probability"], bins=np.linspace(0, 1, 11), include_lowest=True)
        return frame.groupby("bin", observed=False).agg(records=("observed", "size"), mean_predicted=("probability", "mean"), observed_rate=("observed", "mean")).fillna(0).reset_index().astype({"bin": str}).to_dict("records")
    return {"method": "Platt/sigmoid", "evidence_type": evidence_type,
            "fit_fraction_of_training": 0.60, "calibration_fraction_of_training": 0.20,
            "evaluation_fraction_of_training": 0.20, "final_test_used": False,
            "brier_before": float(brier_score_loss(y_eval, p_before)),
            "brier_after": float(brier_score_loss(y_eval, p_after)),
            "reliability_before": reliability(p_before), "reliability_after": reliability(p_after),
            "applied_to_saved_model": False}


def engagement_weight_sensitivity(frame, delta=0.05, evidence_type="synthetic development data"):
    """Measure ranking sensitivity without changing documented business weights."""
    columns = {"events": "event_engagement", "email_open_rate": "email_open_rate",
               "newsletter": "newsletter_engagement", "volunteer": "volunteer_engagement",
               "interaction_recency": "interaction_recency"}
    weights = configured_engagement_weights()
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
    return {"evidence_type": evidence_type, "weights_sum": sum(weights.values()), "perturbation": delta, "results": results}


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
    random_baseline = UniformRandomBaseline(seed=42)
    results.append(evaluate_model(random_baseline, X_test, y_test, "Uniform random baseline"))
    history = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", LogisticRegression(max_iter=1000, random_state=42))])
    history.fit(X_train[["previous_donations"]], processed_data["y_train"])
    results.append(evaluate_model(history, X_test[["previous_donations"]], y_test, "Prior-donation-only Logistic Regression"))
    recency_frequency = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("model", LogisticRegression(max_iter=1000, random_state=42))])
    rf_features = ["previous_donations", "donation_frequency", "days_since_last_donation"]
    recency_frequency.fit(X_train[rf_features], processed_data["y_train"])
    results.append(evaluate_model(recency_frequency, X_test[rf_features], y_test, "Recency-frequency Logistic Regression"))
    results.append(evaluate_model(PriorDonationRule(), X_test[["previous_donations"]], y_test, "Transparent prior-donation rule"))

    results_df = pd.DataFrame(results).sort_values(
        by=["Balanced Accuracy", "PR-AUC"], ascending=False
    ).reset_index(drop=True)
    print("\nDevelopment model/baseline comparison (sorted by balanced accuracy, then PR-AUC):")
    print(results_df.to_string(index=False))
    evidence_type = "synthetic development data" if config.get("data_source", "synthetic") == "synthetic" else "institutional development data"
    sensitivity = engagement_weight_sensitivity(X_test, evidence_type=evidence_type)
    print("Engagement weight sensitivity:", sensitivity)
    recall_analysis = low_recall_validation_analysis(processed_data["X_train"], processed_data["y_train"], processed_data["preprocessor"], evidence_type=evidence_type, top_k=config.get("top_k", 0), top_n_percent=config.get("top_n_percent", 0.0))
    print("Low-recall validation analysis (development-only; no threshold selected):", recall_analysis)
    calibration = calibration_diagnostic(processed_data["X_train"], processed_data["y_train"], processed_data["preprocessor"], evidence_type=evidence_type)
    print("Training-only calibration diagnostic (not applied to saved model):", calibration)
    stability = repeated_seed_stability(processed_data["X_train"], processed_data["y_train"], processed_data["preprocessor"])
    validation_ranking = top_k_metrics(processed_data["y_validation"], positive_probability(state["selected_model"], processed_data["X_validation"])) if processed_data["X_validation"] is not None else None
    configured_ranking = recall_analysis["models"]["LogisticRegression"]["configured_operating_point"]

    # Sample inference using the selected model
    sample_alumni_data = X_test.iloc[:5]
    sample_probabilities = positive_probability(state["selected_model"], sample_alumni_data)

    exec_output = {
        "results_df": results_df,
        "engagement_sensitivity": sensitivity,
        "low_recall_analysis": recall_analysis,
        "calibration_diagnostic": calibration,
        "repeated_seed_stability": stability,
        "temporal_validation_ranking": validation_ranking,
        "configured_validation_operating_point": configured_ranking,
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
    final_probabilities = positive_probability(state["selected_model"], processed_data["X_test"])
    return {"status": "measured_synthetic_development_only" if config.get("data_source", "synthetic") == "synthetic" else "measured_institutional_temporal_entity_split_unapproved",
            "metrics": results["results_df"].to_dict(orient="records"),
            "engagement_weight_sensitivity": results["engagement_sensitivity"],
            "low_recall_validation_analysis": results["low_recall_analysis"],
            "calibration_diagnostic": results["calibration_diagnostic"],
            "bootstrap_95_percent_intervals": {"evidence_type": "synthetic holdout only" if config.get("data_source", "synthetic") == "synthetic" else "institutional holdout; not externally approved", "intervals": bootstrap_metric_intervals(processed_data["y_test"], final_probabilities)},
            "repeated_seed_stability": results["repeated_seed_stability"],
            "temporal_validation_ranking": results["temporal_validation_ranking"],
            "configured_validation_operating_point": results["configured_validation_operating_point"],
            "split_metadata": processed_data["split_metadata"],
            "calibration": "not fitted; no independent institutional outcome data",
            "temporal_or_entity_holdout": processed_data["split_metadata"]["type"]}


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
    os.chmod(model_path, 0o640)
    dataset_path = Path(config["data"]).expanduser().resolve()
    dataset_bytes = dataset_path.read_bytes()
    dataset_hash = hashlib.sha256(dataset_bytes).hexdigest()
    training_data = pd.read_csv(dataset_path)
    training_probabilities = positive_probability(state["selected_model"], state["X_train"])
    run_manifest = {
        "model_version": "1.0.0-synthetic-development" if config.get("data_source", "synthetic") == "synthetic" else "1.0.0-institutional-development-unapproved",
        "dataset_file": dataset_path.name,
        "dataset_source": "synthetic development data; not observed institutional outcomes" if config.get("data_source", "synthetic") == "synthetic" else "institutional development input; production approval not established",
        "source_system": config.get("source_system") if config.get("data_source", "synthetic") == "institutional" else "synthetic generator",
        "extraction_timestamp": config.get("extraction_timestamp") if config.get("data_source", "synthetic") == "institutional" else None,
        "institutional_data_approval_id": os.environ.get("INSTITUTIONAL_DATA_APPROVAL_ID") if config.get("data_source", "synthetic") == "institutional" else None,
        "schema_version": config.get("schema_version", "canonical-v1"),
        "dataset_rows": int(len(training_data)),
        "source_row_count": int(len(training_data)),
        "processed_row_count": int(len(training_data)),
        "prediction_cutoff_range": {"minimum": str(training_data["prediction_cutoff"].min()) if "prediction_cutoff" in training_data else str(config["reference_date"]), "maximum": str(training_data["prediction_cutoff"].max()) if "prediction_cutoff" in training_data else str(config["reference_date"])},
        "dataset_generated_file_timestamp_utc": datetime.fromtimestamp(dataset_path.stat().st_mtime, timezone.utc).isoformat(),
        "target_positive_rate": float(training_data["donated_next_12_months"].mean()),
        "missing_value_rates": {name: float(value) for name, value in training_data.isna().mean().to_dict().items()},
        "training_score_baseline": {"mean": float(np.mean(training_probabilities) * 100), "quantiles": {str(q): float(np.quantile(training_probabilities, q) * 100) for q in (0.10, 0.25, 0.50, 0.75, 0.90)}},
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
        "split": evaluation.get("split_metadata", {"type": "unknown"}),
        "temporal_evaluation_status": "measured_unapproved" if evaluation.get("split_metadata", {}).get("type") == "chronological_and_entity_separated" else "not_available",
        "calibration_status": "not_independently_calibrated",
        "split_seed": 42,
        "calibration": "not fitted; independent outcomes unavailable",
        "feature_configuration": {"engagement_weights": configured_engagement_weights(), "positive_label": 1},
        "donation_event_mapping": configured_event_mapping(),
        "evaluation_type": evaluation.get("status"), "evaluation_metrics": evaluation.get("metrics", []),
        "low_recall_validation_analysis": evaluation.get("low_recall_validation_analysis"),
        "calibration_diagnostic": evaluation.get("calibration_diagnostic"),
        "bootstrap_95_percent_intervals": evaluation.get("bootstrap_95_percent_intervals"),
        "repeated_seed_stability": evaluation.get("repeated_seed_stability"),
        "temporal_validation_ranking": evaluation.get("temporal_validation_ranking"),
        "configured_validation_operating_point": evaluation.get("configured_validation_operating_point"),
        "library_versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "xgboost", "catboost", "fastapi")},
        "dependency_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    }
    try:
        run_manifest["source_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        run_manifest["source_worktree_state"] = "modified; deployment must identify the reviewed source tree"
    except (OSError, subprocess.CalledProcessError):
        run_manifest["source_commit"] = "unavailable"
    model_path.with_suffix(model_path.suffix + ".run.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
    os.chmod(model_path.with_suffix(model_path.suffix + ".run.json"), 0o640)
    tracked = ["pyproject.toml", "app.py", "model/alumni-donor-propensity-forecaster-train.py", "model/alumni-donor-propensity-forecaster-test.py", "model/Alumni-Donor-Propensity-Forecaster-model_pipeline.pkl", "model/Alumni-Donor-Propensity-Forecaster-model_pipeline.pkl.run.json", "README.md", "uv.lock", "data/alumni-donor-propensity-forecaster-synthetic-dataset-generator.py", "data/Alumni-Donor-Propensity-Forecaster-synthetic-dataset.csv"]
    checksum_lines = [f"{hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}  ./{name}" for name in tracked]
    manifest_path = ROOT / "sha256-checksums.txt"
    manifest_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    os.chmod(manifest_path, 0o640)
    private_key_path = os.environ.get("MODEL_MANIFEST_PRIVATE_KEY_PATH")
    if private_key_path:
        signature_path = Path(os.environ.get("MODEL_MANIFEST_SIGNATURE_PATH", ROOT / "sha256-checksums.txt.sig"))
        subprocess.run(["openssl", "pkeyutl", "-sign", "-rawin", "-inkey", private_key_path, "-in", str(manifest_path), "-out", str(signature_path)], check=True, capture_output=True)
        os.chmod(signature_path, 0o640)
    manifest_key = os.environ.get("MODEL_MANIFEST_HMAC_KEY")
    if manifest_key and os.environ.get("APP_ENV", "development").lower() != "production":
        signature = hmac.new(manifest_key.encode("utf-8"), manifest_path.read_bytes(), hashlib.sha256).hexdigest()
        signature_path = ROOT / "sha256-checksums.txt.sig"
        signature_path.write_text(signature + "\n", encoding="ascii")
        os.chmod(signature_path, 0o640)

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
