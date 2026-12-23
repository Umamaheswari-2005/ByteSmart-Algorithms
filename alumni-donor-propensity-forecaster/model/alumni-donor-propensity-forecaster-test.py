# ============================================================
# Converted from Google Colab / Jupyter Notebook via LLM
# Original file : Alumni-Donor-Propensity-Forecaster-test.ipynb
# LLM model     : openai/gpt-oss-120b
# Pipeline Step 1: Colab to Local
# ============================================================

"""
Standardized Pipeline Implementation
"""
import argparse
import asyncio
import hashlib
import hmac
import json
import os
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

# ================================================================
# Original notebook cell 1
# ================================================================
print("Libraries imported successfully!")
print("scikit-learn version:", sklearn.__version__)

# ================================================================
# Original notebook cell 2
# ================================================================
print("Environment check completed.")

# ================================================================
# Constants and helper functions (original notebook cells)
# ================================================================
REFERENCE_YEAR = 2026
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "model" / "Alumni-Donor-Propensity-Forecaster-model_pipeline.pkl"


def engineer_features(frame, reference_year=REFERENCE_YEAR):
    """Apply the same feature engineering used during training."""
    frame = frame.copy()
    if "donation_history_status" not in frame:
        frame["donation_history_status"] = "complete"
    for column in ["graduation_year", "age", "events_attended", "emails_received", "emails_opened", "newsletter_clicks", "volunteer_events", "previous_donations", "total_donation_amount", "donation_frequency", "days_since_last_donation", "days_since_last_interaction"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["donation_history_known"] = frame["donation_history_status"].isin(["complete", "verified_zero"]).astype(int)
    frame["years_since_graduation"] = reference_year - frame["graduation_year"]
    rate_missing = frame["emails_received"].isna() | frame["emails_opened"].isna()
    frame["email_open_rate"] = np.where(rate_missing, np.nan, np.where(
        frame["emails_received"] > 0, frame["emails_opened"] / frame["emails_received"], 0.0)).clip(0, 1)
    donation_average_missing = frame["previous_donations"].isna() | frame["total_donation_amount"].isna()
    frame["average_donation_amount"] = np.where(donation_average_missing, np.nan, np.where(
        frame["previous_donations"] > 0, frame["total_donation_amount"] / frame["previous_donations"], 0.0))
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


def positive_probability(model, frame, positive_label=1):
    classes = list(model.classes_)
    if positive_label not in classes:
        raise ValueError(f"Positive class {positive_label!r} is unavailable")
    return float(np.asarray(model.predict_proba(frame))[0, classes.index(positive_label)])


# ================================================================
# STAGE 0 - ARGUMENTS / CONFIGURATION
# ================================================================
def parse_arguments():
    parser = argparse.ArgumentParser(description="Run sample inferences against the alumni model.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--self-test", action="store_true", help="Run executable API and prediction contract checks.")
    args = parser.parse_args()
    return vars(args)


# ================================================================
# STAGE 1 - INPUT
# ================================================================
def load_data(config):
    """
    Load the trained model from a local .pkl file.
    The original notebook used `files.upload()`; here we discover the file locally.
    """
    model_file = Path(config["model"]).expanduser().resolve()
    print(f"Loading model file: {model_file}")
    if not model_file.is_file():
        raise FileNotFoundError(f"Model file not found: {model_file}. Train the model first.")
    approved_dir = (ROOT / "model").resolve()
    if model_file.parent != approved_dir and os.environ.get("ALLOW_EXTERNAL_MODEL_PATH") != "1":
        raise ValueError("Refusing to load a model outside the approved model directory")
    manifest_path = ROOT / "sha256-checksums.txt"
    hashes = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            hashes[parts[1].strip().lstrip("*./")] = parts[0].lower()
    relative = model_file.relative_to(ROOT).as_posix()
    actual_hash = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if relative not in hashes or not hmac.compare_digest(actual_hash, hashes[relative]):
        raise ValueError("Model integrity verification failed")
    run_file = model_file.with_suffix(model_file.suffix + ".run.json")
    run_relative = run_file.relative_to(ROOT).as_posix()
    if not run_file.is_file() or run_relative not in hashes or not hmac.compare_digest(hashlib.sha256(run_file.read_bytes()).hexdigest(), hashes[run_relative]):
        raise ValueError("Model run metadata integrity verification failed")
    if json.loads(run_file.read_text(encoding="utf-8")).get("model_sha256") != actual_hash:
        raise ValueError("Model and run metadata hashes do not match")
    model = joblib.load(model_file)

    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        raise TypeError(
            "The loaded object is not a prediction pipeline with predict_proba()."
        )

    print("Model loaded successfully!")
    print("Model file:", model_file)
    print(
        "File size:",
        round(model_file.stat().st_size / 1024, 2),
        "KB",
    )
    print("Model type:", type(model))

    # Return both the model and its filename for later use
    return {"model": model, "model_file": model_file}


# ================================================================
# STAGE 2 - PREPROCESSING / FEATURE ENGINEERING
# ================================================================
def preprocess_data(raw_data, config):
    """
    In this pipeline the raw_data is the dictionary returned by load_data.
    No additional preprocessing is required at this stage.
    """
    return raw_data  # simply forward the dictionary containing the model


# ================================================================
# STAGE 3 - INITIALIZATION / SETUP
# ================================================================
def initialize(config, processed_data):
    """
    Prepare the runtime state. Here we keep a reference to the model and its filename.
    """
    state = {
        "model": processed_data["model"],
        "model_file": processed_data["model_file"],
    }
    return state


# ================================================================
# STAGE 4 - CORE EXECUTION
# ================================================================
def execute(state, processed_data, config):
    """
    Perform a single-sample prediction, compute the propensity score,
    and run the batch of test cases.
    """
    model = state["model"]

    # ---- Single sample prediction (original cells 5‑7) ----
    sample_alumni = {
        "graduation_year": 2015,
        "age": 32,
        "events_attended": 5,
        "emails_received": 30,
        "emails_opened": 21,
        "newsletter_clicks": 8,
        "volunteer_events": 2,
        "previous_donations": 3,
        "total_donation_amount": 3500,
        "donation_frequency": 2,
        "days_since_last_donation": 200,
        "career_level": "Senior",
        "industry": "Technology",
        "days_since_last_interaction": 30,
    }
    input_data = pd.DataFrame([sample_alumni])
    input_data = engineer_features(input_data)

    prediction = int(model.predict(input_data)[0])
    probability = positive_probability(model, input_data)
    propensity_score = probability * 100

    if propensity_score >= 80:
        category, interpretation = "High", "Unvalidated high score band"
    elif propensity_score >= 50:
        category, interpretation = "Medium", "Unvalidated medium score band"
    else:
        category, interpretation = "Low", "Unvalidated low score band"

    sample_result = {
        "prediction": prediction,
        "probability": probability,
        "propensity_score": propensity_score,
        "category": category,
        "interpretation": interpretation,
        "input_features": input_data,
    }

    # ---- Batch test cases (original cell 10) ----
    test_cases = [
        {
            "name": "Highly Engaged Alumni",
            "graduation_year": 2020,
            "age": 30,
            "events_attended": 8,
            "emails_received": 40,
            "emails_opened": 35,
            "newsletter_clicks": 12,
            "volunteer_events": 5,
            "previous_donations": 5,
            "total_donation_amount": 5000,
            "donation_frequency": 4,
            "days_since_last_donation": 30,
            "career_level": "Executive",
            "industry": "Technology",
            "days_since_last_interaction": 10,
        },
        {
            "name": "Moderately Engaged Alumni",
            "graduation_year": 2015,
            "age": 35,
            "events_attended": 4,
            "emails_received": 25,
            "emails_opened": 12,
            "newsletter_clicks": 5,
            "volunteer_events": 2,
            "previous_donations": 2,
            "total_donation_amount": 1000,
            "donation_frequency": 1,
            "days_since_last_donation": 200,
            "career_level": "Senior",
            "industry": "Finance",
            "days_since_last_interaction": 100,
        },
        {
            "name": "Low Engagement Alumni",
            "graduation_year": 2005,
            "age": 45,
            "events_attended": 0,
            "emails_received": 20,
            "emails_opened": 2,
            "newsletter_clicks": 0,
            "volunteer_events": 0,
            "previous_donations": 0,
            "total_donation_amount": 0,
            "donation_frequency": 0,
            "days_since_last_donation": 1000,
            "career_level": "Mid",
            "industry": "Manufacturing",
            "days_since_last_interaction": 450,
        },
    ]

    batch_results = []
    for case in test_cases:
        case_name = case["name"]
        raw_case = pd.DataFrame(
            [{k: v for k, v in case.items() if k != "name"}]
        )
        case_features = engineer_features(raw_case)
        prob = positive_probability(model, case_features) * 100

        if prob >= 80:
            cat, interp = "High", "Unvalidated high score band"
        elif prob >= 50:
            cat, interp = "Medium", "Unvalidated medium score band"
        else:
            cat, interp = "Low", "Unvalidated low score band"

        batch_results.append(
            {
                "Alumni": case_name,
                "Propensity Score": f"{prob:.2f}%",
                "Category": cat,
                "Interpretation": interp,
            }
        )

    results = {
        "sample": sample_result,
        "batch": batch_results,
    }
    return results


# ================================================================
# STAGE 5 - VALIDATION / EVALUATION
# ================================================================
def evaluate(state, results, processed_data, config):
    """
    No explicit evaluation metrics are defined in the original notebook.
    """
    return {"status": "not_applicable"}


# ================================================================
# STAGE 6 - OUTPUT / PERSISTENCE
# ================================================================
def generate_output(state, results, evaluation, config):
    """
    Replicate the original notebook's print‑based reporting.
    """
    # ---- Sample prediction output (original cells 7‑9) ----
    sample = results["sample"]
    print("Predicted Class:", sample["prediction"])
    print(
        "Interpretation:",
        "Donated" if sample["prediction"] == 1 else "Did not donate",
    )
    print("\n========== SYNTHETIC DEVELOPMENT RESULT ==========")
    print(f"Uncalibrated model output : {sample['probability']:.4f}")
    print(
        f"Propensity Score     : {sample['propensity_score']:.2f}%"
    )
    print(f"Category             : {sample['category']}")
    print(f"Interpretation       : {sample['interpretation']}")
    print("==============================================")
    print(
        "\nNote: This synthetic-only output is not a validated real-world donation probability."
    )
    print("Propensity Score:", round(sample["propensity_score"], 2), "%")
    print("Category:", sample["category"])
    print("Interpretation:", sample["interpretation"])

    # ---- Batch test case table (original cell 10) ----
    batch_df = pd.DataFrame(results["batch"])
    print("\nBatch Test Cases Results:")
    print(batch_df)

    # ---- Final model test summary (original cell 11) ----
    print("\n--- FINAL MODEL TEST SUMMARY ---")
    print("Model type:", type(state["model"]).__name__)
    print("Task: Binary Classification")
    print("Prediction target: donated_next_12_months")
    print("Output: Uncalibrated synthetic-model output / propensity score")
    print("Categories: High, Medium, Low")
    print("Model source:", state["model_file"])
    print(
        "\nThis script tests the saved model; training is performed in the training notebook."
    )
    return {"status": "completed"}


# ================================================================
# STAGE 7 - ORCHESTRATION
# ================================================================
def main():
    config = parse_arguments()
    if config["self_test"]:
        return run_contract_checks()
    raw_data = load_data(config)
    processed_data = preprocess_data(raw_data, config)
    state = initialize(config, processed_data)
    results = execute(state, processed_data, config)
    evaluation = evaluate(state, results, processed_data, config)
    output = generate_output(state, results, evaluation, config)
    return output


def run_contract_checks():
    """Executable local contract checks; not a substitute for the absent Prompt B definitions."""
    sys.path.insert(0, str(ROOT))
    import app as api
    from fastapi import HTTPException

    class StubModel:
        def __init__(self, classes=(0, 1)):
            self.classes_ = np.asarray(classes)

        def predict_proba(self, frame):
            # Map event counts to stable probability boundaries for tests.
            p = {0: 0.49, 1: 0.50, 2: 0.80, 3: 0.81}.get(int(frame.iloc[0]["events_attended"]), 0.25)
            return np.asarray([[1 - p, p] if list(self.classes_) == [0, 1] else [p, 1 - p]])

        def predict(self, frame):
            p = self.predict_proba(frame)[0][list(self.classes_).index(1)]
            return np.asarray([int(p >= 0.5)])

    record = {"graduation_year": 2015, "age": 32, "events_attended": 0,
              "emails_received": 30, "emails_opened": 21, "newsletter_clicks": 8,
              "volunteer_events": 2, "previous_donations": 3, "total_donation_amount": 3500,
              "donation_frequency": 2, "days_since_last_donation": 200,
              "career_level": "Senior", "industry": "Technology", "days_since_last_interaction": 30}
    checks = []
    api.API_KEY = "self-test-secret"
    api.model, api.model_integrity_ok = StubModel(), True
    assert api.health()["configuration_ready"] is True; checks.append("production auth configuration readiness")
    assert api.home()["status"] == "running"; checks.append("GET / handler")
    assert api.predict_help()["required_fields"]; checks.append("GET /predict help handler")
    assert api.health()["prediction_ready"] is True; checks.append("health readiness")
    assert "model_path" not in api.model_info(); checks.append("path disclosure")
    one = api.predict(api.AlumniInput(**record)); checks.append("valid request/schema")
    batch = api.predict([api.AlumniInput(**record), api.AlumniInput(**{**record, "events_attended": 1})])
    assert len(batch) == 2; checks.append("batch size/order")
    assert batch[0] == one; checks.append("single/batch consistency")
    assert one["category"] == "Low"; checks.append("score/category below 50")
    at_fifty = api.predict(api.AlumniInput(**{**record, "events_attended": 1}))
    assert at_fifty["category"] == "Medium" and at_fifty["prediction"] == 1 and at_fifty["decision_threshold"] == 0.5; checks.append("category at 50 and binary threshold")
    assert api.predict(api.AlumniInput(**{**record, "events_attended": 2}))["category"] == "High"; checks.append("category at 80")
    try:
        api.AlumniInput(**{**record, "unknown": 1})
        raise AssertionError("extra field accepted")
    except Exception as exc:
        assert not isinstance(exc, AssertionError)
    checks.append("extra field rejected")
    try:
        api.AlumniInput(**{**record, "emails_opened": 40})
        raise AssertionError("cross-field invalidity accepted")
    except Exception as exc:
        assert not isinstance(exc, AssertionError)
    checks.append("cross-field validation")
    unknown = {**record, "donation_history_status": "unavailable", "previous_donations": None,
               "donation_frequency": None, "total_donation_amount": None, "days_since_last_donation": None}
    fallback = api.predict(api.AlumniInput(**unknown))
    assert fallback["review_required"] and fallback["propensity_score"] == 50 and fallback["donation_probability"] is None; checks.append("unknown history fallback")
    for status, values in (("incomplete", {"previous_donations": 1, "donation_frequency": 1, "total_donation_amount": None, "days_since_last_donation": None}),
                           ("new_alumnus", {"previous_donations": None, "donation_frequency": None, "total_donation_amount": None, "days_since_last_donation": None})):
        cold = api.predict(api.AlumniInput(**{**record, **values, "donation_history_status": status}))
        assert cold["prediction_status"] == "fallback_insufficient_data" and cold["donation_probability"] is None
    verified_zero = api.predict(api.AlumniInput(**{**record, "previous_donations": 0, "donation_frequency": 0,
        "total_donation_amount": 0, "days_since_last_donation": 10000, "donation_history_status": "verified_zero"}))
    assert verified_zero["prediction_status"] == "model_prediction_unvalidated"
    checks.append("history-status variants and verified-zero distinction")
    missing_engagement = api.AlumniInput(**{**record, "emails_opened": None})
    missing_result = api.predict(missing_engagement)
    assert missing_result["prediction_status"] == "fallback_insufficient_data" and missing_result["review_required"]; checks.append("missing engagement fallback")
    assert api.predict(api.AlumniInput(**{**record, "career_level": "New label"}))["review_required"]; checks.append("unknown category review")
    normalized = api.AlumniInput(**{**record, "career_level": " senior  ", "industry": "technology"})
    assert normalized.career_level == "Senior" and normalized.industry == "Technology"; checks.append("case/whitespace category normalization")
    api.model = StubModel(classes=(1, 0))
    assert api.predict(api.AlumniInput(**{**record, "events_attended": 2}))["donation_probability"] == 0.8; checks.append("reversed class mapping")
    api.model = StubModel(classes=(2, 3))
    try:
        api.predict(api.AlumniInput(**record))
        raise AssertionError("unexpected positive class accepted")
    except HTTPException as exc:
        assert exc.status_code == 503
    checks.append("unexpected positive class rejected safely")
    api.model = StubModel()
    try:
        api.AlumniInput(**{**record, "graduation_year": 2027})
        raise AssertionError("future graduation year accepted")
    except Exception as exc:
        assert not isinstance(exc, AssertionError)
    checks.append("reference-year boundary")
    year_end = api.AlumniInput(**{**record, "as_of_date": "2026-12-31"})
    year_start = api.AlumniInput(**{**record, "as_of_date": "2027-01-01"})
    old_features = api.engineer_features(pd.DataFrame([year_end.model_dump()]), year_end.as_of_date.year)
    new_features = api.engineer_features(pd.DataFrame([year_start.model_dump()]), year_start.as_of_date.year)
    assert new_features["years_since_graduation"].iloc[0] == old_features["years_since_graduation"].iloc[0] + 1
    assert api.predict(year_start) == api.predict(year_start); checks.append("reference-date rollover/reproducibility")
    inconsistent = api.predict(api.AlumniInput(**{**record, "age": 22, "graduation_year": 1980}))
    assert inconsistent["review_required"] and "inconsistent" in inconsistent["review_reason"]; checks.append("inconsistent age/graduation review")
    try:
        api.predict([api.AlumniInput(**record)] * (api.MAX_BATCH_SIZE + 1))
        raise AssertionError("oversized batch accepted")
    except HTTPException as exc:
        assert exc.status_code == 413
    checks.append("batch limit")
    at_limit = api.predict([api.AlumniInput(**record)] * api.MAX_BATCH_SIZE)
    assert len(at_limit) == api.MAX_BATCH_SIZE; checks.append("batch at configured limit")
    with ThreadPoolExecutor(max_workers=8) as pool:
        concurrent = list(pool.map(lambda _: api.predict(api.AlumniInput(**record)), range(32)))
    assert all(item == concurrent[0] for item in concurrent); checks.append("concurrent deterministic predictions")
    monitoring = api.monitoring()
    assert "recent_category_counts" in monitoring and "recent_latency_p95_ms" in monitoring; checks.append("aggregate monitoring fields")
    import importlib.util
    trainer_spec = importlib.util.spec_from_file_location("alumni_trainer", ROOT / "model" / "alumni-donor-propensity-forecaster-train.py")
    trainer = importlib.util.module_from_spec(trainer_spec)
    trainer_spec.loader.exec_module(trainer)
    raw_frame = pd.DataFrame([api.AlumniInput(**record).model_dump()])
    assert api.engineer_features(raw_frame).equals(trainer.engineer_features(raw_frame, api.REFERENCE_YEAR)); checks.append("training/inference feature parity")
    unknown_frame = pd.DataFrame([api.AlumniInput(**unknown).model_dump()])
    assert api.engineer_features(unknown_frame).equals(trainer.engineer_features(unknown_frame, api.REFERENCE_YEAR)); checks.append("missing-history feature parity")
    ledger = pd.DataFrame([
        {"alumni_id": 9, "transaction_id": "T1", "canonical_transaction_id": "C1", "transaction_date": "2025-02-01", "amount": 100, "status": "completed", "transaction_type": "gift", "source_system": "A"},
        {"alumni_id": 9, "transaction_id": "T1-copy", "canonical_transaction_id": "C1", "transaction_date": "2025-02-01", "amount": 100, "status": "completed", "transaction_type": "gift", "source_system": "B"},
        {"alumni_id": 9, "transaction_id": "R1", "canonical_transaction_id": "R1", "original_transaction_id": "T1", "transaction_date": "2025-03-01", "amount": 20, "status": "refund", "transaction_type": "refund", "source_system": "A"},
        {"alumni_id": 9, "transaction_id": "T2", "canonical_transaction_id": "T2", "transaction_date": "2025-04-01", "amount": 500, "status": "pledged", "transaction_type": "pledge", "source_system": "A"},
        {"alumni_id": 9, "transaction_id": "T3", "canonical_transaction_id": "T3", "transaction_date": "2025-05-01", "amount": 25, "status": "completed", "transaction_type": "recurring_installment", "source_system": "A"},
    ])
    reconciled = trainer.reconcile_donation_transactions(ledger, api.REFERENCE_DATE)
    assert reconciled.iloc[0]["previous_donations"] == 2 and reconciled.iloc[0]["total_donation_amount"] == 105
    checks.append("transaction deduplication/refund/pledge/recurring reconciliation")
    conflicting = pd.concat([ledger, pd.DataFrame([{**ledger.iloc[1].to_dict(), "amount": 101}])], ignore_index=True)
    try:
        trainer.reconcile_donation_transactions(conflicting, api.REFERENCE_DATE)
        raise AssertionError("conflicting canonical transaction accepted")
    except ValueError:
        pass
    checks.append("transaction conflict rejected")
    async def verify_startup():
        original_path = api.MODEL_PATH
        api.MODEL_PATH = api.BASE_DIR / "model" / "missing-test-artifact.pkl"
        async with api.lifespan(api.app):
            assert api.model is None and not api.model_integrity_ok
        api.MODEL_PATH = ROOT / "model" / "alumni-donor-propensity-forecaster-train.py"
        async with api.lifespan(api.app):
            assert api.model is None and not api.model_integrity_ok
        api.MODEL_PATH = original_path
        async with api.lifespan(api.app):
            assert api.model is not None and api.model_integrity_ok
            real_result = api._score_one(api.AlumniInput(**record))
            assert isinstance(real_result["propensity_score"], float)
            assert real_result["explanation"]["causal_claim"] is False
            assert real_result["explanation"]["contributions"]
    asyncio.run(verify_startup())
    checks.append("missing/unmanifested-model failure, valid startup, and artifact integrity")
    print("Contract checks passed:", len(checks))
    for name in checks:
        print("PASS", name)
    return {"status": "passed", "checks": checks}


if __name__ == "__main__":
    main()
