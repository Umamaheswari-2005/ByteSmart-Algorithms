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
from datetime import date
import hashlib
import hmac
import json
import os
import stat
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys
import tempfile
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
    if not manifest_path.is_file() or stat.S_IMODE(manifest_path.stat().st_mode) & 0o022:
        raise PermissionError("Artifact manifest is unavailable or group/world writable")
    manifest_signature_path = Path(os.environ.get("MODEL_MANIFEST_SIGNATURE_PATH", ROOT / "sha256-checksums.txt.sig")).expanduser().resolve()
    manifest_key = os.environ.get("MODEL_MANIFEST_HMAC_KEY")
    app_env = os.environ.get("APP_ENV", os.environ.get("ENVIRONMENT", "development")).lower()
    require_signature = os.environ.get("REQUIRE_SIGNED_MANIFEST", "1" if app_env == "production" else "0").strip().lower() not in {"0", "false", "no"}
    if app_env == "production":
        public_key = os.environ.get("MODEL_MANIFEST_PUBLIC_KEY")
        if not public_key or not manifest_signature_path.is_file():
            raise ValueError("Production requires an Ed25519-signed manifest and public key")
        with tempfile.TemporaryDirectory(prefix="adpf-test-verify-") as temp_dir:
            public_key_path = Path(temp_dir) / "manifest-public.pem"
            public_key_path.write_text(public_key, encoding="ascii")
            verified = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(public_key_path), "-sigfile", str(manifest_signature_path), "-rawin", "-in", str(manifest_path)], capture_output=True, check=False)
        if verified.returncode != 0:
            raise ValueError("Ed25519 artifact manifest signature verification failed")
    elif require_signature or manifest_key:
        if not manifest_key or not manifest_signature_path.is_file():
            raise ValueError("Signed model manifest and verification key are required")
        expected_signature = manifest_signature_path.read_text(encoding="ascii").strip()
        actual_signature = hmac.new(manifest_key.encode("utf-8"), manifest_path.read_bytes(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(actual_signature, expected_signature):
            raise ValueError("Artifact manifest signature verification failed")
    hashes = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            hashes[parts[1].strip().lstrip("*./")] = parts[0].lower()
    relative = model_file.relative_to(ROOT).as_posix()
    actual_hash = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if stat.S_IMODE(model_file.stat().st_mode) & 0o022:
        raise PermissionError("Model artifact is group/world writable")
    if relative not in hashes or not hmac.compare_digest(actual_hash, hashes[relative]):
        raise ValueError("Model integrity verification failed")
    run_file = model_file.with_suffix(model_file.suffix + ".run.json")
    run_relative = run_file.relative_to(ROOT).as_posix()
    if not run_file.is_file() or run_relative not in hashes or not hmac.compare_digest(hashlib.sha256(run_file.read_bytes()).hexdigest(), hashes[run_relative]):
        raise ValueError("Model run metadata integrity verification failed")
    if stat.S_IMODE(run_file.stat().st_mode) & 0o022:
        raise PermissionError("Model run metadata is group/world writable")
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
              "do_not_contact": False, "opt_out": False, "outreach_contacts_last_30_days": 0,
              "career_level": "Senior", "industry": "Technology", "days_since_last_interaction": 30}
    checks = []
    api.model, api.model_integrity_ok = StubModel(), True
    assert api.health()["configuration_ready"] is True and api.predict_help()["authentication_required"] is False
    assert not hasattr(api, "API_KEY") and not hasattr(api, "SCORING_API_KEY")
    checks.append("prediction works without a scoring API key")
    assert api.home()["status"] == "running"; checks.append("GET / handler")
    assert api.predict_help()["required_fields"]; checks.append("GET /predict help handler")
    assert api.health()["prediction_ready"] is True; checks.append("health readiness")
    assert "model_path" not in api.model_info(); checks.append("path disclosure")
    one = api.predict(api.AlumniInput(**record)); checks.append("valid request/schema")
    assert one["outreach_eligible"] is True; checks.append("explicit outreach consent/suppression fields permit eligibility")
    missing_suppression = api.predict(api.AlumniInput(**{**record, "do_not_contact": None}))
    assert missing_suppression["outreach_eligible"] is False and missing_suppression["review_required"] is True
    checks.append("missing suppression information blocks outreach eligibility")
    suppressed = api.predict(api.AlumniInput(**{**record, "opt_out": True}))
    assert suppressed["outreach_eligible"] is False and suppressed["outreach_eligibility_status"] == "suppressed"
    checks.append("opt-out blocks outreach eligibility")
    batch = api.predict([api.AlumniInput(**record), api.AlumniInput(**{**record, "events_attended": 1})])
    assert len(batch) == 2; checks.append("batch size/order")
    assert all(batch[0][key] == one[key] for key in one); checks.append("single/batch consistency")
    original_top_k, original_top_n = api.TOP_K, api.TOP_N_PERCENT
    api.TOP_K, api.TOP_N_PERCENT = 1, 0
    ranked_batch = api.predict([api.AlumniInput(**record), api.AlumniInput(**{**record, "events_attended": 2}), api.AlumniInput(**{**record, "events_attended": 3})])
    assert [item["top_k_selected"] for item in ranked_batch] == [False, False, True]
    api.TOP_K, api.TOP_N_PERCENT = original_top_k, original_top_n
    checks.append("configured top-K batch ranking")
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
    original_env = api.APP_ENV
    api.APP_ENV = "production"
    assert "authorised_real_training_data" in api.production_gate_failures() and api.health()["status"] == "degraded"
    api.APP_ENV = original_env
    checks.append("production gate reports synthetic model as not ready")
    original_audit, original_reviewer_key, original_admin_key = api.AUDIT_DB_PATH, api.REVIEWER_API_KEY, api.ADMIN_API_KEY
    with tempfile.TemporaryDirectory() as audit_dir:
        api.AUDIT_DB_PATH = Path(audit_dir) / "audit.sqlite3"
        api.REVIEWER_API_KEY, api.ADMIN_API_KEY = "reviewer-test-key", "admin-test-key"
        from starlette.requests import Request
        request = Request({"type": "http", "method": "POST", "path": "/feedback", "headers": [(b"authorization", b"Bearer reviewer-test-key")], "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 9104), "scheme": "http", "query_string": b""})
        audit_result = api.feedback(api.FeedbackEvent(event_type="review", reference_id="opaque-test-id", review_status="approved", reason="test", old_value="pending", new_value="approved", model_version="test"), request)
        assert audit_result["persisted"] is True
        import sqlite3
        try:
            with sqlite3.connect(api.AUDIT_DB_PATH) as connection:
                connection.execute("UPDATE audit_events SET reason='tamper' WHERE event_id=?", (audit_result["audit_event_id"],))
            raise AssertionError("audit event update was allowed")
        except sqlite3.IntegrityError:
            pass
        try:
            with sqlite3.connect(api.AUDIT_DB_PATH) as connection:
                connection.execute("DELETE FROM audit_events")
            raise AssertionError("audit event deletion was allowed")
        except sqlite3.IntegrityError:
            pass
    api.AUDIT_DB_PATH, api.REVIEWER_API_KEY, api.ADMIN_API_KEY = original_audit, original_reviewer_key, original_admin_key
    checks.append("role-authenticated feedback persists to append-only external SQLite audit store")
    old_rotation_json = os.environ.get("API_KEY_ROTATION_JSON")
    os.environ["API_KEY_ROTATION_JSON"] = json.dumps({"reviewer": [{"id": "old-reviewer", "key": "expired-key", "expires_at": "2020-01-01T00:00:00Z"}, {"id": "reviewer-2027", "key": "active-key", "expires_at": "2099-01-01T00:00:00Z"}]})
    assert api.matching_key_id("reviewer", "expired-key") is None and api.matching_key_id("reviewer", "active-key") == "reviewer-2027"
    if old_rotation_json is None:
        os.environ.pop("API_KEY_ROTATION_JSON", None)
    else:
        os.environ["API_KEY_ROTATION_JSON"] = old_rotation_json
    checks.append("review key rotation accepts active key identity and rejects expired key")
    import importlib.util
    trainer_spec = importlib.util.spec_from_file_location("alumni_trainer", ROOT / "model" / "alumni-donor-propensity-forecaster-train.py")
    trainer = importlib.util.module_from_spec(trainer_spec)
    trainer_spec.loader.exec_module(trainer)
    previous_weights_json = os.environ.get("ENGAGEMENT_WEIGHTS_JSON")
    os.environ["ENGAGEMENT_WEIGHTS_JSON"] = json.dumps({"events": 0.40, "email_open_rate": 0.20, "newsletter": 0.15, "volunteer": 0.15, "interaction_recency": 0.10})
    assert abs(sum(trainer.configured_engagement_weights().values()) - 1.0) < 1e-9
    if previous_weights_json is None:
        os.environ.pop("ENGAGEMENT_WEIGHTS_JSON", None)
    else:
        os.environ["ENGAGEMENT_WEIGHTS_JSON"] = previous_weights_json
    checks.append("configurable normalized engagement weights")
    try:
        trainer.subgroup_fairness_metrics([0, 1], [0.2, 0.8], ["x", "y"])
        raise AssertionError("unapproved subgroup data was accepted")
    except PermissionError:
        pass
    fake_fairness = trainer.subgroup_fairness_metrics([0, 1, 0, 1, 1], [0.1, 0.8, 0.2, 0.7, 0.6], ["fake-a"] * 4 + ["small"] , threshold=0.5, minimum_group_size=3, approved=True)
    assert "fake-a" in fake_fairness["groups"] and fake_fairness["suppressed_groups"][0]["group"] == "small"
    checks.append("fake-only subgroup metrics enforce approval and suppress small groups")
    with tempfile.TemporaryDirectory() as data_dir:
        institutional_path = Path(data_dir) / "institutional.csv"
        institutional = pd.read_csv(ROOT / "data" / "Alumni-Donor-Propensity-Forecaster-synthetic-dataset.csv").head(3).copy()
        institutional["prediction_cutoff"] = "2024-01-01"
        institutional["features_observed_through"] = "2023-12-31"
        institutional["outcome_window_end"] = "2025-01-01"
        institutional["outcome_status"] = "complete_12_month_window"
        institutional.to_csv(institutional_path, index=False)
        config = {"data": institutional_path, "reference_date": date(2026, 12, 31), "data_source": "institutional", "source_system": "fixture", "extraction_timestamp": "2025-02-01T00:00:00Z"}
        assert len(trainer.load_data(config)) == 3
        institutional.loc[0, "features_observed_through"] = "2024-02-01"
        institutional.to_csv(institutional_path, index=False)
        try:
            trainer.load_data(config)
            raise AssertionError("future-dated feature snapshot accepted")
        except ValueError as exc:
            assert "prediction_cutoff" in str(exc)
    checks.append("institutional schema, provenance inputs, and feature cutoff leakage rejection")
    temporal_fixture = pd.DataFrame([{"alumni_id": f"A{i:03d}", "prediction_cutoff": cutoff, "donated_next_12_months": i % 2} for i in range(100) for cutoff in ("2021-12-31", "2022-12-31", "2023-12-31")])
    temporal_parts = trainer.temporal_entity_split(temporal_fixture)
    split_indices, split_meta = temporal_parts[:3], temporal_parts[3]
    entity_parts = [set(temporal_fixture.iloc[index]["alumni_id"]) for index in split_indices]
    assert not (entity_parts[0] & entity_parts[1] or entity_parts[0] & entity_parts[2] or entity_parts[1] & entity_parts[2])
    assert split_meta["cutoff_ranges"][0][1] < split_meta["cutoff_ranges"][1][0] < split_meta["cutoff_ranges"][2][0]
    checks.append("chronological and entity-separated split fixture has no alumni overlap")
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
    try:
        trainer.reconcile_donation_transactions(pd.DataFrame([{**ledger.iloc[0].to_dict(), "status": "unmapped_status"}]), api.REFERENCE_DATE)
        raise AssertionError("unmapped transaction status accepted")
    except ValueError as exc:
        assert "Unmapped" in str(exc)
    checks.append("unmapped transaction event type/status rejected")
    outcome_ledger = pd.DataFrame([
        {"alumni_id": 1, "transaction_id": "before", "transaction_date": "2024-01-01", "amount": 40, "status": "completed", "transaction_type": "gift", "source_system": "test"},
        {"alumni_id": 2, "transaction_id": "inside", "transaction_date": "2025-01-01", "amount": 25, "status": "completed", "transaction_type": "recurring_installment", "source_system": "test"},
        {"alumni_id": 3, "transaction_id": "pledge", "transaction_date": "2024-06-01", "amount": 90, "status": "pledged", "transaction_type": "pledge", "source_system": "test"},
    ])
    outcomes = trainer.build_12_month_outcomes([1, 2, 3], outcome_ledger, "2024-01-01", "2025-01-01")
    assert outcomes["donated_next_12_months"].tolist() == [0, 1, 0]
    incomplete = trainer.build_12_month_outcomes([1, 2], outcome_ledger, "2024-01-01", "2024-12-31")
    assert incomplete["donated_next_12_months"].isna().all() and set(incomplete["outcome_status"]) == {"incomplete_window"}
    checks.append("12-month outcome cutoff/end boundaries, qualifying gifts, pledge exclusion, incomplete windows")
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
        original_required = api.REQUIRE_SIGNED_MANIFEST
        original_key = api.MANIFEST_HMAC_KEY
        original_signature_path = api.MANIFEST_SIGNATURE_PATH
        with tempfile.TemporaryDirectory() as temp_dir:
            signature_path = Path(temp_dir) / "manifest.sig"
            key = "ephemeral-test-only"
            signature_path.write_text(hmac.new(key.encode(), api.MANIFEST_PATH.read_bytes(), hashlib.sha256).hexdigest(), encoding="ascii")
            api.REQUIRE_SIGNED_MANIFEST, api.MANIFEST_HMAC_KEY, api.MANIFEST_SIGNATURE_PATH = True, key, signature_path
            async with api.lifespan(api.app):
                assert api.model is not None and api.model_integrity_ok
            original_env = api.APP_ENV
            api.APP_ENV = "production"
            async with api.lifespan(api.app):
                assert api.model is None and not api.manifest_signature_verified
            api.APP_ENV = original_env
            signature_path.write_text("invalid-signature", encoding="ascii")
            async with api.lifespan(api.app):
                assert api.model is None and not api.model_integrity_ok
        original_env, original_public_key = api.APP_ENV, api.MANIFEST_PUBLIC_KEY
        with tempfile.TemporaryDirectory() as key_dir:
            private_path = Path(key_dir) / "ed25519-private.pem"
            public_path = Path(key_dir) / "ed25519-public.pem"
            signature_path = Path(key_dir) / "manifest.sig"
            subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(private_path)], check=True, capture_output=True)
            subprocess.run(["openssl", "pkey", "-in", str(private_path), "-pubout", "-out", str(public_path)], check=True, capture_output=True)
            subprocess.run(["openssl", "pkeyutl", "-sign", "-rawin", "-inkey", str(private_path), "-in", str(api.MANIFEST_PATH), "-out", str(signature_path)], check=True, capture_output=True)
            api.APP_ENV, api.MANIFEST_PUBLIC_KEY, api.MANIFEST_SIGNATURE_PATH = "production", public_path.read_text(encoding="ascii"), signature_path
            async with api.lifespan(api.app):
                assert api.model is not None and api.manifest_signature_verified
            evidence_path = Path(key_dir) / "production-evidence.json"
            evidence_signature = Path(key_dir) / "production-evidence.sig"
            evidence_path.write_text(json.dumps({"model_sha256": api.artifact_sha256, "fairness_review_approved": True}), encoding="utf-8")
            subprocess.run(["openssl", "pkeyutl", "-sign", "-rawin", "-inkey", str(private_path), "-in", str(evidence_path), "-out", str(evidence_signature)], check=True, capture_output=True)
            old_evidence_path, old_evidence_sig = os.environ.get("PRODUCTION_EVIDENCE_PATH"), os.environ.get("PRODUCTION_EVIDENCE_SIGNATURE_PATH")
            os.environ["PRODUCTION_EVIDENCE_PATH"], os.environ["PRODUCTION_EVIDENCE_SIGNATURE_PATH"] = str(evidence_path), str(evidence_signature)
            assert api.load_signed_production_evidence()["model_sha256"] == api.artifact_sha256
            evidence_path.write_text(json.dumps({"model_sha256": "wrong-model"}), encoding="utf-8")
            assert api.load_signed_production_evidence() is None
            if old_evidence_path is None: os.environ.pop("PRODUCTION_EVIDENCE_PATH", None)
            else: os.environ["PRODUCTION_EVIDENCE_PATH"] = old_evidence_path
            if old_evidence_sig is None: os.environ.pop("PRODUCTION_EVIDENCE_SIGNATURE_PATH", None)
            else: os.environ["PRODUCTION_EVIDENCE_SIGNATURE_PATH"] = old_evidence_sig
            signature_path.write_bytes(b"invalid-signature")
            async with api.lifespan(api.app):
                assert api.model is None and not api.manifest_signature_verified
        api.APP_ENV, api.MANIFEST_PUBLIC_KEY = original_env, original_public_key
        api.REQUIRE_SIGNED_MANIFEST, api.MANIFEST_HMAC_KEY, api.MANIFEST_SIGNATURE_PATH = original_required, original_key, original_signature_path
    asyncio.run(verify_startup())
    checks.append("missing/unmanifested artifacts and valid/invalid HMAC/Ed25519 signed-manifest startup")
    print("Contract checks passed:", len(checks))
    for name in checks:
        print("PASS", name)
    return {"status": "passed", "checks": checks}


if __name__ == "__main__":
    main()
