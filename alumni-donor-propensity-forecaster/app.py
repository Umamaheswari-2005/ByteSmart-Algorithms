"""FastAPI service for alumni donor propensity predictions.

Scores are model outputs on synthetic development data, not validated donation
probabilities. Production use requires institutional outcome and governance review.
"""
from __future__ import annotations

import logging
import math
import os
import stat
import hashlib
import hmac
import json
import sqlite3
import importlib.metadata
import subprocess
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = "Alumni-Donor-Propensity-Forecaster-model_pipeline.pkl"
DEFAULT_MODEL_PATH = BASE_DIR / "model" / MODEL_FILE
MODEL_PATH = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)).expanduser().resolve()
REFERENCE_DATE = date.fromisoformat(os.environ.get("REFERENCE_DATE", "2026-12-31"))
REFERENCE_YEAR = REFERENCE_DATE.year
MIN_AGE = int(os.environ.get("MIN_AGE", "18"))
MAX_AGE = int(os.environ.get("MAX_AGE", "100"))
MIN_GRADUATION_YEAR = int(os.environ.get("MIN_GRADUATION_YEAR", "1980"))
MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", "100"))
MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", "1048576"))
RATE_LIMIT = int(os.environ.get("RATE_LIMIT", "60"))
RATE_WINDOW_SECONDS = int(os.environ.get("RATE_WINDOW_SECONDS", "60"))
MAX_CONTACTS_LAST_30_DAYS = int(os.environ.get("MAX_CONTACTS_LAST_30_DAYS", "3"))
MISSING_RATE_ALERT_THRESHOLD = float(os.environ.get("MISSING_RATE_ALERT_THRESHOLD", "0.10"))
FEATURE_DRIFT_ALERT_THRESHOLD = float(os.environ.get("FEATURE_DRIFT_ALERT_THRESHOLD", "0.10"))
SCORE_DRIFT_ALERT_THRESHOLD = float(os.environ.get("SCORE_DRIFT_ALERT_THRESHOLD", "10"))
OUTCOME_RATE_DRIFT_ALERT_THRESHOLD = float(os.environ.get("OUTCOME_RATE_DRIFT_ALERT_THRESHOLD", "0.10"))
MIN_OUTCOME_DRIFT_SAMPLE = int(os.environ.get("MIN_OUTCOME_DRIFT_SAMPLE", "30"))
TOP_K = int(os.environ.get("TOP_K", "0"))
TOP_N_PERCENT = float(os.environ.get("TOP_N_PERCENT", "0"))
DECISION_THRESHOLD = float(os.environ.get("DECISION_THRESHOLD", "0.5"))
REVIEWER_API_KEY = os.environ.get("REVIEWER_API_KEY")
ADMIN_API_KEY = os.environ.get("ADMIN_API_KEY")
REVIEWER_ACTOR_ID = os.environ.get("REVIEWER_ACTOR_ID", "configured-reviewer-service")
AUDIT_DB_PATH = Path(os.environ["AUDIT_DB_PATH"]).expanduser().resolve() if os.environ.get("AUDIT_DB_PATH") else None
APP_ENV = os.environ.get("APP_ENV", os.environ.get("ENVIRONMENT", "development")).lower()
MANIFEST_PATH = BASE_DIR / "sha256-checksums.txt"
MANIFEST_SIGNATURE_PATH = Path(os.environ.get("MODEL_MANIFEST_SIGNATURE_PATH", BASE_DIR / "sha256-checksums.txt.sig")).expanduser().resolve()
MANIFEST_PUBLIC_KEY = os.environ.get("MODEL_MANIFEST_PUBLIC_KEY")
MANIFEST_HMAC_KEY = os.environ.get("MODEL_MANIFEST_HMAC_KEY")
REQUIRE_SIGNED_MANIFEST = os.environ.get("REQUIRE_SIGNED_MANIFEST", "1" if APP_ENV == "production" else "0").strip().lower() not in {"0", "false", "no"}
manifest_signature_verified = False
DEFAULT_ENGAGEMENT_WEIGHTS = {"events": 0.30, "email_open_rate": 0.30, "newsletter": 0.15, "volunteer": 0.15, "interaction_recency": 0.10}
ENGAGEMENT_WEIGHTS = json.loads(os.environ["ENGAGEMENT_WEIGHTS_JSON"]) if os.environ.get("ENGAGEMENT_WEIGHTS_JSON") else DEFAULT_ENGAGEMENT_WEIGHTS.copy()
if set(ENGAGEMENT_WEIGHTS) != set(DEFAULT_ENGAGEMENT_WEIGHTS) or any(not math.isfinite(float(v)) or float(v) < 0 for v in ENGAGEMENT_WEIGHTS.values()) or abs(sum(float(v) for v in ENGAGEMENT_WEIGHTS.values()) - 1.0) > 1e-9:
    raise ValueError("ENGAGEMENT_WEIGHTS_JSON must define five nonnegative weights summing to 1")
logger = logging.getLogger("uvicorn.error")
model: Any | None = None
model_load_error: str | None = None
model_integrity_ok = False
artifact_sha256: str | None = None
model_metadata: dict[str, Any] = {}
inference_lock = threading.RLock()
rate_lock = threading.Lock()
rate_events: dict[str, list[float]] = {}
monitor = {"requests": 0, "predictions": 0, "errors": 0, "batches": 0, "scores": [], "latencies_ms": [], "categories": {"High": 0, "Medium": 0, "Low": 0}, "missing_history": 0, "unknown_categories": 0, "feature_input_count": 0, "feature_missing_counts": {}}

PositiveInt = Annotated[int, Field(ge=0)]
MONITORED_FIELDS = ("age", "events_attended", "emails_received", "emails_opened", "newsletter_clicks", "volunteer_events", "previous_donations", "total_donation_amount", "donation_frequency", "days_since_last_donation", "career_level", "industry", "days_since_last_interaction", "do_not_contact", "opt_out", "outreach_contacts_last_30_days")


class AlumniInput(BaseModel):
    """Raw alumni features expected by the saved training pipeline."""

    model_config = ConfigDict(extra="forbid")

    graduation_year: int = Field(ge=MIN_GRADUATION_YEAR, le=9999)
    as_of_date: date | None = None
    age: int = Field(ge=MIN_AGE, le=MAX_AGE)
    events_attended: PositiveInt | None = Field(default=None, le=10)
    emails_received: int | None = Field(default=None, ge=0, le=1000)
    emails_opened: int | None = Field(default=None, ge=0, le=1000)
    newsletter_clicks: PositiveInt | None = Field(default=None, le=1000)
    volunteer_events: PositiveInt | None = Field(default=None, le=100)
    previous_donations: PositiveInt | None = Field(default=None, le=1000)
    total_donation_amount: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    donation_frequency: PositiveInt | None = Field(default=None, le=1000)
    days_since_last_donation: PositiveInt | None = Field(default=None, le=10000)
    donation_history_status: str = Field(default="complete", pattern="^(complete|verified_zero|incomplete|unavailable|new_alumnus)$")
    do_not_contact: bool | None = None
    opt_out: bool | None = None
    outreach_contacts_last_30_days: int | None = Field(default=None, ge=0, le=1000)
    career_level: str | None = Field(default=None, min_length=1, max_length=80)
    industry: str | None = Field(default=None, min_length=1, max_length=100)
    days_since_last_interaction: PositiveInt | None = Field(default=None, le=10000)

    @field_validator("career_level", "industry", mode="before")
    @classmethod
    def normalize_categories(cls, value, info: ValidationInfo):
        if value is None:
            return None
        if not isinstance(value, str):
            return value
        cleaned = " ".join(value.split())
        vocabularies = {
            "career_level": {"entry": "Entry", "mid": "Mid", "senior": "Senior", "executive": "Executive"},
            "industry": {name.casefold(): name for name in ("Technology", "Finance", "Healthcare", "Education", "Manufacturing", "Other")},
        }
        return vocabularies[info.field_name].get(cleaned.casefold(), cleaned)

    @model_validator(mode="after")
    def validate_alumni_counts(self):
        if self.emails_opened is not None and self.emails_received is not None and self.emails_opened > self.emails_received:
            raise ValueError("emails_opened cannot exceed emails_received")
        if self.donation_frequency is not None and self.previous_donations is not None and self.donation_frequency > self.previous_donations:
            raise ValueError("donation_frequency cannot exceed previous_donations")
        if self.previous_donations == 0 and self.total_donation_amount not in (None, 0):
            raise ValueError("total_donation_amount must be zero when previous_donations is zero")
        if self.emails_received == 0 and self.emails_opened not in (None, 0):
            raise ValueError("emails_opened must be zero when emails_received is zero")
        reference_year = (self.as_of_date or REFERENCE_DATE).year
        if self.graduation_year > reference_year:
            raise ValueError("graduation_year cannot be after the prediction reference date")
        if self.age < MIN_AGE or self.age > MAX_AGE:
            raise ValueError(f"age must be between {MIN_AGE} and {MAX_AGE}")
        if self.donation_history_status == "verified_zero" and any(v not in (None, 0) for v in (self.previous_donations, self.donation_frequency, self.total_donation_amount)):
            raise ValueError("verified_zero history requires zero donation values")
        return self


class FeedbackEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_type: Literal["review", "outcome"]
    reference_id: str = Field(min_length=1, max_length=160)
    review_status: Literal["pending", "approved", "rejected", "overridden"] | None = None
    old_value: str | None = Field(default=None, max_length=200)
    new_value: str | None = Field(default=None, max_length=200)
    reason: str = Field(min_length=1, max_length=500)
    outcome: int | None = Field(default=None, ge=0, le=1)
    prediction_cutoff: date | None = None
    outcome_observed_through: date | None = None
    model_version: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_event(self):
        if self.event_type == "review" and self.review_status is None:
            raise ValueError("review events require a review_status")
        if self.event_type == "outcome" and self.outcome is None:
            raise ValueError("outcome events require an observed binary outcome")
        if self.event_type == "outcome":
            if self.prediction_cutoff is None or self.outcome_observed_through is None:
                raise ValueError("outcome events require prediction_cutoff and outcome_observed_through")
            minimum_end = (pd.Timestamp(self.prediction_cutoff) + pd.DateOffset(years=1)).date()
            if self.outcome_observed_through < minimum_end:
                raise ValueError("outcome feedback requires a complete 12-month observation window")
        return self


def load_signed_production_evidence() -> dict[str, Any] | None:
    evidence_path = os.environ.get("PRODUCTION_EVIDENCE_PATH")
    signature_path = os.environ.get("PRODUCTION_EVIDENCE_SIGNATURE_PATH")
    if not evidence_path or not signature_path or not MANIFEST_PUBLIC_KEY:
        return None
    evidence_file, signature_file = Path(evidence_path).expanduser().resolve(), Path(signature_path).expanduser().resolve()
    if BASE_DIR in evidence_file.parents or BASE_DIR in signature_file.parents or not evidence_file.is_file() or not signature_file.is_file():
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="adpf-evidence-") as temp_dir:
            public_path = Path(temp_dir) / "evidence-public.pem"
            public_path.write_text(MANIFEST_PUBLIC_KEY, encoding="ascii")
            checked = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(public_path), "-sigfile", str(signature_file), "-rawin", "-in", str(evidence_file)], capture_output=True, check=False)
        if checked.returncode != 0:
            return None
        record = json.loads(evidence_file.read_text(encoding="utf-8"))
        return record if isinstance(record, dict) and record.get("model_sha256") == artifact_sha256 else None
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return None


def production_gate_status() -> dict[str, bool]:
    evidence = load_signed_production_evidence() or {}
    approved_threshold = evidence.get("decision_threshold")
    threshold_ok = bool(evidence.get("thresholds_approved"))
    try:
        threshold_ok = threshold_ok and approved_threshold is not None and float(approved_threshold) == DECISION_THRESHOLD
    except ValueError:
        threshold_ok = False
    audit_path_ok = AUDIT_DB_PATH is not None and BASE_DIR not in AUDIT_DB_PATH.parents
    versions = model_metadata.get("library_versions", {})
    version_packages = {"numpy": "numpy", "pandas": "pandas", "scikit-learn": "scikit-learn", "xgboost": "xgboost", "catboost": "catboost", "fastapi": "fastapi"}
    versions_ok = bool(versions) and all(versions.get(name) == importlib.metadata.version(package) for name, package in version_packages.items())
    lock_path = BASE_DIR / "uv.lock"
    lock_ok = lock_path.is_file() and model_metadata.get("dependency_lock_sha256") == hashlib.sha256(lock_path.read_bytes()).hexdigest()
    return {
        "signed_model": model is not None and model_integrity_ok and manifest_signature_verified,
        "pinned_dependencies": versions_ok and lock_ok,
        "feature_configuration": model_metadata.get("feature_configuration", {}).get("engagement_weights") == ENGAGEMENT_WEIGHTS,
        "signed_evidence_record": bool(evidence),
        "authorised_real_training_data": model_metadata.get("dataset_source", "").startswith("institutional") and bool(model_metadata.get("institutional_data_approval_id")) and bool(evidence.get("authorised_real_training_data")),
        "temporal_evaluation": model_metadata.get("temporal_evaluation_status") == "approved_pass" and evidence.get("temporal_evaluation_status") == "approved_pass",
        "independent_calibration": model_metadata.get("calibration_status") == "approved_independent" and evidence.get("calibration_status") == "approved_independent",
        "approved_thresholds": threshold_ok,
        "fairness_review": bool(evidence.get("fairness_review_approved")),
        "privacy_approval": bool(evidence.get("privacy_approved")),
        "security_approval": bool(evidence.get("security_approved")),
        "role_keys": all(active_key_count(role, require_expiry=True) > 0 for role in ("reviewer", "admin")),
        "shared_rate_limiter": False,
        "tls_proxy": bool(evidence.get("tls_proxy_verified")),
        "restricted_network": bool(evidence.get("network_restriction_verified")),
        "dependency_scan": bool(evidence.get("dependency_scan_approved")),
        "load_test": bool(evidence.get("load_test_approved")),
        "external_audit_store": audit_path_ok,
        "outreach_policy": bool(evidence.get("outreach_policy_approved")),
    }


def role_keys(role: str) -> list[dict[str, Any]]:
    raw = os.environ.get("API_KEY_ROTATION_JSON")
    if raw:
        try:
            value = json.loads(raw).get(role, [])
            return value if isinstance(value, list) else []
        except (ValueError, AttributeError):
            return []
    legacy = {"reviewer": REVIEWER_API_KEY, "admin": ADMIN_API_KEY}.get(role)
    return [{"id": f"legacy-{role}", "key": legacy, "expires_at": None}] if legacy else []


def active_key_count(role: str, require_expiry: bool = False) -> int:
    now = datetime.now(timezone.utc)
    count = 0
    for item in role_keys(role):
        try:
            expires = item.get("expires_at")
            if not item.get("id") or not item.get("key") or (require_expiry and not expires):
                continue
            if expires:
                expiry = datetime.fromisoformat(expires.replace("Z", "+00:00"))
                if expiry.tzinfo is None or expiry <= now:
                    continue
            not_before = item.get("not_before")
            if not_before and datetime.fromisoformat(not_before.replace("Z", "+00:00")) > now:
                continue
            count += 1
        except (AttributeError, TypeError, ValueError):
            continue
    return count


def matching_key_id(role: str, provided: str) -> str | None:
    now = datetime.now(timezone.utc)
    match = None
    for item in role_keys(role):
        try:
            expires = item.get("expires_at")
            not_before = item.get("not_before")
            valid_time = True
            if expires:
                expiry = datetime.fromisoformat(expires.replace("Z", "+00:00"))
                valid_time = expiry.tzinfo is not None and expiry > now
            if not_before:
                start = datetime.fromisoformat(not_before.replace("Z", "+00:00"))
                valid_time = valid_time and start.tzinfo is not None and start <= now
            equal = hmac.compare_digest(str(provided), str(item.get("key", "")))
            if equal and valid_time:
                match = str(item.get("id"))
        except (AttributeError, TypeError, ValueError):
            continue
    return match


def production_gate_failures() -> list[str]:
    return [name for name, passed in production_gate_status().items() if not passed] if APP_ENV == "production" else []


def initialize_audit_store() -> None:
    if AUDIT_DB_PATH is None:
        return
    if AUDIT_DB_PATH == BASE_DIR or BASE_DIR in AUDIT_DB_PATH.parents:
        raise ValueError("AUDIT_DB_PATH must be outside the project directory")
    AUDIT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(AUDIT_DB_PATH) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS audit_events (event_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, actor_role TEXT NOT NULL, actor_id TEXT NOT NULL, event_type TEXT NOT NULL, reference_id TEXT NOT NULL, review_status TEXT, old_value TEXT, new_value TEXT, reason TEXT NOT NULL, outcome INTEGER, model_version TEXT NOT NULL, prediction_cutoff TEXT, outcome_observed_through TEXT)")
        existing = {row[1] for row in connection.execute("PRAGMA table_info(audit_events)")}
        for name in ("prediction_cutoff", "outcome_observed_through"):
            if name not in existing:
                connection.execute(f"ALTER TABLE audit_events ADD COLUMN {name} TEXT")
        connection.execute("CREATE TRIGGER IF NOT EXISTS audit_events_no_update BEFORE UPDATE ON audit_events BEGIN SELECT RAISE(ABORT, 'append-only audit'); END")
        connection.execute("CREATE TRIGGER IF NOT EXISTS audit_events_no_delete BEFORE DELETE ON audit_events BEGIN SELECT RAISE(ABORT, 'append-only audit'); END")
        connection.commit()
    os.chmod(AUDIT_DB_PATH, 0o600)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model, model_load_error, model_integrity_ok, artifact_sha256, model_metadata, manifest_signature_verified, ENGAGEMENT_WEIGHTS
    try:
        initialize_audit_store()
        if not MODEL_PATH.is_file():
            raise FileNotFoundError("Model artifact is unavailable")
        if MODEL_PATH.parent != (BASE_DIR / "model").resolve() and os.environ.get("ALLOW_EXTERNAL_MODEL_PATH") != "1":
            raise ValueError("MODEL_PATH must point to the approved model directory")
        if stat.S_IMODE(MODEL_PATH.stat().st_mode) & 0o022:
            raise PermissionError("Model artifact is group/world writable")
        if not MANIFEST_PATH.is_file() or stat.S_IMODE(MANIFEST_PATH.stat().st_mode) & 0o022:
            raise PermissionError("Artifact manifest is unavailable or group/world writable")
        manifest_signature_verified = False
        if APP_ENV == "production":
            if not MANIFEST_PUBLIC_KEY or not MANIFEST_SIGNATURE_PATH.is_file():
                raise ValueError("Production requires an Ed25519-signed manifest and public key")
            with tempfile.TemporaryDirectory(prefix="adpf-verify-") as temp_dir:
                public_key_path = Path(temp_dir) / "manifest-public.pem"
                public_key_path.write_text(MANIFEST_PUBLIC_KEY, encoding="ascii")
                verify = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(public_key_path), "-sigfile", str(MANIFEST_SIGNATURE_PATH), "-rawin", "-in", str(MANIFEST_PATH)], capture_output=True, check=False)
            if verify.returncode != 0:
                raise ValueError("Ed25519 artifact manifest signature verification failed")
            manifest_signature_verified = True
        elif REQUIRE_SIGNED_MANIFEST or MANIFEST_HMAC_KEY:
            if not MANIFEST_HMAC_KEY or not MANIFEST_SIGNATURE_PATH.is_file():
                raise ValueError("A signed artifact manifest and verification key are required")
            actual_signature = hmac.new(MANIFEST_HMAC_KEY.encode("utf-8"), MANIFEST_PATH.read_bytes(), hashlib.sha256).hexdigest()
            expected_signature = MANIFEST_SIGNATURE_PATH.read_text(encoding="ascii").strip()
            if not hmac.compare_digest(actual_signature, expected_signature):
                raise ValueError("Artifact manifest signature verification failed")
            manifest_signature_verified = True
        expected = {}
        if MANIFEST_PATH.is_file():
            for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    expected[parts[1].strip().lstrip("*./")] = parts[0].lower()
        relative = MODEL_PATH.relative_to(BASE_DIR).as_posix()
        expected_hash = expected.get(relative)
        actual_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        if not expected_hash or not hmac.compare_digest(actual_hash, expected_hash):
            raise ValueError("Model integrity verification failed")
        run_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".run.json")
        run_relative = run_path.relative_to(BASE_DIR).as_posix()
        run_expected = expected.get(run_relative)
        if not run_path.is_file() or not run_expected or not hmac.compare_digest(hashlib.sha256(run_path.read_bytes()).hexdigest(), run_expected):
            raise ValueError("Model run metadata integrity verification failed")
        if stat.S_IMODE(run_path.stat().st_mode) & 0o022:
            raise PermissionError("Model run metadata is group/world writable")
        run_metadata = json.loads(run_path.read_text(encoding="utf-8"))
        if run_metadata.get("model_sha256") != actual_hash:
            raise ValueError("Model and run metadata hashes do not match")
        saved_weights = run_metadata.get("feature_configuration", {}).get("engagement_weights")
        if not isinstance(saved_weights, dict) or set(saved_weights) != set(DEFAULT_ENGAGEMENT_WEIGHTS) or any(not math.isfinite(float(v)) or float(v) < 0 for v in saved_weights.values()) or abs(sum(float(v) for v in saved_weights.values()) - 1.0) > 1e-9:
            raise ValueError("Model run metadata has invalid engagement weights")
        if os.environ.get("ENGAGEMENT_WEIGHTS_JSON") and {k: float(v) for k, v in ENGAGEMENT_WEIGHTS.items()} != {k: float(v) for k, v in saved_weights.items()}:
            raise ValueError("Configured engagement weights do not match model training metadata")
        model = joblib.load(MODEL_PATH)
        if not callable(getattr(model, "predict", None)) or not callable(getattr(model, "predict_proba", None)):
            raise TypeError("Saved object must expose predict() and predict_proba()")
        model_load_error = None
        model_integrity_ok = True
        artifact_sha256 = actual_hash
        model_metadata = run_metadata
        ENGAGEMENT_WEIGHTS = {k: float(v) for k, v in saved_weights.items()}
        logger.info("Alumni donor model loaded and integrity verified")
    except Exception as exc:
        model = None
        model_load_error = f"{type(exc).__name__}: {exc}"
        model_integrity_ok = False
        artifact_sha256 = None
        model_metadata = {}
        manifest_signature_verified = False
        logger.error("Model startup verification failed (%s)", type(exc).__name__)
    yield
    model = None


app = FastAPI(
    title="Alumni Donor Propensity Forecaster",
    version="1.0.0",
    description="Estimates whether an alumnus is likely to donate in the next 12 months.",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def safe_validation_error(_: Request, exc: RequestValidationError):
    """Return schema diagnostics without echoing submitted personal values."""
    safe_errors = [{"loc": list(error.get("loc", ())), "msg": error.get("msg", "Invalid request"), "type": error.get("type", "value_error")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": safe_errors})


@app.middleware("http")
async def request_guards(request: Request, call_next):
    tracked_prediction = request.method == "POST" and request.url.path == "/predict"
    tracked_limited = tracked_prediction or (request.method == "POST" and request.url.path == "/feedback")
    started = time.monotonic()
    if tracked_prediction:
        monitor["requests"] += 1

    def reject(status_code: int, detail: str):
        if tracked_prediction:
            monitor["errors"] += 1
            monitor["latencies_ms"].append((time.monotonic() - started) * 1000)
        return JSONResponse(status_code=status_code, content={"detail": detail})

    if tracked_limited:
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > MAX_BODY_BYTES:
            return reject(413, "Request payload exceeds the configured limit.")
        if not content_length:
            body = await request.body()
            if len(body) > MAX_BODY_BYTES:
                return reject(413, "Request payload exceeds the configured limit.")
        now = time.monotonic()
        client = request.client.host if request.client else "unknown"
        with rate_lock:
            events = [t for t in rate_events.get(client, []) if now - t < RATE_WINDOW_SECONDS]
            if len(events) >= RATE_LIMIT:
                rate_events[client] = events
                return reject(429, "Request rate limit exceeded.")
            events.append(now)
            rate_events[client] = events
        started = time.monotonic()
    else:
        started = time.monotonic()
    protected = (request.method == "POST" and request.url.path == "/predict") or request.url.path == "/monitoring"
    if protected:
        if request.method == "POST" and request.url.path == "/predict" and production_gate_failures():
            return reject(503, "Production release gates are not satisfied.")
        if MAX_BATCH_SIZE < 1 or MAX_BODY_BYTES < 1 or RATE_LIMIT < 1 or RATE_WINDOW_SECONDS < 1 or not 0 < DECISION_THRESHOLD < 1:
            return reject(503, "Prediction service configuration is invalid.")
    response = await call_next(request)
    if tracked_prediction:
        monitor["latencies_ms"].append((time.monotonic() - started) * 1000)
        del monitor["latencies_ms"][:-10000]
        if response.status_code >= 400:
            monitor["errors"] += 1
    return response


def engineer_features(frame: pd.DataFrame, reference_year: int = REFERENCE_YEAR) -> pd.DataFrame:
    """Apply the exact feature engineering used by the training pipeline."""
    result = frame.copy()
    for column, default in (("previous_donations", 0), ("total_donation_amount", 0.0), ("donation_frequency", 0), ("days_since_last_donation", 10000)):
        if column not in result:
            result[column] = default
        else:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    result["donation_history_known"] = result.get("donation_history_status", pd.Series("complete", index=result.index)).isin(["complete", "verified_zero"]).astype(int)
    for column in ("events_attended", "emails_received", "emails_opened", "newsletter_clicks", "volunteer_events", "days_since_last_interaction"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["years_since_graduation"] = reference_year - result["graduation_year"]
    rate_missing = result["emails_received"].isna() | result["emails_opened"].isna()
    result["email_open_rate"] = np.where(rate_missing, np.nan, np.where(
        result["emails_received"] > 0,
        result["emails_opened"] / result["emails_received"], 0.0)).clip(0, 1)
    donation_average_missing = result["previous_donations"].isna() | result["total_donation_amount"].isna()
    result["average_donation_amount"] = np.where(donation_average_missing, np.nan, np.where(
        result["previous_donations"] > 0,
        result["total_donation_amount"] / result["previous_donations"], 0.0))
    result["donation_recency_score"] = 1 / (1 + result["days_since_last_donation"])
    result["event_engagement"] = (result["events_attended"] / 10).clip(0, 1)
    result["newsletter_engagement"] = (result["newsletter_clicks"] / 15).clip(0, 1)
    result["volunteer_engagement"] = (result["volunteer_events"] / 5).clip(0, 1)
    result["interaction_recency"] = (1 - result["days_since_last_interaction"] / 500).clip(0, 1)
    result["engagement_score"] = (ENGAGEMENT_WEIGHTS["events"] * result["event_engagement"]
        + ENGAGEMENT_WEIGHTS["email_open_rate"] * result["email_open_rate"]
        + ENGAGEMENT_WEIGHTS["newsletter"] * result["newsletter_engagement"]
        + ENGAGEMENT_WEIGHTS["volunteer"] * result["volunteer_engagement"]
        + ENGAGEMENT_WEIGHTS["interaction_recency"] * result["interaction_recency"]) * 100
    return result


def _score_one(alumni: AlumniInput) -> dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=503, detail="Prediction service is temporarily unavailable")
    raw = alumni.model_dump()
    monitor["feature_input_count"] += 1
    for field_name in MONITORED_FIELDS:
        if raw.get(field_name) is None:
            monitor["feature_missing_counts"][field_name] = monitor["feature_missing_counts"].get(field_name, 0) + 1
    known_career = {"Entry", "Mid", "Senior", "Executive"}
    known_industry = {"Technology", "Finance", "Healthcare", "Education", "Manufacturing", "Other"}
    unknown_category = raw["career_level"] not in known_career or raw["industry"] not in known_industry
    if unknown_category:
        monitor["unknown_categories"] += 1
    history_unavailable = raw["donation_history_status"] in {"unavailable", "new_alumnus", "incomplete"} or any(raw[k] is None for k in ("previous_donations", "total_donation_amount", "donation_frequency", "days_since_last_donation"))
    missing_critical = any(raw[k] is None for k in ("events_attended", "emails_received", "emails_opened", "newsletter_clicks", "volunteer_events", "days_since_last_interaction", "career_level", "industry"))
    reference_year = (alumni.as_of_date or REFERENCE_DATE).year
    years_since_graduation = reference_year - raw["graduation_year"]
    inconsistent_profile = raw["age"] + 1 < years_since_graduation
    insufficient = history_unavailable or missing_critical
    raw["donation_history_status"] = raw["donation_history_status"]
    features = engineer_features(pd.DataFrame([raw]), reference_year=reference_year)
    with inference_lock:
        probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    if 1 not in classes and True not in classes:
        raise HTTPException(status_code=503, detail="Model does not contain the configured positive class")
    positive_index = classes.index(1) if 1 in classes else classes.index(True)
    probability = float(probabilities[positive_index])
    if not np.isfinite(probability) or probability < 0 or probability > 1:
        raise HTTPException(status_code=503, detail="Model returned an invalid probability")
    prediction = int(probability >= DECISION_THRESHOLD)
    if insufficient:
        probability = None
        prediction = 0
        monitor["missing_history"] += 1
    score = 50.0 if insufficient else probability * 100
    if score >= 80:
        category, interpretation = "High", "High propensity band; score is not independently validated"
    elif score >= 50:
        category, interpretation = "Medium", "Medium propensity band; score is not independently validated"
    else:
        category, interpretation = "Low", "Low propensity band; score is not independently validated"
    suppression_missing = raw["do_not_contact"] is None or raw["opt_out"] is None or raw["outreach_contacts_last_30_days"] is None
    outreach_suppressed = raw["do_not_contact"] is True or raw["opt_out"] is True
    outreach_frequency_limit = raw["outreach_contacts_last_30_days"] is not None and raw["outreach_contacts_last_30_days"] >= MAX_CONTACTS_LAST_30_DAYS
    outreach_eligible = not suppression_missing and not outreach_suppressed and not outreach_frequency_limit
    monitor["scores"].append(score)
    monitor["predictions"] += 1
    monitor["categories"][category] += 1
    del monitor["scores"][:-10000]
    explanation = {"basis": "Neutral cold-start fallback; no donation-history evidence used.", "contributions": [], "causal_claim": False}
    if not insufficient:
        try:
            preprocessor = model.named_steps["preprocessor"]
            estimator = model.named_steps["model"]
            transformed = preprocessor.transform(features)
            values = transformed.toarray()[0] if hasattr(transformed, "toarray") else np.asarray(transformed)[0]
            weights = np.asarray(estimator.coef_)[0]
            names = preprocessor.get_feature_names_out()
            impacts = values * weights
            selected = np.argsort(np.abs(impacts))[-5:][::-1]
            explanation = {"basis": "Largest signed Logistic Regression feature contributions before probability transformation.",
                           "contributions": [{"feature": str(names[i]).replace("num__", "").replace("cat__", "").replace("_", " ").strip().title(), "direction": "positive" if impacts[i] >= 0 else "negative", "log_odds_contribution": round(float(impacts[i]), 4)} for i in selected],
                           "causal_claim": False}
        except (AttributeError, KeyError, TypeError, ValueError):
            explanation = {"basis": "Model prediction; feature contribution details unavailable.", "contributions": [], "causal_claim": False}
    return {
        "prediction": prediction,
        "donation_probability": round(probability, 4) if probability is not None else None,
        "propensity_score": round(score, 2),
        "category": category,
        "interpretation": interpretation,
        "score_interpretation": "Insufficient-evidence fallback score, not a donation probability." if insufficient else f"{model_metadata.get('dataset_source', 'development')} model score; probability calibration is not established.",
        "prediction_status": "fallback_insufficient_data" if insufficient else "model_prediction_unvalidated",
        "decision_threshold": DECISION_THRESHOLD,
        "model_version": f"{model_metadata.get('model_version', 'unknown')}-{(artifact_sha256 or 'unverified')[:12]}",
        "reference_date": str(alumni.as_of_date or REFERENCE_DATE),
        "review_required": insufficient or unknown_category or inconsistent_profile or suppression_missing,
        "review_reason": "; ".join(reason for reason, active in (("Donation history is incomplete, missing, or unavailable", history_unavailable), ("Critical engagement or profile information is missing", missing_critical), ("Unseen categorical value; model encodes it as unknown", unknown_category), ("Age and graduation year appear inconsistent; staff review required", inconsistent_profile), ("Outreach suppression data is missing", suppression_missing)) if active) or None,
        "outreach_eligible": outreach_eligible,
        "outreach_eligibility_status": "eligible" if outreach_eligible else "suppression_data_missing" if suppression_missing else "suppressed" if outreach_suppressed else "contact_frequency_limit",
        "explanation": explanation,
    }


@app.get("/")
def home():
    return {
        "service": "Alumni Donor Propensity Forecaster",
        "status": "running",
        "port": int(os.environ.get("PORT", "9104")),
        "endpoints": {"health": "GET /health", "predict": "POST /predict (no scoring credential required)", "model_info": "GET /model-info", "monitoring": "GET /monitoring", "feedback": "POST /feedback (reviewer/admin bearer credential and audit storage required)", "docs": "/docs"},
    }


@app.get("/health")
def health():
    gate_status = production_gate_status() if APP_ENV == "production" else {}
    gate_failures = [name for name, passed in gate_status.items() if not passed]
    ready = model is not None and model_integrity_ok and not gate_failures
    return {"status": "ready" if ready else "degraded", "application_available": True,
            "model_loaded": model is not None, "model_integrity_verified": model_integrity_ok,
            "prediction_ready": ready, "configuration_ready": MAX_BATCH_SIZE > 0 and MAX_BODY_BYTES > 0 and RATE_LIMIT > 0 and RATE_WINDOW_SECONDS > 0 and 0 < DECISION_THRESHOLD < 1 and TOP_K >= 0 and 0 <= TOP_N_PERCENT <= 100 and not (TOP_K and TOP_N_PERCENT) and 0 <= MISSING_RATE_ALERT_THRESHOLD <= 1,
            "dependencies_ready": True,
            "app_environment": APP_ENV, "production_gates": gate_status, "production_gate_failures": gate_failures,
            "validation": model_metadata.get("dataset_source", "development evidence unavailable")}


@app.get("/predict")
def predict_help():
    return {
        "message": "POST one alumni record or a JSON array of alumni records.",
        "required_fields": [name for name, field in AlumniInput.model_fields.items() if field.is_required()],
        "optional_fields": [name for name, field in AlumniInput.model_fields.items() if not field.is_required()],
        "maximum_batch_size": MAX_BATCH_SIZE,
        "maximum_payload_bytes": MAX_BODY_BYTES,
        "authentication_required": False,
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": "Alumni Donor Propensity Forecaster",
        "algorithm": type(model.named_steps.get("model")).__name__ if model is not None and hasattr(model, "named_steps") else "Unavailable",
        "model_version": f"{model_metadata.get('model_version', 'unknown')}-{(artifact_sha256 or 'unverified')[:12]}",
        "dataset_sha256": model_metadata.get("dataset_sha256"),
        "decision_threshold": DECISION_THRESHOLD,
        "model_loaded": model is not None,
        "integrity_verified": model_integrity_ok,
        "probability_calibration": "not established: no independent future-outcome data",
        "app_environment": APP_ENV,
        "production_gate_failures": production_gate_failures(),
    }


@app.get("/monitoring")
def monitoring():
    scores = monitor["scores"]
    latencies = monitor["latencies_ms"]
    missing_rates = {name: round(monitor["feature_missing_counts"].get(name, 0) / monitor["feature_input_count"], 4) for name in MONITORED_FIELDS} if monitor["feature_input_count"] else {}
    missing_alerts = [name for name, rate in missing_rates.items() if rate > MISSING_RATE_ALERT_THRESHOLD]
    baseline_missing = model_metadata.get("missing_value_rates", {})
    feature_drift = {name: round(rate - float(baseline_missing.get(name, 0.0)), 4) for name, rate in missing_rates.items()}
    feature_drift_alerts = [name for name, delta in feature_drift.items() if abs(delta) > FEATURE_DRIFT_ALERT_THRESHOLD]
    score_baseline = model_metadata.get("training_score_baseline", {})
    score_mean = round(sum(scores) / len(scores), 2) if scores else None
    score_delta = round(score_mean - score_baseline["mean"], 2) if score_mean is not None and score_baseline.get("mean") is not None else None
    outcome_summary = {"count": 0, "observed_rate": None, "cohorts": [], "drift_alert": False, "status": "not_assessed: verified outcomes unavailable"}
    if AUDIT_DB_PATH is not None and AUDIT_DB_PATH.is_file():
        try:
            with sqlite3.connect(AUDIT_DB_PATH) as connection:
                count, rate = connection.execute("SELECT COUNT(*), AVG(outcome) FROM audit_events WHERE event_type='outcome' AND outcome IS NOT NULL").fetchone()
                cohorts = connection.execute("SELECT strftime('%Y-%m', prediction_cutoff), COUNT(*), AVG(outcome) FROM audit_events WHERE event_type='outcome' AND outcome IS NOT NULL AND prediction_cutoff IS NOT NULL GROUP BY 1 ORDER BY 1").fetchall()
            eligible_cohorts = [{"cutoff_month": item[0], "count": int(item[1]), "observed_rate": float(item[2])} for item in cohorts if item[0] and item[1] >= MIN_OUTCOME_DRIFT_SAMPLE]
            drift_alert = len(eligible_cohorts) >= 2 and abs(eligible_cohorts[-1]["observed_rate"] - eligible_cohorts[-2]["observed_rate"]) > OUTCOME_RATE_DRIFT_ALERT_THRESHOLD
            outcome_summary = {"count": int(count), "observed_rate": float(rate) if rate is not None else None, "cohorts": eligible_cohorts, "minimum_cohort_sample": MIN_OUTCOME_DRIFT_SAMPLE, "drift_alert_threshold": OUTCOME_RATE_DRIFT_ALERT_THRESHOLD, "drift_alert": drift_alert, "status": "insufficient_temporal_cohorts" if len(eligible_cohorts) < 2 else "drift_alert" if drift_alert else "no_threshold_breach"}
        except sqlite3.Error:
            outcome_summary = {"count": 0, "observed_rate": None, "status": "audit_store_unavailable"}
    return {"request_count": monitor["requests"], "error_count": monitor["errors"],
            "prediction_count": monitor["predictions"], "batch_request_count": monitor["batches"],
            "recent_score_count": len(scores),
            "recent_score_mean": round(sum(scores) / len(scores), 2) if scores else None,
            "recent_category_counts": dict(monitor["categories"]),
            "recent_latency_p95_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else None,
            "missing_history_count": monitor["missing_history"],
            "feature_missing_rates": missing_rates,
            "missing_rate_alert_threshold": MISSING_RATE_ALERT_THRESHOLD,
            "missing_rate_alerts": missing_alerts,
            "feature_missing_rate_drift": feature_drift,
            "feature_drift_alert_threshold": FEATURE_DRIFT_ALERT_THRESHOLD,
            "feature_drift_alerts": feature_drift_alerts,
            "training_score_baseline": score_baseline,
            "recent_score_mean": score_mean,
            "score_mean_delta": score_delta,
            "score_drift_alert_threshold": SCORE_DRIFT_ALERT_THRESHOLD,
            "score_drift_alert": score_delta is not None and abs(score_delta) > SCORE_DRIFT_ALERT_THRESHOLD,
            "outcome_summary": outcome_summary,
            "unknown_category_count": monitor["unknown_categories"],
            "model_version": f"{model_metadata.get('model_version', 'unknown')}-{(artifact_sha256 or 'unverified')[:12]}", "model_integrity_verified": model_integrity_ok,
            "drift_status": "not_assessed: prediction distributions alone do not establish outcome drift"}


@app.post("/feedback")
def feedback(event: FeedbackEvent, request: Request):
    if AUDIT_DB_PATH is None:
        raise HTTPException(status_code=503, detail="Audit storage is not configured")
    authorization = request.headers.get("authorization", "")
    provided_key = authorization[7:].strip() if authorization.lower().startswith("bearer ") else ""
    role = "reviewer" if event.event_type == "review" else "admin"
    key_identity = matching_key_id(role, provided_key)
    if key_identity is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    initialize_audit_store()
    try:
        with sqlite3.connect(AUDIT_DB_PATH) as connection:
            actor_id = f"{REVIEWER_ACTOR_ID if role == 'reviewer' else 'configured-admin-service'}:{key_identity}"
            cursor = connection.execute("INSERT INTO audit_events (created_at, actor_role, actor_id, event_type, reference_id, review_status, old_value, new_value, reason, outcome, model_version, prediction_cutoff, outcome_observed_through) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (pd.Timestamp.now(tz="UTC").isoformat(), role, actor_id, event.event_type, event.reference_id, event.review_status, event.old_value, event.new_value, event.reason, event.outcome, event.model_version, str(event.prediction_cutoff) if event.prediction_cutoff else None, str(event.outcome_observed_through) if event.outcome_observed_through else None))
            event_id = cursor.lastrowid
    except (OSError, sqlite3.Error):
        logger.exception("Feedback audit write failed")
        raise HTTPException(status_code=503, detail="Audit storage is temporarily unavailable")
    return {"accepted": True, "audit_event_id": event_id, "persisted": True}


@app.post("/predict")
def predict(payload: Annotated[AlumniInput | list[AlumniInput], Body()]):
    is_batch = isinstance(payload, list)
    alumni_records = payload if is_batch else [payload]
    if not alumni_records:
        raise HTTPException(status_code=422, detail="The alumni batch cannot be empty.")
    if len(alumni_records) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=413, detail=f"Batch exceeds maximum size of {MAX_BATCH_SIZE} records.")
    if is_batch:
        monitor["batches"] += 1
    results = [_score_one(alumni) for alumni in alumni_records]
    if is_batch:
        if TOP_K < 0 or not 0 <= TOP_N_PERCENT <= 100 or (TOP_K and TOP_N_PERCENT):
            raise HTTPException(status_code=503, detail="Batch ranking configuration is invalid")
        ranked = sorted((index for index, result in enumerate(results) if result["donation_probability"] is not None), key=lambda index: (-results[index]["donation_probability"], index))
        selected_count = min(len(ranked), TOP_K if TOP_K else int(np.ceil(len(ranked) * TOP_N_PERCENT / 100)) if TOP_N_PERCENT else 0)
        ranks = {index: rank + 1 for rank, index in enumerate(ranked)}
        for index, result in enumerate(results):
            result["priority_rank"] = ranks.get(index)
            result["top_k_selected"] = index in set(ranked[:selected_count])
            result["ranking_status"] = "configured_top_k" if TOP_K else "configured_top_n_percent" if TOP_N_PERCENT else "ranking_not_configured"
    return results if is_batch else results[0]


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "9104")))
