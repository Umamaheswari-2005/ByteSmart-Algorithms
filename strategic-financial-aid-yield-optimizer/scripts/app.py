"""
Strategic Financial Aid Yield Optimizer - XGBoost prediction API (FastAPI).

No external services: every request is scored directly by the model (no cache,
no message queue).

IMPORTANT: the model is trained on SYNTHETIC data with a CIRCULAR label (the
label is generated from the inputs; Prompt A LB-01). Its probabilities are not
validated for real applicants and must not drive real aid decisions.

Endpoints:
    GET  /                  -> service info + list of every endpoint
    GET  /health            -> status, model version, data origin
    POST /predict           -> yield_probability, predicted_enrolled, model_version, data_origin

Run locally (from the project root, after training):
    MODEL_SHA256=<artifact sha256 printed by the train script> python scripts/app.py
    (default port 9101; PORT=3000 is still honoured, e.g. by docker-compose)

The model is a pickled scikit-learn pipeline. Because a pickle can execute code
when loaded, the service refuses to start unless the file's SHA-256 matches both
its manifest and MODEL_SHA256 (checked BEFORE the file is opened), and it opens
the file with a restricted unpickler that only allows the classes the model
contains. It also refuses to start unless the shared feature specification below
matches the one the model was trained with.
Self-contained: the feature specification and the safe model loader are included
in this file.
"""
import datetime
import hashlib
import json
import math
import os
import re
import uuid

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

# =============================================================================
# BEGIN SHARED FEATURE SPECIFICATION (v3.1.0)
# This block is copied IDENTICALLY into the dataset generator, the training
# script and app.py so that each file is self-contained. Do not edit one copy
# alone: feature_spec_fingerprint() hashes the constants AND sample outputs of
# derive() and encode(). The generator records the fingerprint next to the data,
# training refuses to run and the service refuses to start if their copy gives a
# different fingerprint (remediation A-05 safeguard for the single-file layout).
# =============================================================================
import hashlib
import json

import numpy as np
import pandas as pd

# Ordinal tier codes used by the trained model. Prompt A (CL-10) found the
# ordering unjustified; it is kept unchanged here because changing it requires
# retraining and a human decision (see remediation report).
TIER_MAPPING = {
    "Community College": 0,
    "Regional Comprehensive": 1,
    "R2 Doctoral": 2,
    "R1 Research": 3,
    "Liberal Arts College": 4,
}

LOCALE_CATEGORIES = ["City", "Suburb", "Town", "Rural"]
# pandas.get_dummies(drop_first=True) drops the alphabetically first category
# and appends the remaining dummies in alphabetical order.
LOCALE_BASELINE = "City"
LOCALE_DUMMY_CATEGORIES = sorted(c for c in LOCALE_CATEGORIES if c != LOCALE_BASELINE)

# Training-time aid rules (original generator L110-115, L506-519).
# PROVISIONAL at serving time pending reviewer decision Q3.
MAX_AID_SHARE_OF_COA = 0.95
NPIR_INCOME_FLOOR = 1000
NPIR_CLIP_MAX = 5.0

# Ordered model inputs, by name. Serving aligns to the model manifest by name.
MODEL_FEATURES = [
    "is_in_state", "student_aid_index", "adjusted_gross_income", "first_gen", "pell_eligible",
    "hs_gpa", "sat_act_percentile", "institutional_tier", "cost_of_attendance", "miles_from_campus",
    "fafsa_month_sin", "fafsa_month_cos", "demonstrated_interest", "merit_scholarship_amt",
    "need_grant_amt", "net_price", "net_price_to_income_ratio", "financial_aid_discount_rate",
    "unmet_financial_need_gap", "engagement_velocity",
] + [f"urban_centric_locale_{c}" for c in LOCALE_DUMMY_CATEGORIES]

DERIVED_FIELDS = ["net_price", "net_price_to_income_ratio", "financial_aid_discount_rate", "unmet_financial_need_gap"]


class FeatureAlignmentError(ValueError):
    """Raised when produced features and expected model features differ by name."""


def derive(cost_of_attendance, merit, need, sai, agi):
    """Derived aid quantities, computed exactly as in training.

    Works on scalars or numpy arrays. Returns a dict with total_aid_package,
    net_price, net_price_to_income_ratio (raw, before log1p),
    financial_aid_discount_rate and unmet_financial_need_gap.
    """
    coa = np.asarray(cost_of_attendance, dtype=float)
    total = np.clip(np.asarray(merit, dtype=float) + np.asarray(need, dtype=float), 0,
                    coa * MAX_AID_SHARE_OF_COA).round(0)
    net_price = np.clip(coa - total, 0, None).round(0)
    npir = (coa - total) / np.clip(np.asarray(agi, dtype=float), NPIR_INCOME_FLOOR, None)
    npir = np.clip(npir, 0, NPIR_CLIP_MAX).round(4)
    fadr = (total / coa).round(4)
    ufng = np.clip(coa - (np.asarray(sai, dtype=float) + total), 0, None).round(0)
    out = {"total_aid_package": total, "net_price": net_price, "net_price_to_income_ratio": npir,
           "financial_aid_discount_rate": fadr, "unmet_financial_need_gap": ufng}
    if np.ndim(coa) == 0:
        out = {k: float(v) for k, v in out.items()}
    return out


def encode(df):
    """Encode raw applicant columns into model columns (tier code, locale dummies, log1p NPIR).

    Only transforms the columns present; never adds placeholder values.
    """
    out = df.copy()
    if "institutional_tier" in out.columns:
        out["institutional_tier"] = out["institutional_tier"].map(TIER_MAPPING)
    if "urban_centric_locale" in out.columns:
        locale = out.pop("urban_centric_locale")
        for cat in LOCALE_DUMMY_CATEGORIES:
            out[f"urban_centric_locale_{cat}"] = (locale == cat).astype(int)
    if "net_price_to_income_ratio" in out.columns:
        out["net_price_to_income_ratio"] = np.log1p(out["net_price_to_income_ratio"])
    return out


def check_alignment(produced_columns, expected_columns):
    """Raise FeatureAlignmentError unless both name sets are identical."""
    produced, expected = list(produced_columns), list(expected_columns)
    missing = [c for c in expected if c not in produced]
    extra = [c for c in produced if c not in expected]
    if missing or extra:
        raise FeatureAlignmentError(
            f"Feature mismatch between preprocessing and model: missing={missing} unexpected={extra}")


def align(df, expected_columns):
    """Return df with columns in the expected order, after an exact name check."""
    check_alignment(df.columns, expected_columns)
    return df[list(expected_columns)]


ARTIFACT_FORMAT = "sklearn-pipeline-pickle"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_manifest_path(model_path):
    base, _ = os.path.splitext(model_path)
    return base + "-manifest.json"


def feature_spec_fingerprint():
    """SHA-256 over the feature constants and sample outputs of derive()/encode()."""
    probe_derive = derive([63000.0, 8000.0, 19000.0], [22000.0, 0.0, 1500.0], [18000.0, 9000.0, 6000.0],
                          [3200.0, -1500.0, 3200.0], [61000.0, 0.0, 58000.0])
    probe_raw = pd.DataFrame({
        "institutional_tier": list(TIER_MAPPING),
        "urban_centric_locale": ["City", "Suburb", "Town", "Rural", "City"],
        "net_price_to_income_ratio": [0.0, 0.377, 1.0, 5.0, 0.1],
    })
    encoded = encode(probe_raw)
    spec = {
        "TIER_MAPPING": TIER_MAPPING, "LOCALE_CATEGORIES": LOCALE_CATEGORIES, "LOCALE_BASELINE": LOCALE_BASELINE,
        "MODEL_FEATURES": MODEL_FEATURES, "DERIVED_FIELDS": DERIVED_FIELDS,
        "MAX_AID_SHARE_OF_COA": MAX_AID_SHARE_OF_COA, "NPIR_INCOME_FLOOR": NPIR_INCOME_FLOOR,
        "NPIR_CLIP_MAX": NPIR_CLIP_MAX, "ARTIFACT_FORMAT": ARTIFACT_FORMAT,
        "derive_probe": {k: [float(x) for x in v] for k, v in probe_derive.items()},
        "encode_probe": {"columns": list(encoded.columns),
                         "values": encoded.astype(float).round(12).to_numpy().tolist()},
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
# =============================================================================
# END SHARED FEATURE SPECIFICATION
# =============================================================================


# =============================================================================
# Safe model loading (formerly yield_model_io.py): verified, restricted pickle
# =============================================================================
import pickle  # noqa: E402

# The only classes the trained pipeline contains (recorded from the reviewed,
# byte-for-byte reproduced artifact). Anything else in a pickle is refused
# before it can be constructed or called.
ALLOWED_PICKLE_GLOBALS = frozenset({
    ("builtins", "bytearray"),
    ("builtins", "slice"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("sklearn.compose._column_transformer", "ColumnTransformer"),
    ("sklearn.pipeline", "Pipeline"),
    ("sklearn.preprocessing._function_transformer", "FunctionTransformer"),
    ("xgboost.core", "Booster"),
    ("xgboost.sklearn", "XGBClassifier"),
})


class ModelArtifactError(RuntimeError):
    """Raised when a model artifact is missing, unsafe or does not match its manifest."""


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that resolves only the allow-listed classes."""

    def find_class(self, module, name):
        if (module, name) not in ALLOWED_PICKLE_GLOBALS:
            raise ModelArtifactError(f"Refusing to load model: pickle references disallowed object {module}.{name}")
        return super().find_class(module, name)


def load_model(model_path, manifest_path, expected_sha256):
    """Load the pickled pipeline after integrity checks. Raises ModelArtifactError on any problem.

    Order matters: the SHA-256 is verified against MODEL_SHA256 and the manifest
    BEFORE the file is unpickled, and unpickling only resolves allow-listed classes.
    """
    if not expected_sha256:
        raise ModelArtifactError("MODEL_SHA256 is not set: the expected artifact hash must be supplied by deployment configuration")
    if not model_path or not os.path.isfile(model_path):
        raise ModelArtifactError(f"Model artifact not found: {model_path}")
    if not os.path.isfile(manifest_path):
        raise ModelArtifactError(f"Model manifest not found: {manifest_path}")
    with open(manifest_path) as f:
        manifest = json.load(f)
    if manifest.get("artifact_format") != ARTIFACT_FORMAT:
        raise ModelArtifactError(f"Unsupported artifact format: {manifest.get('artifact_format')!r}")
    actual = sha256_file(model_path)
    if actual != expected_sha256.strip().lower():
        raise ModelArtifactError(f"Artifact hash {actual} does not match MODEL_SHA256 {expected_sha256}")
    if actual != manifest.get("artifact_sha256"):
        raise ModelArtifactError(f"Artifact hash {actual} does not match manifest {manifest.get('artifact_sha256')}")
    with open(model_path, "rb") as f:
        model = RestrictedUnpickler(f).load()
    if not hasattr(model, "predict_proba"):
        raise ModelArtifactError("Loaded object has no predict_proba: not a classifier pipeline")
    if list(getattr(model, "feature_names_in_", [])) != list(manifest["feature_names"]):
        raise ModelArtifactError("Feature names stored in the artifact do not match the manifest")
    return model, manifest

# ---------------------------------------------------------------------------
# Core app config
# ---------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(APP_DIR, "..", "model", "strategic-financial-aid-yield-model-pipeline.pkl"))
MODEL_MANIFEST_PATH = os.environ.get("MODEL_MANIFEST_PATH", default_manifest_path(MODEL_PATH))
# Maximum accepted request body (bytes). PROVISIONAL default pending reviewer decision Q5.
MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", 1_000_000))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", os.path.join(APP_DIR, "..", "predictions"))
PORT = int(os.environ.get("PORT", 9101))

PERSIST_PREDICTIONS = os.environ.get("PERSIST_PREDICTIONS", "1").strip().lower() in {"1", "true", "yes", "on"}

# ---------------------------------------------------------------------------
# Load the trained model once, at process start-up. load_model refuses any
# artifact whose SHA-256 differs from MODEL_SHA256 or its manifest (checked
# before unpickling) and any pickle that references a non-allow-listed class;
# the alignment check refuses a model whose inputs differ (by name) from what
# preprocessing produces. Any failure stops the process.
# ---------------------------------------------------------------------------
model, MODEL_MANIFEST = load_model(MODEL_PATH, MODEL_MANIFEST_PATH, os.environ.get("MODEL_SHA256", ""))
FEATURE_COLUMNS = list(MODEL_MANIFEST["feature_names"])
check_alignment(MODEL_FEATURES, FEATURE_COLUMNS)
if MODEL_MANIFEST.get("feature_spec_sha256") != feature_spec_fingerprint():
    raise ModelArtifactError("Feature specification mismatch: this app.py's copy of the shared feature "
                             "specification differs from the one the model was trained with")
MODEL_VERSION = MODEL_MANIFEST["artifact_sha256"]
DATA_ORIGIN = ("SYNTHETIC_TRAINING_DATA" if MODEL_MANIFEST.get("training_data_origin") == "SYNTHETIC"
               else str(MODEL_MANIFEST.get("training_data_origin", "UNKNOWN")))
DECISION_THRESHOLD = 0.5  # unchanged from the original service


CATEGORICAL_FIELDS = ["institutional_tier", "urban_centric_locale"]
NUMERIC_FIELDS = [
    "is_in_state", "student_aid_index", "adjusted_gross_income", "first_gen",
    "pell_eligible", "hs_gpa", "sat_act_percentile", "cost_of_attendance",
    "miles_from_campus", "fafsa_month_sin", "fafsa_month_cos",
    "demonstrated_interest", "merit_scholarship_amt", "need_grant_amt",
    "net_price", "net_price_to_income_ratio", "financial_aid_discount_rate",
    "unmet_financial_need_gap", "engagement_velocity",
]
NULLABLE_NUMERIC_FIELDS = {"sat_act_percentile"}
REQUIRED_FIELDS = NUMERIC_FIELDS + CATEGORICAL_FIELDS

# Value rules taken only from the documented field meanings or from invariants
# (remediation A-04). GPA upper bound and SAI bounds await reviewer decision Q4.
BINARY_FIELDS = ["is_in_state", "first_gen", "pell_eligible"]
NON_NEGATIVE_FIELDS = [
    "adjusted_gross_income", "hs_gpa", "miles_from_campus", "merit_scholarship_amt",
    "need_grant_amt", "net_price", "net_price_to_income_ratio", "unmet_financial_need_gap",
    "engagement_velocity",
]
RANGE_FIELDS = {
    "financial_aid_discount_rate": (0.0, 1.0),
    "sat_act_percentile": (1.0, 99.0),
    "demonstrated_interest": (0.0, 100.0),
}
MONTH_CIRCLE_TOLERANCE = 0.001   # |sin^2 + cos^2 - 1|
MONTH_INTEGER_TOLERANCE = 0.01   # distance of the decoded month from a whole month
# Tolerances for caller-supplied derived fields (Prompt B TC-013 oracle).
DERIVED_TOLERANCE = {"net_price": 1.0, "unmet_financial_need_gap": 1.0,
                     "net_price_to_income_ratio": 0.001, "financial_aid_discount_rate": 0.001}

app = FastAPI(title="Strategic Financial Aid Yield Optimizer API")


# ---------------------------------------------------------------------------
# Preprocessing / validation
# ---------------------------------------------------------------------------
def preprocess_applicant_for_model(raw_df):
    """Raw applicant row(s) -> model-ready row(s), aligned to FEATURE_COLUMNS by name.

    Uses the same encoder as the training data (shared feature specification). Raises
    FeatureAlignmentError if any expected column is missing or any produced
    column is unexpected; nothing is zero-filled (remediation A-05).
    """
    return align(encode(raw_df), FEATURE_COLUMNS).astype(float)


def _month_problem(sin_v, cos_v):
    if abs(sin_v * sin_v + cos_v * cos_v - 1.0) > MONTH_CIRCLE_TOLERANCE:
        return "fafsa_month_sin/cos must lie on the unit circle (sin^2 + cos^2 = 1)"
    month = (math.degrees(math.atan2(sin_v, cos_v)) / 30.0) % 12
    if abs(month - round(month)) > MONTH_INTEGER_TOLERANCE:
        return f"fafsa_month_sin/cos decode to month {month:.2f}, not a whole month 1-12"
    return None


def validate_payload(payload):
    if not isinstance(payload, dict):
        return "Request body must be a JSON object of applicant features."

    missing = [f for f in REQUIRED_FIELDS if f not in payload]
    if missing:
        return f"Missing required fields: {missing}"

    bad_types = []
    for f in NUMERIC_FIELDS:
        v = payload.get(f)
        if v is None:
            if f not in NULLABLE_NUMERIC_FIELDS:
                bad_types.append(f)
        elif not isinstance(v, (int, float)) or isinstance(v, bool):
            bad_types.append(f)
    if bad_types:
        return f"These fields must be numeric (only sat_act_percentile may be null): {bad_types}"

    tier = payload.get("institutional_tier")
    if tier not in TIER_MAPPING:
        return f"institutional_tier must be one of {list(TIER_MAPPING)}, got {tier!r}"

    locale = payload.get("urban_centric_locale")
    if locale not in LOCALE_CATEGORIES:
        return f"urban_centric_locale must be one of {LOCALE_CATEGORIES}, got {locale!r}"

    problems = {}
    for f in NUMERIC_FIELDS:
        v = payload[f]
        if v is None:
            continue
        try:
            finite = math.isfinite(float(v))
        except OverflowError:
            finite = False
        if not finite:
            problems[f] = "must be a finite number"
    if problems:
        return f"Invalid values: {problems}"

    for f in BINARY_FIELDS:
        if payload[f] not in (0, 1):
            problems[f] = "must be 0 or 1"
    for f in NON_NEGATIVE_FIELDS:
        if payload[f] < 0:
            problems[f] = "must be >= 0"
    if payload["cost_of_attendance"] <= 0:
        problems["cost_of_attendance"] = "must be > 0"
    for f, (lo, hi) in RANGE_FIELDS.items():
        v = payload[f]
        if v is not None and not (lo <= v <= hi):
            problems[f] = f"must be between {lo:g} and {hi:g}"
    month_problem = _month_problem(payload["fafsa_month_sin"], payload["fafsa_month_cos"])
    if month_problem:
        problems["fafsa_month_sin/fafsa_month_cos"] = month_problem
    if problems:
        return f"Invalid values: {problems}"

    # Derived aid fields must agree with the server's computation (remediation A-03).
    expected = server_derived_fields(payload)
    for f in DERIVED_FIELDS:
        if abs(payload[f] - expected[f]) > DERIVED_TOLERANCE[f]:
            problems[f] = (f"inconsistent with cost_of_attendance, merit_scholarship_amt, need_grant_amt, "
                           f"student_aid_index and adjusted_gross_income: expected {expected[f]:g}, got {payload[f]:g}")
    if problems:
        return f"Invalid values: {problems}"

    return None


def server_derived_fields(payload):
    """Derived aid fields computed exactly as in training (shared derive())."""
    return derive(payload["cost_of_attendance"], payload["merit_scholarship_amt"], payload["need_grant_amt"],
                  payload["student_aid_index"], payload["adjusted_gross_income"])


def model_input_from_payload(payload):
    """The 21 request fields with derived aid fields replaced by server-computed values."""
    row = {f: payload[f] for f in REQUIRED_FIELDS}
    expected = server_derived_fields(payload)
    for f in DERIVED_FIELDS:
        row[f] = expected[f]
    return row


def save_prediction_output(payload, response_body):
    """Save one successful prediction in the ML UI pipeline envelope format."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    request_id = f"YO-{uuid.uuid4().hex[:12].upper()}"
    student_id = payload.get("student_id")
    student_name = payload.get("student_name") or payload.get("name")

    def filename_part(value):
        if value is None or not str(value).strip():
            return None
        safe = re.sub(r"[^\w-]+", "_", str(value).strip()).strip("_-")
        return safe[:100] or None

    filename_stem = filename_part(student_id) or filename_part(student_name) or request_id
    record = {
        "request_id": request_id,
        "input": {field: payload[field] for field in REQUIRED_FIELDS},
        "input_complete": True,
        "fields_not_recovered": [],
        "yield_probability": response_body["yield_probability"],
        "predicted_enrolled": response_body["predicted_enrolled"],
    }
    if student_id is not None and str(student_id).strip():
        record["student_id"] = str(student_id).strip()
    if student_name is not None and str(student_name).strip():
        record["student_name"] = str(student_name).strip()

    artifact = {
        "algorithm": {
            "name": "Strategic Financial Aid Yield Optimizer",
            "version": response_body.get("model_version", MODEL_VERSION),
            "entity_type": "admitted_student",
            "description": "Predicts the probability that an admitted student enrolls under a given financial aid offer",
            "data_origin": response_body.get("data_origin", DATA_ORIGIN),
        },
        "generated_at": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "fields": {
            "request_id": {"label": "Request ID", "description": "Unique identifier for this prediction request.", "type": "text"},
            "student_id": {"label": "Student ID", "description": "Student identifier supplied with the request, when available.", "type": "text"},
            "student_name": {"label": "Student Name", "description": "Student name supplied with the request, when available.", "type": "text"},
            "input_complete": {"label": "Input Complete", "description": "False when part of the request was not recovered from the source material.", "type": "text"},
            "fields_not_recovered": {"label": "Fields Not Recovered", "description": "Required request fields missing from this record's input.", "type": "string_list"},
            "yield_probability": {"label": "Yield Probability", "description": "Model probability (0-1) that the admitted student enrolls under this aid offer.", "type": "number"},
            "predicted_enrolled": {"label": "Predicted Enrolled", "description": "True when yield probability is 0.5 or above (fixed decision threshold).", "type": "text"},
            "input.urban_centric_locale": {"label": "Applicant Locale", "description": "Applicant home locale category supplied to the model.", "type": "text"},
            "input.institutional_tier": {"label": "Institutional Tier", "description": "Institution category supplied to the model.", "type": "text"},
            "input.is_in_state": {"label": "In State", "description": "Whether the applicant is a resident of the institution's state.", "type": "number"},
            "input.student_aid_index": {"label": "Student Aid Index", "description": "FAFSA-derived indicator of expected ability to pay, in USD.", "type": "number"},
            "input.adjusted_gross_income": {"label": "Adjusted Gross Income", "description": "Applicant household adjusted gross income, in USD.", "type": "number"},
            "input.first_gen": {"label": "First Generation", "description": "Whether the applicant is a first-generation college student (0 or 1).", "type": "number"},
            "input.pell_eligible": {"label": "Pell Eligible", "description": "Whether the applicant is Pell Grant eligible (0 or 1).", "type": "number"},
            "input.hs_gpa": {"label": "High School GPA", "description": "Applicant high-school grade point average.", "type": "number"},
            "input.sat_act_percentile": {"label": "SAT/ACT Percentile", "description": "SAT/ACT percentile; null represents a test-optional applicant.", "type": "number"},
            "input.cost_of_attendance": {"label": "Cost of Attendance", "description": "Annual estimated total cost of attendance, in USD.", "type": "number"},
            "input.miles_from_campus": {"label": "Miles from Campus", "description": "Distance between the applicant's home and campus, in miles.", "type": "number"},
            "input.fafsa_month_sin": {"label": "FAFSA Month Sine", "description": "Sine component of the cyclical FAFSA submission month encoding.", "type": "number"},
            "input.fafsa_month_cos": {"label": "FAFSA Month Cosine", "description": "Cosine component of the cyclical FAFSA submission month encoding.", "type": "number"},
            "input.demonstrated_interest": {"label": "Demonstrated Interest", "description": "Synthetic applicant interest measure, from 0 to 100.", "type": "number"},
            "input.merit_scholarship_amt": {"label": "Merit Scholarship Amount", "description": "Merit scholarship amount supplied to the model, in USD.", "type": "number"},
            "input.need_grant_amt": {"label": "Need Grant Amount", "description": "Need-based grant amount supplied to the model, in USD.", "type": "number"},
            "input.net_price": {"label": "Net Price", "description": "Cost of attendance remaining after aid, as supplied in the request.", "type": "number"},
            "input.net_price_to_income_ratio": {"label": "Net Price to Income Ratio", "description": "Net price divided by adjusted gross income; model preprocessing applies log1p.", "type": "number"},
            "input.financial_aid_discount_rate": {"label": "Financial Aid Discount Rate", "description": "Share of cost of attendance covered by aid, represented from 0 to 1.", "type": "number"},
            "input.unmet_financial_need_gap": {"label": "Unmet Financial Need Gap", "description": "Estimated financial need remaining after aid, in USD.", "type": "number"},
            "input.engagement_velocity": {"label": "Engagement Velocity", "description": "Synthetic measure of engagement frequency over the application period.", "type": "number"},
        },
        "records": [record],
    }
    filepath = os.path.join(OUTPUT_DIR, f"{filename_stem}.json")

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")

    return filepath


# ---------------------------------------------------------------------------
# Home page content
# ---------------------------------------------------------------------------
PREDICT_FIELDS = {
    "student_id": {
        "required": False,
        "meaning": "Optional student identifier used only for the saved prediction filename and record metadata.",
    },
    "student_name": {
        "required": False,
        "meaning": "Optional student name used only for the saved prediction filename and record metadata; name is accepted as an alias.",
    },
    "urban_centric_locale": {
        "required": True,
        "meaning": "Applicant's home locale category: City, Suburb, Town or Rural "
                   "(in the synthetic training data it is assigned per applicant; it is not the campus locale)",
    },
    "institutional_tier": {
        "required": True,
        "meaning": "One of: Community College, Regional Comprehensive, R2 Doctoral, R1 Research, Liberal Arts College",
    },
    "is_in_state": {"required": True, "meaning": "1 if the applicant is in-state, else 0"},
    "student_aid_index": {
        "required": True,
        "meaning": "Student Aid Index (SAI). The synthetic training data uses a simplified formula, "
                   "not the federal methodology",
    },
    "adjusted_gross_income": {"required": True, "meaning": "Family adjusted gross income in USD"},
    "first_gen": {"required": True, "meaning": "1 if first-generation college student, else 0"},
    "pell_eligible": {
        "required": True,
        "meaning": "1 if Pell-grant eligible, else 0. In the synthetic training data this is the bottom 34% "
                   "of the sample's SAI, not the federal rule",
    },
    "hs_gpa": {
        "required": True,
        "meaning": "High-school GPA (training data 1.5 - 4.0). Negative values are rejected; the accepted "
                   "upper bound is pending a decision on GPA scales",
    },
    "sat_act_percentile": {
        "required": True,
        "meaning": "SAT/ACT percentile (1-99). Must be sent, but may be null for test-optional applicants",
    },
    "cost_of_attendance": {"required": True, "meaning": "Total yearly cost of attendance in USD"},
    "miles_from_campus": {"required": True, "meaning": "Distance from home to campus in miles"},
    "fafsa_month_sin": {"required": True, "meaning": "sin(2*pi*month/12) of the FAFSA submission month (whole month 1-12)"},
    "fafsa_month_cos": {"required": True, "meaning": "cos(2*pi*month/12) of the FAFSA submission month (whole month 1-12)"},
    "demonstrated_interest": {
        "required": True,
        "meaning": "Demonstrated interest score (0-100). No production definition exists yet (Prompt A FT-12)",
    },
    "merit_scholarship_amt": {"required": True, "meaning": "Merit scholarship offered in USD"},
    "need_grant_amt": {"required": True, "meaning": "Need-based grant offered in USD"},
    "net_price": {
        "required": True,
        "meaning": "Cost of attendance minus total aid (total aid capped at 95% of COA), in USD. "
                   "Must match the server's computation within 1 USD or the request is rejected",
    },
    "net_price_to_income_ratio": {
        "required": True,
        "meaning": "net_price / max(adjusted_gross_income, 1000), clipped to 0-5. Must match within 0.001",
    },
    "financial_aid_discount_rate": {
        "required": True,
        "meaning": "total aid / cost_of_attendance (0 - 1). Must match within 0.001",
    },
    "unmet_financial_need_gap": {
        "required": True,
        "meaning": "max(cost_of_attendance - student_aid_index - total aid, 0), in USD. Must match within 1 USD",
    },
    "engagement_velocity": {
        "required": True,
        "meaning": "Touchpoints divided by days to decision, as defined by the synthetic generator. Days to "
                   "decision is only known after the applicant decides (post-outcome information, Prompt A FT-19)",
    },
}

EXAMPLE_REQUEST = {
    "urban_centric_locale": "City",
    "institutional_tier": "Liberal Arts College",
    "is_in_state": 0,
    "student_aid_index": 3200.0,
    "adjusted_gross_income": 61000.0,
    "first_gen": 1,
    "pell_eligible": 1,
    "hs_gpa": 3.85,
    "sat_act_percentile": 88.0,
    "cost_of_attendance": 63000.0,
    "miles_from_campus": 320.0,
    "fafsa_month_sin": 1.0,
    "fafsa_month_cos": 0.0,
    "demonstrated_interest": 68.0,
    "merit_scholarship_amt": 22000.0,
    "need_grant_amt": 18000.0,
    "net_price": 23000.0,
    "net_price_to_income_ratio": 0.377,
    "financial_aid_discount_rate": 0.6349,
    "unmet_financial_need_gap": 19800.0,
    "engagement_velocity": 0.18,
}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def home(request: Request):
    base = str(request.base_url).rstrip("/")
    return JSONResponse({
        "service": "Strategic Financial Aid Yield Optimizer API",
        "status": "running",
        "what_it_does": "Predicts the probability that an admitted applicant will enroll, "
                        "given their profile and financial-aid offer. The model was trained on SYNTHETIC data "
                        "with a label generated from the inputs; its outputs are not validated for real "
                        "applicants and must not drive real aid decisions.",
        "model_version": MODEL_VERSION,
        "data_origin": DATA_ORIGIN,
        "endpoints": [
            {
                "method": "GET",
                "url": f"{base}/",
                "what_it_does": "This page: lists every endpoint and how to call it.",
            },
            {
                "method": "GET",
                "url": f"{base}/health",
                "what_it_does": "Shows that the service is up, with the model version and data origin.",
            },
            {
                "method": "POST",
                "url": f"{base}/predict",
                "what_it_does": "Returns the enrollment (yield) probability for one applicant, "
                                "computed by the model on every request.",
                "how_to_send": [
                    "Method: POST",
                    f"URL: {base}/predict",
                    "Header: Content-Type: application/json",
                    "Body: JSON with the fields below (see example_request)",
                ],
                "fields": PREDICT_FIELDS,
                "example_request": EXAMPLE_REQUEST,
            },
        ],
    })


@app.get("/health")
def health():
    # The service has no external dependencies; the model is verified at start-up,
    # so a running process can always serve predictions.
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_version": MODEL_VERSION,
        "data_origin": DATA_ORIGIN,
    }


def _predict_sync(payload):
    """Blocking model work - run in a worker thread."""
    model_input = model_input_from_payload(payload)

    try:
        raw_row = pd.DataFrame([model_input])
        model_row = preprocess_applicant_for_model(raw_row)

        proba = float(model.predict_proba(model_row)[:, 1][0])
        predicted_enrolled = proba >= DECISION_THRESHOLD
    except Exception as e:
        # Logged server-side with an id; the client gets no internal details (remediation A-14).
        error_id = uuid.uuid4().hex
        print(f"[predict] ERROR error_id={error_id}: {e!r}")
        return JSONResponse({"error": "internal error", "error_id": error_id}, status_code=500)

    response_body = {
        "yield_probability": proba,
        "predicted_enrolled": predicted_enrolled,
        "model_version": MODEL_VERSION,
        "data_origin": DATA_ORIGIN,
    }

    if PERSIST_PREDICTIONS:
        # The file path is logged, not returned to the client (remediation A-02.1).
        print(f"[persist] saved {save_prediction_output(payload, response_body)}")

    return JSONResponse(response_body, status_code=200)


class NonFiniteJSONError(ValueError):
    pass


def _reject_non_finite(token):
    raise NonFiniteJSONError(token)


@app.post("/predict")
async def predict(request: Request):
    # Parse manually (instead of a pydantic model) so every bad body - invalid
    # JSON, a JSON array, missing/wrong-typed fields - gets the same 400 +
    # {"error": ...} response the Flask version returned.
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        return JSONResponse({"error": f"Request body exceeds {MAX_BODY_BYTES} bytes"}, status_code=413)
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        return JSONResponse({"error": f"Request body exceeds {MAX_BODY_BYTES} bytes"}, status_code=413)
    try:
        payload = json.loads(body, parse_constant=_reject_non_finite)
    except NonFiniteJSONError:
        return JSONResponse({"error": "NaN and Infinity are not valid JSON numbers"}, status_code=400)
    except Exception:
        payload = None

    error = validate_payload(payload)
    if error:
        return JSONResponse({"error": error}, status_code=400)

    return await run_in_threadpool(_predict_sync, payload)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
