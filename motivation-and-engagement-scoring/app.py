"""
app.py — Student Motivation & Engagement Scoring API (FastAPI, port 9201)
=========================================================================
Endpoints
  GET  /                          health + model metadata
  GET  /model/info                metrics, thresholds, feature list
  GET  /features                  how every model input is measured/calculated
  GET  /students/{enrollment_id}  profile for a historical OULAD snapshot
  POST /predict                   real-time scoring from aggregated LMS counts
  POST /predict/from-events       real-time scoring from raw LMS click/submission logs

Both POST routes run through the same feature code used to build the training
data (data/...-preprocessing.py), so there is no train/serve skew.

Run:  uvicorn app:app --host 0.0.0.0 --port 9201     (or: python app.py)
"""

from __future__ import annotations

import importlib.util
import hashlib
import json
import logging
import math
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

PORT = 9201
ROOT = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


prep = _load(ROOT / "data" / "motivation-and-engagement-scoring-dataset-preprocessing.py", "mes_preprocessing")
trainer = _load(ROOT / "model" / "motivation-and-engagement-scoring-train.py", "mes_train")
MODEL_PATH = trainer.MODEL_PATH
DATASET_PATH = prep.DATASET_PATH

STATE: dict = {"bundle": None, "dataset": None}
logger = logging.getLogger("mes.api")
MONITOR_LOCK = threading.Lock()
MAX_REQUEST_BYTES = 2_000_000
MAX_EVENT_COUNT = 5_000


def verify_artifact_checksums() -> None:
    """Fail closed when a listed runtime artifact differs from its manifest."""
    manifest = ROOT / "sha256-checksums.txt"
    if not manifest.is_file():
        raise RuntimeError("artifact checksum manifest is missing")
    listed: set[str] = set()
    for line_no, line in enumerate(manifest.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            fields = line.split()
            if len(fields) != 2:
                raise ValueError("expected two fields")
            expected, relative = fields
        except ValueError as exc:
            raise RuntimeError(f"invalid checksum entry on line {line_no}") from exc
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise RuntimeError(f"invalid digest on checksum line {line_no}")
        if not relative.startswith("./") or ".." in Path(relative).parts:
            raise RuntimeError(f"invalid path on checksum line {line_no}")
        rel = str(Path(relative[2:]))
        if rel in listed:
            raise RuntimeError(f"duplicate checksum path on line {line_no}")
        listed.add(rel)
        path = (ROOT / rel).resolve()
        if ROOT.resolve() not in path.parents or not path.is_file() or path.is_symlink():
            raise RuntimeError(f"invalid or missing artifact listed on line {line_no}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"artifact checksum mismatch: {path.relative_to(ROOT)}")
    required = {str(MODEL_PATH.relative_to(ROOT)), str(DATASET_PATH.relative_to(ROOT)),
                "data/evaluation-manifest.json", "data/intake-manifest.json"}
    if not required.issubset(listed):
        raise RuntimeError(f"checksum manifest omits required artifacts: {sorted(required - listed)}")


def _validate_bundle(bundle: dict) -> None:
    required = {"model", "features", "thresholds", "engagement_reference", "cohort_median_reference",
                "model_version", "horizon_days", "test_metrics"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise RuntimeError("model bundle is missing required metadata")
    if bundle["features"] != prep.FEATURE_COLUMNS:
        raise RuntimeError("model feature schema does not match preprocessing schema")
    if not hasattr(bundle["model"], "predict_proba"):
        raise RuntimeError("model bundle has no probability predictor")
    thresholds = bundle["thresholds"]
    if not 0 <= float(thresholds["moderate"]) <= float(thresholds["high"]) <= 1:
        raise RuntimeError("model bundle contains invalid risk thresholds")
    ref = bundle["cohort_median_reference"]
    if not ref or any(not math.isfinite(float(v)) or float(v) < 0 for v in ref.values()):
        raise RuntimeError("model bundle has an invalid cohort reference")
    for values in bundle["engagement_reference"].values():
        if not values or not np.isfinite(np.asarray(values, dtype=float)).all():
            raise RuntimeError("model bundle has an invalid engagement reference")


class RequestBodyLimitMiddleware:
    """Bound JSON request buffering before FastAPI/Pydantic validation."""
    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                if int(content_length) > self.max_bytes:
                    return await self._too_large(send)
            except ValueError:
                return await self._bad_length(send)
        chunks, size, more = [], 0, True
        while more:
            message = await receive()
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.max_bytes:
                return await self._too_large(send)
            chunks.append(chunk)
            more = message.get("more_body", False)
        body = b"".join(chunks)
        sent = False
        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}
        await self.app(scope, replay, send)

    @staticmethod
    async def _too_large(send):
        body = b'{"detail":{"code":"payload_too_large","message":"Request body exceeds configured limit."}}'
        await send({"type":"http.response.start","status":413,"headers":[(b"content-type",b"application/json")]})
        await send({"type":"http.response.body","body":body})

    @staticmethod
    async def _bad_length(send):
        body = b'{"detail":{"code":"invalid_content_length","message":"Invalid request length."}}'
        await send({"type":"http.response.start","status":400,"headers":[(b"content-type",b"application/json")]})
        await send({"type":"http.response.body","body":body})


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE.update({"bundle": None, "dataset": None, "ready": False, "readiness_error": None,
                  "monitor": {"requests": 0, "scored": 0, "abstained": 0, "invalid_requests": 0,
                              "fallbacks": 0, "prediction_bins": [0] * 10,
                              "missing_features": {"count": 0}, "latency_ms_total": 0.0,
                              "latency_ms_max": 0.0}})
    logger.info("service_starting", extra={"port": PORT})
    try:
        verify_artifact_checksums()
        if not MODEL_PATH.exists() or not DATASET_PATH.exists():
            raise RuntimeError("required model or dataset artifact is unavailable")
        STATE["bundle"] = joblib.load(MODEL_PATH)
        _validate_bundle(STATE["bundle"])
        eval_manifest = json.loads((ROOT / "data" / "evaluation-manifest.json").read_text())
        if eval_manifest.get("model_version") != STATE["bundle"].get("model_version"):
            raise RuntimeError("evaluation manifest and model version do not match")
        STATE["dataset"] = pd.read_csv(DATASET_PATH)
        STATE["ready"] = True
        STATE["readiness_error"] = None
        logger.info("model_initialized", extra={"model_version": STATE["bundle"]["model_version"],
                                                 "historical_rows": len(STATE["dataset"])})
    except Exception as exc:
        STATE["bundle"] = None
        STATE["ready"] = False
        STATE["readiness_error"] = type(exc).__name__
        logger.exception("service_not_ready")
    yield


app = FastAPI(
    title="Student Motivation & Engagement Scoring API",
    description="28-day withdrawal-risk estimate, observable LMS activity score, and rule-based "
                "advisor guidance. Decision support only; human review is required. The activity "
                "score does not measure internal motivation or intent.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(RequestBodyLimitMiddleware, max_bytes=MAX_REQUEST_BYTES)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    STATE.setdefault("monitor", {}).setdefault("invalid_requests", 0)
    STATE["monitor"]["invalid_requests"] += 1
    fields = [{"field": ".".join(str(x) for x in err.get("loc", ()) if x != "body"),
               "code": err.get("type", "invalid")[:80]} for err in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": {"code": "invalid_request", "fields": fields}})


@app.exception_handler(HTTPException)
async def http_error_handler(_: Request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else {"code": "request_failed", "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content={"detail": detail}, headers=exc.headers)


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("unexpected_request_error", extra={"path": request.url.path})
    return JSONResponse(status_code=500, content={"detail": {"code": "internal_error",
                                                              "message": "Request could not be completed."}})


# -----------------------------------------------------------------------------
# SCHEMAS
# -----------------------------------------------------------------------------
class StrictRequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CourseContext(StrictRequestModel):
    snapshot_day: int = Field(..., ge=0, le=400, description="Days since official course start (today)")
    module_presentation_length: int = Field(..., gt=0, le=400, description="Course length in days (timetable)")
    date_registration: int = Field(..., ge=-400, le=400, description="Registration day relative to course start (e.g. -30)")
    num_of_prev_attempts: int = Field(0, ge=0, le=10)
    studied_credits: int = Field(60, ge=0, le=700)
    cohort_median_clicks_14d: Optional[float] = Field(
        None, ge=0, le=10_000_000, allow_inf_nan=False,
        description="Median clicks in the last 14 days of currently enrolled classmates. "
                                "If omitted, a training reference for the nearest snapshot day is used.")
    history_complete: bool = Field(False, description="Caller asserts that the supplied event/aggregate history is complete.")
    history_coverage_days: Optional[int] = Field(
        None, ge=0, le=400, description="Contiguous complete history days ending at snapshot_day.")

    @model_validator(mode="after")
    def _check_ctx(self):
        if self.snapshot_day > self.module_presentation_length:
            raise ValueError("snapshot_day cannot exceed module_presentation_length")
        if self.date_registration > self.snapshot_day:
            raise ValueError("student was not registered yet on snapshot_day")
        if self.history_coverage_days is not None and self.history_coverage_days > self.snapshot_day + 1:
            raise ValueError("history_coverage_days cannot exceed elapsed course days")
        if self.cohort_median_clicks_14d is not None and not math.isfinite(self.cohort_median_clicks_14d):
            raise ValueError("cohort median must be finite")
        return self


class AggregatedFeatures(CourseContext):
    clicks_before_start: int = Field(0, ge=0, le=10_000_000)
    clicks_last_14d: int = Field(..., ge=0, le=10_000_000)
    clicks_prev_14d: int = Field(..., ge=0, le=10_000_000)
    active_days_last_14d: int = Field(..., ge=0, le=14)
    active_days_prev_14d: int = Field(..., ge=0, le=14)
    distinct_resources_last_14d: int = Field(..., ge=0, le=100_000)
    active_days_since_start: int = Field(..., ge=0)
    weeks_active_last_4: int = Field(..., ge=0, le=4)
    days_since_last_activity: int = Field(..., ge=0, le=800)
    longest_inactive_streak: int = Field(..., ge=0)
    forum_clicks_28d: int = Field(0, ge=0, le=20_000_000)
    quiz_clicks_28d: int = Field(0, ge=0, le=20_000_000)
    assessments_due: int = Field(..., ge=0, le=500)
    assessments_submitted_due: int = Field(..., ge=0, le=500)
    late_submissions: int = Field(0, ge=0, le=500)
    mean_submission_lead_days: Optional[float] = Field(None, allow_inf_nan=False, description="mean(deadline - submitted day)")
    days_to_next_deadline: Optional[float] = Field(None, ge=0, le=1000, allow_inf_nan=False)
    next_deadline_weight: Optional[float] = Field(None, ge=0, le=100, allow_inf_nan=False)
    graded_assessments: int = Field(0, ge=0, le=500)
    avg_graded_score: Optional[float] = Field(None, ge=0, le=100, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_consistency(self):
        errs = []
        if self.assessments_submitted_due > self.assessments_due:
            errs.append("assessments_submitted_due > assessments_due")
        if (self.clicks_last_14d == 0) != (self.active_days_last_14d == 0):
            errs.append("clicks_last_14d and active_days_last_14d must both be zero or both positive")
        if (self.clicks_prev_14d == 0) != (self.active_days_prev_14d == 0):
            errs.append("clicks_prev_14d and active_days_prev_14d must both be zero or both positive")
        if self.active_days_last_14d > 0 and self.days_since_last_activity > 13:
            errs.append("days_since_last_activity must be <= 13 when active in the last 14 days")
        if self.active_days_since_start > self.snapshot_day + 1:
            errs.append("active_days_since_start > snapshot_day + 1")
        if self.forum_clicks_28d + self.quiz_clicks_28d > self.clicks_last_14d + self.clicks_prev_14d:
            errs.append("forum + quiz clicks exceed total clicks in last 28 days")
        if self.avg_graded_score is not None and self.graded_assessments == 0:
            errs.append("avg_graded_score given but graded_assessments == 0")
        if self.longest_inactive_streak > self.snapshot_day + 1:
            errs.append("longest_inactive_streak > snapshot_day + 1")
        if self.history_complete and (self.history_coverage_days is None or self.history_coverage_days < 14):
            errs.append("complete prediction history must cover at least 14 days")
        if errs:
            raise ValueError("; ".join(errs))
        return self


class ClickEvent(StrictRequestModel):
    date: int = Field(..., ge=-400, le=1000, description="Day relative to course start")
    id_site: int = Field(..., gt=0, le=2_147_483_647, description="LMS resource id")
    clicks: int = Field(..., ge=1, le=100_000)
    activity_type: str = Field("resource", min_length=1, max_length=64,
                               description="LMS type; unrecognized types are rejected by the event validator")

    @model_validator(mode="after")
    def _activity_type_valid(self):
        recognized = prep.FORUM_TYPES | prep.QUIZ_TYPES | {"resource", "oucontent"}
        if self.activity_type not in recognized:
            raise ValueError("unrecognized activity_type")
        return self


class ScheduledAssessment(StrictRequestModel):
    id_assessment: int = Field(..., gt=0)
    deadline: int = Field(..., ge=-400, le=1000)
    weight: float = Field(0, ge=0, le=100, allow_inf_nan=False)


class Submission(StrictRequestModel):
    id_assessment: int = Field(..., gt=0)
    date_submitted: int = Field(..., ge=-400, le=1000)
    is_banked: bool = False
    score: Optional[float] = Field(None, ge=0, le=100, allow_inf_nan=False)


class EventPayload(CourseContext):
    events: list[ClickEvent] = Field(default_factory=list, max_length=MAX_EVENT_COUNT)
    assessments: list[ScheduledAssessment] = Field(default_factory=list, max_length=500,
                                                    description="Non-exam schedule")
    submissions: list[Submission] = Field(default_factory=list, max_length=2_000)

    @model_validator(mode="after")
    def _unique_assessment_ids(self):
        ids = [a.id_assessment for a in self.assessments]
        if len(ids) != len(set(ids)):
            raise ValueError("assessment schedule contains duplicate IDs")
        return self


class PredictionResponse(BaseModel):
    withdrawal_risk_28d: Optional[float] = None
    risk_tier: Optional[str] = None
    overall_engagement_score: Optional[float] = None
    engagement_level: Optional[str] = None
    sub_scores: dict = Field(default_factory=dict)
    trend_direction: Optional[str] = None
    warning_reasons: list[str] = Field(default_factory=list)
    advisor_action: Optional[str] = None
    features: dict = Field(default_factory=dict)
    model: Optional[str] = None
    decision_support_only: bool = True
    cohort_reference_source: str = "historical_training_fallback"
    cohort_reference_version: str = "unknown"
    prediction_status: str = "scored"
    prediction_horizon_days: int = 28
    abstention_reason: Optional[str] = None
    missing_information: list[str] = Field(default_factory=list)
    minimum_history_days: int = 14
    retryable: bool = False
    risk_interpretation: str = "Estimated risk, not a confirmed outcome or intent."
    model_version: Optional[str] = None
    high_risk_precision_in_test: Optional[float] = None
    evaluation_prevalence: Optional[float] = None
    risk_precision_caution: Optional[str] = None


class StudentProfileResponse(PredictionResponse):
    enrollment_id: str
    snapshot_day: int
    available_snapshot_days: list[int]
    actual_withdrew_within_28d: int


# -----------------------------------------------------------------------------
# CORE SCORING
# -----------------------------------------------------------------------------
def _bundle() -> dict:
    if STATE["bundle"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run the training script first.")
    return STATE["bundle"]


def _cohort_median(ctx: CourseContext, bundle: dict) -> float:
    if ctx.cohort_median_clicks_14d is not None:
        value = float(ctx.cohort_median_clicks_14d)
        if not math.isfinite(value) or value < 0 or value > 10_000_000:
            raise HTTPException(status_code=422, detail={"code": "invalid_cohort_reference",
                                                         "message": "Cohort median must be finite and within supported range."})
        return value
    ref = bundle["cohort_median_reference"]
    if not ref:
        raise HTTPException(status_code=503, detail={"code": "cohort_reference_unavailable",
                                                     "message": "No valid cohort reference is available."})
    nearest = min(ref, key=lambda d: abs(d - ctx.snapshot_day))
    value = float(ref[nearest])
    if not math.isfinite(value) or value < 0:
        raise HTTPException(status_code=503, detail={"code": "cohort_reference_invalid",
                                                     "message": "Stored cohort reference failed validation."})
    return value


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if math.isnan(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    return v


def score_feature_row(row: dict, bundle: dict) -> dict:
    expected = bundle["features"]
    if expected != prep.FEATURE_COLUMNS or any(f not in row for f in expected):
        raise HTTPException(status_code=500, detail={"code": "feature_schema_mismatch",
                                                     "message": "Prediction features do not match the loaded model."})
    raw = pd.to_numeric(pd.Series({f: row[f] for f in expected}), errors="coerce")
    if np.isinf(raw.to_numpy(dtype=float)).any():
        raise HTTPException(status_code=422, detail={"code": "invalid_feature_value",
                                                     "message": "Feature values must not contain infinity."})
    X = pd.DataFrame([raw.to_dict()], columns=expected).astype(float)
    prob = float(bundle["model"].predict_proba(X)[0, 1])
    if not math.isfinite(prob) or not 0 <= prob <= 1:
        raise HTTPException(status_code=503, detail={"code": "invalid_model_output",
                                                     "message": "Model returned an invalid probability."})
    feats = {f: _clean(row[f]) for f in bundle["features"]}
    feats_nan = {k: (float("nan") if v is None else v) for k, v in feats.items()}
    profile = trainer.engagement_profile(feats_nan, bundle["engagement_reference"])
    reasons, action = trainer.advisor_guidance(feats_nan)
    return {
        "withdrawal_risk_28d": round(prob, 4),
        "risk_tier": trainer.risk_tier(prob, bundle["thresholds"]),
        "overall_engagement_score": profile["overall_engagement_score"],
        "engagement_level": profile["engagement_level"],
        "sub_scores": profile["sub_scores"],
        "trend_direction": profile["trend_direction"],
        "warning_reasons": reasons,
        "advisor_action": action,
        "features": feats,
        "model": bundle["model_name"],
        "cohort_reference_source": row.get("_cohort_reference_source", "historical_training_fallback"),
        "cohort_reference_version": bundle.get("cohort_reference_version", "unknown"),
        "prediction_status": "scored",
        "prediction_horizon_days": int(bundle["horizon_days"]),
        "model_version": bundle.get("model_version"),
        "high_risk_precision_in_test": bundle.get("test_metrics", {}).get("precision"),
        "evaluation_prevalence": bundle.get("test_metrics", {}).get("prevalence"),
        "risk_precision_caution": "Historical high-risk precision is limited; review source evidence before any supportive outreach.",
    }


def abstention_response(body: CourseContext, bundle: dict) -> dict | None:
    missing = []
    if not body.history_complete:
        missing.append("history_complete assertion")
    if body.history_coverage_days is None or body.history_coverage_days < 14:
        missing.append("14 contiguous days of complete event history ending at snapshot_day")
    if body.snapshot_day < 14:
        missing.append("minimum 14-day observation window")
    if not missing:
        return None
    monitor_observation(None, None, "abstained", 0.0)
    return {
        "withdrawal_risk_28d": None, "risk_tier": None,
        "overall_engagement_score": None, "engagement_level": None,
        "sub_scores": {}, "trend_direction": None, "warning_reasons": [],
        "advisor_action": "Do not interpret an absent prediction as low risk. Obtain complete history and retry.",
        "features": {}, "model": bundle.get("model_name"), "decision_support_only": True,
        "cohort_reference_source": "not_used", "cohort_reference_version": bundle.get("cohort_reference_version", "unknown"),
        "prediction_status": "abstained", "prediction_horizon_days": int(bundle["horizon_days"]),
        "abstention_reason": "insufficient_or_unverified_history", "missing_information": missing,
        "minimum_history_days": 14, "retryable": True,
        "risk_interpretation": "No risk estimate was produced because required history was insufficient or unverified.",
        "model_version": bundle.get("model_version"),
        "high_risk_precision_in_test": bundle.get("test_metrics", {}).get("precision"),
        "evaluation_prevalence": bundle.get("test_metrics", {}).get("prevalence"),
        "risk_precision_caution": "No risk estimate was produced.",
    }


def monitor_observation(row: dict | None, probability: float | None, status: str, elapsed_ms: float,
                        cohort_source: str = "not_used") -> None:
    monitor = STATE.setdefault("monitor", {"requests": 0, "scored": 0, "abstained": 0, "fallbacks": 0,
                                             "prediction_bins": [0] * 10, "missing_features": {"count": 0},
                                             "latency_ms_total": 0.0, "latency_ms_max": 0.0})
    with MONITOR_LOCK:
        monitor["requests"] += 1
        monitor["latency_ms_total"] += max(0.0, float(elapsed_ms))
        monitor["latency_ms_max"] = max(monitor["latency_ms_max"], float(elapsed_ms))
        if status == "abstained":
            monitor["abstained"] += 1
            return
        if status != "scored":
            return
        monitor["scored"] += 1
        if cohort_source == "historical_training_fallback":
            monitor["fallbacks"] += 1
        if probability is not None:
            idx = min(int(float(probability) * 10), 9)
            monitor["prediction_bins"][max(idx, 0)] += 1
        if row is not None:
            missing = monitor["missing_features"]
            reference = (STATE.get("bundle") or {}).get("monitoring_reference", {})
            histograms = monitor.setdefault("feature_bins", {})
            for key, definition in reference.items():
                value = row.get(key)
                cuts = definition.get("decile_cuts", [])
                bucket = 10 if value is None or not math.isfinite(float(value)) else int(np.searchsorted(cuts, float(value), side="right"))
                histograms.setdefault(key, [0] * 11)[bucket] += 1
                if bucket == 10:
                    missing[key] = missing.get(key, 0) + 1
            missing["count"] += 1


def features_from_aggregates(body: AggregatedFeatures, bundle: dict) -> dict:
    d = body.model_dump()
    source = "current_cohort_supplied" if body.cohort_median_clicks_14d is not None else "historical_training_fallback"
    d["cohort_median_clicks_14d"] = _cohort_median(body, bundle)
    for k in ("mean_submission_lead_days", "days_to_next_deadline", "next_deadline_weight", "avg_graded_score"):
        if d[k] is None:
            d[k] = np.nan
    row = prep.add_derived_features(pd.DataFrame([d])).iloc[0].to_dict()
    row["_cohort_reference_source"] = source
    return row


def features_from_events(body: EventPayload, bundle: dict) -> dict:
    T = body.snapshot_day
    enr = pd.DataFrame([{
        "eid": 0, "enrollment_id": "LIVE", "id_student": 0, "code_module": "LIVE", "code_presentation": "LIVE",
        "date_registration": float(body.date_registration), "date_unregistration": np.nan,
        "module_presentation_length": body.module_presentation_length,
        "num_of_prev_attempts": body.num_of_prev_attempts, "studied_credits": body.studied_credits,
    }])
    ev = pd.DataFrame([e.model_dump() for e in body.events],
                      columns=["date", "id_site", "clicks", "activity_type"])
    vle = pd.DataFrame({
        "eid": np.zeros(len(ev), dtype=np.int32),
        "date": ev["date"].astype(np.int32).to_numpy(),
        "id_site": ev["id_site"].astype(np.int32).to_numpy(),
        "clicks": ev["clicks"].astype(np.int32).to_numpy(),
        "is_forum": ev["activity_type"].isin(prep.FORUM_TYPES).to_numpy(),
        "is_quiz": ev["activity_type"].isin(prep.QUIZ_TYPES).to_numpy(),
    })
    assess = pd.DataFrame([a.model_dump() for a in body.assessments],
                          columns=["id_assessment", "deadline", "weight"]).astype(float)
    assess["code_module"], assess["code_presentation"] = "LIVE", "LIVE"
    subs = pd.DataFrame([s.model_dump() for s in body.submissions],
                        columns=["id_assessment", "date_submitted", "is_banked", "score"])
    subs["eid"] = 0
    subs["date_submitted"] = subs["date_submitted"].astype(float)
    subs["score"] = subs["score"].astype(float)
    subs["is_banked"] = subs["is_banked"].astype(bool)
    unknown = set(subs["id_assessment"]) - set(assess["id_assessment"])
    if unknown:
        raise HTTPException(status_code=422, detail=f"submissions reference unknown assessments: {sorted(unknown)}")

    out = prep.build_snapshot_features(
        enr, vle, assess, subs, [T], require_horizon=False,
        cohort_median_override=_cohort_median(body, bundle),
    )
    if out.empty:
        raise HTTPException(status_code=422, detail="Student is not enrolled on snapshot_day")
    row = out.iloc[0].to_dict()
    row["_cohort_reference_source"] = (
        "current_cohort_supplied" if body.cohort_median_clicks_14d is not None else "historical_training_fallback"
    )
    return row


# -----------------------------------------------------------------------------
# ROUTES
# -----------------------------------------------------------------------------
@app.get("/")
def health():
    b = STATE["bundle"]
    return {
        "status": "ready" if STATE.get("ready") else "degraded",
        "service": "Student Motivation & Engagement Scoring API",
        "port": PORT,
        "model_loaded": b is not None,
        "model": b["model_name"] if b else None,
        "historical_snapshots": 0 if STATE["dataset"] is None else len(STATE["dataset"]),
        "readiness": "ready" if STATE.get("ready") else "not_ready",
    }


@app.get("/livez")
def liveness():
    return {"status": "alive"}


@app.get("/readyz")
def readiness():
    if not STATE.get("ready") or STATE["bundle"] is None:
        raise HTTPException(status_code=503, detail={"code": "not_ready",
                                                     "message": "Required model artifacts are unavailable or invalid."})
    return {"status": "ready", "model_version": STATE["bundle"]["model_version"],
            "feature_schema_available": STATE["bundle"]["features"] == prep.FEATURE_COLUMNS,
            "evaluation_manifest_available": (ROOT / "data" / "evaluation-manifest.json").is_file()}


@app.get("/monitoring/summary")
def monitoring_summary():
    """Process-local operational counters; contains no student IDs or raw events."""
    with MONITOR_LOCK:
        m = dict(STATE.get("monitor", {}))
        m["prediction_bins"] = list(m.get("prediction_bins", []))
        m["missing_features"] = dict(m.get("missing_features", {}))
        m["feature_bins"] = {k: list(v) for k, v in m.get("feature_bins", {}).items()}
    m["mean_latency_ms"] = m.get("latency_ms_total", 0.0) / max(m.get("requests", 0), 1)
    m["feature_drift_psi"] = {}
    reference = (STATE.get("bundle") or {}).get("monitoring_reference", {})
    for feature, counts in m["feature_bins"].items():
        n = sum(counts)
        if not n or feature not in reference:
            continue
        missing_rate = reference[feature]["missing_rate"]
        expected = np.asarray(reference[feature]["bin_shares"], dtype=float) * (1 - missing_rate)
        expected = np.append(expected, missing_rate)
        observed = np.asarray(counts, dtype=float) / n
        eps = 1e-6
        m["feature_drift_psi"][feature] = float(np.sum((observed - expected) *
                                                          np.log((observed + eps) / (expected + eps))))
    m["prediction_drift_status"] = "descriptive only; process-local counts, no labels"
    m["performance_drift_status"] = "not evaluated; verified delayed outcomes are unavailable"
    return m


@app.get("/model/info")
def model_info():
    b = _bundle()
    split_summary = {name: {"presentations": item["presentations"],
                            "student_count": len(item["students"]), "rows": item["rows"],
                            "positive_rows": item["positive_rows"]}
                     for name, item in b["splits"].items()}
    return {
        "model": b["model_name"],
        "target": f"{b['target']}: student withdraws within the next {b['horizon_days']} days",
        "features": b["features"],
        "thresholds": b["thresholds"],
        "train_prevalence": b["train_prevalence"],
        "splits": split_summary,
        "test_metrics": b["test_metrics"],
        "marking_lag_days": b["marking_lag_days"],
        "model_version": b.get("model_version", "unknown"),
        "trained_at_utc": b.get("trained_at_utc"),
        "model_type": b.get("model_type", type(b["model"]).__name__),
        "calibration_method": b.get("calibration_method", "unknown"),
        "training_dataset_sha256": b.get("dataset_sha256", "unknown"),
        "decision_support_only": True,
        "fairness_status": "not established; approved subgroup data is unavailable",
        "cohort_reference_version": b.get("cohort_reference_version", "unknown"),
        "cohort_reference_effective_through": b.get("cohort_reference_effective_through", "unknown"),
    }


@app.get("/features")
def feature_dictionary():
    return prep.FEATURE_DICTIONARY


@app.get("/students/{enrollment_id}", response_model=StudentProfileResponse)
def student_profile(enrollment_id: str,
                    snapshot_day: Optional[int] = Query(None, description="Defaults to the latest snapshot")):
    b = _bundle()
    ds = STATE["dataset"]
    if ds is None:
        raise HTTPException(status_code=503, detail="Historical dataset not loaded.")
    rows = ds[ds["enrollment_id"] == enrollment_id]
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"Enrollment '{enrollment_id}' not found (format AAA_2013J_11391).")
    days = sorted(int(d) for d in rows["snapshot_day"])
    if snapshot_day is None:
        snapshot_day = days[-1]
    row = rows[rows["snapshot_day"] == snapshot_day]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"No snapshot on day {snapshot_day}; available: {days}")
    r = row.iloc[0].to_dict()
    result = score_feature_row(r, b)
    return StudentProfileResponse(
        **result, enrollment_id=enrollment_id, snapshot_day=snapshot_day,
        available_snapshot_days=days, actual_withdrew_within_28d=int(r[prep.TARGET_COLUMN]),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(body: AggregatedFeatures):
    b = _bundle()
    abstained = abstention_response(body, b)
    if abstained is not None:
        logger.info("prediction_abstained", extra={"reason": abstained["abstention_reason"]})
        return abstained
    started = time.perf_counter()
    row = features_from_aggregates(body, b)
    result = score_feature_row(row, b)
    elapsed = (time.perf_counter() - started) * 1000
    monitor_observation(row, result["withdrawal_risk_28d"], "scored", elapsed,
                        result["cohort_reference_source"])
    logger.info("prediction_completed", extra={"status": "scored", "latency_ms": round(elapsed, 3),
                                                "cohort_reference_source": result["cohort_reference_source"]})
    return result


@app.post("/predict/from-events", response_model=PredictionResponse)
def predict_from_events(body: EventPayload):
    b = _bundle()
    abstained = abstention_response(body, b)
    if abstained is not None:
        logger.info("prediction_abstained", extra={"reason": abstained["abstention_reason"]})
        return abstained
    started = time.perf_counter()
    row = features_from_events(body, b)
    result = score_feature_row(row, b)
    elapsed = (time.perf_counter() - started) * 1000
    monitor_observation(row, result["withdrawal_risk_28d"], "scored", elapsed,
                        result["cohort_reference_source"])
    logger.info("prediction_completed", extra={"status": "scored", "latency_ms": round(elapsed, 3),
                                                "cohort_reference_source": result["cohort_reference_source"]})
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=PORT)
