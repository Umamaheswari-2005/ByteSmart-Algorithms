"""FastAPI service. Run: python3 app/app.py (listens on port 9102)

GET  /               -> JSON: model info, endpoint list, input/output formats, live example
GET  /health         -> liveness + model-loaded flag
POST /predict        -> score ONE student
POST /predict/batch  -> score up to 1000 students in one call
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import uvicorn

try:  # importable as app.app from the project root
    from .runtime import (
        DEFAULT_MODEL_PATH, MIN_BEHAVIOUR_SIGNALS, MAX_HISTORY_ROWS,
        MAX_TERM_WEEKS, CLASS_STANDING, MAJOR_GROUP, RESIDENCE_TYPE,
        NUMERIC_FEATURES, TREND_SIGNALS, CLASSES, HORIZON_WEEKS,
        EXAMPLE_REQUEST, BatchRequest, BatchResponse, Prediction,
        PredictRequest, Predictor,
    )
except ImportError:  # also supports `uvicorn app:app` from the app directory
    from runtime import (
        DEFAULT_MODEL_PATH, MIN_BEHAVIOUR_SIGNALS, MAX_HISTORY_ROWS,
        MAX_TERM_WEEKS, CLASS_STANDING, MAJOR_GROUP, RESIDENCE_TYPE,
        NUMERIC_FEATURES, TREND_SIGNALS, CLASSES, HORIZON_WEEKS,
        EXAMPLE_REQUEST, BatchRequest, BatchResponse, Prediction,
        PredictRequest, Predictor,
    )

VERSION = "2.0.0"
state: dict = {"predictor": None, "error": None, "example_response": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        state["predictor"] = Predictor(DEFAULT_MODEL_PATH)
        state["example_response"] = state["predictor"].predict([EXAMPLE_REQUEST])[0]
    except Exception as e:  # keep the service up so / and /health can explain what is wrong
        state["error"] = f"{type(e).__name__}: {e}"
    yield


app = FastAPI(
    title="Campus Life Wellness Sentinel",
    version=VERSION,
    description="Early-warning API: probability that a US college student will be at Low / Medium / High "
                "wellness-academic risk over the next 4 weeks, from weekly campus-system signals.",
    lifespan=lifespan,
)


def _predictor() -> Predictor:
    if state["predictor"] is None:
        raise HTTPException(503, f"Model not loaded ({state['error']}). Train it with Models/predictive-campus-life-wellness-sentinel-train.py")
    return state["predictor"]


def _require_enough_signals(req: PredictRequest) -> None:
    records = [req, *req.history]
    observed = [key for key in TREND_SIGNALS
                if any(getattr(record, key, None) is not None for record in records)]
    if len(observed) < MIN_BEHAVIOUR_SIGNALS:
        raise InsufficientData(
            f"Provide at least {MIN_BEHAVIOUR_SIGNALS} distinct weekly behavioural signals "
            f"from the accepted campus fields; received {len(observed)}."
        )


class InsufficientData(Exception):
    pass


@app.exception_handler(InsufficientData)
async def insufficient_handler(_: Request, exc: InsufficientData):
    return JSONResponse(status_code=422, content={"error": "insufficient_data", "details": [{"problem": str(exc)}],
                                                   "hint": "GET / lists the weekly signals; send at least 4 of them."})


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    errs = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body", "problem": e["msg"], "got": e.get("input") if not isinstance(e.get("input"), (dict, list)) else None}
            for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "validation_error", "details": errs,
                                                   "hint": "This model requires `week` and campus-signal fields such as `lms_logins`, `class_attendance_pct`, and `assignment_on_time_rate`. GET / lists the accepted fields and an example; unsupported fields are rejected."})


# ----------------------------------------------------------------------------- GET /
def _input_fields() -> dict:
    fields = {
        "student_id": {"type": "string", "required": False, "description": "Your pseudonymous identifier, echoed back."},
        "term": {"type": "string", "required": False, "example": "Fall 2025",
                 "description": "Term name; must contain Fall or Spring so break/finals seasonality is applied."},
        "week": {"type": "integer", "required": True, "min": 1, "max": MAX_TERM_WEEKS, "description": "Current week of the term."},
        "class_standing": {"type": "string", "required": False, "allowed": CLASS_STANDING},
        "major_group": {"type": "string", "required": False, "allowed": MAJOR_GROUP},
        "residence_type": {"type": "string", "required": False, "allowed": RESIDENCE_TYPE},
    }
    for f in NUMERIC_FEATURES:
        fields[f.key] = {"type": "boolean" if f.kind == "bool" else "number", "required": False,
                         **({} if f.kind == "bool" else {"min": f.lo, "max": f.hi}),
                         "description": f.description, "example": f.example}
    fields["history"] = {
        "type": "array of weekly objects", "required": False, "max_items": MAX_HISTORY_ROWS,
        "description": "Earlier weeks of the same term. Each item needs 'week' plus any weekly fields above. "
                       "Using the last 4+ weeks materially improves accuracy."}
    return fields


@app.get("/", tags=["info"])
def home():
    p: Predictor | None = state["predictor"]
    model_info = None
    if p:
        m = p.metrics["test_with_history"]
        model_info = {
            "name": p.metadata["model_name"], "version": p.metadata["version"], "algorithm": p.metadata["algorithm"],
            "trained_at": p.metadata["trained_at"], "training_data": p.metadata["training_data"],
            "training_students": p.metadata["n_students"], "target": p.metadata["label"],
            "classes": CLASSES, "n_model_features": len(p.columns),
            "alert_thresholds": p.thresholds,
            "decision_rule": "High if P(High) >= thresholds.high; else Medium if P(High)+P(Medium) >= thresholds.elevated; else Low",
            "holdout_metrics_unseen_students": {
                "high_vs_rest_roc_auc": m["high_roc_auc"], "macro_roc_auc": m["macro_roc_auc"],
                "high_recall": m["high_recall"], "high_precision": m["high_precision"],
                "share_of_high_risk_captured_in_top_10pct_flagged": m["capture_top10pct_high"],
                "single_snapshot_no_history_macro_roc_auc": p.metrics["test_no_history"]["macro_roc_auc"],
                "note": "Measured on synthetic data. Re-validate on your institution's real outcomes before use.",
            },
        }
    return {
        "service": "Campus Life Wellness Sentinel",
        "version": VERSION,
        "status": "ok" if p else "model_not_loaded",
        **({"error": state["error"]} if state["error"] else {}),
        "description": "Predicts Low / Medium / High wellness-academic risk for a US college student over the next "
                       f"{HORIZON_WEEKS} weeks from weekly LMS, attendance, campus-card, advising and SIS signals.",
        "model": model_info,
        "endpoints": [
            {"method": "GET", "path": "/", "description": "This document: model info, endpoints, input/output formats."},
            {"method": "GET", "path": "/health", "description": "Liveness check.",
             "example_response": {"status": "ok", "model_loaded": True}},
            {"method": "POST", "path": "/predict", "content_type": "application/json",
             "description": "Score one student. Send the current week plus (recommended) earlier weeks in 'history'.",
             "request_schema": "see 'input_fields'",
             "example_request": EXAMPLE_REQUEST,
             "example_response": state["example_response"]},
            {"method": "POST", "path": "/predict/batch", "content_type": "application/json",
             "description": "Score up to 1000 students. Body: {\"students\": [<same object as /predict>, ...]}",
             "example_request": {"students": ["<PredictRequest>", "<PredictRequest>"]},
             "example_response": {"count": 2, "predictions": ["<Prediction>", "<Prediction>"]}},
        ],
        "input_fields": _input_fields(),
        "minimum_data": f"At least {MIN_BEHAVIOUR_SIGNALS} of the {len(TREND_SIGNALS)} weekly behavioural signals must be non-null. "
                        "All other fields are optional; missing values are handled natively.",
        "output_fields": {
            "risk_level": "Low | Medium | High (applies alert thresholds)",
            "risk_score": "P(High) + 0.5*P(Medium); 0-1; rank students by this to prioritise outreach",
            "probabilities": "Calibrated probabilities for Low / Medium / High",
            "recommended_action": "Suggested human follow-up",
            "top_risk_indicators": "Plain-language unusual signals (descriptive, not causal)",
            "data_quality": "History used, missing fields, warnings",
        },
        "error_format": {"status": 422, "body": {"error": "validation_error", "details": [{"field": "cumulative_gpa", "problem": "Input should be less than or equal to 4", "got": 8.6}]}},
        "responsible_use": [
            "Decision-support only: a trained staff member must review every alert; never use it for punitive action.",
            "Uses no counseling, medical, race, gender or disability data. First-gen / Pell status are excluded from the model and used only for fairness audits.",
            "Audit alert rates and recall across student groups regularly; comply with FERPA and your institution's data-governance policy.",
        ],
        "docs": {"interactive_swagger": "/docs", "openapi_json": "/openapi.json"},
    }


@app.get("/health", tags=["info"])
def health():
    return {"status": "ok" if state["predictor"] else "degraded", "model_loaded": state["predictor"] is not None}


# ----------------------------------------------------------------------------- POST /predict
@app.post("/predict", response_model=Prediction, tags=["predict"])
def predict(req: PredictRequest):  # type: ignore[valid-type]
    try:
        _require_enough_signals(req)
        return _predictor().predict([req.model_dump()])[0]
    except ValueError as e:
        raise InsufficientData(str(e))


@app.post("/predict/batch", response_model=BatchResponse, tags=["predict"])
def predict_batch(req: BatchRequest):  # type: ignore[valid-type]
    try:
        for student in req.students:
            _require_enough_signals(student)
        preds = _predictor().predict([s.model_dump() for s in req.students])
    except ValueError as e:
        raise InsufficientData(str(e))
    return {"count": len(preds), "predictions": preds}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9102)
