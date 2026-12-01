#!/usr/bin/env python3
"""
app.py  -  FastAPI service for the DIAM model
(Dynamic Intention Alignment Mapping: predicts next-term academic alignment)

Routes
------
GET  /          home page: service details and every endpoint with its fields
GET  /health    server and model status
GET  /features  the exact input fields the model expects, allowed values and example inputs
POST /predict   JSON in, predictions out

Run (port 9106):
    uv run python app.py
    uv run uvicorn app:app --host 0.0.0.0 --port 9106
"""

# ----------------------------------------------------------------------------
# 1. IMPORTS AND SETTINGS
# ----------------------------------------------------------------------------
import json                                       # pretty-printed home page
import math                                       # finite-number check
import os                                         # environment variables
import sys                                        # so the model/ folder can be imported
from pathlib import Path                          # portable file paths
from typing import Any

import numpy as np                                # NaN
import pandas as pd                               # tables
import pickle                                     # load the model
import uvicorn                                    # the server that runs FastAPI
import sklearn 
from fastapi import FastAPI, Request              # the web framework
from fastapi.responses import JSONResponse        # JSON replies
from starlette.concurrency import run_in_threadpool            # runs CPU-heavy work off the event loop
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "model"))


ACTIONS = {
    "Aligned": "Monitor: path supports the new intention",
    "At Risk": "Advisor check-in: review course plan against the new intention",
    "Misaligned": "Trigger advising: re-plan the path for the new intention",
}

APP_TITLE = os.environ.get("APP_TITLE", "Dynamic Intention Alignment Mapping (DIAM)")
MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE_DIR / "model" / "dynamic-intention-alignment-mapping-model.pkl"))
TABLE_PATH = BASE_DIR / "data" / "diam_training_table.csv"     # only used to build an example request
MAX_ROWS = int(os.environ.get("MAX_ROWS", "1000"))                             # limit per request
PORT = int(os.environ.get("PORT", "9106"))

# ----------------------------------------------------------------------------
# 2. LOAD THE MODEL ONCE WHEN THE SERVER STARTS
# ----------------------------------------------------------------------------

def load_bundle(path: Path):
    if not path.exists():
        sys.exit(f"Model not found: {path}\nTrain it first:  python3 model/training_model.py")
    with open(path, "rb") as f:
        bundle = pickle.load(f)

    trained = bundle.get("versions", {}).get("scikit_learn")
    if trained and trained != sklearn.__version__:
        print(f"WARNING: model trained with scikit-learn {trained}, you are running {sklearn.__version__}.\n"
              f"         Install the versions in requirements.txt to avoid problems.\n")
    return bundle


def to_frame(records, bundle):
    """Build a DataFrame with exactly the model's feature columns."""
    cols = bundle["feature_columns"]
    frame = pd.DataFrame(records).reindex(columns=cols)
    for c in bundle["numeric_columns"]:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    for c in bundle["categorical_columns"]:
        frame[c] = frame[c].replace("", np.nan)
    return frame


def predict(bundle, frame):
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(frame)
    labels = pipe.classes_[proba.argmax(axis=1)]
    return labels, proba

try:
    BUNDLE = load_bundle(Path(MODEL_PATH))        # load_bundle needs a Path, not a str
    LOAD_ERROR = None
except (Exception, SystemExit) as exc:            # load_bundle calls sys.exit() when the file is missing
    BUNDLE, LOAD_ERROR = None, str(exc)

if BUNDLE is not None:
    FEATURES = list(BUNDLE["feature_columns"])
    NUMERIC = list(BUNDLE["numeric_columns"])
    CATEGORICAL = list(BUNDLE["categorical_columns"])
    CATEGORY_VALUES = BUNDLE["categorical_values"]
    RANGES = BUNDLE["numeric_ranges"]
    CLASSES = [str(c) for c in BUNDLE["pipeline"].classes_]    # same order as predict_proba columns
else:
    FEATURES, NUMERIC, CATEGORICAL, CATEGORY_VALUES, RANGES, CLASSES = [], [], [], {}, {}, []

# Plain-language meaning of every model input (used by the home page).
FIELD_MEANINGS = {
    "intended_program": "The student's current intended program, e.g. BS-CS",
    "degree_level": "Level of that program: Certificate, Associate or Bachelor",
    "major_area": "Academic field, e.g. Business or Computer Science",
    "first_time_student": "1 if the student entered as a first-time student, otherwise 0",
    "transfer_student": "1 if the student transferred from another institution, otherwise 0",
    "prior_credits_accepted": "Credits accepted from previous education",
    "institution_type": "Type of institution, e.g. 2-year or 4-year",
    "enrollment_status": "Full-Time or Part-Time in this term",
    "registration_hold_flag": "1 if a registration hold blocks enrolment, otherwise 0",
    "class_level": "Freshman, Sophomore, Junior or Senior",
    "current_gpa": "Cumulative GPA up to this term (0-4)",
    "term_gpa": "GPA earned in this term (0-4)",
    "credits_attempted_term": "Credits attempted in this term",
    "credits_earned_term": "Credits successfully earned in this term",
    "cumulative_credits_attempted": "Total credits attempted so far",
    "cumulative_credits_earned": "Total credits earned so far (including accepted prior credits)",
    "failed_courses_term": "Courses failed in this term",
    "withdrawn_courses_term": "Courses withdrawn from in this term",
    "remaining_program_credits": "Credits still needed to finish the intended program",
    "program_completion_flag": "1 if the program requirements are complete, otherwise 0",
    "previous_intention": "The goal before the latest change (same as the current goal if it never changed)",
    "previous_degree_level": "Degree level of the previous goal",
    "current_degree_level": "Degree level of the current goal",
    "intention_transition_type": "Level Upgrade, Level Downgrade, Lateral Change or No Change",
    "major_area_changed": "1 if the field of study changed with the goal, otherwise 0",
    "intention_is_inferred": "1 if the goal was inferred rather than stated by the student, otherwise 0",
    "intention_changed_this_term": "1 if the goal changed in this term, otherwise 0",
    "terms_since_intention_change": "Terms since the most recent goal change (0 if none)",
    "intention_change_window": "1 if the goal changed within the last 2 terms, otherwise 0",
    "credits_applicable_new_program": "Earned credits that count toward the current program",
    "credits_applicable_old_program": "Earned credits that count toward the previous program",
    "credit_carryover_ratio": "Share of earned credits that carry over to the current program (0-1)",
    "old_goal_course_match_ratio": "Share of this term's courses that fit the previous goal (0-1)",
    "goal_shift_course_gap": "Old-goal course match minus new-goal course match",
    "current_path_alignment_score": "How well the current path fits the goal right now (0-100)",
    "current_path_alignment_status": "Current alignment: Aligned, At Risk or Misaligned",
    "course_match_ratio": "Share of this term's courses that count toward the current goal (0-1)",
    "program_progress_ratio": "Share of the current program already completed (0-1)",
    "major_core_credits_completed": "Completed credits in major or core requirements",
    "general_ed_credits_completed": "Completed general education credits",
    "elective_credits_completed": "Completed elective credits that apply to the program",
    "gateway_completion_ratio": "Share of gateway courses (math, English) completed (0-1)",
    "velocity_ratio": "Credits earned this term compared with the expected pace",
    "velocity_trend": "Change in velocity compared with the previous term",
    "avg_velocity_2term": "Average velocity over the last two terms",
    "advising_visits_term": "Advising visits in this term",
    "recent_2term_advising_visits": "Advising visits in the last two terms",
    "academic_plan_updates_term": "Academic-plan updates in this term",
    "recent_2term_plan_updates": "Academic-plan updates in the last two terms",
    "plan_updates_since_change": "Plan updates since the last goal change",
    "program_change_requests_term": "Program or major change requests in this term",
    "gpa_change_from_prior_term": "Term GPA minus the previous term's GPA",
    "credits_earned_change": "Credits earned this term minus the previous term",
    "credits_attempted_change": "Credits attempted this term minus the previous term",
}

# Words accepted for yes/no style numeric fields (flags): converted to 1 / 0.
BOOL_WORDS = {"true": 1, "yes": 1, "y": 1, "false": 0, "no": 0, "n": 0}


class PrettyJSONResponse(JSONResponse):
    """JSON with indentation, so the home page is easy to read in a browser."""
    def render(self, content: Any) -> bytes:
        return json.dumps(content, indent=2, ensure_ascii=False).encode("utf-8")


def clean(value):
    """Makes values safe for JSON (NaN becomes null, numpy numbers become Python numbers)."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return value.item() if hasattr(value, "item") else value


def is_blank(v):
    """True for null, NaN and empty text. The model fills these in itself."""
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and v.strip() == ""


def make_example():
    """One working request. Taken from the training table if present, otherwise built from the model."""
    try:
        sample = pd.read_csv(TABLE_PATH, nrows=1)
        if all(c in sample.columns for c in FEATURES):
            return {c: clean(sample.iloc[0][c]) for c in FEATURES}
    except Exception:
        pass
    example = {}
    for c in FEATURES:
        if c in CATEGORICAL:
            vals = CATEGORY_VALUES.get(c) or [None]
            example[c] = clean(vals[0]) if not isinstance(vals[0], str) else vals[0]
        else:
            lo, hi = RANGES[c]
            example[c] = round((float(lo) + float(hi)) / 2, 3)
    return example


EXAMPLE = make_example() if BUNDLE is not None else {}


def field_docs():
    """One entry per model input, built from the trained model so it is always correct."""
    docs = {}
    for name in FEATURES:
        entry = {"required": False, "meaning": FIELD_MEANINGS.get(name, "Model input column")}
        if name in CATEGORICAL:
            entry["type"] = "text"
            entry["allowed_values"] = CATEGORY_VALUES[name]
        else:
            entry["type"] = "number"
            lo, hi = RANGES[name]
            entry["seen_in_training"] = [round(float(lo), 3), round(float(hi), 3)]
        docs[name] = entry
    return docs


def validate_and_clean(df: pd.DataFrame):
    """
    Checks every model input column that was sent and converts it to the type the model expects.
    Returns (cleaned_df, problems, notes_per_row).
    - number fields: "3.2" becomes 3.2, true/false/yes/no become 1/0, blank/null stay empty
      (the model fills them), anything else ("abc") is reported as a problem
    - text fields: trimmed and matched to the allowed values ignoring upper/lower case,
      always sent to the model as text (this removes number-vs-text mismatch errors)
    """
    problems = {}
    notes = [[] for _ in range(len(df))]
    out = df.copy()

    for col in NUMERIC:
        if col not in df.columns:
            continue
        values, bad_rows, bad_vals = [], [], []
        lo, hi = float(RANGES[col][0]), float(RANGES[col][1])
        for i, v in enumerate(df[col].tolist()):
            if is_blank(v):
                values.append(np.nan)
                continue
            if isinstance(v, str):
                v = BOOL_WORDS.get(v.strip().lower(), v.strip())
            try:
                x = float(v)
                if not math.isfinite(x):
                    raise ValueError
            except (TypeError, ValueError):
                values.append(np.nan)
                bad_rows.append(i)
                bad_vals.append(str(df[col].iloc[i]))
                continue
            values.append(x)
            if x < lo or x > hi:
                notes[i].append(f"{col}={x:g} is outside the range seen in training ({lo:g} to {hi:g})")
        if bad_rows:
            problems[col] = {"error": "not a valid number", "rows": bad_rows, "got": bad_vals[:5]}
        out[col] = pd.Series(values, index=df.index, dtype=float)

    for col in CATEGORICAL:
        if col not in df.columns:
            continue
        allowed = CATEGORY_VALUES[col]
        lookup = {str(a).strip().lower(): a for a in allowed}
        values, bad_rows, bad_vals = [], [], []
        for i, v in enumerate(df[col].tolist()):
            if is_blank(v):
                values.append(np.nan)
                continue
            key = str(v).strip().lower()
            if key in lookup:
                values.append(str(lookup[key]))
            else:
                values.append(np.nan)
                bad_rows.append(i)
                bad_vals.append(str(v))
        if bad_rows:
            problems[col] = {"error": "value not allowed", "rows": bad_rows, "got": bad_vals[:5],
                             "allowed": [str(a) for a in allowed]}
        out[col] = pd.Series(values, index=df.index, dtype=object)

    return out, problems, notes


# ----------------------------------------------------------------------------
# 3. THE APP
# ----------------------------------------------------------------------------
app = FastAPI(
    title=APP_TITLE,
    description="Predicts whether a student's academic path will be Aligned, At Risk or Misaligned next term.",
    version="1.0.0",
    docs_url=None,        # removes /docs
    redoc_url=None,       # removes /redoc
    openapi_url=None,     # removes /openapi.json
)
ROUTES = ["/", "/health", "/features", "/predict"]


@app.get("/", response_class=PrettyJSONResponse, tags=["Home"],
         summary="Home: lists every endpoint and how to call it")
async def home(request: Request):
    """Service details with every endpoint of this project."""
    base = str(request.base_url).rstrip("/")
    loaded = BUNDLE is not None
    return {
        "service": APP_TITLE,
        "status": "running",
        "what_it_does": "Predicts whether a student's academic path will be Aligned, At Risk or Misaligned "
                        "in the next term, so advisors can act early.",
        "model": ({"loaded": True, "name": BUNDLE["model_name"], "classes": CLASSES}
                  if loaded else {"loaded": False, "detail": LOAD_ERROR}),
        "endpoints": [
            {"method": "GET", "url": f"{base}/",
             "what_it_does": "This page: lists every endpoint and how to call it."},
            {"method": "GET", "url": f"{base}/health",
             "what_it_does": "Checks that the server is up and shows the loaded model details."},
            {"method": "GET", "url": f"{base}/features",
             "what_it_does": "Lists the exact input fields the model expects, their allowed values and example inputs."},
            {"method": "POST", "url": f"{base}/predict",
             "what_it_does": "Predicts next-term alignment for one or more student-terms.",
             "how_to_send": [
                 "Method: POST",
                 f"URL: {base}/predict",
                 "Header: Content-Type: application/json",
                 "Body: JSON with the fields below: one object, a list of objects, or {\"students\": [...]} "
                 "(see example_request). Fields you leave out are filled in by the model."],
             "fields": field_docs(),
             "example_request": EXAMPLE,
             "returns": "For every student: predicted_label (Aligned / At Risk / Misaligned), probabilities, "
                        "advisor_action and data_quality_notes."},
        ],
    }


@app.get("/health", tags=["Status"], summary="Server and model status")
async def health():
    """Reports whether the model is loaded."""
    if BUNDLE is None:
        return JSONResponse(status_code=503, content={"status": "error", "detail": LOAD_ERROR})
    return {"status": "ok", "model": BUNDLE["model_name"], "n_features": len(FEATURES),
            "classes": CLASSES, "trained_at": clean(BUNDLE.get("trained_at")),
            "versions": BUNDLE.get("versions")}


@app.get("/features", tags=["Status"], summary="Input fields the model expects")
async def features():
    """Describes the input the model expects."""
    if BUNDLE is None:
        return JSONResponse(status_code=503, content={"error": LOAD_ERROR})
    return {"numeric": NUMERIC, "categorical": CATEGORY_VALUES,
            "numeric_ranges_seen_in_training": {k: [float(v[0]), float(v[1])] for k, v in RANGES.items()},
            "example_inputs": [EXAMPLE],
            "note": "Send one object, a list of objects, or {'students': [...]} to POST /predict."}


@app.post("/predict", tags=["Prediction"], summary="Predict next-term alignment")
async def predict_route(request: Request):
    """Predicts next-term alignment for one or more student-terms."""
    if BUNDLE is None:
        return JSONResponse(status_code=503, content={"error": "Model not loaded", "detail": LOAD_ERROR})
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Send a JSON body with Content-Type: application/json"})
    if isinstance(payload, dict) and "students" in payload:
        payload = payload["students"]
    records = [payload] if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        return JSONResponse(status_code=400, content={
            "error": "Body must be an object, a list of objects, or {'students': [...]}"})
    if len(records) > MAX_ROWS:
        return JSONResponse(status_code=413, content={"error": f"Too many rows: {len(records)} (limit {MAX_ROWS})"})

    df = pd.DataFrame(records)
    known = [c for c in FEATURES if c in df.columns]
    if not known:
        return JSONResponse(status_code=400, content={
            "error": "None of the model's fields were found in the request",
            "hint": "See GET /features for the full list and example inputs"})

    # ---- type check and cleanup (fixes the "numerical mismatch" errors) ----
    cleaned, problems, notes = validate_and_clean(df)
    if problems:
        return JSONResponse(status_code=422, content={
            "error": "Invalid field values", "problems": problems,
            "hint": "Copy a working example from GET /"})

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        for n in notes:
            n.append(f"{len(missing)} field(s) not sent, filled in by the model: {', '.join(missing[:8])}"
                     + (" ..." if len(missing) > 8 else ""))

    try:
        frame = to_frame(cleaned, BUNDLE)                                  # same code as the command line
        labels, proba = await run_in_threadpool(predict, BUNDLE, frame)    # same prediction code as the command line
    except Exception as exc:                                               # show the real reason instead of a blank 500
        return JSONResponse(status_code=500, content={"error": "Prediction failed", "detail": str(exc)})

    predictions = []
    for i, (label, p) in enumerate(zip(labels, proba)):
        label = str(label)
        item = {"index": i, "predicted_label": label,
                "probabilities": {c: round(float(v), 4) for c, v in zip(CLASSES, p)},
                "advisor_action": ACTIONS.get(label, ""),
                "data_quality_notes": notes[i] if notes[i] else ["ok"]}
        for key in ("student_id", "term"):                                 # echo ids if the caller sent them
            if key in df.columns:
                item[key] = clean(df[key].iloc[i])
        predictions.append(item)
    return {"count": len(predictions), "model": BUNDLE["model_name"], "predictions": predictions}


@app.exception_handler(StarletteHTTPException)
async def http_error(_, exc: StarletteHTTPException):
    """Same JSON error shape for 404, 405 and friends."""
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail, "routes": ROUTES})


# ----------------------------------------------------------------------------
# 4. LOCAL RUN
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=PORT)
