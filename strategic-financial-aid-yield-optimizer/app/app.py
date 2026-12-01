"""
Strategic Financial Aid Yield Optimizer - XGBoost prediction API (FastAPI).

Same behaviour as the Flask version: Redis result cache + RabbitMQ event feed.
Only the web framework changed (Flask -> FastAPI, served by uvicorn).

Endpoints:
    GET  /                  -> service info + list of every endpoint
    GET  /health            -> status, model / redis / rabbitmq details
    POST /predict           -> yield_probability, predicted_enrolled, cache_key, source
    GET  /cache/{cache_key} -> the exact JSON cached for that key
    GET  /events            -> prediction events the RabbitMQ consumer has processed

Run locally:  uv run python app/app.py      (default port 9101)
In Docker:    PORT=3000 is still set by docker-compose, so Docker keeps working.
"""
import datetime
import json
import os
import pickle
import re
import ssl
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
import pika
import redis
import uvicorn
from fastapi import FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

# ---------------------------------------------------------------------------
# Core app config
# ---------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(APP_DIR, "..", "model", "strategic-financial-aid-yield-model-pipeline.pkl"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/app/predictions")
PORT = int(os.environ.get("PORT", 9101))

PERSIST_PREDICTIONS = os.environ.get("PERSIST_PREDICTIONS", "0") == "1"
LATEST_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "latest_prediction.json")

# ---------------------------------------------------------------------------
# Redis config
# ---------------------------------------------------------------------------
REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT = int(os.environ.get("REDIS_PORT", 6379))
REDIS_USERNAME = os.environ.get("REDIS_USERNAME", "default")
REDIS_PASSWORD = os.environ.get("REDIS_PASSWORD", "")
REDIS_DB = int(os.environ.get("REDIS_DB", 0))
REDIS_USE_TLS = os.environ.get("REDIS_USE_TLS", "false").lower() == "true"
CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL_SECONDS", 3600))

# ---------------------------------------------------------------------------
# RabbitMQ config
# ---------------------------------------------------------------------------
RABBITMQ_HOST = os.environ.get("RABBITMQ_HOST", "localhost")
RABBITMQ_PORT = int(os.environ.get("RABBITMQ_PORT", 5672))
RABBITMQ_USERNAME = os.environ.get("RABBITMQ_USERNAME", "guest")
RABBITMQ_PASSWORD = os.environ.get("RABBITMQ_PASSWORD", "guest")
RABBITMQ_VHOST = os.environ.get("RABBITMQ_VHOST", "/")
RABBITMQ_USE_TLS = os.environ.get("RABBITMQ_USE_TLS", "false").lower() == "true"
QUEUE_NAME = os.environ.get("QUEUE_NAME", "prediction_events")

# ---------------------------------------------------------------------------
# Load the trained pipeline once, at process start-up
# ---------------------------------------------------------------------------
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURE_COLUMNS = list(model.feature_names_in_)

TIER_MAPPING = {
    "Community College": 0,
    "Regional Comprehensive": 1,
    "R2 Doctoral": 2,
    "R1 Research": 3,
    "Liberal Arts College": 4,
}
LOCALE_CATEGORIES = ["City", "Suburb", "Town", "Rural"]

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

# ---------------------------------------------------------------------------
# Redis client (one shared, connection-pooled, thread-safe client)
# ---------------------------------------------------------------------------
redis_client = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    username=REDIS_USERNAME,
    password=REDIS_PASSWORD or None,
    db=REDIS_DB,
    ssl=REDIS_USE_TLS,
    decode_responses=True,
    socket_connect_timeout=3,
    socket_timeout=3,
)


def redis_is_connected():
    try:
        return redis_client.ping()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# RabbitMQ - short-lived connection per publish + one long-lived consumer
# thread (pika connections are not thread-safe).
# ---------------------------------------------------------------------------
def get_rabbitmq_connection():
    credentials = pika.PlainCredentials(RABBITMQ_USERNAME, RABBITMQ_PASSWORD)

    if RABBITMQ_USE_TLS:
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ssl_options = pika.SSLOptions(ssl_context, RABBITMQ_HOST)
        params = pika.ConnectionParameters(
            host=RABBITMQ_HOST, port=RABBITMQ_PORT, virtual_host=RABBITMQ_VHOST,
            credentials=credentials, ssl_options=ssl_options,
        )
    else:
        params = pika.ConnectionParameters(
            host=RABBITMQ_HOST, port=RABBITMQ_PORT, virtual_host=RABBITMQ_VHOST,
            credentials=credentials,
        )
    return pika.BlockingConnection(params)


def publish_event(message):
    """Opens a short-lived connection, publishes one message, closes it again."""
    connection = get_rabbitmq_connection()
    try:
        channel = connection.channel()
        channel.queue_declare(queue=QUEUE_NAME, durable=True)
        channel.basic_publish(
            exchange="",
            routing_key=QUEUE_NAME,
            body=json.dumps(message),
            properties=pika.BasicProperties(delivery_mode=2),  # persistent
        )
    finally:
        connection.close()


processed_events = []
_events_lock = threading.Lock()
MAX_EVENTS_KEPT = 200


def handle_prediction_event(ch, method, properties, body):
    try:
        event = json.loads(body)
        event["_consumed_at"] = datetime.datetime.now().isoformat()
        with _events_lock:
            processed_events.append(event)
            if len(processed_events) > MAX_EVENTS_KEPT:
                del processed_events[0]
    finally:
        ch.basic_ack(delivery_tag=method.delivery_tag)


def run_consumer():
    """Runs forever in a background thread; retries if RabbitMQ is down."""
    while True:
        try:
            connection = get_rabbitmq_connection()
            channel = connection.channel()
            channel.queue_declare(queue=QUEUE_NAME, durable=True)
            channel.basic_qos(prefetch_count=1)
            channel.basic_consume(queue=QUEUE_NAME, on_message_callback=handle_prediction_event)
            print(f"[consumer] connected, listening on queue '{QUEUE_NAME}'")
            channel.start_consuming()
        except Exception as e:
            print(f"[consumer] RabbitMQ unavailable ({e}); retrying in 5s")
            time.sleep(5)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Start the RabbitMQ consumer when the server starts (replaces the
    # module-level thread start used in the Flask version).
    threading.Thread(target=run_consumer, daemon=True).start()
    yield


app = FastAPI(
    title="Strategic Financial Aid Yield Optimizer API",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Preprocessing / validation (unchanged)
# ---------------------------------------------------------------------------
def preprocess_applicant_for_model(raw_df):
    """Raw applicant row(s) -> model-ready row(s), aligned to FEATURE_COLUMNS."""
    model_df = raw_df.copy()

    if "institutional_tier" in model_df.columns:
        model_df["institutional_tier"] = model_df["institutional_tier"].map(TIER_MAPPING)

    if "urban_centric_locale" in model_df.columns:
        locale = model_df["urban_centric_locale"].copy()
        model_df = model_df.drop(columns=["urban_centric_locale"])

        locale_columns = [c for c in FEATURE_COLUMNS if c.startswith("urban_centric_locale_")]
        for col in locale_columns:
            category = col.replace("urban_centric_locale_", "", 1)
            model_df[col] = (locale == category).astype(int)

    if "net_price_to_income_ratio" in model_df.columns:
        model_df["net_price_to_income_ratio"] = np.log1p(model_df["net_price_to_income_ratio"])

    model_df = model_df.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    return model_df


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

    return None


def make_cache_key(payload):
    """Readable Redis key, e.g. prediction:student_aid_index:40056."""
    aid_index = payload.get("student_aid_index")
    if aid_index is not None:
        safe_aid_index = re.sub(
            r"[^A-Za-z0-9_.-]+", "-", str(aid_index)
        ).strip("-").lower()
        return f"prediction:student_aid_index:{safe_aid_index}"

    parts = ["prediction"]
    for field in REQUIRED_FIELDS:
        value = payload[field]
        value = "none" if value is None else str(value)
        safe_value = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-").lower()
        parts.append(f"{field}={safe_value}")

    return ":".join(parts)


def save_prediction_output(payload, response_body):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    record = {
        "timestamp": datetime.datetime.now().isoformat(),
        "input": payload,
        "output": response_body,
    }
    filename = f"prediction_{datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f')}.json"
    filepath = os.path.join(OUTPUT_DIR, filename)

    with open(filepath, "w") as f:
        json.dump(record, f, indent=2)
    with open(LATEST_OUTPUT_PATH, "w") as f:
        json.dump(record, f, indent=2)

    return filepath


# ---------------------------------------------------------------------------
# Home page content
# ---------------------------------------------------------------------------
PREDICT_FIELDS = {
    "urban_centric_locale": {"required": True, "meaning": "Campus locale: City, Suburb, Town or Rural"},
    "institutional_tier": {
        "required": True,
        "meaning": "One of: Community College, Regional Comprehensive, R2 Doctoral, R1 Research, Liberal Arts College",
    },
    "is_in_state": {"required": True, "meaning": "1 if the applicant is in-state, else 0"},
    "student_aid_index": {"required": True, "meaning": "Student Aid Index (SAI); also used as the cache key"},
    "adjusted_gross_income": {"required": True, "meaning": "Family adjusted gross income in USD"},
    "first_gen": {"required": True, "meaning": "1 if first-generation college student, else 0"},
    "pell_eligible": {"required": True, "meaning": "1 if Pell-grant eligible, else 0"},
    "hs_gpa": {"required": True, "meaning": "High-school GPA (about 1.5 - 4.0)"},
    "sat_act_percentile": {
        "required": True,
        "meaning": "SAT/ACT percentile (1-99). Must be sent, but may be null for test-optional applicants",
    },
    "cost_of_attendance": {"required": True, "meaning": "Total yearly cost of attendance in USD"},
    "miles_from_campus": {"required": True, "meaning": "Distance from home to campus in miles"},
    "fafsa_month_sin": {"required": True, "meaning": "sin(2*pi*month/12) of the FAFSA submission month"},
    "fafsa_month_cos": {"required": True, "meaning": "cos(2*pi*month/12) of the FAFSA submission month"},
    "demonstrated_interest": {"required": True, "meaning": "Demonstrated interest score (0-100)"},
    "merit_scholarship_amt": {"required": True, "meaning": "Merit scholarship offered in USD"},
    "need_grant_amt": {"required": True, "meaning": "Need-based grant offered in USD"},
    "net_price": {"required": True, "meaning": "Cost of attendance minus total aid, in USD"},
    "net_price_to_income_ratio": {"required": True, "meaning": "net_price / adjusted_gross_income"},
    "financial_aid_discount_rate": {"required": True, "meaning": "total aid / cost_of_attendance (0 - 1)"},
    "unmet_financial_need_gap": {"required": True, "meaning": "Need that is still not covered by aid, in USD"},
    "engagement_velocity": {"required": True, "meaning": "How quickly the applicant is engaging with the school"},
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
    "fafsa_month_sin": 0.966,
    "fafsa_month_cos": 0.259,
    "demonstrated_interest": 68.0,
    "merit_scholarship_amt": 22000.0,
    "need_grant_amt": 18000.0,
    "net_price": 23000.0,
    "net_price_to_income_ratio": 0.377,
    "financial_aid_discount_rate": 0.635,
    "unmet_financial_need_gap": 0.0,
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
                        "given their profile and financial-aid offer.",
        "endpoints": [
            {
                "method": "GET",
                "url": f"{base}/",
                "what_it_does": "This page: lists every endpoint and how to call it.",
            },
            {
                "method": "GET",
                "url": f"{base}/health",
                "what_it_does": "Checks that the server is up and shows model, Redis and RabbitMQ status.",
            },
            {
                "method": "POST",
                "url": f"{base}/predict",
                "what_it_does": "Returns the enrollment (yield) probability for one applicant. "
                                "Results are cached in Redis and a prediction event is sent to RabbitMQ.",
                "how_to_send": [
                    "Method: POST",
                    f"URL: {base}/predict",
                    "Header: Content-Type: application/json",
                    "Body: JSON with the fields below (see example_request)",
                ],
                "fields": PREDICT_FIELDS,
                "example_request": EXAMPLE_REQUEST,
            },
            {
                "method": "GET",
                "url": f"{base}/cache/{{cache_key}}",
                "what_it_does": "Fetches the exact result stored in Redis for a cache_key "
                                "(the cache_key is returned by /predict).",
                "example": f"{base}/cache/prediction:student_aid_index:3200.0",
            },
            {
                "method": "GET",
                "url": f"{base}/events?limit=50",
                "what_it_does": "Shows prediction events the RabbitMQ consumer has processed so far "
                                "(limit = how many latest events to return, default 50).",
            },
        ],
    })


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "redis_connected": redis_is_connected(),
        "rabbitmq_queue": QUEUE_NAME,
        "events_consumed": len(processed_events),
    }


def _predict_sync(payload):
    """Blocking work (Redis, model, RabbitMQ) - run in a worker thread."""
    cache_key = make_cache_key(payload)

    # 1. cache lookup
    try:
        cached = redis_client.get(cache_key)
    except Exception as e:
        cached = None
        print(f"[redis] read failed, falling back to the model: {e}")

    if cached:
        body = json.loads(cached)
        body["source"] = "cache"
        return JSONResponse(body, status_code=200)

    # 2. cache miss: run the model
    try:
        raw_row = pd.DataFrame([{f: payload[f] for f in REQUIRED_FIELDS}])
        model_row = preprocess_applicant_for_model(raw_row)

        proba = float(model.predict_proba(model_row)[:, 1][0])
        predicted_enrolled = proba >= 0.5
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

    response_body = {
        "yield_probability": proba,
        "predicted_enrolled": predicted_enrolled,
        "cache_key": cache_key,
        "source": "model",
    }

    if PERSIST_PREDICTIONS:
        response_body["saved_to"] = save_prediction_output(payload, response_body)

    # 3. write-through cache
    try:
        redis_client.setex(cache_key, CACHE_TTL_SECONDS, json.dumps(response_body))
    except Exception as e:
        print(f"[redis] write failed, prediction still returned uncached: {e}")

    # 4. best-effort event publish
    try:
        publish_event({
            "event": "prediction_made",
            "cache_key": cache_key,
            "timestamp": datetime.datetime.now().isoformat(),
            "input": payload,
            "output": response_body,
        })
    except Exception as e:
        print(f"[rabbitmq] publish failed: {e}")

    return JSONResponse(response_body, status_code=200)


@app.post("/predict")
async def predict(request: Request):
    # Parse manually (instead of a pydantic model) so every bad body - invalid
    # JSON, a JSON array, missing/wrong-typed fields - gets the same 400 +
    # {"error": ...} response the Flask version returned.
    try:
        payload = await request.json()
    except Exception:
        payload = None

    error = validate_payload(payload)
    if error:
        return JSONResponse({"error": error}, status_code=400)

    return await run_in_threadpool(_predict_sync, payload)


@app.get("/cache/{cache_key}")
def get_cached_prediction(cache_key: str):
    """Fetches the exact JSON /predict stored in Redis under this key."""
    try:
        cached = redis_client.get(cache_key)
    except Exception as e:
        return JSONResponse({"error": f"could not reach redis: {e}"}, status_code=502)

    if cached is None:
        return JSONResponse(
            {"error": f"no cached entry for key '{cache_key}' (missing, expired, or never predicted)"},
            status_code=404,
        )

    return JSONResponse(json.loads(cached), status_code=200)


@app.get("/events")
def get_events(limit: int = Query(50)):
    """Prediction events the RabbitMQ consumer thread has processed so far."""
    with _events_lock:
        events = processed_events[-limit:]
        count = len(processed_events)
    return {"count": count, "events": events}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
