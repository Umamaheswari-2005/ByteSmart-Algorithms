"""FastAPI service for the cold-start course recommender."""
import importlib.util
import hmac
import logging
import math
import os
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from prediction_output import save_prediction_json

PROJECT_ROOT = Path(__file__).resolve().parent
RECOMMENDER_PATH = PROJECT_ROOT / "recommender-system" / "exploratory-cold-star-recommender-engine-recommender-system.py"
spec = importlib.util.spec_from_file_location("cold_start_recommender", RECOMMENDER_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load recommender module: {RECOMMENDER_PATH}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
load_recommender = module.load_recommender
recommend_courses = module.recommend_courses

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("course_recommender")
model_bundle: dict[str, Any] | None = None
startup_error: str | None = None
MAX_BODY_BYTES = int(os.getenv("MAX_REQUEST_BYTES", "12000"))
RECOMMENDATION_TIMEOUT_SECONDS = float(os.getenv("RECOMMENDATION_TIMEOUT_SECONDS", "2.0"))
RATE_LIMIT_PER_MINUTE = int(os.getenv("RECOMMENDATION_RATE_LIMIT_PER_MINUTE", "120"))
RATE_LIMIT_BURST = max(1, int(os.getenv("RECOMMENDATION_RATE_LIMIT_BURST", "30")))
RATE_LIMIT_MAX_CLIENTS = int(os.getenv("RATE_LIMIT_MAX_TRACKED_CLIENTS", "10000"))
if RECOMMENDATION_TIMEOUT_SECONDS <= 0 or RATE_LIMIT_PER_MINUTE <= 0 or RATE_LIMIT_MAX_CLIENTS <= 0:
    raise ValueError("Timeout, rate-limit and tracked-client settings must be positive.")
request_durations_ms: deque[float] = deque(maxlen=1000)
request_count = 0
request_errors = 0
request_rejections = 0
rate_limit_buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
rate_limit_lock = threading.Lock()

def consume_recommendation_token(client_key: str, now: float | None = None) -> tuple[bool, int]:
    """Process-local token bucket. Use an ingress/shared store for fleet-wide limits."""
    now = time.monotonic() if now is None else now
    refill_per_second = RATE_LIMIT_PER_MINUTE / 60.0
    capacity = float(RATE_LIMIT_BURST)
    with rate_limit_lock:
        state = rate_limit_buckets.get(client_key)
        if state is None:
            tokens, previous = capacity, now
        else:
            tokens, previous = state
            tokens = min(capacity, tokens + max(0.0, now - previous) * refill_per_second)
        allowed = tokens >= 1.0
        if allowed:
            tokens -= 1.0
        retry_after = 0 if allowed else max(1, math.ceil((1.0 - tokens) / refill_per_second))
        rate_limit_buckets[client_key] = (tokens, now)
        rate_limit_buckets.move_to_end(client_key)
        while len(rate_limit_buckets) > RATE_LIMIT_MAX_CLIENTS:
            rate_limit_buckets.popitem(last=False)
        return allowed, retry_after

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_bundle, startup_error
    if os.getenv("APP_ENV", "development").casefold() == "production" and not os.getenv("RECOMMENDER_API_TOKEN"):
        model_bundle = None
        startup_error = "Production configuration requires RECOMMENDER_API_TOKEN"
        logger.error("recommender_initialization_blocked reason=missing_production_api_token")
        yield
        return
    try:
        model_bundle = load_recommender()
        startup_error = None
        logger.info("recommender_ready courses=%d model_version=%s sha256=%s", len(model_bundle["courses"]), model_bundle["model_version"], model_bundle["catalog_sha256"])
    except Exception:
        model_bundle = None
        startup_error = "Catalog initialization failed"
        logger.exception("recommender_initialization_failed")
    yield

app = FastAPI(title="Exploratory Cold-Start Recommender Engine", version="2.0.0", lifespan=lifespan)

@app.middleware("http")
async def request_controls(request: Request, call_next):
    global request_count, request_errors, request_rejections
    started = time.perf_counter()
    length = request.headers.get("content-length")
    if length and int(length) > MAX_BODY_BYTES:
        request_count += 1
        request_rejections += 1
        elapsed_ms = (time.perf_counter() - started) * 1000
        request_durations_ms.append(elapsed_ms)
        logger.warning("http_request_rejected method=%s path=%s reason=body_too_large", request.method, request.url.path)
        return JSONResponse(status_code=413, content={"detail": "Request body too large"})
    if request.method == "POST" and request.url.path == "/recommend":
        client_key = request.client.host if request.client else "unknown"
        allowed, retry_after = consume_recommendation_token(client_key)
        if not allowed:
            request_count += 1
            request_rejections += 1
            request_durations_ms.append((time.perf_counter() - started) * 1000)
            logger.warning("http_request_rejected method=POST path=/recommend reason=rate_limit client=%s", client_key)
            return JSONResponse(status_code=429, content={"detail": "Recommendation rate limit exceeded"}, headers={"Retry-After": str(retry_after)})
    try:
        response = await call_next(request)
        if response.status_code >= 500:
            request_errors += 1
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        request_count += 1
        request_durations_ms.append(elapsed_ms)
        logger.info("http_request method=%s path=%s elapsed_ms=%.2f", request.method, request.url.path, elapsed_ms)

class RecommendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    course_title: str = Field(min_length=1, max_length=200)
    subject: str = Field(default="", max_length=100)
    description: str = Field(default="", max_length=5000)
    top_n: int = Field(default=5, ge=1, le=20)
    delivery_type: str | None = Field(default=None, max_length=64)
    requester_type: str | None = Field(default=None, max_length=64)
    requester_id: str | None = Field(default=None, max_length=120)
    requester_name: str | None = Field(default=None, max_length=200)

@app.get("/")
def home():
    return {"message": "Course recommender API", "docs": "/docs", "health": "/health", "recommend_endpoint": "POST /recommend"}

@app.get("/live")
def live():
    return {"status": "alive"}

@app.get("/health")
def health():
    ready = model_bundle is not None
    return {"status": "ok" if ready else "not_ready", "model_loaded": ready, "courses_indexed": len(model_bundle["courses"]) if ready else 0, "model_version": model_bundle.get("model_version") if ready else None, "catalog_sha256": model_bundle.get("catalog_sha256") if ready else None, "detail": startup_error}

@app.get("/metrics")
def metrics():
    ordered = sorted(request_durations_ms)
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * .95))] if ordered else 0.0
    return {"requests_total": request_count, "server_errors_total": request_errors, "client_rejections_total": request_rejections, "rate_limiter_clients": len(rate_limit_buckets), "observed_requests": len(ordered), "request_latency_ms_p95": round(p95, 2)}

def require_admin(token: str | None):
    expected = os.getenv("RECOMMENDER_ADMIN_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="Catalogue refresh is disabled: admin token is not configured")
    if not hmac.compare_digest(token or "", expected):
        raise HTTPException(status_code=401, detail="Invalid admin token")

@app.post("/admin/refresh")
def refresh_catalog(x_admin_token: str | None = Header(default=None)):
    global model_bundle, startup_error
    require_admin(x_admin_token)
    try:
        replacement = load_recommender()
        model_bundle = replacement
        startup_error = None
        logger.info("catalog_refresh_succeeded courses=%d model_version=%s sha256=%s", len(replacement["courses"]), replacement["model_version"], replacement["catalog_sha256"])
        return {"status": "refreshed", "courses_indexed": len(replacement["courses"]), "model_version": replacement["model_version"], "catalog_sha256": replacement["catalog_sha256"]}
    except Exception:
        logger.exception("catalog_refresh_failed; retaining previous bundle")
        raise HTTPException(status_code=503, detail="Catalogue refresh failed; previous index retained")

@app.post("/recommend")
def recommend(request: RecommendRequest, authorization: str | None = Header(default=None)):
    if model_bundle is None:
        raise HTTPException(status_code=503, detail="Recommender is not ready")
    expected = os.getenv("RECOMMENDER_API_TOKEN")
    # Deployments can require bearer-style shared-secret authentication without
    # adding an external identity dependency; local development stays simple.
    if expected and not hmac.compare_digest(authorization or "", f"Bearer {expected}"):
        raise HTTPException(status_code=401, detail="Authentication required")
    try:
        result = recommend_courses(request.course_title, request.subject, request.description, request.top_n, model_bundle, delivery_type=request.delivery_type, timeout_seconds=RECOMMENDATION_TIMEOUT_SECONDS)
        output_path = save_prediction_json(
            result=result,
            model_version=model_bundle.get("model_version", "unknown"),
            requester_type=request.requester_type,
            requester_id=request.requester_id,
            requester_name=request.requester_name,
        )
        result["prediction_file"] = str(output_path)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Recommendation timed out") from exc
    except Exception:
        logger.exception("recommendation_failed")
        raise HTTPException(status_code=500, detail="Recommendation failed")

def main():
    import uvicorn
    uvicorn.run("app:app", host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "9110")), workers=int(os.getenv("WEB_CONCURRENCY", "1")), limit_concurrency=int(os.getenv("UVICORN_LIMIT_CONCURRENCY", "100")), timeout_keep_alive=int(os.getenv("UVICORN_TIMEOUT_KEEP_ALIVE", "5")), timeout_graceful_shutdown=int(os.getenv("UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN", "30")))

if __name__ == "__main__":
    main()
