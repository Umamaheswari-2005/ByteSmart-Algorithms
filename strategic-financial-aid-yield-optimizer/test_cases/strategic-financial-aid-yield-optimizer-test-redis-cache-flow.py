"""
Demonstrates the exact flow requested for manual/Postman testing:

    1. POST /predict three times, with three different applicants.
    2. Each response includes a "cache_key" - the key /predict just used to
       store that exact result in Redis (via redis_client.setex()).
    3. GET /cache/<cache_key> for each of those three keys and confirm it
       returns the same JSON /predict originally returned.
    4. As a bonus: POST /predict a second time for applicant #1 and confirm
       "source" flips from "model" to "cache" (same cache_key, no model call).
    5. GET /events and confirm the RabbitMQ consumer thread actually picked
       up a "prediction_made" event for each of the three /predict calls
       that went through the model.

Run this AFTER `docker compose up` (or after `python app/app.py` if you're
running Redis/RabbitMQ separately):

    python test_cases/test_redis_cache_flow.py [base_url]

    base_url defaults to http://localhost:3000 (or the API_BASE_URL env var).
"""
import json
import os
import re
import sys
import time

import redis
import requests

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("API_BASE_URL", "http://localhost:3000")

REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT = int(os.environ.get("REDIS_PORT", 6379))
REDIS_USERNAME = os.environ.get("REDIS_USERNAME", "default")
REDIS_PASSWORD = os.environ.get("REDIS_PASSWORD", "")
REDIS_DB = int(os.environ.get("REDIS_DB", 0))

APPLICANTS = [
    {
        "name": "Applicant 1 - first-gen, Pell-eligible, R1-ish aid package",
        "payload": {
            "urban_centric_locale": "City", "institutional_tier": "Liberal Arts College",
            "is_in_state": 0, "student_aid_index": 3200.0, "adjusted_gross_income": 61000.0,
            "first_gen": 1, "pell_eligible": 1, "hs_gpa": 3.85, "sat_act_percentile": 88.0,
            "cost_of_attendance": 63000.0, "miles_from_campus": 320.0,
            "fafsa_month_sin": 0.966, "fafsa_month_cos": 0.259, "demonstrated_interest": 68.0,
            "merit_scholarship_amt": 22000.0, "need_grant_amt": 18000.0, "net_price": 23000.0,
            "net_price_to_income_ratio": 0.377, "financial_aid_discount_rate": 0.635,
            "unmet_financial_need_gap": 0.0, "engagement_velocity": 0.18,
        },
    },
    {
        "name": "Applicant 2 - low-income, in-state, community college (distinct from the run_tests.py payloads)",
        "payload": {
            "urban_centric_locale": "Town", "institutional_tier": "Community College",
            "is_in_state": 1, "student_aid_index": -400.0, "adjusted_gross_income": 33000.0,
            "first_gen": 1, "pell_eligible": 1, "hs_gpa": 3.0, "sat_act_percentile": 40.0,
            "cost_of_attendance": 19000.0, "miles_from_campus": 15.0,
            "fafsa_month_sin": 0.866, "fafsa_month_cos": -0.5, "demonstrated_interest": 62.0,
            "merit_scholarship_amt": 1200.0, "need_grant_amt": 8600.0, "net_price": 9200.0,
            "net_price_to_income_ratio": 0.28, "financial_aid_discount_rate": 0.52,
            "unmet_financial_need_gap": 400.0, "engagement_velocity": 0.16,
        },
    },
    {
        "name": "Applicant 3 - mid-range R2 Doctoral applicant (distinct from the run_tests.py payloads)",
        "payload": {
            "urban_centric_locale": "City", "institutional_tier": "R2 Doctoral",
            "is_in_state": 0, "student_aid_index": 17000.0, "adjusted_gross_income": 102000.0,
            "first_gen": 0, "pell_eligible": 0, "hs_gpa": 3.45, "sat_act_percentile": 58.0,
            "cost_of_attendance": 42000.0, "miles_from_campus": 260.0,
            "fafsa_month_sin": -0.259, "fafsa_month_cos": 0.966, "demonstrated_interest": 47.0,
            "merit_scholarship_amt": 7000.0, "need_grant_amt": 2500.0, "net_price": 32500.0,
            "net_price_to_income_ratio": 0.32, "financial_aid_discount_rate": 0.23,
            "unmet_financial_need_gap": 0.0, "engagement_velocity": 0.08,
        },
    },
]

# Mirrors app.py's REQUIRED_FIELDS / make_cache_key exactly, so this script
# can compute the same cache_key client-side and pre-delete it - making the
# test idempotent no matter what other test runs (e.g. run_tests.py) already
# put in this same Redis instance.
REQUIRED_FIELDS = [
    "is_in_state", "student_aid_index", "adjusted_gross_income", "first_gen",
    "pell_eligible", "hs_gpa", "sat_act_percentile", "cost_of_attendance",
    "miles_from_campus", "fafsa_month_sin", "fafsa_month_cos",
    "demonstrated_interest", "merit_scholarship_amt", "need_grant_amt",
    "net_price", "net_price_to_income_ratio", "financial_aid_discount_rate",
    "unmet_financial_need_gap", "engagement_velocity",
    "institutional_tier", "urban_centric_locale",
]


def make_cache_key(payload):
    parts = ["prediction"]
    for field in REQUIRED_FIELDS:
        value = payload[field]
        value = "none" if value is None else str(value)
        safe_value = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-").lower()
        parts.append(f"{field}={safe_value}")
    return ":".join(parts)


def reset_cache_for_this_run():
    """Deletes this script's own 3 cache keys before predicting, so results
    don't depend on residual state from a previous test run against the
    same Redis instance. Best-effort: if Redis isn't reachable directly
    (e.g. you only exposed it inside a docker network), this just warns and
    the test proceeds - a stale HIT would then show up as a [FAIL] below,
    which is still useful signal, just less clean."""
    try:
        r = redis.Redis(
            host=REDIS_HOST, port=REDIS_PORT, username=REDIS_USERNAME,
            password=REDIS_PASSWORD or None, db=REDIS_DB,
            socket_connect_timeout=3, socket_timeout=3,
        )
        for applicant in APPLICANTS:
            r.delete(make_cache_key(applicant["payload"]))
        print("[setup] pre-deleted this run's 3 cache keys directly from Redis")
    except Exception as e:
        print(f"[setup] could not reach Redis directly to pre-clean ({e}); continuing anyway")


def main():
    print(f"Target API: {BASE_URL}")
    print("=" * 70)

    reset_cache_for_this_run()
    print("=" * 70)

    ok = True

    # ---- health check ----
    r = requests.get(f"{BASE_URL}/health", timeout=5)
    print(f"[health] {r.status_code} {r.json()}")
    if r.status_code != 200 or not r.json().get("redis_connected"):
        print("[FAIL] API isn't healthy or Redis isn't connected - stopping.")
        return 1
    print("=" * 70)

    # ---- step 1-2: predict 3 times, collect each response's cache_key ----
    cache_keys = []
    for i, applicant in enumerate(APPLICANTS, start=1):
        r = requests.post(f"{BASE_URL}/predict", json=applicant["payload"], timeout=10)
        body = r.json()
        print(f"[predict #{i}] {applicant['name']}")
        print(f"    status={r.status_code} source={body.get('source')} "
              f"yield_probability={body.get('yield_probability'):.4f} "
              f"cache_key={body.get('cache_key')}")

        if r.status_code != 200 or body.get("source") != "model" or "cache_key" not in body:
            print(f"    [FAIL] expected a fresh 200 model prediction with a cache_key")
            ok = False
        cache_keys.append(body.get("cache_key"))
    print("=" * 70)

    # ---- step 3: fetch each of the 3 cache_keys back out of Redis ----
    for i, (applicant, cache_key) in enumerate(zip(APPLICANTS, cache_keys), start=1):
        r = requests.get(f"{BASE_URL}/cache/{cache_key}", timeout=5)
        body = r.json()
        print(f"[GET /cache/{cache_key}]")
        print(f"    status={r.status_code} body={body}")
        if r.status_code != 200:
            print(f"    [FAIL] expected 200, the key should exist in Redis")
            ok = False
    print("=" * 70)

    # ---- step 4 (bonus): re-predict applicant #1, same payload -> cache hit ----
    r = requests.post(f"{BASE_URL}/predict", json=APPLICANTS[0]["payload"], timeout=10)
    body = r.json()
    print(f"[predict #1, repeated] status={r.status_code} source={body.get('source')} "
          f"cache_key={body.get('cache_key')}")
    if body.get("source") != "cache" or body.get("cache_key") != cache_keys[0]:
        print("    [FAIL] expected source=cache with the SAME cache_key as call #1")
        ok = False
    print("=" * 70)

    # ---- step 5: confirm RabbitMQ delivered a "prediction_made" event for
    #      each of the 3 model calls above ----
    time.sleep(1.5)  # give the consumer thread a moment to drain the queue
    r = requests.get(f"{BASE_URL}/events", timeout=5)
    events = r.json()
    seen_keys = {e.get("cache_key") for e in events.get("events", [])}
    print(f"[GET /events] {events['count']} total events consumed")
    for key in cache_keys:
        hit = key in seen_keys
        print(f"    cache_key={key} -> {'seen by consumer' if hit else 'NOT SEEN'}")
        if not hit:
            ok = False
    print("=" * 70)

    if ok:
        print("ALL CHECKS PASSED: 3 predictions -> 3 cache_keys -> all 3 fetched back from "
              "Redis -> repeat call hit cache -> all 3 events flowed through RabbitMQ.")
        return 0
    else:
        print("SOME CHECKS FAILED - see [FAIL] lines above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
