"""
Sends every payload in test_payloads.json to a running instance of the
/predict API (by default a local instance) and checks that the
returned JSON matches what's expected: the right HTTP status, the right
fields present, a probability that actually falls inside [0, 1], and -
where the test case says so - a directionally-correct prediction (e.g. a
clearly high-price/low-engagement applicant should score low).

Also runs any "relational_checks": comparisons BETWEEN two test cases'
predicted probabilities (e.g. higher demonstrated_interest should never
score lower than an otherwise-identical low-interest applicant), the same
directional-sanity idea as Notebook 3's price-sensitivity monotonicity test.

Run this AFTER the app is up, e.g.:
    python scripts/app.py &
    python3 test_cases/strategic-financial-aid-yield-optimizer-run-tests.py

Usage:
    python3 test_cases/strategic-financial-aid-yield-optimizer-run-tests.py [base_url]

    base_url defaults to http://localhost:9101 (or the API_BASE_URL env var).
"""
import json
import os
import sys

import requests

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("API_BASE_URL", "http://localhost:9101")
PAYLOADS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_payloads.json")


def check_health():
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        ok = r.status_code == 200 and r.json().get("model_loaded") is True
        print(f"[{'PASS' if ok else 'FAIL'}] GET /health -> {r.status_code} {r.json()}")
        return ok
    except Exception as e:
        print(f"[ERROR] GET /health -> could not reach {BASE_URL} ({e})")
        return False


def post_case(case):
    """Sends one test case's payload the right way and returns the requests.Response."""
    if case.get("raw_payload") == "literal":
        # Deliberately malformed JSON syntax, sent as raw bytes rather than
        # through requests' json= (which would always emit valid JSON).
        return requests.post(
            f"{BASE_URL}/predict",
            data=case["payload"],
            headers={"Content-Type": "application/json"},
            timeout=10,
        )
    return requests.post(f"{BASE_URL}/predict", json=case["payload"], timeout=10)


def run_case(case, probabilities):
    name = case["id"]
    try:
        r = post_case(case)
    except Exception as e:
        return False, f"request failed: {e}"

    if r.status_code != case["expect_status"]:
        return False, f"expected status {case['expect_status']}, got {r.status_code} - body: {r.text[:200]}"

    try:
        body = r.json()
    except Exception:
        return False, f"response was not valid JSON: {r.text[:200]}"

    missing_fields = [f for f in case["expect_fields"] if f not in body]
    if missing_fields:
        return False, f"response missing expected fields {missing_fields} - got keys {list(body.keys())}"

    if case["expect_status"] != 200:
        return True, f"correctly rejected with: {body.get('error')}"

    proba = body.get("yield_probability")
    if not isinstance(proba, (int, float)) or not (0.0 <= proba <= 1.0):
        return False, f"yield_probability out of range or wrong type: {proba}"
    if not isinstance(body.get("predicted_enrolled"), bool):
        return False, f"predicted_enrolled is not a boolean: {body.get('predicted_enrolled')}"

    probabilities[name] = proba

    if "min_yield_probability" in case and proba < case["min_yield_probability"]:
        return False, f"yield_probability={proba:.3f} is below the expected minimum {case['min_yield_probability']}"
    if "max_yield_probability" in case and proba > case["max_yield_probability"]:
        return False, f"yield_probability={proba:.3f} is above the expected maximum {case['max_yield_probability']}"

    return True, f"yield_probability={proba:.3f}, predicted_enrolled={body['predicted_enrolled']}"


def run_relational_checks(spec, probabilities):
    results = []
    for rc in spec.get("relational_checks", []):
        higher_id, lower_id = rc["higher_id"], rc["lower_id"]
        tol = rc.get("tolerance", 0.0)
        if higher_id not in probabilities or lower_id not in probabilities:
            results.append((rc["id"], False, f"missing probabilities for {higher_id}/{lower_id} (did those cases fail?)"))
            continue
        p_high, p_low = probabilities[higher_id], probabilities[lower_id]
        ok = p_high >= p_low - tol
        results.append((rc["id"], ok, f"{higher_id}={p_high:.3f} vs {lower_id}={p_low:.3f} (tolerance={tol})"))
    return results


def main():
    with open(PAYLOADS_PATH) as f:
        spec = json.load(f)

    print(f"Target API: {BASE_URL}")
    print("=" * 70)

    health_ok = check_health()
    print("=" * 70)

    try:
        requests.get(f"{BASE_URL}/health", timeout=5)
    except requests.RequestException:
        print(f"No API is answering at {BASE_URL}, so no test cases were run.")
        print("Start it in another terminal, from the project root, and leave it running:")
        print("    export MODEL_SHA256=$(sha256sum model/strategic-financial-aid-yield-model.json | cut -d' ' -f1)")
        print("    python3 scripts/app.py")
        print("If it listens on a different port, pass the URL: <this script> http://localhost:PORT")
        sys.exit(2)

    probabilities = {}
    results = []
    for case in spec["test_cases"]:
        ok, msg = run_case(case, probabilities)
        results.append((case["id"], ok, msg))
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['id']} - {case['description']}")
        print(f"        {msg}")

    print("=" * 70)
    relational_results = run_relational_checks(spec, probabilities)
    for rc_id, ok, msg in relational_results:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {rc_id} (relational check)")
        print(f"        {msg}")

    print("=" * 70)
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    rel_passed = sum(1 for _, ok, _ in relational_results if ok)
    rel_total = len(relational_results)
    print(
        f"{passed}/{total} predict test cases passed, "
        f"{rel_passed}/{rel_total} relational checks passed"
        + (" | health check OK" if health_ok else " | health check FAILED")
    )

    if passed != total or rel_passed != rel_total or not health_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()