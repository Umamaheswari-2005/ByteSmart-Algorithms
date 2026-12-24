"""Run real local HTTP security/integration checks and bounded load tests.

All tokens and review records are ephemeral. The script does not change the model or dataset.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def request(base, path, method="GET", payload=None, headers=None, timeout=15):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers or {})
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers)


def wait_ready(base, process):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("uvicorn exited before becoming healthy")
        try:
            if request(base, "/ready")[0] == 200:
                return
        except Exception:
            time.sleep(.1)
    raise TimeoutError("application readiness timed out")


def start_server(port, extra_env):
    env = os.environ.copy()
    env.update(extra_env)
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.Popen([PYTHON, "-m", "uvicorn", "app:app", "--host", "127.0.0.1",
                             "--port", str(port), "--no-access-log"], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"
    wait_ready(base, proc)
    return proc, base


def stop_server(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            output, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            output, _ = proc.communicate(timeout=5)
    else:
        output, _ = proc.communicate(timeout=5)
    return output


def test_chunked_limit(port, token, size):
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest("POST", "/recommend")
    conn.putheader("Authorization", f"Bearer {token}")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Transfer-Encoding", "chunked")
    conn.endheaders()
    chunk = b"x" * 2048
    for _ in range(size // len(chunk) + 1):
        conn.send((f"{len(chunk):X}\r\n").encode() + chunk + b"\r\n")
    conn.send(b"0\r\n\r\n")
    response = conn.getresponse()
    body = response.read()
    status = response.status
    conn.close()
    return status, body


def security_integration(port):
    api_token = secrets.token_urlsafe(40)
    review_token = secrets.token_urlsafe(40)
    with TemporaryDirectory(prefix="elp-validation-") as tmp:
        env = {"ELP_ENV": "development", "ELP_REQUIRE_AUTH": "true", "ELP_API_TOKEN": api_token,
               "ELP_REVIEW_TOKEN": review_token, "ELP_REVIEW_LOG": str(Path(tmp) / "reviews.jsonl"),
               "ELP_MAX_REQUEST_BYTES": "4096", "ELP_RATE_LIMIT_PER_MINUTE": "20"}
        proc, base = start_server(port, env)
        results = {}
        logs = ""
        review_path = Path(env["ELP_REVIEW_LOG"])
        try:
            results["ready"] = request(base, "/ready")[0] == 200
            results["unauthenticated_recommend_rejected"] = request(base, "/recommend", "POST", {"history": []})[0] == 401
            results["invalid_token_rejected"] = request(base, "/skills", headers={"Authorization": "Bearer invalid"})[0] == 401
            results["docs_require_auth"] = request(base, "/docs")[0] == 401
            auth = {"Authorization": f"Bearer {api_token}"}
            status, _, headers = request(base, "/recommend", "POST", {"history": []}, auth)
            results["empty_history_abstains"] = status == 200
            results["security_headers_present"] = headers.get("x-content-type-options") == "nosniff"
            oversized = b'{"history":[]}' + b" " * 4200
            req = urllib.request.Request(base + "/recommend", data=oversized, method="POST",
                                         headers={**auth, "Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req, timeout=10)
                size_status = 200
            except urllib.error.HTTPError as exc:
                size_status = exc.code
            results["declared_oversized_body_rejected"] = size_status == 413
            results["streamed_chunked_body_rejected"] = test_chunked_limit(port, api_token, 8192)[0] == 413
            invalid = b'{"student_id":"SENSITIVE_MARKER","history":[{"skill_id":1,"responses":[true]}]}'
            bad_req = urllib.request.Request(base + "/recommend", data=invalid, method="POST",
                                             headers={**auth, "Content-Type": "application/json"})
            try:
                urllib.request.urlopen(bad_req, timeout=10)
                validation_status, validation_body = 200, b""
            except urllib.error.HTTPError as exc:
                validation_status, validation_body = exc.code, exc.read()
            results["malformed_request_sanitized"] = validation_status == 422 and b"SENSITIVE_MARKER" not in validation_body
            results["review_auth_rejected"] = request(base, "/reviews")[0] == 401
            review = {"recommendation": {"recommended_skill_id": 49}, "final_skill_id": 49,
                      "reviewer_id": "claimed-only", "decision": "approve", "reason": "Integration test"}
            review_headers = {"X-Reviewer-Token": review_token, "Idempotency-Key": "validation-key-001"}
            review_status = request(base, "/reviews", "POST", review, review_headers)[0]
            results["review_recorded"] = review_status == 201
            results["duplicate_review_rejected"] = request(base, "/reviews", "POST", review, review_headers)[0] == 409
            results["review_history_paginated"] = request(base, "/reviews?limit=1", headers={"X-Reviewer-Token": review_token})[0] == 200
            review_path.rename(review_path.with_suffix(".saved"))
            review_path.mkdir()
            results["review_storage_failure_controlled"] = request(
                base, "/reviews", headers={"X-Reviewer-Token": review_token})[0] == 503
            results["prometheus_metrics_available"] = request(base, "/metrics/prometheus", headers=auth)[0] == 200
            # Consume the remaining per-IP quota, then verify 429 is explicit.
            rate_codes = [request(base, "/recommend", "POST", {"history": []}, auth)[0] for _ in range(25)]
            results["rate_limit_enforced"] = 429 in rate_codes
        finally:
            logs = stop_server(proc)
        results["sensitive_marker_absent_from_logs"] = "SENSITIVE_MARKER" not in logs
        results["secret_absent_from_logs"] = api_token not in logs and review_token not in logs
    bad_token = secrets.token_urlsafe(40)
    bad_proc = subprocess.Popen([PYTHON, "-m", "uvicorn", "app:app", "--host", "127.0.0.1",
                                 "--port", str(port + 2), "--no-access-log"], cwd=ROOT,
                                env={**os.environ, "PYTHONPATH": str(ROOT), "ELP_REQUIRE_AUTH": "true",
                                     "ELP_API_TOKEN": bad_token, "ELP_REVIEW_TOKEN": secrets.token_urlsafe(40),
                                     "ELP_MODEL_SHA256": "0" * 64}, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
    bad_base = f"http://127.0.0.1:{port + 2}"
    bad_deadline = time.monotonic() + 30
    while time.monotonic() < bad_deadline:
        if bad_proc.poll() is not None:
            raise RuntimeError("bad-hash application exited unexpectedly")
        try:
            if request(bad_base, "/health")[0] == 200:
                break
        except Exception:
            time.sleep(.1)
    ready_status, ready_body, _ = request(bad_base, "/ready")
    rec_status, rec_body, _ = request(bad_base, "/recommend", "POST", {"history": [
        {"skill_id": 49, "responses": [1]}]}, {"Authorization": f"Bearer {bad_token}"})
    failed_logs = stop_server(bad_proc)
    results["tampered_model_prevents_readiness"] = ready_status == 503
    results["model_unavailable_api_is_sanitized"] = rec_status == 503 and b"/home/" not in rec_body
    results["model_failure_logs_no_student_payload"] = "49" not in failed_logs
    return results


def process_stats(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split()
        ticks = int(fields[13]) + int(fields[14])
        status = Path(f"/proc/{pid}/status").read_text()
        rss_kb = int(next(line.split()[1] for line in status.splitlines() if line.startswith("VmRSS:")))
        return ticks, rss_kb
    except Exception:
        return 0, 0


def summarize(values):
    vals = sorted(values)
    if not vals:
        return {"count": 0}
    def pct(p):
        return vals[min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))]
    return {"count": len(vals), "mean_ms": mean(vals), "median_ms": median(vals),
            "p90_ms": pct(.90), "p95_ms": pct(.95), "p99_ms": pct(.99), "max_ms": vals[-1]}


def performance_load(port):
    token = secrets.token_urlsafe(40)
    with TemporaryDirectory(prefix="elp-load-") as tmp:
        proc, base = start_server(port, {"ELP_ENV": "development", "ELP_REQUIRE_AUTH": "true",
                                         "ELP_API_TOKEN": token, "ELP_REVIEW_TOKEN": secrets.token_urlsafe(40),
                                         "ELP_REVIEW_LOG": str(Path(tmp) / "reviews.jsonl"),
                                         "ELP_MAX_REQUEST_BYTES": str(2 * 1024 * 1024),
                                         "ELP_RATE_LIMIT_PER_MINUTE": "100000"})
        auth = {"Authorization": f"Bearer {token}"}
        payload = {"history": [{"skill_id": 49, "responses": [1, 1, 0, 1], "attempts": [1, 1, 2, 1],
                                "hints": [0, 0, 1, 0], "response_times_sec": [12, 9, 35, 11]}]}
        latencies, errors = [], []
        try:
            for _ in range(5):
                request(base, "/recommend", "POST", payload, auth)
            start = time.perf_counter()
            def one_call():
                began = time.perf_counter()
                code, body, _ = request(base, "/recommend", "POST", payload, auth, timeout=20)
                return (time.perf_counter() - began) * 1000, code, body
            with ThreadPoolExecutor(max_workers=16) as pool:
                futures = [pool.submit(one_call) for _ in range(120)]
                for future in as_completed(futures):
                    latency, code, body = future.result()
                    latencies.append(latency)
                    if code != 200:
                        errors.append({"status": code, "body": body[:200].decode("utf-8", "replace")})
            concurrent_seconds = time.perf_counter() - start
            start_ticks, start_rss = process_stats(proc.pid)
            sustained_times = []
            stop = threading.Event()
            samples = []
            def sampler():
                while not stop.wait(.1):
                    samples.append(process_stats(proc.pid))
            monitor = threading.Thread(target=sampler, daemon=True)
            monitor.start()
            sustained_started = time.perf_counter()
            deadline = sustained_started + 15
            def loop_calls():
                local = []
                while time.perf_counter() < deadline:
                    began = time.perf_counter()
                    code, body, _ = request(base, "/recommend", "POST", payload, auth, timeout=20)
                    local.append(((time.perf_counter() - began) * 1000, code, body))
                return local
            with ThreadPoolExecutor(max_workers=16) as pool:
                results = list(pool.map(lambda _: loop_calls(), range(16)))
            stop.set(); monitor.join()
            sustained_seconds = time.perf_counter() - sustained_started
            for batch in results:
                for latency, code, body in batch:
                    sustained_times.append(latency)
                    if code != 200:
                        errors.append({"status": code, "body": body[:200].decode("utf-8", "replace")})
            end_ticks, end_rss = process_stats(proc.pid)
            ticks_per_second = os.sysconf("SC_CLK_TCK")
            cpu_percent = 100.0 * ((end_ticks - start_ticks) / ticks_per_second) / max(sustained_seconds, .001)
            max_rss = max([start_rss, end_rss] + [rss for _, rss in samples]) / 1024
            large_payload = {"history": [{"skill_id": 49, "responses": [1]} for _ in range(300)]}
            large_start = time.perf_counter()
            large_status, large_body, _ = request(base, "/recommend", "POST", large_payload, auth, timeout=30)
            large_latency = (time.perf_counter() - large_start) * 1000
            metrics_status, metrics_body, _ = request(base, "/metrics", headers=auth)
            ready_status = request(base, "/ready")[0]
            report = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "environment": {"python": sys.version, "platform": sys.platform, "worker_count": 1,
                                "host": socket.gethostname()},
                "methodology": {"warmup_requests": 5, "concurrency": 16, "concurrent_requests": 120,
                                "sustained_duration_seconds": sustained_seconds,
                                "sustained_workers": 16, "large_history_entries": 300},
                "single_and_concurrent_request_latency": summarize(latencies),
                "concurrent_requests_per_second": 120 / max(concurrent_seconds, .001),
                "sustained_request_latency": summarize(sustained_times),
                "sustained_requests_per_second": len(sustained_times) / max(sustained_seconds, .001),
                "api_errors": len(errors), "error_samples": errors[:10],
                "process_cpu_percent_during_sustained_load": cpu_percent,
                "process_peak_sampled_rss_mib": max_rss,
                "max_history_status": large_status, "max_history_latency_ms": large_latency,
                "max_history_response": large_body[:200].decode("utf-8", "replace"),
                "metrics_endpoint_status": metrics_status, "readiness_status": ready_status,
                "acceptance_targets": "No deployment SLOs supplied; measurements are local baseline only.",
            }
        finally:
            stop_server(proc)
    return report


def main():
    security = security_integration(9121)
    performance = performance_load(9122)
    result = {"security_integration": security, "performance": performance,
              "all_security_checks_passed": all(security.values())}
    out = ROOT / "PRODUCTION_VALIDATION_REPORT.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"security": security, "performance_summary": {
        "single_concurrent": performance["single_and_concurrent_request_latency"],
        "sustained_rps": performance["sustained_requests_per_second"],
        "sustained_latency": performance["sustained_request_latency"],
        "errors": performance["api_errors"], "cpu_percent": performance["process_cpu_percent_during_sustained_load"],
        "peak_rss_mib": performance["process_peak_sampled_rss_mib"],
        "max_history_status": performance["max_history_status"]}}, indent=2))


if __name__ == "__main__":
    main()
