"""Concurrent HTTP smoke/load test using only the Python standard library."""
import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
QUERY_PATH = ROOT / "data" / "recommendation-evaluation-queries.jsonl"

def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, int(quantile * len(ordered)) - 1))]

def make_request(url: str, token: str | None, payload: dict, timeout: float) -> tuple[int, float, str | None]:
    body = json.dumps({"course_title": payload["title"], "subject": payload["subject"], "description": payload["description"], "top_n": 5}).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, data=body, headers=headers)
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read())
            recs = result.get("related_courses", [])
            ids = [item.get("course_id") for item in recs]
            if len(ids) != len(set(ids)) or any(not value for value in ids):
                return response.status, (time.perf_counter() - started) * 1000, "duplicate or missing course ID"
            return response.status, (time.perf_counter() - started) * 1000, None
    except Exception as exc:
        return getattr(exc, "code", 0), (time.perf_counter() - started) * 1000, str(exc)

async def run(args) -> int:
    token = args.token or os.getenv("RECOMMENDER_API_TOKEN")
    queries = [json.loads(line) for line in QUERY_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    semaphore = asyncio.Semaphore(args.concurrency)
    async def one(index: int):
        async with semaphore:
            return await asyncio.to_thread(make_request, args.url, token, queries[index % len(queries)], args.timeout)
    started = time.perf_counter()
    results = await asyncio.gather(*(one(index) for index in range(args.requests)))
    elapsed = time.perf_counter() - started
    latencies = [entry[1] for entry in results]
    statuses = {str(code): sum(entry[0] == code for entry in results) for code in sorted({entry[0] for entry in results})}
    print(json.dumps({"requests": args.requests, "concurrency": args.concurrency, "elapsed_seconds": round(elapsed, 3), "throughput_rps": round(args.requests / elapsed, 2), "statuses": statuses, "latency_ms": {"p50": round(statistics.median(latencies), 2), "p95": round(percentile(latencies, .95), 2), "p99": round(percentile(latencies, .99), 2), "max": round(max(latencies), 2)}, "failures": [entry[2] for entry in results if entry[2]][:5]}, indent=2))
    return 0 if all(entry[0] == 200 and entry[2] is None for entry in results) else 1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:9110/recommend")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--token", default=None)
    args = parser.parse_args()
    if args.requests < 1 or args.concurrency < 1:
        parser.error("--requests and --concurrency must be positive")
    raise SystemExit(asyncio.run(run(args)))

if __name__ == "__main__":
    main()
