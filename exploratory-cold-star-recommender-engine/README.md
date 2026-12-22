# Exploratory Cold-Start Recommender Engine

A content-based course recommender for new course descriptions. The service builds an in-memory TF-IDF index from the local catalog at startup. It does not load pickle files. Scores measure text similarity and are not probabilities or evidence of academic equivalence.

## Data and known limits

`data/course-catalog.csv` is the supplied catalog from [UIUC Data Science Discovery](https://dsdiscovery.web.illinois.edu/dataset/course-catalog/). The provided file currently contains 13,437 section rows, all from Fall 2026. This is one institution and one term. It does not support claims about cross-term or cross-institution quality. The source currently omits `Number`, `YearTerm`, and prerequisite data despite those fields being described by the dataset documentation. The system generates deterministic internal `course_id` values from available catalog fields; these are not registrar IDs. It does not infer course level, prerequisites, or difficulty when those fields are absent.

The dataset page describes the catalog and links the CSV but does not state a reuse license or permissions terms. Confirm the applicable reuse permission with the data owner before external/commercial deployment. This repository does not assert a license for the source data.

Preprocessing decodes HTML entities, normalizes subject codes, drops section-only fields and combines delivery variants into course-level rows:

```bash
uv run python data/exploratory-cold-star-recommender-engine-dataset-preprocess.py
```

## Install and run

```bash
uv sync --active
uv run python app.py
```

The default port is `9110`; configure `PORT`, `HOST`, and `WEB_CONCURRENCY` for deployment. Use one worker unless memory budgeting permits one full index per worker. Startup builds the catalog index; `/live` reports process liveness, `/health` reports model readiness and the source checksum, and `/metrics` exposes in-memory request/error counts and observed p95 latency (last 1,000 requests).

`POST /recommend` accepts `course_title` (1–200 chars), optional `subject` (up to 100 chars), optional `description` (up to 5,000 chars), and `top_n` (1–20). Optional `requester_type`, `requester_id`, and `requester_name` fields let a caller attach a student, institution, or company identity; names are caller supplied and are not inferred. Each successful recommendation is saved as an atomic JSON document under `prediction_outputs/` using the `algorithm`, `generated_at`, `fields`, and `records` envelope. Set `RECOMMENDER_PREDICTION_DIR` to change the output directory. The API response includes the saved path as `prediction_file`. Requests over `MAX_REQUEST_BYTES` (default 12,000) are rejected. Set `RECOMMENDER_API_TOKEN` to require `Authorization: Bearer <token>`. Set `APP_ENV=production` to fail readiness closed if that token is missing. Set `RECOMMENDER_ADMIN_TOKEN` to enable authenticated `POST /admin/refresh` after replacing the catalog file. Refresh swaps the index only after successful rebuild; failures retain the previous index. Logs go to stderr and include readiness, refresh and failure events.

Responses include deterministic internal course IDs, scores, a text-overlap explanation, a weak/moderate/strong label, available delivery types and available catalog metadata. Optional `delivery_type` filters against values actually present in the catalog. Course level is derived only when a numeric course number exists; academic difficulty is not inferred. The provisional similarity floor defaults to 0.04 and can be set with `RECOMMENDER_MIN_SIMILARITY`; strength cutoffs can be set with `RECOMMENDER_MODERATE_THRESHOLD` and `RECOMMENDER_STRONG_THRESHOLD`. These defaults are configurable but not empirically calibrated because human relevance labels are unavailable. Results are deduplicated by internal ID and capped per department to reduce single-department exposure. This is a basic exposure constraint, not a fairness audit.

## Evaluation and tests

Install the development test tools and run:

```bash
uv sync --active --group dev
uv run pytest -q recommender-system/exploratory-cold-star-recommender-engine-test.py
```

The test suite covers catalog identity/cleanup, aliases and ranking, duplicate exclusion, threshold and explanation fields, human-label `Precision@K`, BM25 baseline generation, request validation, live HTTP behavior, authentication, and failed-refresh rollback. `evaluate_labels()` accepts JSONL rows of `{"query":"...", "ranked_ids":[...], "relevant_ids":[...], "bm25_ranked_ids":[...]}` and reports Precision@K, Recall@K and NDCG@K for TF-IDF and BM25 against human judgments. `data/recommendation-evaluation-queries.jsonl` and `recommender-system/evaluate-recommendations.py` provide a reproducible five-query descriptive comparison with coverage, department impressions, BM25 overlap and a clearly labeled keyword proxy. No relevance annotation file is supplied, so no human Precision@K or BM25 quality comparison is claimed. A human review protocol and relevance labels are required before selecting a production ranking model.

## Operational readiness limits

The implementation includes input size/schema validation, production fail-closed shared-secret authentication, request latency/error logs, readiness/liveness checks, in-memory request counters, catalog-derived model version IDs and deterministic catalog checksums, safe model construction without deserialization, refresh rollback, and a one-worker default. Run `uv run python recommender-system/load-test.py --requests 200 --concurrency 20` against a running service to exercise a mixed-topic load. Local concurrent tests passed, but their host-specific numbers are not a deployment SLO. No external metrics backend/alerts, shared rate-limit storage, durable model registry/rollback, academic compatibility filters, or multi-institution/term quality validation is implemented. Treat the application as a hardened prototype until human labels, authorized datasets, target-host load results, and deployment controls are approved.
