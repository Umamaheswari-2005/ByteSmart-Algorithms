# Explainable Learning Path

FastAPI service for historical next-topic prediction using Bayesian Knowledge Tracing (BKT), a LightGBM and feed-forward MLP ensemble, verified prerequisite constraints, candidate ranking, and student/educator explanations. It preserves the existing model and endpoints. Historical next-topic prediction does not establish pedagogical suitability or learning benefit.

## Architecture and prediction flow

1. Validate and bound the request; identify unsupported skill IDs.
2. Update a per-skill BKT estimate of latent mastery.
3. Extract existing feature and sequence vectors and obtain LightGBM (70%) plus MLP (30%) next-topic probabilities.
4. Align model class probabilities to the checked vocabulary and reject invalid outputs.
5. Remove candidates only for educator-verified prerequisites. Historical/inferred links are explanatory and do not block.
6. Rank remaining candidates, apply the configured confidence floor, or abstain.
7. Return compatible recommendation fields, confidence meaning, and evidence-based student and educator explanations.
8. Record bounded aggregate counters without learner IDs or request bodies.

The manifest is validated before exact verified pickle bytes are deserialized. Pickle remains a trusted-artifact format: deployment must supply an independently protected SHA-256 and mount model and manifest read-only. The checked-in manifest is not a digital signature.

## Setup

From this directory:

    uv sync --frozen
    export ELP_API_TOKEN="$(uv run python -c 'import secrets; print(secrets.token_urlsafe(40))')"
    export ELP_REVIEW_TOKEN="$(uv run python -c 'import secrets; print(secrets.token_urlsafe(40))')"
    uv run uvicorn app:app --host 127.0.0.1 --port 9115

Auth is required by default. These generated tokens are for a local session; use a secret manager in deployment. CatBoost training is optional and excluded from runtime dependencies. Install only if needed with uv sync --frozen --extra catboost-training. Training is explicit; serving does not train or replace the model.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| ELP_ENV | development | Set production to enforce production deployment checks |
| ELP_API_TOKEN | unset | Bearer token for protected API |
| ELP_REQUIRE_AUTH | true | Authentication fail-closed default |
| ELP_REVIEW_TOKEN | unset | Separate review access token |
| ELP_REVIEW_LOG | /var/lib/explainable-learning-path/reviews.jsonl | Append-only persistent review history |
| ELP_REVIEW_STORAGE_APPROVED | unset | Production acknowledgement of protected persistent storage |
| ELP_REVIEW_IDENTITY_GATEWAY | unset | Production acknowledgement of trusted identity gateway |
| ELP_MODEL_SHA256 | manifest value in development | External release pin required in production |
| ELP_MIN_CONFIDENCE | 0.05 | Provisional confidence floor; not institution-approved |
| ELP_MAX_REQUEST_BYTES | 2097152 | Declared and streamed request-body ceiling |
| ELP_RATE_LIMIT_PER_MINUTE | 120 | Per-process client rate limit |
| ELP_TLS_TERMINATED | unset | Set only when trusted ingress enforces TLS |
| ELP_HOST / ELP_PORT | 127.0.0.1 / 9115 | Direct server bind |
| ELP_ALERT_MISSING_RATE | 0.20 | Provisional alert threshold |
| ELP_ALERT_UNKNOWN_SKILL_RATE | 0.01 | Provisional alert threshold |
| ELP_ALERT_ERROR_RATE | 0.02 | Provisional alert threshold |
| ELP_ALERT_P95_LATENCY_MS | 1000 | Provisional alert threshold |

Production startup/readiness requires API and reviewer secrets (at least 32 characters), external model pin, TLS-terminated flag, protected persistent review storage, identity gateway, and read-only artifacts. X-Authenticated-Reviewer must be injected by a trusted gateway that strips client-supplied copies; the shared token alone does not establish individual identity or role.

## API

| Method/path | Purpose and access |
|---|---|
| GET / | Service/model metadata; authenticated when auth enabled |
| GET /health | Liveness |
| GET /ready | Model and deployment readiness |
| POST /recommend | Validate history and return recommendation or structured abstention |
| GET /skills | Known skills and candidate vocabulary |
| GET /metrics | Aggregate JSON metrics |
| GET /metrics/prometheus | Bounded-cardinality Prometheus exposition |
| POST /reviews | Authenticated reviewer decision |
| GET /reviews | Authenticated, paginated review history |
| GET /docs, /openapi.json | Authenticated when auth enabled |

Example:

    curl -sS http://127.0.0.1:9115/recommend -H 'Content-Type: application/json' -H "Authorization: Bearer $ELP_API_TOKEN" -d '{"top_k":3,"history":[{"skill_id":49,"responses":[1,1,0,1],"attempts":[1,1,2,1],"hints":[0,0,1,0],"response_times_sec":[12,9,35,11]}]}'

Each entry supports 1–500 binary responses; history is limited to 300 entries and total responses to 5,000. Optional measurement arrays must match response lengths. Missing measurements are imputed for compatibility, flagged, and disclosed; the existing model has not been retrained to learn missingness indicators. Duplicate activity IDs and malformed/non-finite values are rejected. Empty/unsupported histories abstain or return controlled validation responses.

A successful response retains existing recommendation fields and adds status/reason/next action. Abstention statuses include insufficient_evidence, no_suitable_candidate, invalid_input, or model-unavailable behavior. Confidence is normalized model mass among eligible candidates; it is neither calibrated educational benefit nor a mastery probability. BKT mastery is an estimate, not an independent assessment.

Review requests require recommendation reference, valid decision, and reason where applicable. Writes are append-only and idempotency-aware. Production reviewer identity/RBAC and audit retention still require an institution gateway and storage controls.

## Training, evaluation, and tests

    uv run python data/explainable-learning-path-data-preprocessing.py
    uv run python model/explainable-learning-path-train.py
    uv run python -m unittest discover -s model -p 'test_safety_and_evaluation.py' -v
    uv run python model/explainable-learning-path-test.py
    uv run python model/production_validation.py
    uv run python model/evaluate_existing_model.py

Training saves a model/manifest pair and keeps .previous rollback copies; serving verifies the configured model. Restore both files together after stopping the service. Promote only through a reviewed release process.

## Deployment and monitoring

Terminate TLS at trusted ingress; set production variables; use a secret manager; mount artifacts read-only; provide persistent, protected review storage; configure trusted reviewer identity injection; and export /metrics/prometheus to an external collector/alert manager. Configure alerts for availability, errors, latency, missingness, unknown skills, abstention and recommendation coverage. Threshold defaults are provisional. Process-local rate limits and counters need external aggregation and do not provide distributed coordination.

Use /health for liveness and /ready for readiness. Failed model loads fail readiness and prediction errors are sanitized. Do not automatically retrain or roll forward. Limit log access and set review-data retention per institutional policy.

## Validation and readiness

See PRODUCTION_VALIDATION_REPORT.json, MODEL_EVALUATION_REPORT.json, TEST_EXECUTION_REPORT.json, SECURITY_SCAN_REPORT.json, HARNESS_RUN_REPORT.txt, and RUN_MANIFEST.json. The local HTTP suite covers auth, malformed/oversized bodies, security headers, review storage and pagination, metrics, rate limiting, tampered artifacts, and load behavior. It does not substitute for infrastructure tests. Local load results are host-specific: 25.4 requests/second over 15 seconds, p95 896 ms and p99 1,181 ms, sampled CPU 50.9%, and peak sampled RSS 191 MiB on one worker. No deployment SLO has been established. Dependency scans found unresolved vulnerabilities.

NOT_PRODUCTION_READY. The unresolved runtime dependency finding, local-only performance evidence, missing production identity/TLS/storage/monitoring infrastructure, and independent educational/institution approvals preclude release. Existing known-class held-out top-1 is 0.653; unseen-class top-1 is 0.220. Neither proves educational effectiveness. Expert suitability labels, independent mastery data, approved curriculum mappings, fairness cohorts/criteria, external institution validation, and approved operating thresholds remain external requirements.
