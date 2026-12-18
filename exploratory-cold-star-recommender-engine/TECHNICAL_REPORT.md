# Exploratory Cold-Start Recommender Engine — Technical Report

**Assessment date:** 2026-12-17  
**Final status: NOT PRODUCTION READY**

## 1. Executive summary

The service and data pipeline were hardened, the saved pickle model was removed from runtime use, section rows now map consistently to 4,458 indexed course records, API and ranking regressions were added, and the actual ASGI server was exercised over HTTP. The updated test suite passes 19/19 tests. The latest follow-up exercised 700 concurrent HTTP requests across moderate and stress profiles and verified a two-worker production-mode startup.

This work does not establish recommendation quality. The five-query keyword proxy scores 100% for both the committed baseline and updated engine, but that proxy is not ground truth. A reproducible run reports 0.48 mean TF-IDF/BM25 top-five course-ID overlap; this measures ranking agreement only. Human Precision@K/Recall@K/NDCG, academic compatibility, multiple-term/institution generalization, data reuse permissions, and deployed load behavior remain unverified. These are critical requirements from the request, so the system is not production ready.

The evaluation report was not present as a separate repository file. The 14 numbered items in the task were used as the evaluation checklist. The committed baseline implementation and model were recoverable from Git and were executed for a before-change baseline.

## 2. Architecture assessment and baseline

The original service used TF-IDF/cosine ranking over a preprocessed CSV, with a pickle bundle for the fitted vectorizer and matrix. The original loader deserialized that pickle directly and retrained on selected load failures. Catalog rows were section-shaped, and the API did not enforce request body size or authentication. The original tests evaluated execution and a substring keyword proxy, not labeled course relevance.

The recommender still uses TF-IDF/cosine for the primary list. It normalizes aliases and lightweight plurals, aggregates section delivery variants, emits deterministic internal IDs, applies a similarity floor and a department cap, and includes a BM25 comparison path. No embedding model was introduced because no labels were available to justify the added complexity or select it over the lexical baselines.

### Baseline execution

The exact committed test and model were extracted to `/tmp/cold-start-baseline` with `git show`, then executed using the project environment:

```bash
git show HEAD:./recommender-system/exploratory-cold-star-recommender-engine-test.py > /tmp/cold-start-baseline/recommender-system/exploratory-cold-star-recommender-engine-test.py
git show HEAD:./recommender-system/exploratory-cold-star-recommender-engine-recommender-system-model.pkl > /tmp/cold-start-baseline/recommender-system/exploratory-cold-star-recommender-engine-recommender-system-model.pkl
git show HEAD:./data/exploratory-cold-star-recommender-engine-dataset.csv > /tmp/cold-start-baseline/data/exploratory-cold-star-recommender-engine-dataset.csv
.venv/bin/python /tmp/cold-start-baseline/recommender-system/exploratory-cold-star-recommender-engine-test.py
```

Observed baseline evidence: model loaded with 4,458 indexed rows and 50,000 TF-IDF features; 5/5 functional scenarios passed; the test's keyword proxy averaged 100%. The baseline test explicitly reports Precision@K and other human-label metrics as not evaluated. Its 100% proxy must not be interpreted as accuracy.

## 3. Implementation map for the 14 gaps

| # | Root cause / change | Files and verification | Status |
|---|---|---|---|
| 1 | The supplied catalog lacks official course numbers/IDs. Deterministic internal IDs are built from subject, available number, term, title and (when needed) normalized description. Runtime checks the catalog manifest and indexes the same 4,458 records produced by preprocessing. | `data/exploratory-cold-star-recommender-engine-dataset-preprocess.py`, `recommender-system/exploratory-cold-star-recommender-engine-recommender-system.py`, manifest; ID uniqueness, same-title and parity checks pass. | Improved; internal IDs are not registrar IDs. |
| 2 | Section duplicates, HTML entities, inconsistent subject formatting and case-only title variants are normalized. Delivery/credit variants are aggregated rather than changing course identity. Descriptions are decoded and whitespace-normalized; factual descriptions were not rewritten without an authoritative correction source. | Preprocessor and normalized CSV; 13,437 source section rows become 4,458 course rows, 183 departments; manifest checksum validates. | Improved; cannot certify source facts. |
| 3 | Alias expansion covers selected abbreviations/synonyms (`AI`, `ML`, etc.); a light suffix rule handles common plurals. BM25 is implemented as a comparison baseline. | Recommender and evaluation tests; alias, plural and expected-ranking regressions pass. | Partial; this is lexical matching, not general semantic understanding or full lemmatization. |
| 4 | Results include catalog IDs, available metadata, scores, and a configurable minimum score; exact query title is excluded. Tests check expected top ranks and that IDs resolve to catalog rows. | Recommender tests; five representative smoke queries also run in the eval script. | Partial; textual overlap cannot verify academic relevance; no labels were provided. |
| 5 | Added Precision@K, Recall@K, NDCG@K for supplied human labels and BM25 metrics when BM25 rankings are included. Added a fixed five-query TF-IDF/BM25 report. | `evaluate_labels()`, `data/recommendation-evaluation-queries.jsonl`, `recommender-system/evaluate-recommendations.py`, result JSON. | Metric code implemented; human quality metrics remain unavailable without annotations. |
| 6 | Section variants group into canonical internal records; IDs are unique. Identical titles remain distinct when subject/content differs; same-title records are not blindly deduplicated by title alone. | Same-title and duplicate tests pass; recommendations resolve to the indexed catalog. | Improved within supplied fields; absent official numbers limit canonical cross-list detection. |
| 7 | Optional delivery-type filtering accepts only values in the catalog. Course level is derived from `Number` only when present; prerequisite metadata is indexed when provided. | Request/model code and invalid delivery-type regression. | Partial/blocking: current supplied catalog has no `Number` or structured prerequisites, so level/difficulty/prerequisite compatibility cannot be verified or enforced. |
| 8 | Each result has a text-overlap explanation, cosine score and weak/moderate/strong label. Minimum and strength cutoffs are configurable through environment variables. | Explanation, label and threshold tests pass. | Partial; defaults (0.04, 0.12, 0.25) are provisional and not relevance-calibrated. |
| 9 | A per-department result cap limits one department's impressions. The five-query run covered 25 recommendations across 15 departments; the highest department count was 5/25 (20%). | Evaluation artifact records department impressions and coverage. | Basic exposure balancing only; five smoke queries are not a fairness audit and no relevance/exposure trade-off has been labeled. |
| 10 | Removed executable pickle deserialization and deleted the legacy model file. The service builds the vectorizer from CSV and verifies the processed catalog SHA-256 against its manifest. Input schemas, string bounds and body-size limit are enforced; tokens use constant-time comparison. | Manifest tampering, request validation, auth and 413 tests pass. | Improved; manifest is an integrity check, not a signed trust root. API token auth is optional shared-secret auth, not an identity provider. |
| 11 | Tests now cover expected rankings, IDs, duplicates, data normalization, threshold/explanation, human metric math, BM25 output, HTTP validation, authentication, 500 handling and refresh rollback. | `19 passed` in final pytest run. | Implemented for tested behaviors; worker crash and sustained network-fault injection remain untested. |
| 12 | Startup initializes the index through FastAPI lifespan; `/live` and `/health` have separate meanings. Configurable workers default to one; production mode refuses readiness without an API token. API errors are bounded; body size is limited. | Uvicorn one- and two-worker starts, repeated health checks, token enforcement and refresh were exercised. | Improved; cooperative request deadline is now implemented and live-tested; memory-bound scaling remains open. |
| 13 | Added request logs, in-process counts/error counts/rejections and observed p95, catalog hash, authenticated refresh, and atomic in-memory replacement that retains the old bundle on refresh failure. Optimized sorting after profiling and added a mixed-query concurrent-load harness. | Metrics endpoint, rollback test, 40-call serial timing, 200-request/20-client and 500-request/50-client loads. | Partial; no external metrics/alerts, durable model versions or target-host SLO. |
| 14 | Provenance and dataset limits are documented. The provided file has one institution/term; documentation and supplied file differ. Reuse terms were not identified on the linked dataset page. | README and this report; source page linked below. | Blocked pending more catalogs/terms and permission confirmation. |

## 4. Recommendation evaluation

### Dataset audit

- Supplied source: 13,437 section rows.
- Normalized catalog and indexed model: 4,458 course rows each; IDs unique.
- Subject departments: 183.
- Terms/years present: Fall 2026 only.
- `Number` and structured prerequisite columns: absent.
- The dataset page describes a UIUC course catalog and documents a Fall 2019 snapshot, while the supplied file contains Fall 2026 rows. The page lists fields such as course number, but those fields are absent from this supplied file. [Dataset documentation](https://dsdiscovery.web.illinois.edu/dataset/course-catalog/)
- That page links the CSV but does not establish a reuse license/permission statement. Confirm use rights with the data owner before external or commercial deployment.

### Same-query baseline comparison

The original test's same five scenarios were rerun against committed baseline artifacts and the updated engine. Both scored 5/5 functional execution and 100% on the same substring keyword proxy. This proxy is permissive (one matching phrase makes a result “relevant”) and does not demonstrate a quality improvement. It also does not expose the Cybersecurity list's weaker lower-ranked entries.

Run the updated reproducible comparison with:

```bash
.venv/bin/python recommender-system/evaluate-recommendations.py
```

Observed output, for the current catalog checksum:

- Queries: 5; top K: 5.
- Keyword proxy Precision@5-like average: 1.00 (heuristic only; not human relevance).
- Human Precision@5 and Recall@5: unavailable (`null`).
- Mean TF-IDF/BM25 top-five ID overlap: 0.48. This is model agreement, not accuracy.
- Distinct TF-IDF recommendations: 25/4,458 catalog courses (0.56% coverage over these five queries only).
- Departments represented: 15; maximum impression count: 5 of 25.

The saved machine-readable run is [recommendation-evaluation-results.json](</home/zora/algorithms/exploratory-cold-star-recommender-engine/data/recommendation-evaluation-results.json>). No result is presented as human Precision@K or as a validated production quality score.

## 5. Testing and execution evidence

Final commands and observed outcomes (clean environment `/tmp/cold-start-clean-venv`, built with `uv sync --group dev --python 3.12`):

```bash
UV_PROJECT_ENVIRONMENT=/tmp/cold-start-clean-venv uv sync --group dev --python 3.12
# Resolved 51 packages; installed 39 packages into a newly created environment.
LOG_LEVEL=WARNING /tmp/cold-start-clean-venv/bin/python -m pytest -q recommender-system/exploratory-cold-star-recommender-engine-test.py
# 19 passed in 24.89s; 0 failed
/tmp/cold-start-clean-venv/bin/python recommender-system/evaluate-recommendations.py
# 5 queries; human metrics null; keyword proxy 1.00; TF-IDF/BM25 ID overlap 0.48
uv lock --check --offline
# exit 0
```

A real-server smoke check used `.venv/bin/uvicorn app:app --host 127.0.0.1 --port 9110`, then `curl`:

- `GET /health`: HTTP 200, `status=ok`, `model_loaded=true`, `courses_indexed=4458`.
- Valid `POST /recommend`: HTTP 200, three catalog-resolving results, scores/explanations/strength/delivery metadata included.
- Oversize `POST /recommend`: HTTP 413, `Request body too large`.
- `GET /metrics`: HTTP 200, `server_errors_total=0`, `client_rejections_total=1`.
- Production guard regression: `APP_ENV=production` without `RECOMMENDER_API_TOKEN` left readiness false and recommendation returned 503.
- Two-worker production run with a configured token: both worker PIDs logged application startup complete; 10/10 health requests returned 200; no-token recommendation returned 401; valid-token recommendation returned 200; graceful shutdown completed.
- Uvicorn one-worker log: startup complete; health and recommendation requests 200; oversized body 413; clean shutdown.

A serial in-process API timing run warmed up 5 calls and measured 40 valid recommendation requests: p50 24.00 ms, p95 24.86 ms, max 25.28 ms; all 40 returned 200. Profiling before optimization found repeated pandas row materialization dominated ranking (about 0.51 seconds cumulative in the profile); sorting with cached IDs reduced measured p95 from 221.03 ms to 24.86 ms in this runner.

A reproducible mixed-topic HTTP load test is available as `recommender-system/load-test.py`. Commands (with the server running as one worker and the same test token configured on both processes):

```bash
.venv/bin/python recommender-system/load-test.py --requests 200 --concurrency 20 --token "$RECOMMENDER_API_TOKEN"
.venv/bin/python recommender-system/load-test.py --requests 500 --concurrency 50 --token "$RECOMMENDER_API_TOKEN"
```

The captured run is preserved in [load-test-results.json](</home/zora/algorithms/exploratory-cold-star-recommender-engine/data/load-test-results.json>).

Against the current local one-worker Uvicorn build with authentication and the configured token-bucket limiter enabled (test override 6,000 requests/minute, burst 600), 200 requests at 20 clients completed with 200/200 HTTP 200, 37.17 requests/s, p50 125.22 ms, p95 153.06 ms, p99 333.68 ms, max 466.29 ms. A 500-request/50-client profile completed with 500/500 HTTP 200, 38.65 requests/s, p50 124.42 ms, p95 162.84 ms, p99 232.03 ms, max 258.13 ms. No failures occurred in either correctly authenticated run. An initial harness attempt used a mismatched token and returned 200/200 HTTP 401; the token was corrected and both successful profiles were rerun.

For this test host only, proposed guardrails based on these results are p95 <=250 ms, p99 <=500 ms, throughput >=30 requests/s at 20–50 clients, and <=0.5% server errors. The current-build profiles with the token-bucket limiter enabled met these provisional limits. This does not substitute for target-host, sustained-duration, memory, network or deployment load testing.

### Dependency resolution

A clean project environment was created from the committed dependency configuration using `UV_PROJECT_ENVIRONMENT=/tmp/cold-start-clean-venv uv sync --group dev --python 3.12`; it resolved 51 packages and installed 39. The entire 19-test suite passed in that environment. This verifies clean dependency installation in the current runner, not an isolated production image/container build.

## 6. Deployment and security

- Runtime does not deserialize pickle/model artifacts; the old pickle was deleted.
- The local preprocessed catalog hash is checked before index construction; each startup reports the current hash.
- Set `RECOMMENDER_API_TOKEN` to require `Authorization: Bearer …` for recommendations. Set `RECOMMENDER_ADMIN_TOKEN` to enable refresh. Configure these through a secret manager in deployment.
- `MAX_REQUEST_BYTES` defaults to 12,000; request fields and `top_n` are bounded.
- `/live` checks process liveness; `/health` reports index readiness; `/metrics` is in-memory and resets on restart.
- Refresh only swaps in a successfully built replacement. Failure retains the prior in-memory bundle, as tested; a live authenticated `POST /admin/refresh` returned 200 and retained 4,458 indexed courses.
- Configurable cooperative recommendation timeout is 2 seconds by default. A live request on a deliberately tiny timeout test instance returned HTTP 504. Computation checks a deadline between major scoring steps; this is not hard process preemption.
- Token-bucket request limiting is enabled on `/recommend` (default 120/minute, burst 30); a live over-limit request returned HTTP 429 and `Retry-After: 1`. State is bounded and process-local, so multi-worker/fleet-wide limits require an ingress/shared limiter.
- One worker is the default. Two Uvicorn workers were started in production mode with the required token; both logged startup complete, ten health checks passed, unauthenticated recommendation returned 401, authenticated recommendation returned 200, and both shut down cleanly. Additional workers each build a full index; memory scaling beyond two workers is unmeasured.

## 7. Latest blocker follow-up and status

Implemented and verified since the previous assessment:

- Added configurable cooperative recommendation timeout (`RECOMMENDATION_TIMEOUT_SECONDS`, default 2s): live production-mode API probe with a deliberately tiny value returned HTTP 504 `Recommendation timed out`.
- Added bounded, per-process token-bucket limiting on `/recommend` (`RECOMMENDATION_RATE_LIMIT_PER_MINUTE`, burst and tracked-client settings): live request above a test limit returned HTTP 429 with `Retry-After: 1`. This does not coordinate limits across workers or replicas.
- Model version now incorporates the catalog hash and relevant vectorizer/ranking configuration; live `/health`, `/recommend`, and authenticated catalog refresh expose the model version.
- Clean dependency installation and all 19 tests were verified in a newly created Python 3.12 environment.
- Re-ran 200/20 and 500/50 HTTP load profiles against the current build with authentication and rate limiting enabled; see results above and `data/load-test-results.json`.

Not resolved: no qualified human evaluators or relevance annotations were available; no legally cleared source met the needed cross-institution/multi-term production criteria; supplied data has no course numbers or structured prerequisites; no production infrastructure credentials were available for external monitoring/alert delivery, target-host resource and sustained tests, or fleet-level recovery validation. These remain critical release gates.

## 8. Remaining limitations and production gates

1. Obtain human relevance judgments across representative topics, then report Precision@K, Recall@K, NDCG and BM25 comparison; calibrate the threshold and strength labels using these labels.
2. Obtain authoritative course numbers, levels, prerequisite structure and difficulty/compatibility policy; implement hard compatibility filters and missing-data behavior.
3. Confirm the UIUC source's reuse permission and obtain compatible catalog metadata from additional institutions and terms; assess schema drift and institutional bias. OU sources are single-institution and CPR-Recover has a noncommercial share-alike license; OULAD is temporal but learner-analytics rather than a course-description/relevance dataset.
4. Run target-host, sustained, multi-worker and memory load tests; add external metrics/alerts. The local concurrent test does not close this deployment gate.
5. The service now has a configurable cooperative execution deadline and per-process token-bucket rate limit; live HTTP probes returned 504 and 429 as expected. Configure an ingress/shared limiter for multi-worker or multi-replica deployment, and use infrastructure request timeouts for hard cancellation.
6. Correct inaccurate catalog descriptions only against an authoritative source; the supplied CSV is not a verified correction source.

## 9. Dataset source and license investigation

The original UIUC file remains the only catalog actually integrated. I checked the OU Course Descriptions and XCRI-CAP data portals, OULAD primary dataset documentation, and CPR-Recover's source repository against their own license/provenance descriptions:

- The Open University Course Descriptions graph identifies its source as OU Study course descriptions and specifies CC BY 3.0. It is a legally reusable single-institution metadata source with attribution, but does not establish multiple institutions or a multi-term historical cohort. [Dataset graph and license](https://data.open.ac.uk/page/context/course)
- The Open University XCRI-CAP graph describes courses and qualifications and specifies Open Government Licence v1.0. It is also one institution, and term-history coverage was not established. [Dataset graph and license](https://data.open.ac.uk/page/context/xcri)
- The CPR-Recover research data README documents CS courses from 11 named US universities and prerequisite edges. It specifies CC BY-NC-SA 4.0; course and edge records do not provide academic term labels. Its annotations concern prerequisite direction/no relation, not user/course recommendation relevance. It is a possible noncommercial prerequisite-research benchmark, subject to attribution/share-alike obligations, but not a suitable unrestricted production catalog. It was not copied into this repository. [Dataset description and terms](https://github.com/harrylclc/eaai17-cpr-recover/blob/master/README.md)

Additional source investigation in this follow-up:

- OULAD is officially described by the OU as anonymized course, student, and VLE interaction data for seven modules, with presentations in February and October. Its dataset publication documents 22 course presentations from 2013–2014 and a CC BY 4.0 release. It is a legally reusable temporal learning-analytics dataset with course identifiers, but it is single-institution, learner-interaction focused, and does not provide the catalog descriptions/prerequisite/difficulty fields or course-to-course human relevance judgments needed by this cold-start content recommender. It also contains sensitive learner-derived attributes, so no student-level data was downloaded or integrated. [OU dataset page](https://research.stem.open.ac.uk/ouanalyse/dataset/), [original dataset descriptor and license](https://www.nature.com/articles/sdata2017171).
- Rechecked CPR-Recover's repository README: 11 US institutions and course prerequisite edges are documented; its three-annotator labels are for prerequisite direction/no-prerequisite concept pairs. Its stated CC BY-NC-SA 4.0 license does not permit unrestricted commercial use, and it has no term labels. It can support noncommercial prerequisite research with attribution/share-alike compliance, but cannot serve as this system's relevance ground truth or a production catalog. [CPR-Recover README](https://github.com/harrylclc/eaai17-cpr-recover/blob/master/README.md).
- OU Course Descriptions are explicitly CC BY 3.0 and XCRI-CAP is explicitly OGL v1.0 in the OU data portal, but these are one-institution datasets; availability of metadata does not establish currentness, required prerequisite completeness, or term history. [OU datasets and declared licenses](https://data.open.ac.uk/datasets).

No source verified here provides multi-institution and multi-term catalog metadata, explicit permissive production licensing, authoritative compatibility fields, and human judgments for course recommendation relevance together. No external rows or labels were added.

## 10. Production-readiness decision

**NOT PRODUCTION READY.** Core service behavior, safe model construction, input validation, catalog/index consistency, production-mode auth, one- and two-worker startup, authenticated catalog refresh, clean dependency installation, current-build local concurrent load, cooperative request deadlines, and process-local request limiting are verified. Recommendation quality is still unverified: the catalog has no human relevance labels and the external prerequisite annotations answer a different question. Academic compatibility, multi-term generalization, production-suitable cross-institution data rights, target-host memory/scalability, fleet-wide rate limiting, external metrics/alerts, and hard timeout recovery remain unresolved. The implementation is a materially stronger, measured prototype, not a production-certified recommender.
