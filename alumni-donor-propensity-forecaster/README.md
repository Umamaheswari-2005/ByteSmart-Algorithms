# Alumni Donor Propensity Forecaster

A binary classification pipeline and FastAPI service that estimates whether an alumnus will make a donation in the next 12 months. It combines past giving, alumni engagement, interaction recency, and basic profile information to produce a donation probability and an easy-to-read propensity band.

> **Data and intended use:** The included 5,000-row dataset is synthetic engineering data. Its target simulates a future 12-month donation outcome from latent affinity/capacity and random variation; it is not an observed institutional outcome. Synthetic metrics are not evidence of predictive performance, calibration, fairness, or fundraising suitability. Prediction scores must receive staff review.

## What the model predicts

The development target `donated_next_12_months` proposes the following outcome definition: at least one completed, non-refunded gift with transaction date in the 12 months after a prediction cutoff. Pledges are excluded until paid; recurring installments count as separate completed transactions. The CSV contains simulated labels only. Real evaluation requires authorized records, a fixed cutoff, a non-overlapping 12-month outcome window, and predictors restricted to information available by the cutoff.

The target is `donated_next_12_months`:

- `1`: predicted class is donation within the next 12 months.
- `0`: predicted class is no donation within the next 12 months.

The API also returns the positive-class probability as `donation_probability`, a 0–100 `propensity_score`, and a category:

| Score | Category | Interpretation |
|---:|---|---|
| 80–100 | High | Unvalidated high score band |
| 50–79.99 | Medium | Unvalidated medium score band |
| Below 50 | Low | Unvalidated low score band |

Categories use the unrounded model score (High ≥80; Medium ≥50 and <80; Low <50). Binary prediction uses configurable `DECISION_THRESHOLD` (default 0.5) and is separate. Neither probabilities nor category boundaries are calibrated on independent outcomes. Insufficient/unknown critical history returns the documented fallback score 50, `donation_probability: null`, `prediction_status: fallback_insufficient_data`, and `review_required: true`; 50 is not a 50% donation probability.

## Input features

The source dataset expects these raw fields:

| Field | Description |
|---|---|
| `alumni_id` | Record identifier; excluded from model predictors. |
| Field | Meaning, type/unit, source/window, missing and zero semantics |
|---|---|
| `graduation_year` | Integer calendar year; synthetic source in supplied data, registrar source required in production; through cutoff; required, zero invalid. |
| `as_of_date` | Optional ISO calendar date for reproducible inference; when absent, configured `REFERENCE_DATE` is used. |
| `age` | Integer years; source and observation date require approval; 18–100 accepted; zero invalid; cross-field policy requires institutional approval. |
| `events_attended` | Integer count of attendance events before cutoff; event IDs/source reconciliation required; 0 valid. |
| `emails_received`, `emails_opened`, `newsletter_clicks` | Integer delivery/open/click counts before cutoff; email platform; event IDs should deduplicate repeats; 0 valid; opens cannot exceed received. |
| `volunteer_events` | Integer count of distinct volunteer activities before cutoff; activity IDs required; 0 valid. |
| `previous_donations` | Count of completed non-refunded gift transactions before cutoff; recurring installments count separately; pledges excluded; 0 means verified zero only. |
| `total_donation_amount` | Currency amount; currency normalization and institutional source are not supplied; completed, non-refunded gifts before cutoff; 0 valid only for verified zero. |
| `donation_frequency` | Count of distinct completed gift transactions in the source-defined aggregation window; same rules as previous donations; 0 valid. |
| `days_since_last_donation` | Whole days from last eligible gift to cutoff; synthetic 10000 sentinel means verified zero only in development; unknown is not zero. |
| `career_level`, `industry` | Categorical strings; production source/mapping policy requires approval; unseen values are flagged for human review. |
| `days_since_last_interaction` | Whole days since latest eligible interaction; event IDs and timestamps required; 0 valid. |
| `donation_history_status` | Enum: complete, verified_zero, incomplete, unavailable, new_alumnus. Keeps unknown separate from zero; synthetic CSV includes simulated statuses. |
| `alumni_id` | Synthetic identifier, excluded from predictors. |
| `donated_next_12_months` | Simulated future outcome, never a predictor. |

The trainer exposes `reconcile_donation_transactions()` for a canonical source-adapter contract. It deduplicates stable canonical/source transaction IDs, rejects conflicting duplicates, subtracts linked refunds, excludes pledges until completed, counts recurring installments once, and filters at the prediction cutoff. Institutional source mappings and reconciliation remain unverified. Deduplicating on person/date/amount could erase legitimate repeated gifts.
`build_12_month_outcomes()` builds retrospective labels only when the extract reaches the full 12-month endpoint. It includes transactions strictly after the cutoff through the endpoint, excludes pledges and fully refunded gifts through reconciliation, and returns a nullable target with `incomplete_window` when follow-up is too short. Source feature snapshots must still be generated separately using cutoff-only data.
| `donated_next_12_months` | Binary prediction target; not a predictor. |

Training and inference apply the same feature engineering:

- `years_since_graduation` from configurable `REFERENCE_DATE` (default `2026-12-31`) minus graduation year.
- `email_open_rate` from opened / received emails (zero when none were received).
- `average_donation_amount` from total amount / prior donation count (zero when there were no donations).
- `donation_recency_score` as `1 / (1 + days_since_last_donation)`.
- Scaled and clipped event, newsletter, volunteer, and interaction recency features.
- `engagement_score`, a weighted index: 30% event engagement, 30% email open rate, 15% newsletter engagement, 15% volunteer engagement, and 10% interaction recency, scaled to 0–100.

Numeric columns use median imputation with missing indicators and `StandardScaler`; categorical columns use most-frequent imputation and one-hot encoding with unknown categories ignored. The transformations are stored with the selected estimator in one scikit-learn pipeline. Missing or unseen critical API data triggers review; it is not treated as evidence against donation.

## Model comparison and selected model

Training fits and evaluates four classifiers and five technical baselines on a stratified 80/20 synthetic development split (`random_state=42`):

1. **Logistic Regression** (`max_iter=1000`) — selected for inference, prioritizing a comparatively interpretable baseline.
2. **Random Forest** (200 trees, class weighting balanced).
3. **XGBoost** (200 estimators, depth 5, learning rate 0.05).
4. **CatBoost** (300 iterations, depth 6, learning rate 0.05).

The training script prints accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, log loss, false-positive/negative rates, confusion matrices, and a classification report. Baselines include prevalence-only, uniform random, prior-donation-only Logistic Regression, recency-frequency Logistic Regression, and a transparent prior-gift rule. All results are synthetic-only. The comparison is informational and does not automatically select the best scorer: Logistic Regression is explicitly saved and used by the API. Revisit selection using representative temporal/entity-separated institutional validation.

The trainer reports regular and class-weighted Logistic Regression diagnostics on a training-only validation split, including fixed-threshold and top-5/10/20% precision, recall, and lift. `--top-k K` or `--top-n-percent P` adds a configurable validation-only operating point; use only one. A separate internal split fits a Platt/sigmoid calibrator and reports reliability tables and Brier before/after; that calibrator is diagnostic only and is not applied to the saved model. Bootstrap 95% intervals are reported for holdout ROC-AUC, PR-AUC, recall@K and lift, and repeated-seed development stability is measured without reusing the final test for tuning. Institutional input with at least three cutoff periods and sufficient alumni automatically uses disjoint chronological windows and disjoint entity cohorts; it fails closed when those partitions cannot be formed. The synthetic data retains its original stratified 80/20 split. No threshold is chosen from the holdout.

The saved service model remains Logistic Regression. Its synthetic holdout recall at 0.5 remains 3.0%; validation diagnostics show recall/false-positive tradeoffs rather than solving the real-data problem. An internal baseline comparison is informational and does not automatically select a candidate.

## Dataset generation

The included generator creates 5,000 synthetic records by default with seed 42. Independent latent affinity/capacity and random shocks simulate future outcomes; historical features are noisy proxies. It simulates missing engagement, donation, and category fields with explicit history statuses. These labels remain synthetic and cannot support real-world validation. Dataset and model hashes are recorded in `sha256-checksums.txt`.

Regenerate the default CSV:

```bash
uv run python data/alumni-donor-propensity-forecaster-synthetic-dataset-generator.py
```

Optional generator arguments:

```bash
uv run python data/alumni-donor-propensity-forecaster-synthetic-dataset-generator.py --students 5000 --seed 42 --out data/Alumni-Donor-Propensity-Forecaster-synthetic-dataset.csv
```

## Setup and training

Requires Python 3.11 or newer. From this project directory:

```bash
uv sync
uv run python model/alumni-donor-propensity-forecaster-train.py
```

The trainer accepts `--data PATH` and `--out PATH`. By default it reads `data/Alumni-Donor-Propensity-Forecaster-synthetic-dataset.csv` and writes the selected pipeline to:

```text
model/Alumni-Donor-Propensity-Forecaster-model_pipeline.pkl
```

The pipeline includes preprocessing and the fitted Logistic Regression model. Run the sample inference script with:

```bash
uv run python model/alumni-donor-propensity-forecaster-test.py
```

It accepts `--model PATH` to load a different saved pipeline. Only load joblib/pickle artifacts from trusted sources.

The SHA-256 manifest detects artifact changes but is not a trust anchor by itself. Production uses an Ed25519 detached signature: train/sign with `MODEL_MANIFEST_PRIVATE_KEY_PATH` pointing to an out-of-project private key, and configure `APP_ENV=production`, `MODEL_MANIFEST_PUBLIC_KEY` (PEM text), and the signature path at service startup. The service holds only the public key. HMAC is retained for local development tests only. The production key and signature are not supplied here.

Institutional CSV training requires `--data-source institutional`, `--source-system`, and a timezone-aware `--extraction-timestamp`. In addition to the canonical feature/target fields, each row must include `prediction_cutoff`, `features_observed_through`, `outcome_window_end`, and `outcome_status=complete_12_month_window`; feature observation must not extend past cutoff and the window end must be exactly 12 months later. This validates an already prepared snapshot. It does not replace institution-specific source adapters or independent evaluation. `INSTITUTIONAL_DATA_APPROVAL_ID` is recorded only when provided; production remains blocked without approval and temporal evidence.

`DONATION_EVENT_MAPPING_JSON` optionally configures the required transaction status/type lists. Unknown mappings fail closed. `ENGAGEMENT_WEIGHTS_JSON` optionally configures the five nonnegative engagement weights, which must sum to one; the trained model metadata stores them and inference checks for a match. `MIN_AGE`, `MAX_AGE`, and `MIN_GRADUATION_YEAR` configure technical ranges.

## FastAPI service

Start the API on port **9104**:

```bash
uv run python app.py
```

The service binds to `0.0.0.0` by default on port 9104. Configure `HOST`, `PORT`, `REFERENCE_DATE`, `DECISION_THRESHOLD` (0.5), `MAX_BATCH_SIZE` (100), `MAX_BODY_BYTES` (1 MiB), and `RATE_LIMIT` (60 per `RATE_WINDOW_SECONDS`). `POST /predict` does not require a scoring credential. Keep the service on a trusted local network or behind an institution-managed gateway. Production still requires TLS and shared gateway-level limits; the in-process limiter is per worker.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Service information and endpoint list. |
| `GET` | `/health` | Reports application, model, integrity, and prediction readiness without exposing filesystem paths. |
| `GET` | `/predict` | Describes the required prediction fields. |
| `GET` | `/model-info` | Reports approved metadata and integrity status, not filesystem paths. |
| `GET` | `/monitoring` | Aggregate request/error, batch, score, category, latency and integrity metrics; no record-level attributes. |
| `POST` | `/predict` | Scores one alumni record or a JSON array of records; optional `do_not_contact`, `opt_out`, and `outreach_contacts_last_30_days` are eligibility checks only and never model features. |
| `POST` | `/feedback` | Appends authorized review/outcome events to SQLite at `AUDIT_DB_PATH`, which must be outside this project. Reviewer/admin credentials are sent with `Authorization: Bearer ...`. |

Example request:

```bash
curl -X POST http://localhost:9104/predict \
  -H 'Content-Type: application/json' \
  -d '{"graduation_year":2015,"age":32,"events_attended":5,"emails_received":30,"emails_opened":21,"newsletter_clicks":8,"volunteer_events":2,"previous_donations":3,"total_donation_amount":3500,"donation_frequency":2,"days_since_last_donation":200,"career_level":"Senior","industry":"Technology","days_since_last_interaction":30}'
```

For batch scoring, send a JSON array of records using the same fields. The API validates input ranges and consistency, including `emails_opened <= emails_received`, `donation_frequency <= previous_donations`, and zero donation amount when there are no previous donations. It normalizes case and whitespace for known categories; unseen values remain unseen and are flagged for review. It returns a single result object for one record and a list for a batch.

Each result contains prediction, probability (null on fallback), score, category, status, reference date, explanation, and review information. A missing/corrupt model or required auth configuration makes readiness degraded and prediction requests return HTTP 503.

`review_required` is an integration signal, not an outreach action. `outreach_eligible` is false if suppression/opt-out/contact-frequency fields are missing, the alumnus opted out, or the configured contact cap is reached. The feedback endpoint stores append-only audit events with server timestamp, role/service actor, opaque record reference, prior/new value, reason and model version. Use an institution-managed identity proxy or distinct reviewer credentials to bind events to individual staff; the default configured service actor is not an individual identity. Do not put raw alumni records in audit events or ordinary logs.

`GET /monitoring` compares recent missing rates and mean score with the stored training baseline using configurable alert thresholds. It reports outcome rates by prediction-cutoff month after complete 12-month outcomes arrive, suppressing cohorts below `MIN_OUTCOME_DRIFT_SAMPLE`. It does not claim outcome drift when those records are absent. The trainer exposes `subgroup_fairness_metrics()` only when its caller explicitly marks group data/methodology approved; it suppresses groups below the supplied minimum size. No real subgroup analysis was run.

### Production configuration boundary

Run this service behind an institution-managed TLS reverse proxy or gateway on a private network. Prediction does not require a scoring credential; therefore the deployment gateway must enforce access control. The application does not terminate TLS and has no shared limiter integration, so production remains blocked. Configure expiring reviewer/admin credentials with `API_KEY_ROTATION_JSON`, `REVIEWER_ACTOR_ID`, `AUDIT_DB_PATH` outside the project, and the Ed25519 public key through the platform secret store. `APP_ENV=production` enables fail-closed release gates. Verifiable institutional approvals and evaluation must be supplied as a JSON evidence record and Ed25519 signature at `PRODUCTION_EVIDENCE_PATH` and `PRODUCTION_EVIDENCE_SIGNATURE_PATH`, both outside the project. The record must bind `model_sha256` and include the approved training, temporal evaluation, independent calibration, threshold, fairness, privacy, security, TLS, network, dependency-scan, and outreach fields. The current model has no qualifying evidence record, and the app has no shared limiter, so production scoring remains refused.

`API_KEY_ROTATION_JSON` has `reviewer` and `admin` role arrays of entries containing unique `id`, secret `key`, ISO-8601 `expires_at`, and optional `not_before`. Multiple unexpired credentials can overlap during rotation; expired credentials stop authorizing feedback writes. Audit events record role and credential ID with the configured actor identity. In production, both roles need at least one expiring credential.

For batch `POST /predict`, `TOP_K` selects a fixed number or `TOP_N_PERCENT` selects a percentage of non-fallback predictions, never both. Results include additive `priority_rank`, `top_k_selected`, and `ranking_status` fields. This only marks a batch priority shortlist; it does not alter the per-record probability/threshold prediction or authorize outreach. Single-record scoring has no cohort rank.

Production startup should fail readiness if the signed manifest is missing or invalid. A minimal platform launch (with all secrets injected by the platform) is:

```bash
APP_ENV=production HOST=0.0.0.0 PORT=9104 uv run python app.py
```

When any production gate is missing, `/health` reports its name and prediction requests return HTTP 503. The app’s limiter remains per process; gateway enforcement is a separately attested deployment requirement. Configure alerting, deletion/retention, backup, and service supervision in the platform.

### Artifact backup and rollback

Treat a model release as the exact model `.pkl`, matching `.run.json`, checksum manifest, detached `.sig`, and reviewed source/dependency revision. Before rollout, archive that complete release in an access-controlled, versioned artifact store and verify the signature and checksums. Keep the previous approved release immutable. To roll back, deploy the previous release bundle as a unit with its matching source/configuration and signer verification key; never combine a model with another release's metadata or manifest. Verify `/health`, `/model-info`, and a prediction before restoring traffic. The project does not implement a backup service or automated rollback controller; those must be configured and tested by the deployment owner.

## Limitations and responsible use

- No authorized institutional data, calibrated probability, validated performance, fairness result, outreach exposure data, or security/privacy review is included here.
- The synthetic target is generated from predictors related to engagement and giving, so it is not independent evidence of future donor behavior.
- Synthetic metrics use a random development split. Institutional time/entity separation has fixture coverage but has not been run on approved institutional data.
- Probabilities and score bands should be calibrated and reviewed against representative historical and prospective data before operational use.
- Donor outreach should follow institutional policy and applicable privacy requirements; avoid using sensitive or proxy variables without a fairness and governance review.

## Production release gates

Real readiness is blocked pending authorized 12-month outcomes, preregistered baselines and acceptance thresholds, calibration and subgroup fairness analysis with approved sample sizes, lawful-basis/consent/retention decisions, authentication/TLS deployment review, source-specific reconciliation, and an outreach exposure/override process. No synthetic-data metrics are real-world evidence.

The local app provides append-only SQLite event persistence when configured, but does not provide individual staff identity integration, retention/deletion automation, TLS, multi-instance rate limiting, alert routing, backup automation, or a tested rollback controller. Record named owners and evidence for these controls in the institution's deployment/release record before promoting a release.

## Project files

- `app.py` — FastAPI schemas, shared feature engineering, model loading, and prediction routes.
- `model/alumni-donor-propensity-forecaster-train.py` — data validation, feature engineering, training, comparison, and model persistence.
- `model/alumni-donor-propensity-forecaster-test.py` — loading and sample inference against the saved pipeline.
- `data/alumni-donor-propensity-forecaster-synthetic-dataset-generator.py` — synthetic dataset generator.
- `data/Alumni-Donor-Propensity-Forecaster-synthetic-dataset.csv` — checked-in synthetic input dataset.

## License

No license is specified in the project. Add a license before redistribution.
