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

Training fits and evaluates four classifiers and three technical baselines on a stratified 80/20 synthetic development split (`random_state=42`):

1. **Logistic Regression** (`max_iter=1000`) — selected for inference, prioritizing a comparatively interpretable baseline.
2. **Random Forest** (200 trees, class weighting balanced).
3. **XGBoost** (200 estimators, depth 5, learning rate 0.05).
4. **CatBoost** (300 iterations, depth 6, learning rate 0.05).

The training script prints accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, log loss, false-positive/negative rates, confusion matrices, and a classification report. Baselines include prevalence-only, prior-donation-only Logistic Regression, and a transparent prior-gift rule. All results are synthetic-only. The comparison is informational and does not automatically select the best scorer: Logistic Regression is explicitly saved and used by the API. Revisit selection using representative temporal/entity-separated institutional validation.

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

## FastAPI service

Start the API on port **9104**:

```bash
uv run python app.py
```

The service binds to `0.0.0.0` by default on port 9104. Configure `HOST`, `PORT`, `REFERENCE_DATE`, `DECISION_THRESHOLD` (0.5), `MAX_BATCH_SIZE` (100), `MAX_BODY_BYTES` (1 MiB), `RATE_LIMIT` (60 per `RATE_WINDOW_SECONDS`), and `API_KEY`. Authentication is required by default; send `x-api-key`. Missing key configuration makes readiness false and prediction requests return 503. `REQUIRE_API_KEY=0` is for explicitly controlled development only. Production still requires TLS and shared gateway-level limits; the in-process limiter is per worker.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Service information and endpoint list. |
| `GET` | `/health` | Reports application, model, integrity, and prediction readiness without exposing filesystem paths. |
| `GET` | `/predict` | Describes the required prediction fields. |
| `GET` | `/model-info` | Reports approved metadata and integrity status, not filesystem paths. |
| `GET` | `/monitoring` | Authenticated aggregate request/error, batch, score, category, latency and integrity metrics; no record-level attributes. |
| `POST` | `/predict` | Scores one alumni record or a JSON array of records. |

Example request:

```bash
curl -X POST http://localhost:9104/predict \
  -H 'Content-Type: application/json' \
  -H "x-api-key: ${API_KEY}" \
  -d '{"graduation_year":2015,"age":32,"events_attended":5,"emails_received":30,"emails_opened":21,"newsletter_clicks":8,"volunteer_events":2,"previous_donations":3,"total_donation_amount":3500,"donation_frequency":2,"days_since_last_donation":200,"career_level":"Senior","industry":"Technology","days_since_last_interaction":30}'
```

For batch scoring, send a JSON array of records using the same fields. The API validates input ranges and consistency, including `emails_opened <= emails_received`, `donation_frequency <= previous_donations`, and zero donation amount when there are no previous donations. It normalizes case and whitespace for known categories; unseen values remain unseen and are flagged for review. It returns a single result object for one record and a list for a batch.

Each result contains prediction, probability (null on fallback), score, category, status, reference date, explanation, and review information. A missing/corrupt model or required auth configuration makes readiness degraded and prediction requests return HTTP 503.

`review_required` is an integration signal, not a review application. The API does not persist reviewer identity, timestamp, override, or final action. An authorized institutional workflow must store those fields alongside the original prediction and model version before outreach use. Do not write raw input records to ordinary logs.

## Limitations and responsible use

- No authorized institutional data, calibrated probability, validated performance, fairness result, outreach exposure data, or security/privacy review is included here.
- The synthetic target is generated from predictors related to engagement and giving, so it is not independent evidence of future donor behavior.
- The checked-in trainer uses a random development split, not an entity/time-separated prospective evaluation.
- Probabilities and score bands should be calibrated and reviewed against representative historical and prospective data before operational use.
- Donor outreach should follow institutional policy and applicable privacy requirements; avoid using sensitive or proxy variables without a fairness and governance review.

## Production release gates

Real readiness is blocked pending authorized 12-month outcomes, preregistered baselines and acceptance thresholds, calibration and subgroup fairness analysis with approved sample sizes, lawful-basis/consent/retention decisions, authentication/TLS deployment review, source-specific reconciliation, and an outreach exposure/override process. No synthetic-data metrics are real-world evidence.

## Project files

- `app.py` — FastAPI schemas, shared feature engineering, model loading, and prediction routes.
- `model/alumni-donor-propensity-forecaster-train.py` — data validation, feature engineering, training, comparison, and model persistence.
- `model/alumni-donor-propensity-forecaster-test.py` — loading and sample inference against the saved pipeline.
- `data/alumni-donor-propensity-forecaster-synthetic-dataset-generator.py` — synthetic dataset generator.
- `data/Alumni-Donor-Propensity-Forecaster-synthetic-dataset.csv` — checked-in synthetic input dataset.

## License

No license is specified in the project. Add a license before redistribution.
