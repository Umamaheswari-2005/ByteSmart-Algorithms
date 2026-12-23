# Strategic Financial Aid Yield Optimizer

A research and prototype service for estimating whether an admitted applicant will enroll under a particular financial-aid offer. The model estimates

\[
P(\text{enrollment} \mid \text{applicant profile}, \text{aid offer})
\]

with an XGBoost classifier trained on a reproducible, synthetic U.S. higher-education dataset. A FastAPI service exposes predictions and optionally uses Redis for result caching and RabbitMQ for prediction events.

> **Scope:** The current implementation predicts enrollment probability for the aid package supplied in a request. It does not yet search aid scenarios, allocate an institutional aid budget, or return an optimized/recommended package. Scenario simulation and allocation optimization are the intended next stage of the broader project.
>
> **Data:** The included records are synthetic, not real student records. They are suitable for prototyping software and illustrating a modeling workflow, not for validating institutional decisions or making real financial-aid offers.

## How it works

1. Generate synthetic applicant, academic, financial, institutional, engagement, aid, and enrollment outcome data.
2. Transform categorical fields and prepare the model-ready CSV.
3. Train an XGBoost classification pipeline to predict `enrolled` (0/1).
4. Send an applicant profile and proposed aid amounts to `POST /predict`.
5. Receive a probability and a thresholded enrollment prediction. When available, Redis caches results and RabbitMQ receives an event.

```mermaid
flowchart LR
    D[Synthetic applicant data] --> P[Model-ready preprocessing]
    P --> T[XGBoost training]
    T --> M[Saved pipeline]
    I[Applicant profile + aid offer] --> API[FastAPI]
    M --> API
    API <--> R[(Redis cache)]
    API --> Q[(RabbitMQ event queue)]
    API --> O[Yield probability + predicted enrollment]
```

The API sets `predicted_enrolled` to `true` when the estimated probability is at least 0.5. This is a classification threshold, not an optimized institutional enrollment target.

## Feature explanations

The prediction request contains 21 fields. They cover applicant finances, academics, institution and location, engagement, and the aid package being evaluated. These fields describe the current applicant and proposed award; the model does not calculate or recommend the award.

| Feature | Meaning |
|---|---|
| `student_aid_index` | Student Aid Index (SAI), a FAFSA-derived indicator of expected ability to pay. |
| `adjusted_gross_income` | Applicant household's adjusted gross income, in USD. |
| `first_gen` | `1` if the student is a first-generation college student; otherwise `0`. |
| `pell_eligible` | `1` if the student is Pell Grant eligible; otherwise `0`. |
| `is_in_state` | `1` if the student is a resident of the institution's state; otherwise `0`. |
| `hs_gpa` | High-school grade point average. |
| `sat_act_percentile` | SAT/ACT percentile; `null` represents a test-optional applicant with no score. |
| `institutional_tier` | Institution category: Community College, Regional Comprehensive, R2 Doctoral, R1 Research, or Liberal Arts College. |
| `urban_centric_locale` | Campus setting: City, Suburb, Town, or Rural. |
| `cost_of_attendance` | Annual estimated total cost of attendance, in USD. |
| `miles_from_campus` | Distance between the student's home and campus, in miles. |
| `fafsa_month_sin`, `fafsa_month_cos` | Sine and cosine encoding of FAFSA submission month, preserving the cyclical relationship between December and January. |
| `demonstrated_interest` | Synthetic 0–100 measure of applicant interest, informed by activities such as campus visits and admissions contact. |
| `merit_scholarship_amt` | Merit scholarship amount offered, in USD. |
| `need_grant_amt` | Need-based grant amount offered, in USD. |
| `net_price` | Cost of attendance remaining after aid, in USD. |
| `net_price_to_income_ratio` | Net price divided by adjusted gross income; represents affordability burden. The model-ready pipeline applies `log1p` to this ratio. |
| `financial_aid_discount_rate` | Total aid divided by cost of attendance; represents the share of cost covered by aid. |
| `unmet_financial_need_gap` | Estimated financial need that remains uncovered after aid. |
| `engagement_velocity` | Synthetic measure of engagement frequency over the application period. |

The generator also creates raw columns such as state residency, FAFSA month, and total aid package. The model-ready dataset drops selected redundant or leakage-prone columns, converts institution tier to numeric codes, one-hot encodes locale, and retains missing SAT/ACT values for XGBoost. Derived features are generated from the synthetic applicant and aid values; verify their definitions and availability before using an equivalent schema with institutional data.

## Model selection

The prediction target is `enrolled` (`1` for enrolled, `0` otherwise). XGBoost's gradient-boosted trees were selected for this structured, tabular task because enrollment may depend on non-linear combinations of finances, aid, academics, location, institutional type, and engagement. The classifier returns an enrollment probability, which can later be used to compare aid scenarios.

The project research considered Logistic Regression, Random Forest, neural networks, and Bayesian approaches. XGBoost offers a practical fit for tabular data, can represent feature interactions and threshold effects, supports probability prediction, and can handle missing feature values such as optional test scores. Its tree behavior can also be explored with tools such as SHAP, although no SHAP explanation endpoint is currently included.

The training script currently fits XGBoost only; it does not run a head-to-head benchmark against those alternatives. Its reported holdout metrics describe performance on a split of synthetic data, not expected performance on real student records. The current model parameters are 300 estimators, maximum depth 5, learning rate 0.05, subsample 0.8, and column subsample 0.8. Enrollment predictions use a 0.5 threshold, and aid-response monotonicity is not enforced.

## API framework and ports

The current service is **FastAPI**, served by Uvicorn. Although earlier project notes refer to Flask, `app/app.py` imports and creates a FastAPI application; the README documents the code that is present.

| Run mode | Default URL / port | How to change it |
|---|---|---|
| Run `app/app.py` directly | `http://localhost:9101` | Set `PORT`, for example `PORT=3000 uv run python app/app.py`. |
| Docker Compose | `http://localhost:3000` | Compose sets `PORT=3000` and maps host port 3000 to container port 3000. |

When running directly, Uvicorn binds to `0.0.0.0` on the configured port. FastAPI's interactive schema is at `/docs` (for example, `http://localhost:9101/docs` locally).

## Repository layout

```text
.
├── app/app.py                                  # FastAPI inference service
├── model/strategic-financial-aid-yield-model-pipeline.pkl
├── data/
│   ├── strategic-financial-aid-yield-dataset.csv
│   ├── strategic-financial-aid-yield-dataset-model-ready.csv
│   └── yield_test_holdout.csv
├── scripts/
│   ├── strategic-financial-aid-yield-optimizer-synthetic-dataset-generator.py
│   └── strategic-financial-aid-yield-optimizer-train.py
├── test_cases/
│   ├── test_payloads.json
│   ├── strategic-financial-aid-yield-optimizer-run-tests.py
│   └── strategic-financial-aid-yield-optimizer-test-redis-cache-flow.py
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── uv.lock
```

## Requirements

- Python 3.12 or newer for local execution and model training.
- Docker Engine and Docker Compose for the containerized stack.
- `uv` is used by the project configuration and lockfile; `pip` can also install `requirements.txt`.

The checked-in model and generated data allow inference without first regenerating the dataset or retraining. Keep the Python and pinned library versions aligned with the versions used to serialize the model when loading the pickle.

## Run with Docker Compose

Compose starts the API, Redis, and RabbitMQ. The Compose file expects environment values such as `REDIS_PASSWORD`, `REDIS_USERNAME`, `RABBITMQ_USERNAME`, `RABBITMQ_PASSWORD`, and `RABBITMQ_VHOST`. Set these in your shell or a local `.env` file before starting; do not publish real credentials.

```bash
cd strategic-financial-aid-yield-optimizer
# Set the required Compose variables in your local environment first.
docker compose up --build
```

The API is available at `http://localhost:3000`. RabbitMQ's management UI is exposed at `http://localhost:15672`; Redis is exposed on port `6379`.

```bash
curl http://localhost:3000/health
```

Stop the services with `Ctrl+C`, or run `docker compose down`. Add `-v` if you also want to remove persisted Redis and RabbitMQ volumes.

## Run locally

To enable caching and event delivery, start the local Redis and RabbitMQ services first. The app reads `.env` values for local runs, while shell environment variables take precedence. Without these services, predictions still run but the API reports `degraded` and skips caching/event delivery.

```bash
cd strategic-financial-aid-yield-optimizer
uv sync
docker compose up -d redis rabbitmq
uv run python scripts/app.py
```

The local API listens on port `9101` by default. Override it with `PORT`, for example `PORT=3000 uv run python scripts/app.py`.

## API

Interactive OpenAPI documentation is available at `/docs` when the service is running.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Service description, endpoints, and an example request |
| `GET` | `/health` | API/model status and Redis connectivity status |
| `POST` | `/predict` | Validate an applicant payload and return enrollment probability |
| `GET` | `/cache/{cache_key}` | Retrieve a cached prediction by the key returned from `/predict` |
| `GET` | `/events?limit=50` | Return recently consumed RabbitMQ prediction events in this process |

### `POST /predict`

The request is JSON and requires 21 fields. `sat_act_percentile` must be present but can be `null` for test-optional applicants. The categorical values must match the options below.

```json
{
  "urban_centric_locale": "City",
  "institutional_tier": "Regional Comprehensive",
  "is_in_state": 1,
  "student_aid_index": 8000.0,
  "adjusted_gross_income": 70000.0,
  "first_gen": 0,
  "pell_eligible": 0,
  "hs_gpa": 3.3,
  "sat_act_percentile": 60.0,
  "cost_of_attendance": 31000.0,
  "miles_from_campus": 60.0,
  "fafsa_month_sin": 0.5,
  "fafsa_month_cos": 0.866,
  "demonstrated_interest": 55.0,
  "merit_scholarship_amt": 4000.0,
  "need_grant_amt": 3000.0,
  "net_price": 24000.0,
  "net_price_to_income_ratio": 0.34,
  "financial_aid_discount_rate": 0.23,
  "unmet_financial_need_gap": 2000.0,
  "engagement_velocity": 0.1
}
```

Allowed `institutional_tier` values: `Community College`, `Regional Comprehensive`, `R2 Doctoral`, `R1 Research`, and `Liberal Arts College`. Allowed `urban_centric_locale` values: `City`, `Suburb`, `Town`, and `Rural`.

```bash
curl -X POST http://localhost:3000/predict \
  -H 'Content-Type: application/json' \
  -d @request.json
```

A successful response has this shape:

```json
{
  "yield_probability": 0.71,
  "predicted_enrolled": true,
  "cache_key": "prediction:student_aid_index:8000.0",
  "source": "model"
}
```

`source` is `model` for a fresh inference and `cache` when Redis returns a prior result. The current cache key is based on `student_aid_index`; applicants sharing that value can therefore map to the same cache entry. For real use, replace this key strategy with a collision-safe identifier or a hash of the full input. Redis and RabbitMQ failures are handled as best-effort dependencies for prediction requests; `/health` reports Redis connectivity, and `/events` is an in-memory view of events consumed by this running API process.

When prediction persistence is enabled, each successful `POST /predict` writes a UI-pipeline envelope JSON file under `predictions/` (or `OUTPUT_DIR`). The record contains the submitted model input, yield probability, enrollment classification, and completeness fields. Add optional `student_id` or `student_name` (or `name`) properties to the request to use that identifier as the filename; `student_id` takes precedence. If neither is supplied, the generated request ID is used. Filenames are sanitized, and a later prediction for the same identifier replaces that identifier's previous file. These optional identity properties are for output organization and are not model features. Incomplete requests are rejected and are not saved.

Validation errors return HTTP 400 with an `error` field. Predictions and event payloads may include sensitive applicant information; use appropriately secured infrastructure and access controls before connecting real data.

## Generate data and train

Run from the project directory. The generator creates 6,000 records with seed 42 and writes raw and model-ready CSVs under `data/`.

```bash
uv run python scripts/strategic-financial-aid-yield-optimizer-synthetic-dataset-generator.py
uv run python scripts/strategic-financial-aid-yield-optimizer-train.py
```

Training uses a stratified 80/20 train/test split (`random_state=42`), fits an XGBoost pipeline, prints accuracy, precision, recall, F1, ROC-AUC, and a classification report, then writes the fitted pipeline and held-out split to `model/` and `data/`. The model-ready transformation is defined in the generator's `build_model_ready_dataset()` function.

## Test the running API

The test scripts call the service, so start the API first. The payload suite is stored in `test_cases/test_payloads.json`.

```bash
uv run python test_cases/strategic-financial-aid-yield-optimizer-run-tests.py
uv run python test_cases/strategic-financial-aid-yield-optimizer-test-redis-cache-flow.py
```

Check each script's command-line options if your API is not listening at its default URL. The cache-flow check also needs Redis access.

## Configuration

The application reads configuration from environment variables. Common settings include:

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `9101` locally; `3000` in Compose | HTTP listen port |
| `MODEL_PATH` | Bundled XGBoost JSON model path | Path to the model artifact |
| `MODEL_SHA256` | Value in `.env` for the bundled model | Expected model artifact SHA-256; set this in the environment when using a different model |
| `REDIS_HOST` / `REDIS_PORT` | `localhost` / `6379` | Redis connection |
| `REDIS_USERNAME` / `REDIS_PASSWORD` | `default` / empty | Redis authentication |
| `REDIS_DB` | `0` | Redis database number |
| `REDIS_USE_TLS` | `false` | Use TLS for Redis |
| `CACHE_TTL_SECONDS` | `3600` | Prediction cache lifetime |
| `RABBITMQ_HOST` / `RABBITMQ_PORT` | `localhost` / `5672` | RabbitMQ connection |
| `RABBITMQ_USERNAME` / `RABBITMQ_PASSWORD` | `guest` / `guest` | RabbitMQ authentication |
| `RABBITMQ_VHOST` | `/` | RabbitMQ virtual host |
| `RABBITMQ_USE_TLS` | `false` | Use TLS for RabbitMQ |
| `QUEUE_NAME` | `prediction_events` | Queue for prediction events |
| `PERSIST_PREDICTIONS` | `1` | Set to `0` to disable prediction JSON files |
| `OUTPUT_DIR` | `predictions/` in the project root | Directory used when saving prediction JSON files |

## Modeling and responsible use

The dataset generator encodes assumptions about applicant attributes, aid, and enrollment into synthetic outcomes. High offline metrics on these generated records would measure fit to those assumptions, not demonstrated performance on actual applicants. Before any operational use, the model needs evaluation on appropriate, authorized institutional data, calibration and subgroup analysis, privacy review, and human oversight. Do not use this prototype as the sole basis for admissions, aid, or enrollment decisions.

## Research context

The project notes identify scholarship allocation and enrollment prediction literature, including work by Aulck, Nambi, and West (2020) on scholarship allocation using machine learning and genetic algorithms, and Phan, Wright, and Decent (2022) on competing objectives in scholarship and need-based aid allocation. The research motivates the two-stage direction: estimate enrollment likelihood, then evaluate aid allocation strategies under budget, revenue, and access objectives. The second optimization stage is not implemented in the current API.

## License

No license is specified yet. Add a license before redistributing this project.
