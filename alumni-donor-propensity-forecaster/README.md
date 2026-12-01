# Alumni Donor Propensity Forecaster

A binary classification pipeline and FastAPI service that estimates whether an alumnus will make a donation in the next 12 months. It combines past giving, alumni engagement, interaction recency, and basic profile information to produce a donation probability and an easy-to-read propensity band.

> **Data and intended use:** The included 5,000-row dataset is synthetic. Its target was generated using a rule based on engagement and prior giving. Model results on this dataset do not demonstrate performance on real alumni or future fundraising outcomes. Use predictions as planning signals for staff review, not as guarantees or as the sole basis for outreach decisions.

## What the model predicts

The target is `donated_next_12_months`:

- `1`: predicted class is donation within the next 12 months.
- `0`: predicted class is no donation within the next 12 months.

The API also returns the positive-class probability as `donation_probability`, a 0–100 `propensity_score`, and a category:

| Score | Category | Interpretation |
|---:|---|---|
| 80–100 | High | Likely to Donate |
| 50–79.99 | Medium | Moderate Donation Likelihood |
| Below 50 | Low | Lower Donation Likelihood |

These category cutoffs are fixed in the API; they are not calibrated fundraising thresholds.

## Input features

The source dataset expects these raw fields:

| Field | Description |
|---|---|
| `alumni_id` | Record identifier; excluded from model predictors. |
| `graduation_year`, `age` | Alumni cohort and age information. |
| `events_attended`, `emails_received`, `emails_opened`, `newsletter_clicks`, `volunteer_events` | Engagement and communication history. |
| `previous_donations`, `total_donation_amount`, `donation_frequency`, `days_since_last_donation` | Prior giving history and recency. |
| `career_level`, `industry` | Categorical profile features. |
| `days_since_last_interaction` | Time since the most recent recorded interaction. |
| `donated_next_12_months` | Binary prediction target; not a predictor. |

Training and inference apply the same feature engineering:

- `years_since_graduation` from reference year 2026 minus graduation year.
- `email_open_rate` from opened / received emails (zero when none were received).
- `average_donation_amount` from total amount / prior donation count (zero when there were no donations).
- `donation_recency_score` as `1 / (1 + days_since_last_donation)`.
- Scaled and clipped event, newsletter, volunteer, and interaction recency features.
- `engagement_score`, a weighted index: 30% event engagement, 30% email open rate, 15% newsletter engagement, 15% volunteer engagement, and 10% interaction recency, scaled to 0–100.

Numeric columns are standardized with `StandardScaler`; categorical columns are one-hot encoded with unknown categories ignored. The transformations are stored with the selected estimator in a single scikit-learn pipeline.

## Model comparison and selected model

Training fits and evaluates four classifiers on a stratified 80/20 train/test split (`random_state=42`):

1. **Logistic Regression** (`max_iter=1000`) — selected for inference, prioritizing a comparatively interpretable baseline.
2. **Random Forest** (200 trees, class weighting balanced).
3. **XGBoost** (200 estimators, depth 5, learning rate 0.05).
4. **CatBoost** (300 iterations, depth 6, learning rate 0.05).

The training script prints accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrices, and a classification report for each. It displays a comparison sorted by balanced accuracy and then PR-AUC, but **does not automatically choose the best-scoring model**: Logistic Regression is explicitly saved and used by the API. The model choice should be revisited using representative, time-aware real-world validation before deployment.

## Dataset generation

The included generator creates 5,000 synthetic records by default with seed 42. It assigns a synthetic donation probability from engagement and prior donation attributes, then samples the binary target. Consequently, the target is tied by construction to several input fields. This is useful for checking the pipeline end to end, but can make test-set scores look better than performance on genuine future donor behavior.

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

The service binds to `0.0.0.0` by default. Override the host or port with `HOST` and `PORT`; override the model location with `MODEL_PATH`. Interactive documentation is at `http://localhost:9104/docs`.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Service information and endpoint list. |
| `GET` | `/health` | Reports whether the model loaded. |
| `GET` | `/predict` | Describes the required prediction fields. |
| `GET` | `/model-info` | Reports model filename and load status. |
| `POST` | `/predict` | Scores one alumni record or a JSON array of records. |

Example request:

```bash
curl -X POST http://localhost:9104/predict \
  -H 'Content-Type: application/json' \
  -d '{"graduation_year":2015,"age":32,"events_attended":5,"emails_received":30,"emails_opened":21,"newsletter_clicks":8,"volunteer_events":2,"previous_donations":3,"total_donation_amount":3500,"donation_frequency":2,"days_since_last_donation":200,"career_level":"Senior","industry":"Technology","days_since_last_interaction":30}'
```

For batch scoring, send a JSON array of records using the same fields. The API validates input ranges and consistency, including `emails_opened <= emails_received`, `donation_frequency <= previous_donations`, and zero donation amount when there are no previous donations. It returns a single result object for one record and a list for a batch.

Each result contains `prediction`, `donation_probability`, `propensity_score`, `category`, and `interpretation`. A missing or incompatible model results in a degraded health status and prediction requests return HTTP 503.

## Limitations and responsible use

- No real-world donor dataset, calibration result, or validated performance estimate is included here.
- The synthetic target is generated from predictors related to engagement and giving, so it is not independent evidence of future donor behavior.
- The split is random rather than time-based or donor-group based. It does not measure drift or prospective performance.
- Probabilities and score bands should be calibrated and reviewed against representative historical and prospective data before operational use.
- Donor outreach should follow institutional policy and applicable privacy requirements; avoid using sensitive or proxy variables without a fairness and governance review.

## Project files

- `app.py` — FastAPI schemas, shared feature engineering, model loading, and prediction routes.
- `model/alumni-donor-propensity-forecaster-train.py` — data validation, feature engineering, training, comparison, and model persistence.
- `model/alumni-donor-propensity-forecaster-test.py` — loading and sample inference against the saved pipeline.
- `data/alumni-donor-propensity-forecaster-synthetic-dataset-generator.py` — synthetic dataset generator.
- `data/Alumni-Donor-Propensity-Forecaster-synthetic-dataset.csv` — checked-in synthetic input dataset.

## License

No license is specified in the project. Add a license before redistribution.
