# Forgetting Curve Prediction

A personalized spaced-review prototype that estimates the probability a learner will recall a concept after a specified review gap, then recommends when to review it again. The system combines a forgetting-curve baseline with a calibrated machine-learning classifier and exposes predictions through a FastAPI service.

> **Data and intended use:** The included review histories are simulated. They are useful for developing and demonstrating the pipeline, but reported results do not establish performance with real learners. Treat recommendations as experimental study-planning support, not as a guarantee of retention or a substitute for learner feedback.

## How it works

1. Generate synthetic student-concept review timelines and recall outcomes.
2. Derive learner history, concept difficulty, and retrievability features using information available before each review.
3. Compare Logistic Regression and calibrated, monotonic Histogram-based Gradient Boosting using student-grouped cross-validation.
4. Predict recall probability for the supplied review gap.
5. Re-evaluate the probability over candidate gaps and find when it falls below the requested retention target.
6. Apply a safety factor to suggest an earlier review time.

```mermaid
flowchart LR
    A[Review history] --> B[Feature engineering]
    B --> C[Calibrated recall probability model]
    C --> D[Recall probability now]
    C --> E[Probability curve over future review gaps]
    E --> F[Target-retention crossing]
    F --> G[Safety-adjusted review interval]
```

The saved model predicts `recalled` (`1` = recall, `0` = lapse). The review interval is then calculated from a probability curve; it is not a separately trained regression target at inference time.

## Model features

The classifier uses 13 features: 12 numeric and one categorical. The generator, training script, test script, and API share the feature definitions so that training and inference apply the same calculations.

| Feature | Type | Meaning |
|---|---|---|
| `time_delta` | Numeric | Days since the concept's previous review. |
| `log_time_delta` | Numeric, derived | Natural log of `1 + time_delta`; compresses the highly skewed range of review gaps. |
| `history_correct` | Numeric | Number of earlier successful recalls for this student-concept pair. |
| `history_wrong` | Numeric | Number of earlier recall failures for this student-concept pair. |
| `scaled_correct` | Numeric, derived | `sqrt(1 + history_correct)`, reducing diminishing returns from many successes. |
| `scaled_wrong` | Numeric, derived | `sqrt(1 + history_wrong)`, reducing diminishing returns from many failures. |
| `success_streak` | Numeric | Consecutive successful recalls immediately before the current review. |
| `last_rating` | Numeric | Previous review rating: 1 (Again), 2 (Hard), 3 (Good), or 4 (Easy). |
| `response_duration` | Numeric | Duration of the previous response, in seconds. The current response duration is unavailable before answering. |
| `concept_complexity` | Numeric | Smoothed concept error-rate estimate; a proxy for difficulty, between 0 (easier) and 1 (harder). |
| `student_avg_accuracy` | Numeric | Smoothed historical recall rate for the learner, calculated from prior reviews only. |
| `retrievability` | Numeric, derived | Estimated probability of recall at the current gap from the forgetting-curve baseline. |
| `concept_type` | Categorical | Concept category: `vocabulary`, `formula`, `procedure`, or `conceptual`. |

### Derived memory features

The system estimates memory stability `S` in days from prior review history. This transparent, hand-weighted estimate is a baseline feature; it is not the fitted classifier:

```text
S = exp(1.2
        + 0.60 × scaled_correct
        − 0.35 × scaled_wrong
        − 1.00 × concept_complexity
        + 0.15 × (last_rating − 3)
        + 1.00 × (student_avg_accuracy − 0.8))
```

`S` is clipped to the range 0.05–365 days. Baseline retrievability follows the 0.9-form forgetting curve:

```text
retrievability = 0.9 ** (time_delta / S)
```

The estimated stability gives the model a useful mathematical signal about memory strength. The classifier can adjust the estimate using the full set of learner and concept features.

### Preprocessing

- The 12 numeric model features are standardized for Logistic Regression.
- `concept_type` is one-hot encoded using `OneHotEncoder(handle_unknown="ignore")`.
- Gradient Boosting uses numeric features without scaling and the same one-hot treatment for `concept_type`.
- The generated training rows are complete; no general-purpose imputer is used. The API requires its raw history fields and a `concept_complexity` value or a known `concept_id` from which complexity can be looked up.
- Concept complexity is estimated using training data only. Student accuracy and history features use past reviews only, avoiding future information in those features.

## Model selection

Two probabilistic classifiers are compared:

| Candidate | Configuration and role |
|---|---|
| Logistic Regression | L2-regularized baseline (`C=0.5`, `max_iter=2000`); numeric features are standardized. It is simpler and easier to inspect. |
| Calibrated Histogram-based Gradient Boosting | Shallow trees with early stopping, sigmoid probability calibration, and monotonic constraints. It can model nonlinear patterns while encoding expected forgetting behavior. |

The model-selection process uses five-fold `GroupKFold` cross-validation, grouped by student so a learner's reviews do not occur in both sides of a fold. It compares log loss, Brier score, AUC, and expected calibration error (ECE), rather than selecting by accuracy alone.

The predefined cautious rule selects Gradient Boosting only when it improves mean log loss by at least 1% relative to Logistic Regression and its ECE is no more than 0.01 worse. In the checked-in training report, Gradient Boosting improved log loss by **1.23%** and met the calibration condition, so the saved model is **calibrated Gradient Boosting**. Logistic Regression remains the selected fallback when that threshold is not met.

| Five-fold student-wise CV metric | Logistic Regression | Calibrated Gradient Boosting |
|---|---:|---:|
| Log loss (lower is better) | 0.3613 | 0.3568 |
| Brier score (lower is better) | 0.1141 | 0.1130 |
| AUC (higher is better) | 0.8939 | 0.8954 |
| ECE (lower is better) | 0.0151 | 0.0077 |

On the held-out validation students, the saved boosting model reports log loss **0.3630**, Brier score **0.1153**, AUC **0.8913**, and ECE **0.0066**. These figures are from the synthetic experiment and should not be interpreted as real-world learner performance.

For Gradient Boosting, monotonic constraints require predicted recall to be non-increasing as `time_delta` and `log_time_delta` increase, and non-decreasing as `retrievability` increases. The calibration step uses sigmoid calibration with student-grouped folds.

## Review-interval recommendation

At prediction time, the service:

1. Predicts recall probability for the current `time_delta`.
2. Evaluates that same learner-concept record over a logarithmic grid from one hour to 180 days, holding other history features fixed and recomputing time-derived features.
3. Finds the first time the predicted recall curve crosses below `target_retention` (default `0.90`), with interpolation between grid points.
4. Multiplies that interval by `safety_factor` (default `0.85`) to schedule a more cautious, earlier review.

The interval is bounded by a one-hour minimum and a 180-day search horizon. The endpoint reports when the horizon cap was reached. The 180-day horizon reflects the configured inference search bound; the synthetic data may contain longer gaps, so intervals beyond that horizon are not extrapolated.

## Dataset and leakage controls

The synthetic generator creates review sequences for 1,000 simulated learners by default, with concept types, study calendars, review ratings, outcomes, and hidden simulation quantities. The checked-in generated file contains 91,824 review rows. Its train, validation, and test partitions are assigned by learner (70% / 15% / 15%), not by individual review row.

The target is sampled from the simulator's 0.9-form recall curve. A student's history and accuracy features use only earlier reviews; concept complexity is estimated from training records. Hidden simulator values such as true stability, true recall probability, and true concept complexity are retained for audit and interval evaluation, but are not classifier inputs.

The data-generation rules make assumptions about learner ability, memory stability, review scheduling, concept difficulty, and school calendars. The built-in audit checks the generated data's temporal ordering, student splits, feature calculations, recall behavior, and simulation consistency. Passing those checks verifies the simulator's internal logic, not how closely it matches real learning.

## Project files

```text
.
├── app.py                                           # FastAPI recall and interval API
├── forgetting-curve-prediction-synthetic-dataset-generator.py
├── forgetting-curve-prediction-train.py             # model comparison and training
├── forgetting-curve-prediction-test.py              # evaluation and CLI inference
├── forgetting-curve-prediction-synthetic-dataset.csv
├── forgetting-curve-prediction-model.pkl             # serialized model bundle
├── training-report.json                              # selection and validation metrics
├── pyproject.toml
├── uv.lock
├── Dockerfile
└── docker-compose.yml
```

## Setup and run locally

Python 3.11 or later and `uv` are specified by the project configuration. From this directory:

```bash
uv sync
uv run python app.py
```

The FastAPI service listens on **port 9107** by default. Override it with `PORT`, for example `PORT=8000 uv run python app.py`.

The API provides `GET /` for service details and a request example, `GET /health` for model status, and `POST /predict` for inference. Interactive Swagger documentation is disabled in the current application.

```bash
curl http://localhost:9107/health
```

### `POST /predict` input

Required input fields are the prior history, learner, and concept details. Provide either `concept_complexity` or a known `concept_id`; the API uses the bundled training-only lookup table for known concept IDs and falls back to average training complexity for an unknown ID. The API derives `log_time_delta`, scaled counts, estimated stability, and retrievability itself.

```json
{
  "time_delta": 7,
  "history_correct": 3,
  "history_wrong": 1,
  "success_streak": 2,
  "last_rating": 3,
  "response_duration": 5.0,
  "student_avg_accuracy": 0.85,
  "concept_type": "formula",
  "concept_complexity": 0.2,
  "target_retention": 0.9,
  "safety_factor": 0.85
}
```

`target_retention` must be greater than 0 and no more than 0.99. `safety_factor` must be greater than 0 and no more than 1; values below 1 schedule a review earlier than the model interval.

Example call:

```bash
curl -X POST http://localhost:9107/predict \
  -H 'Content-Type: application/json' \
  -d '{"time_delta":7,"history_correct":3,"history_wrong":1,"success_streak":2,"last_rating":3,"response_duration":5.0,"student_avg_accuracy":0.85,"concept_type":"formula","concept_complexity":0.2}'
```

The response includes `recall_probability`, `estimated_stability_days`, the target, `model_interval_days`, the safety-adjusted `safe_interval_days` and `safe_interval_hours`, a horizon-cap flag, and the model used.

## Generate data, train, and evaluate

The repository includes a generated CSV, trained model, and report. To regenerate and run the pipeline locally:

```bash
# Generate synthetic review records; defaults are 1,000 students and seed 42.
uv run python forgetting-curve-prediction-synthetic-dataset-generator.py

# Compare candidates, train the selected model, and write the model/report.
uv run python forgetting-curve-prediction-train.py

# Evaluate the held-out test learners and print sample predictions.
uv run python forgetting-curve-prediction-test.py --mode both
```

The prediction/evaluation script also supports:

```bash
uv run python forgetting-curve-prediction-test.py --mode evaluate
uv run python forgetting-curve-prediction-test.py --mode predict --record '{"time_delta":7,"history_correct":3,"history_wrong":1,"success_streak":2,"last_rating":3,"response_duration":5.0,"student_avg_accuracy":0.85,"concept_type":"formula","concept_complexity":0.2}'
```

The scripts use relative default paths, so run them from the project directory or pass explicit `--data`, `--model_out`, and `--report_out` paths where supported. Training uses pickle serialization; only load model files you trust.

## Deployment note

The checked-in Dockerfile and Compose file contain older Flask/Gunicorn assumptions and refer to generic filenames such as `requirements.txt`, `generate_dataset.py`, and `train_model.py`, which are not present in the current directory. The current API is FastAPI, and dependencies are declared in `pyproject.toml`. Use the local `uv` workflow above; update the container files before relying on Docker deployment.

## Limitations and responsible use

- The results are based on generated data rather than observed learner review histories.
- Synthetic simulator consistency does not demonstrate generalization to real students, concepts, or school schedules.
- The interval search is capped at 180 days, and the safety factor is a configurable heuristic.
- The model estimates recall probability, not mastery, comprehension, or long-term educational outcomes.
- Before real deployment, validate against appropriately collected review data, review calibration and performance across learner groups, and give learners control over study scheduling.

## License

No license is currently specified. Add a license before redistributing this project.
