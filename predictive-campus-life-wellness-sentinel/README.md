# Predictive Campus Life Wellness Sentinel

A prototype early-warning service that estimates a three-level campus wellness and academic risk tier for a US college student over the **next four weeks**. It uses weekly signals from learning systems, attendance, coursework, campus participation, advising, and student information systems. The intended use is to help trained staff prioritize supportive follow-up.

> **Decision support only:** This model is not a medical, psychological, or clinical assessment. It must not be used for punitive action or as the sole basis for decisions about a student. The included training and evaluation data are synthetic and do not establish performance on real students.

## Current implementation

The current codebase consists of a scikit-learn training pipeline and a FastAPI prediction service:

1. Training prepares weekly records and splits by student into training, validation, and held-out test sets.
2. A `HistGradientBoostingClassifier` learns `Low`, `Medium`, and `High` risk classes. Isotonic calibration is fitted on the validation set.
3. Alert thresholds are selected from validation probabilities and stored with the model bundle.
4. FastAPI loads that bundle and serves single-record and batch predictions.

The older notebooks and project notes refer to a Flask API, Random Forest, Redis cache, and RabbitMQ. Those are not part of the current `app/app.py` inference flow. The active API does not cache results or publish messaging events. The Docker files are also not the recommended run path at present: the `Dockerfile` references a `requirements.txt` that is not in the project.

## Model and selection

The model uses `HistGradientBoostingClassifier` with native missing-value handling, ordinal encoding for categorical inputs, and fixed configuration values (`learning_rate=0.05`, up to 500 boosting iterations, 15 max leaf nodes, minimum 80 samples per leaf, and L2 regularization 2.0). The number of boosting rounds is chosen by validation log loss. Isotonic calibration is fitted on validation data using the selected pipeline.

This is not a comparison among multiple classifier families. The current trainer builds and calibrates this one estimator. Alert cutoffs use validation probabilities: the High threshold is the 25th percentile of High-class probabilities among validation High examples; the elevated threshold is the 25th percentile of `P(High) + P(Medium)` among validation non-Low examples.

At inference:

- **High** when `P(High)` meets or exceeds the saved High threshold.
- **Medium** when that threshold is not met, but `P(High) + P(Medium)` meets or exceeds the saved elevated threshold.
- **Low** otherwise.
- `risk_score` is `P(High) + 0.5 × P(Medium)` on a 0–1 scale.

The model bundle records its class labels, feature columns, thresholds, metadata, and evaluation metrics.

## Input features

The API accepts a current weekly snapshot plus optional earlier weeks from the same term. At least **4 distinct behavioral signals** must be provided across the current record and its history. Other fields can be omitted; missing values are supported by the estimator.

| Group | Accepted fields |
|---|---|
| Enrollment and academic context | `credit_hours_enrolled`, `cumulative_gpa`, `class_standing`, `major_group` |
| Learning and coursework | `lms_logins`, `lms_active_days`, `late_night_lms_pct`, `assignment_on_time_rate`, `missing_assignments_count`, `avg_assessment_score_pct` |
| Attendance and campus activity | `class_attendance_pct`, `campus_days_present`, `library_visits`, `dining_swipes`, `rec_center_visits`, `club_org_meetings`, `campus_events_attended`, `tutoring_writing_center_visits` |
| Support and other context | `advisor_meetings_term_to_date`, `early_alerts_term_to_date`, `work_hours_per_week`, `bursar_hold`, `residence_type` |

A request also requires `week` (1–18). Optional fields include `student_id`, `term`, and `history` (up to 17 earlier weekly records). When a current numeric feature is missing, the predictor fills it with the mean of available values for that feature in the last four history records. It also supplies history-count and term-week features to the model. The `term` string is accepted as request metadata; it is not a model input feature in the current implementation.

Categorical values are ordinal encoded using the configured class-standing, major-group, and residence categories. Numeric fields are passed through. Categorical fields include `class_standing`, `major_group`, and `residence_type`; unknown values are represented as missing by the encoder.

## Data and evaluation

The checked-in CSV, `predictive-campus-life-wellness-sentinel-dataset.csv`, contains **45,000 weekly rows**. The trainer requires `Student_ID`, `Week`, and `Risk_Tier`; it uses other available fields as predictors and accepts missing values. If `Term` is absent, training adds an `unknown` value. The dataset includes synthetic records and a `Risk_Tier` target; validate target construction and feature timing before using any institution-supplied data.

Students—not individual rows—are divided into 70% training, 15% validation, and 15% held-out test groups. The validation set is used to choose boosting rounds, calibrate probabilities, and tune alert thresholds. Test results are reported separately for students with weekly history and for single-snapshot input. The saved metrics in `Models/metrics.json` are:

| Held-out metric | With history | No history |
|---|---:|---:|
| Macro ROC-AUC | 0.778 | 0.774 |
| Macro F1 | 0.476 | 0.463 |
| Balanced accuracy | 0.542 | 0.534 |
| Accuracy | 0.634 | 0.630 |
| High-risk ROC-AUC | 0.836 | 0.828 |
| High-risk recall | 0.683 | 0.687 |
| High-risk precision | 0.279 | 0.267 |
| Share of High cases captured in top 10% scored | 0.411 | 0.411 |

These are synthetic-data holdout results. In particular, the reported High-risk precision means many flagged records are not High in the synthetic test labels. Do not interpret the metrics as validated institutional performance or deploy without prospective validation and threshold review.

## Setup and training

Requires Python 3.11 or newer. From the project root:

```bash
uv sync
```

Train the model using the checked-in dataset:

```bash
uv run python Models/predictive-campus-life-wellness-sentinel-train.py
```

The trainer writes:

```text
Models/predictive-campus-life-wellness-sentinel-model.pkl
Models/metrics.json
```

Use a different CSV or output path with `--data PATH` and `--out PATH`. The input CSV must include `Student_ID`, `Week`, and `Risk_Tier` with labels `Low`, `Medium`, or `High`.

The generator in `Dataset/predictive-campus-life-wellness-sentinel-synthetic-dataset-generator.py` can create a development dataset. Review its command-line arguments before running; the checked-in root CSV is the default trainer input. The model file is a Python pickle and must only be loaded from a trusted source.

## Run the API

Start the service from the repository root:

```bash
uv run python app/app.py
```

It listens on port **9102** at `0.0.0.0`. The API loads the model from `Models/predictive-campus-life-wellness-sentinel-model.pkl` at startup. Interactive documentation is available at `http://localhost:9102/docs`.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Service, model, schema, thresholds, and saved metric information. |
| `GET` | `/health` | Reports whether the model loaded. |
| `POST` | `/predict` | Score one student record. |
| `POST` | `/predict/batch` | Score 1–1,000 records in `{"students": [...]}`. |

Example single-record request (four distinct behavioral fields are supplied):

```bash
curl -X POST http://localhost:9102/predict \
  -H 'Content-Type: application/json' \
  -d '{"student_id":"student-123","term":"Fall 2025","week":8,"class_standing":"Junior","major_group":"Sciences","residence_type":"On-campus","lms_logins":18,"lms_active_days":5,"class_attendance_pct":90,"assignment_on_time_rate":85,"cumulative_gpa":3.2}'
```

The response contains `student_id`, `risk_level`, `risk_score`, calibrated class `probabilities`, `recommended_action`, `top_risk_indicators`, and `data_quality`. In the current predictor, `top_risk_indicators` is always an empty list; do not expect generated explanations from that field yet. Suggested actions are generic follow-up guidance and are not individualized treatment recommendations.

A request with fewer than four distinct behavioral signals, invalid field ranges, or unsupported fields returns HTTP 422. A request made while the model is unavailable returns HTTP 503. See `GET /` or `/docs` for the full accepted schema.

## Project files

```text
app/
  app.py                                      FastAPI routes and request validation
  runtime.py                                  Input schema, feature assembly, prediction logic
Models/
  predictive-campus-life-wellness-sentinel-train.py
  predictive-campus-life-wellness-sentinel-model.pkl
  metrics.json
Dataset/
  predictive-campus-life-wellness-sentinel-synthetic-dataset-generator.py
predictive-campus-life-wellness-sentinel-dataset.csv
pyproject.toml
```

The `Notebooks/` directory contains earlier development and integration material. Consult the Python application, trainer, and runtime as the source of truth for current behavior.

## Responsible use and limitations

- This is a synthetic-data prototype, not a validated student-risk assessment.
- Risk tiers and recommended actions require trained human review; the output does not explain causality.
- Use only data that the institution is authorized to process, with appropriate privacy, access-control, retention, and governance safeguards.
- The model card returned by `GET /` says First-Generation and Pell status are excluded from model inputs and used only for fairness audits. Do not infer that this README or the model bundle independently verifies that audit process.
- Validate calibration, alert burden, false-positive rates, and outcomes across relevant student groups using representative institutional data before any operational use.
- Never use predictions for punitive decisions, discipline, or denial of services.

## License

No license is specified in the project. Add a license before redistribution.
