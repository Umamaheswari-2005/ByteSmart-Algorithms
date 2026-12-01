# Spaced Repetition Optimization

A prototype that estimates whether a learner will successfully recall a topic and proposes a date for the next review. The project combines synthetic student review histories, topic difficulty, a recall classifier, and an interval-regression model behind a FastAPI endpoint.


> **Data note:** The included records are simulated. They are not actual student, school, or college records, and model metrics on them do not demonstrate real-world performance.

## What the system does

For a completed review, the service takes the elapsed time since the preceding review, prior assessment information, the number of items attempted, and topic difficulty. It returns a predicted chance of recall and identifies a candidate review interval that meets a requested recall threshold when possible.

The current pipeline contains two CatBoost models:

1. A **recall classifier** estimates `P(recall_success = 1)` for a given review gap.
2. An **interval regressor** estimates the historical `days_since_last_review` from assessment score, items attempted, and topic difficulty. The API uses this estimate as an upper bound while checking candidate future gaps with the classifier.

This does not yet implement a validated optimizer over a student's full course/topic taxonomy or a cohort-wide schedule. The broader project design discusses that direction, but the checked-in implementation returns a single topic-level recommendation.

## Workflow

```mermaid
flowchart LR
    A[Generated review, topic, course, institution, term records] --> B[Validate and process]
    B --> C[Training table]
    C --> D[CatBoost recall classifier]
    C --> E[CatBoost historical-gap regressor]
    D --> F[FastAPI recommendation]
    E --> F
    G[Review context and target recall] --> F
    F --> H[Recall estimate and suggested next-review date]
```

## Model features

The model uses four numeric predictor fields. Identifiers and descriptive metadata are retained for joining, reporting, or grouping, but are not used as numeric memory predictors.

| Feature | Used by | Meaning |
|---|---|---|
| `days_since_last_review` | Recall classifier | Elapsed days between the previous review of the topic and the current recall event. This is the main spacing signal and is also the recall model's regression target in the interval regressor. |
| `previous_assessment_score_pct` | Classifier and regressor | Previous assessment score for the topic, on a 0–100 scale. It provides a signal of earlier demonstrated knowledge. |
| `items_attempted` | Classifier and regressor | Number of questions attempted in the recall event. The API uses a positive integer. |
| `empirical_difficulty` | Classifier and regressor | Topic-level difficulty estimate on a 0–1 scale, where larger values represent more difficult topics. |

The supervised classification label is `recall_success`: `1` means successful recall and `0` means a lapse. In the synthetic generator, success is defined using the event score (`items_correct / items_attempted >= 0.80`) and a hint limit (`hints_used <= 1`). Events with no attempted items are unlabeled and removed during processing. `items_correct` and `hints_used` help define or validate the label; they are not model inputs.

### Dataset fields versus model inputs

The project notes describe six related datasets: student retention, course, topic, institution, term, and a merged training dataset. The implementation generates five source CSVs and a processor produces `training.csv`.

| Dataset | Example fields | Role in this implementation |
|---|---|---|
| Student retention | `student_id`, `topic_id`, review timestamps, `days_since_last_review`, activity type, prior score, attempt/correct counts, `recall_success` | Event-level records; supplies the label and most training fields. |
| Course | `course_id`, institution, title, subject, level, modality | Synthetic course catalog. |
| Topic | `topic_id`, `course_id`, topic name, standard, cognitive level, `empirical_difficulty` | Topic metadata; supplies the difficulty predictor. |
| Institution | `institution_id`, institution type, state, locale, term system, timezone | Synthetic institution reference data. |
| Term | `term_id`, institution, term dates and instructional dates | Synthetic academic calendar reference data. |
| Training table | Event identifiers, `days_since_last_review`, prior score, attempts/correct, difficulty, label | Output of preprocessing. The current model only uses the four predictors listed above. |

Although course, institution, and term tables are generated, the current preprocessing script joins retention events to topic difficulty and carries identifiers into `training.csv`; course/institution/term descriptive fields are not currently model predictors. The proposed OneRoster, NCES, IPEDS, Canvas, and standards references informed the schema design. The checked-in CSVs themselves are synthetic, not downloaded from those sources.

### Identifiers and privacy

Fields such as `student_id`, `institution_id`, `course_id`, `topic_id`, and `term_id` are join keys, not ordered numeric measures of learning. The training code excludes them from both model feature lists. For real records, use authorized data, pseudonymous identifiers, access controls, and a privacy review before processing student-level information.

## Model selection and evaluation

The current training script fits two CatBoost models; it does not perform a comparison among different classifier families:

| Model | Target | Inputs | Configuration |
|---|---|---|---|
| CatBoost classifier | `recall_success` | `days_since_last_review`, `previous_assessment_score_pct`, `items_attempted`, `empirical_difficulty` | 500 iterations, depth 6, learning rate 0.05, Logloss objective, seed 42 |
| CatBoost regressor | `days_since_last_review` | `previous_assessment_score_pct`, `items_attempted`, `empirical_difficulty` | 500 iterations, depth 6, learning rate 0.05, MAE objective, seed 42 |

CatBoost was chosen in the implementation because it supports tabular supervised-learning tasks and probability estimates for classification. The classifier and regressor are separate estimators; the project does not currently report a head-to-head model-selection study or hyperparameter search for them.

The checked-in metadata reports these holdout results:

| Metric | Result | Interpretation |
|---|---:|---|
| Recall accuracy | 68.9% | Classifier accuracy at a 0.5 probability cutoff. |
| Recall ROC-AUC | 0.7684 | Classifier ranking performance on the held-out rows. |
| Interval MAE | 5.509 days | Error predicting the *historical* review gap, not a true optimal next interval. |

The trainer uses a random 80/20 row split with `train_test_split`. It does not currently split by student, despite student-wise or institution-wise validation being part of the dataset plan. Since each learner can contribute multiple correlated events, these holdout metrics may be optimistic if the same students appear in both partitions. A student-separated and, where practical, time-aware evaluation should be added before drawing conclusions about generalization.

## Recommendation logic

For one review record, the API:

1. Predicts a historical review-gap proxy using the interval regressor, rounded and clipped to 1–60 days.
2. Creates candidate intervals from 1 day up to that predicted gap.
3. Uses the recall classifier to estimate recall probability for each candidate interval.
4. Selects the longest candidate whose estimated recall is at least `target_recall`.
5. If no candidate reaches the target, returns the one-day candidate. In that case the response probability may still be below the requested target.
6. Adds the chosen number of days to `review_timestamp` to produce `review_on`.

The default API `target_recall` is 0.5. A threshold is a caller preference; it does not make the model's output a guarantee that the learner will remember the topic. Because `days_since_last_review` is only a historical-gap proxy for the interval regressor, the candidate search is bounded by an imperfect estimate rather than a directly trained next-review target.

## Project structure

```text
.
├── app.py
├── spaced-repetition-optimization-synthetic-dataset-generation.py
├── spaced-repetition-optimization-dataset-processing.py
├── data/
│   ├── student_retention.csv
│   ├── course.csv
│   ├── topic.csv
│   ├── institution.csv
│   ├── term.csv
│   └── training.csv
├── model/
│   ├── spaced-repetition-optimization-train.py
│   ├── spaced-repetition-optimization-test.py
│   ├── recall_classifier.pkl
│   ├── interval_regressor.pkl
│   └── model_metadata.json
├── pyproject.toml
└── uv.lock
```

## Setup and run

Python 3.12 or newer and `uv` are specified in `pyproject.toml`. From the project directory:

```bash
uv sync
uv run python app.py
```

The FastAPI service listens on **port 9105**. The interactive API documentation is available at `http://127.0.0.1:9105/docs`; the root endpoint `GET /` also returns a JSON service description and request example.

```bash
curl http://127.0.0.1:9105/health
```

### `POST /recommend`

Required fields are `review_timestamp`, `previous_assessment_score_pct`, `items_attempted`, and `empirical_difficulty`. `days_since_last_review` defaults to 1, and `target_recall` defaults to 0.5.

```json
{
  "review_timestamp": "2026-10-09T18:00:00",
  "days_since_last_review": 5,
  "previous_assessment_score_pct": 70,
  "items_attempted": 8,
  "empirical_difficulty": 0.45,
  "target_recall": 0.5
}
```

Example request:

```bash
curl -X POST http://127.0.0.1:9105/recommend \
  -H 'Content-Type: application/json' \
  -d '{"review_timestamp":"2026-10-09T18:00:00","days_since_last_review":5,"previous_assessment_score_pct":70,"items_attempted":8,"empirical_difficulty":0.45,"target_recall":0.5}'
```

The response includes a plain-language headline, suggested number of days and date, estimated recall chance, model-suggested upper bound, and the target used. The service is a prototype and should not be treated as a student-facing guarantee.

## Generate and process the synthetic data

The checked-in CSVs contain 69,288 synthetic review events before filtering. The recorded processing run removed 365 unlabeled events and produced `training.csv` with 68,923 rows and 39 columns. To recreate the source tables and processed training table from the project root:

```bash
uv run python spaced-repetition-optimization-synthetic-dataset-generation.py
uv run python spaced-repetition-optimization-dataset-processing.py
```

The generator uses seed 42 by default, creates records for simulated high-school and undergraduate institutions, and runs built-in checks for keys, relationships, chronology, ranges, and recall-label consistency. The processor recalculates review gaps from timestamps, filters invalid/unlabeled events, joins topic difficulty, and saves `data/training.csv`.

## Train and evaluate

Run these commands from the project root:

```bash
uv run python model/spaced-repetition-optimization-train.py
uv run python model/spaced-repetition-optimization-test.py
```

The trainer saves the two pickle models and metadata in `model/`. The test script runs four example recommendation scenarios. Both training and the inference tools use Python pickle files; only load model artifacts you trust.

## Limitations and next steps

- The source data is synthetic; schema resemblance to U.S. education systems does not make it real institutional data.
- The recall outcomes are generated using a rule involving answer accuracy and hints. Real assessment design and recall labels may differ.
- The interval model predicts a historical gap because the dataset lacks a directly observed next-review target. It should not be described as a learned optimal interval.
- The current trainer uses a random row split rather than student-separated or time-aware validation.
- The current training table/model uses only four predictors and does not make use of most course, institution, calendar, or activity metadata.
- Real deployment requires authorized longitudinal review data, student- and time-separated evaluation, calibration analysis, subgroup checks, privacy safeguards, and evaluation of whether recommendations actually improve learning outcomes.

## License

No license is specified yet. Add a license before redistribution.
