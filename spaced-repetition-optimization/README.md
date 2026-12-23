# Spaced Repetition Optimization

## Purpose

Generate synthetic review events, train one CatBoost recall classifier, and recommend a future review interval from a completed review history supplied on every request. The service is stateless: it has no database and does not retain review history between requests.

## Users and decisions

Intended users are teachers and authorized learning teams. The response is a planning suggestion for one student and topic. It does not grade learners, make placement decisions, or replace teacher judgment. Missing topic/course difficulty, insufficient topic support, too few items, unreachable recall targets, or low-confidence output returns `needs_teacher_review` with a reason.

## Data handling

The generated CSV data is synthetic. API input is not stored as learner history. Each recommendation creates one JSON file in `predictions/`, using the `algorithm`, `generated_at`, `fields`, and one-item `records` structure; IDs are hashed, and records include recommendation probabilities, review outcomes, and aggregate feature values for monitoring. Configure approved access, retention, deletion, and protected storage before using real student data. No consent, privacy review, expert label approval, owner sign-off, prospective study, or independent review is implied.

## Generate, process, train, and check

Use the existing `uv` environment and lockfile:

```bash
uv run python spaced-repetition-optimization-synthetic-dataset-generation.py
uv run python spaced-repetition-optimization-dataset-processing.py
uv run python model/spaced-repetition-optimization-train.py
uv run python tests.py
uv run python model/spaced-repetition-optimization-test.py
uv run python model/spaced-repetition-optimization-test.py --load-test
```

The generator writes review timestamps in UTC, exports hints, stores unassisted `items_correct`, and labels only reviews with at least five attempted items. A label is successful when at least 80% are correct without hints. Abandoned and too-small events are not training labels. The processor drops duplicate/abandoned events and rebuilds elapsed gaps from the last completed review, or learning date for the first review.

Training uses one CatBoost classifier with CPU `thread_count=1`, a fixed seed, and monotone constraints for elapsed days, score, success/failure counts, hints, and difficulty. Attempt count is used to score an event but is not a model feature. The whole held-out institution is kept out of training; the evaluation also uses a time cutoff and checks student overlap. Metadata records calibration bins, subgroups, fixed 1/3/7/14/30 schedules, Leitner and SM-2 comparisons, predeclared thresholds, hardware, versions, and data/model hashes. Logistic and half-life baselines are omitted because the project is CatBoost-only.

`model/recall_classifier.cbm` is the only model artifact. The API checks its SHA-256 against `model/model_metadata.json` before loading. No `.pkl` model is used.

## API

Run on localhost:

```bash
uv run python app.py
```

The service binds to `127.0.0.1:9105`. `GET /health` checks CBM, metadata, and training-data integrity. `POST /recommend` accepts `student_id`, `topic_id`, `course_id`, `learning_date`, `review_timestamp` in UTC, `previous_interval_days`, and `review_history`. History contains review timestamps in UTC and `items_correct`, `items_attempted`, and `hints_used`; it must include the review just finished. An optional assessment score is accepted only with its UTC timestamp earlier than the completed review. Other optional fields are `target_recall` and `institution_timezone`. Requests over 16 KB are rejected and invalid shapes/counts return 422.

```json
{
  "student_id": "pseudonym-123",
  "topic_id": "topic-from-training",
  "course_id": "course-from-training",
  "learning_date": "2026-11-01",
  "review_timestamp": "2026-12-22T18:00:00+00:00",
  "previous_interval_days": 7.0,
  "review_history": [
    {"review_timestamp":"2026-12-15T18:00:00+00:00","items_correct":9,"items_attempted":10,"hints_used":0},
    {"review_timestamp":"2026-12-22T18:00:00+00:00","items_correct":9,"items_attempted":10,"hints_used":0}
  ],
  "target_recall": 0.5,
  "institution_timezone": "America/Chicago"
}
```

The classifier scores every integer candidate day from 1 through `MAX_INTERVAL_DAYS` (capped at 180), in one batch. A completed success cannot shorten the supplied previous interval; a failure cannot lengthen it. `SCHEDULER_MODE=fixed_control` and `FIXED_CONTROL_FRACTION` enable a deterministic fixed-schedule control assignment.

## Monitoring

The existing test script reports realised recall and feature drift from individual prediction files:

```bash
uv run python model/spaced-repetition-optimization-test.py --monitor
```

It reports realised recall calibration and feature drift against training reference distributions. The separate `--load-test` mode measures HTTP p95. The synthetic dataset cannot establish real-world calibration or learning benefit.

## License and human review

No license has been selected. Human actions still required: real consented data, privacy review, licence choice, expert label approval, owner sign-off, prospective study, and independent review.
