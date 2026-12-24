# Motivation and Engagement Scoring

This project provides a 28-day withdrawal-risk estimate, a deterministic score describing five observable LMS activity dimensions, and rule-based advisor guidance. The engagement score describes recorded activity; it does not measure a student's motivation, intent, commitment, or psychological state. Outputs are decision support and require human review. They must not be used for automated discipline, eligibility, or other punitive decisions.

## Data and reproducibility

The bundled CSV is a derived OULAD dataset. The preprocessing code identifies the OULAD authors' package and CC-BY 4.0, but the original source records and acquisition date are not included with this checkout. Therefore, the lineage of the bundled derived CSV has not been independently verified. Do not treat the provenance statement as source-record verification.

Feature generation is point-in-time: the observation windows are `(T-14, T]` and `(T-28, T]`, a score is eligible only when its submission is at least 14 days old at T, and the target is withdrawal after T through T+28 inclusive. Future events are ignored. Cohort-relative values use the contemporaneous enrolled presentation in batch preprocessing; live scoring accepts a current cohort median or explicitly falls back to the training reference stored in the model bundle.

Student partitions are deterministic and disjoint. The training presentations precede validation, calibration, threshold selection, and final test presentations. Student IDs are recorded in `data/evaluation-manifest.json` to make overlap auditable. The manifest records that fairness has not been established and that no stakeholder-approved acceptance thresholds were supplied. Reported metrics are not production approval.

## Run

Use Python 3.12 and install the locked dependencies with `uv sync`. From this directory:

```sh
uv run python model/motivation-and-engagement-scoring-train.py
uv run python model/motivation-and-engagement-scoring-test.py
uv run uvicorn app:app --host 127.0.0.1 --port 9201
```

Training rewrites the model bundle and `data/evaluation-manifest.json`. After training, refresh `sha256-checksums.txt` for changed runtime files before starting the API. The API verifies every listed file before loading the pickle model and fails closed on a mismatch.

## API

- `GET /` reports service and model load status.
- `GET /model/info` reports model metadata, metrics, and limitations.
- `GET /features` describes the model inputs.
- `GET /students/{enrollment_id}` retrieves a bundled historical snapshot.
- `POST /predict` scores validated aggregate features.
- `POST /predict/from-events` builds point-in-time features from event records.

The API does not authenticate callers; deploy it only behind the institution's authenticated and authorized service boundary. Advisor actions, overrides, reasons, and student data corrections must be recorded by the institution's case-management system. No approved subgroup data is provided, so fairness cannot be established. Human review, source-data correction, privacy review, and institutional approval remain required before operational use.
