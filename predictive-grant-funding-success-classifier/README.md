# Predictive Grant Funding Success Classifier

A FastAPI prototype that scores a grant proposal using proposal, sponsor, research-team, and reviewer-alignment information. The service returns a binary funding prediction and the model's estimated probability for the funded class.

> **Prototype scope:** The bundled grant model is available for inference, but this repository does not contain a grant-specific training dataset or trainer. The similarly named generator and trainer currently present in `data/` and `model/` generate and train on campus-wellness data, so they cannot reproduce or retrain the grant pipeline. Validate the model with real, appropriately governed grant outcomes before using its scores in research-funding decisions.

## Prediction inputs

`POST /predict` requires all ten fields below. Extra fields are rejected.

| Field | Meaning | Validation |
|---|---|---|
| `proposal_length` | Proposal length, typically a word count | Integer greater than 0 |
| `requested_budget` | Requested funding amount | Integer greater than 0 |
| `methodology_type` | Research methodology category | Non-empty string |
| `agency` | Sponsor or funding agency | Non-empty string |
| `strategic_alignment_score` | Alignment with sponsor priorities | Number from 0 to 1 |
| `team_size` | Number of research-team members | Integer greater than 0 |
| `avg_team_experience_years` | Mean team experience | Number greater than or equal to 0 |
| `prior_grants_won` | Prior grants won by the team | Integer greater than or equal to 0 |
| `avg_publication_count` | Average team publication count | Number greater than or equal to 0 |
| `reviewer_focus_match` | Match between proposal and reviewer focus | Number from 0 to 1 |

The API validates field types and ranges, but it does not establish that the supplied scores or proposal measurements are accurate or comparable across sponsors.

## Model and output

The API loads the pre-trained scikit-learn pipeline at `model/yield_model_pipeline.pkl` using `joblib`. The grant-specific training code and provenance are not included here, so the estimator family, training cohort, validation method, and calibration should be confirmed from the artifact's source before making performance claims.

The response contains:

- `funded_prediction`: predicted class (`1` funded, `0` not funded).
- `funding_probability`: probability assigned to class `1`, rounded to four decimal places.

The probability is a model output, not a guarantee of funding or a causal assessment of proposal quality.

## Run locally

Requires Python 3.11 or newer. From the repository root:

```bash
uv sync
uv run python -m app.app
```

The server listens on `0.0.0.0:9103` by default. Configure `HOST`, `PORT`, or `MODEL_PATH` with environment variables. The default model path is `model/yield_model_pipeline.pkl`.

Interactive API documentation is available at `http://localhost:9103/docs` and the OpenAPI schema at `http://localhost:9103/openapi.json`.

## API endpoints

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Service status, configured port, endpoint list, and expected input fields. |
| `GET` | `/health` | Returns model load status. |
| `POST` | `/predict` | Validates and scores one grant proposal. |

Example request:

```bash
curl -X POST http://localhost:9103/predict \
  -H 'Content-Type: application/json' \
  -d '{"proposal_length":3200,"requested_budget":180000,"methodology_type":"mixed_methods","agency":"NSF","strategic_alignment_score":0.85,"team_size":5,"avg_team_experience_years":12.0,"prior_grants_won":3,"avg_publication_count":30,"reviewer_focus_match":0.80}'
```

Example response shape:

```json
{
  "funded_prediction": 1,
  "funding_probability": 0.8682
}
```

The exact scores depend on the bundled model. Invalid requests return HTTP 422. If model loading fails during application startup, the service fails to start; check `MODEL_PATH` and the artifact before serving requests.

## API smoke check

With the API running on `127.0.0.1:9103`, run:

```bash
uv run python test_cases/test_api.py
```

The script checks `GET /health` and submits a representative `POST /predict` payload. It is an endpoint smoke check, not a model-quality evaluation.

## Docker

The repository includes a Dockerfile and Compose configuration. Build and start the service with:

```bash
docker compose up --build
```

The container exposes port 9103 and loads `/app/model/yield_model_pipeline.pkl`. The Compose file publishes the service at `http://localhost:9103`.

## Project contents and training boundary

```text
app/app.py
    FastAPI app, schema validation, model loading, and inference
model/yield_model_pipeline.pkl
    Bundled grant inference pipeline
model/predictive-grant-funding-success-classifier-train.py
    Campus-wellness trainer; not compatible with the grant pipeline
model/predictive-campus-life-wellness-sentinel-model-pipeline.pkl
    Separate campus-wellness model artifact
data/Predictive-Campus-Life-Wellness-Sentinel-dataset.csv
    Campus-wellness data, not grant-proposal data
data/predictive-grant-funding-success-classifier-synthetic-dataset-generator.py
    Despite its filename, generates campus-wellness records
```

There is no reproducible grant-model training workflow in the current project. Do not use the campus-wellness trainer, dataset, or artifact to retrain or evaluate the grant classifier. A grant-specific training pipeline would need a compatible, documented dataset, target definition, validation split, metrics, and model provenance.

## Limitations and responsible use

- No grant training data, model card, or reproducible grant-specific evaluation is included, so predictive performance cannot be established from this repository alone.
- Funding outcomes depend on sponsor, program, review panel, competition, and time period. Validate and monitor performance by relevant cohort and agency before use.
- A probability should support expert review, not determine funding, submission priority, or resource allocation automatically.
- Proposal, investigator, and sponsor information can be sensitive. Apply access controls, retention limits, institutional policy, and applicable privacy requirements.

## License

No license is specified in the project. Add a license before redistribution.
