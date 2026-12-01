# Docker Deployment & Containerization Guide: Predictive Grant Funding Success Classifier

This guide documents the lifecycle for containerizing and deploying the trained model (`model/yield_model_pipeline.pkl`) inside a Linux Docker container.

---

## Architecture & Directory Structure

```
PredictiveGrantFundingSuccessClassifier/
├── app/
│   ├── __init__.py
│   └── app.py                      # FastAPI REST API (bound to 0.0.0.0:9103)
├── model/
│   └── yield_model_pipeline.pkl    # Serialized scikit-learn pipeline
├── Dockerfile                      # Python 3.11-slim container spec with Uvicorn ASGI
├── docker-compose.yml              # Service orchestration with health checks & restart policy
├── .dockerignore                   # Build context optimization rules
├── pyproject.toml                   # Project metadata and dependencies
├── uv.lock                          # Locked dependency versions
├── test_api.py                     # API test & validation script
└── grant_funding_synthetic_dataset.csv
```

---

## 7-Step Implementation Summary

### Step 1: Preparation and Local Verification
- Validated model compatibility with `Python 3.12 / scikit-learn` & `joblib`.
- Exposed `/health` and `POST /predict` endpoints in `app/app.py`.
- Verified local endpoint functionality before wrapping in container layers.

### Step 2: Docker Engine Setup
- Validated Docker Desktop & WSL 2 backend environment (`Docker version 29.8.0`).

### Step 3: Application Directory Restructuring
- Isolated executable service code into `app/app.py`.
- Isolated binary serialized pipeline into `model/yield_model_pipeline.pkl`.
- Kept environment configs (`Dockerfile`, `docker-compose.yml`, `pyproject.toml`, `uv.lock`) at the repository root.

### Step 4: Build Optimization & Context Management
- Created `.dockerignore` to exclude virtual environments (`venv/`, `.venv/`), Jupyter checkpoints (`notebooks/`), and cache files from the build context.
- Minimized image context to under **15 MB**.

### Step 5: FastAPI Container Packaging
- Authored multi-layer `Dockerfile` based on `python:3.11-slim`.
- Configured layer caching: locked uv dependencies are installed before application code is copied.
- Configured **Uvicorn** ASGI server with `--host 0.0.0.0 --port 9103`.

### Step 6: Interface Binding & Container Launch
- Built standalone image:
  ```bash
  docker build -t grant-funding-classifier:v1 .
  ```
- Launched container with automatic restart:
  ```bash
  docker run -d --name grant_funding_classifier --restart always -p 9103:9103 grant-funding-classifier:v1
  ```

### Step 7: Operational Validation & Monitoring
- Verified live process via `docker ps`.
- Test endpoints at `http://127.0.0.1:9103`:

#### 1. Liveness Health Check (`GET /health`)
**Request:**
```bash
curl http://127.0.0.1:9103/health
```
**Response:**
```json
{
  "model_loaded": true,
  "status": "ok"
}
```

#### 2. Model Prediction Endpoint (`POST /predict`)
**Request:**
```bash
curl -X POST http://127.0.0.1:9103/predict \
     -H "Content-Type: application/json" \
     -d '{
           "proposal_length": 3200,
           "requested_budget": 180000,
           "methodology_type": "mixed_methods",
           "agency": "NSF",
           "strategic_alignment_score": 0.85,
           "team_size": 5,
           "avg_team_experience_years": 12.0,
           "prior_grants_won": 3,
           "avg_publication_count": 30,
           "reviewer_focus_match": 0.80
         }'
```

**Response:**
```json
{
  "funded_prediction": 1,
  "funding_probability": 0.8682
}
```

---

## Command Reference

### Docker Commands
- **Build Image:** `docker build -t grant-funding-classifier:v1 .`
- **Run Container:** `docker run -d --name grant_funding_classifier --restart always -p 9103:9103 grant-funding-classifier:v1`
- **View Container Status:** `docker ps`
- **View Container Logs:** `docker logs -f grant_funding_classifier`
- **Stop Container:** `docker stop grant_funding_classifier`

### Docker Compose Commands
- **Start Stack:** `docker compose up -d`
- **Stop Stack:** `docker compose down`
- **View Stack Logs:** `docker compose logs -f`
