# Corporate Partnership Alignment Engine

A recommendation prototype that ranks potential company–university partnerships by comparing organizational descriptions, research and training priorities, and skill requirements. It supports recommendations in both directions: companies to universities, and university profiles to companies.

> **Scope:** The checked-in data and partnership history are synthetic. The engine ranks profile similarity using fixed weights; it does not learn partnership success from the generated outcome labels. Treat results as candidates for human review, not validated predictions of real partnership outcomes.

## How matching works

For a company–university pair, the score is a weighted sum of three normalized components:

```text
score = 0.50 × text_similarity
      + 0.30 × skill_coverage
      + 0.20 × graph_score
```

| Component | What it measures |
|---|---|
| **Text similarity (0.50)** | Similarity between company profile text (industry, description, research areas, training needs, collaboration interests) and university text (research areas, faculty expertise, academic programs, research capability summary). |
| **Skill coverage (0.30)** | The share of a company's required skills represented among a university's graduate skills. |
| **Graph score (0.20)** | Weighted overlap of company and university skills in a bipartite organization–skill graph. Skills shared by fewer organizations receive greater inverse-degree weight. |

The final score is used to sort recommendations. Each result exposes component scores and shared skills so users can inspect why a pair ranked highly. Scores are relative to the profiles, vocabulary, and configuration used to build the current model; they are not probabilities of a successful partnership.

### Partnership objectives

All recommendation directions accept an objective: `research_sponsorship`, `corporate_training`, or `hiring_pipeline`. Existing calls default to `balanced` for backward compatibility. Objective views select relevant profile fields before text matching: research uses research areas/projects, faculty expertise, and HERD field evidence; training uses corporate training needs and job titles against academic programs and graduate skills; hiring uses corporate required skills, job titles, and technology against graduate skills, academic programs, and graduation-related information when supplied. Explanations return the objective, selected scoring weights, component scores, shared skills, and the relevant HERD evidence where available.

Objective component weights are explicit heuristic policy (`objective_policy.version` is `heuristic-v1-unvalidated`), not learned from synthetic partnership histories or validated against expert judgments. They support domain-specific candidate discovery, but the ranking quality for each objective remains unmeasured. Graduation/alumni outcomes are not present in the current university profiles; the API accepts those fields for future sourced data and does not infer them.

## Text representation and model selection

The engine supports two text similarity methods:

- **TF-IDF** represents profile text with word and two-word-phrase weights (`ngram_range=(1, 2)`) and compares vectors with cosine similarity. It is smaller and does not require a pretrained model download, but mostly rewards vocabulary overlap.
- **Sentence Transformers** uses `all-MiniLM-L6-v2` to create dense semantic embeddings. It can recognize related wording with fewer shared terms, at additional package, model-download, memory, and compute cost.

TF-IDF is the default. Sentence Transformers is an explicit opt-in, and training fails if the encoder cannot load. Inference uses the fitted vocabulary and IDF values stored in the model bundle.

## Skill normalization and graph features

Skill text is normalized to lowercase and parsed from the dataset's delimiter-separated fields. The engine maps exact canonical O*NET terms. It does not infer aliases or use fuzzy matches. O*NET software examples stay attached to their occupational context and demand flags. The response includes mapped and unmapped skills, shared skills, skill coverage, and graph score.

A score with no mapped shared skills may still be nonzero because of text similarity. It should not be interpreted as a strong skills match. Review the returned `skill_mapping`, `unmapped_skills`, and component scores, especially when supplying custom profiles.

## Data

The project includes generated company, university, and partnership-history CSVs, plus source/cleaning files for skills and university data. The generator creates 120 synthetic company profiles, 60 synthetic university profiles, and 250 synthetic partnership-history records using a fixed seed. Generated descriptions and outcome labels are for prototyping and functional checks; they are not verified institutional/company profiles or observed partnership outcomes.

Training uses synthetic company profiles, exact canonical O*NET terms, and NCSES HERD FY 2024 field expenditure features for the 60 development universities. HERD values preserve reported, imputed, estimated, and unavailable status. Synthetic partnership labels are never used. Since capability descriptions and all 120 company profiles remain synthetic, this does not establish real-world recommendation quality.

## Installation and training

From this project directory:

```bash
uv sync
```

Train the reproducible TF-IDF model (the default):

```bash
uv run python model/corporate-partnership-alignment-engine-ml-algorithm-train.py
```

Sentence Transformers is only used when explicitly requested. If it is unavailable, training fails instead of changing the model silently:

```bash
uv run python model/corporate-partnership-alignment-engine-ml-algorithm-train.py --sentence-transformers
```

Training reads the synthetic company and university CSVs, the generated O*NET catalog, and HERD field features. It writes a non-executable JSON/NPZ bundle and checksum manifest:

```text
model/corporate-partnership-alignment-engine-ml-algorithm-model.json
model/corporate-partnership-alignment-engine-ml-algorithm-model.npz
model/corporate-partnership-alignment-engine-ml-algorithm-model.json.checksums.json
```

The bundle stores model metadata in JSON and numeric arrays in NPZ. The loader uses `allow_pickle=False`, checks hashes, versions, required fields, and array dimensions. The TF-IDF vocabulary and IDF data are reconstructed from the bundle.

The model check/recommendation script is:

```bash
uv run python model/corporate-partnership-alignment-engine-ml-algorithm-test.py
```

The model diagnostic checks API-independent recommendation behavior. It is not a ranking-quality evaluation.

## FastAPI service

Start the API on **port 9111**:

```bash
uv run python app.py
```

The server binds to `127.0.0.1` by default. Interactive API documentation is available at `http://127.0.0.1:9111/docs`.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Service status, port, and route list. |
| `GET` | `/health` | Model load status and active embedder. |
| `GET` | `/ready` | Readiness probe for loaded model and company dataset. |
| `GET` | `/companies` | List known company IDs and names. |
| `GET` | `/recommend/{company_id}?k=5` | Rank universities for a stored company profile. |
| `POST` | `/recommend` | Rank universities for a custom company profile. |
| `POST` | `/match` | Rank companies for a supplied university profile. |

Example custom company request:

```bash
curl -X POST http://127.0.0.1:9111/recommend \
  -H 'Content-Type: application/json' \\
  -d '{"description":"AI-based healthcare analytics and predictive research", "required_skills":["machine learning","data analytics","predictive modeling"], "k":5}'
```

`/recommend` accepts `description`, `required_skills` (a list of strings), structured company fields, `partnership_objective`, and `k` (default 5, maximum 60). The response contains ranked university recommendations with `score`, `text_similarity`, `skill_coverage`, `graph_score`, `shared_skills`, objective explanations, and skill mapping details. The objective may also be supplied as a query parameter to `GET /recommend/{company_id}`.

`/match` accepts a university `description` and optional lists for `research_interests`, `faculty_expertise`, `graduate_skills`, `academic_programs`, `graduation_outcomes`, `graduation_related_information`, and `herd_research_fields`, plus `partnership_objective` and `k` (default 5, maximum 120). It returns company recommendations and skill-mapping diagnostics. `/ready` returns 200 only when required artifacts and datasets loaded. Startup fails when required data or checksum verification fails.

Every successful recommendation response also writes a timestamped JSON file under `prediction_outputs/` with the top-level keys `algorithm`, `generated_at`, `fields`, and `records`. Records contain both organization names and IDs when available, objective, rank, alignment score, component scores, explanation, shared skills, and provenance. The directory is ignored by Git. Set `CORPORATE_ALIGNMENT_PREDICTION_DIR` to change the output directory. Custom request names can be provided using `company_name` on `/recommend` and `university_name`/`university_id` on `/match`.

## Limitations and responsible use

- Synthetic records and rule-generated labels do not establish real-world recommendation quality.
- The component weights are hand-set and fixed, not estimated from partnership outcomes.
- TF-IDF can miss semantic relationships when wording differs. Audit mappings for consequential decisions.
- Recommendation quality should be assessed with verified organization profiles, observed outcomes, expert review, and an evaluation design that separates development and evaluation data.
- Recommendations should support partnership discovery and human assessment, not make funding, hiring, or institutional decisions automatically.

## Production hardening implemented in this repository

- Model training uses TF-IDF by default. Sentence Transformers is an explicit opt-in (`--sentence-transformers`) and errors instead of silently changing models.
- Model metadata records model and feature versions plus dataset digests. The API loads JSON and NPZ, checks integrity and compatibility, and rejects invalid artifacts.
- Ranking ties are broken by stable organization IDs. Empty skill entries are ignored, API payloads reject unknown keys, and profile text and skill lists have size limits.
- `/ready` is a readiness probe; `/health` reports model and feature versions and dataset lineage. API responses identify synthetic versus user-supplied profiles, state that scores are not success probabilities, and expose an explicit `match_status`.
- HERD preprocessing preserves institution IDs and survey category codes as strings and retains every row. `data/herd_research_fields.py` aggregates FY 2024 field spending without summing parent subtotals and checks against source “All” totals.
- The O*NET preprocessor creates a licensed/provenance-tracked catalog. Rated skills use the Importance scale, apply a 3.0 threshold, and remove records marked not relevant or recommended for suppression. Only exact canonical terms and aliases explicitly sourced and reviewer-approved in `data/verified-skill-aliases.csv` are mapped. No fuzzy mappings are active.
- Company profiles stay synthetic until source records pass `data/import_verified_companies.py`. The importer requires citations, license/version/date, verification scope, and reviewer approval. It stages the profiles first; `--activate-reviewed` adds verified records or replaces an explicitly named synthetic ID. Training then uses the active profile file automatically.
- `model/scoring.py` implements one pair scorer with fixed O*NET occupation-frequency weights, independent of candidate order or batch size.
- `evaluation/skill_mapping.py`, `evaluation/ranking_benchmark.py`, and `evaluation/fairness_audit.py` accept traceable independent annotations, expert judgments, and recommendation logs. No such real evaluation data is present in this repository.
- Run API contract tests with `python -m pytest -q`. The model behavior script is a manual diagnostic and is not an independent quality evaluation.

## Production blockers

No independent real job-description annotation set, blinded expert judgments, or observed partnership outcomes are included. Therefore skill-mapping precision/recall/F1 and the 90% coverage target, ranking baselines and ablations, inter-rater agreement, confidence calibration, and algorithm fairness are not measured. All 120 company profiles and the 60 university capability descriptions remain synthetic. HERD provides official field expenditures for these 60 identities; the separate short-form HERD file is absent. See `PRODUCTION_READINESS.md` for evidence and blockers.

## License

No license is specified in the project. Add a license before redistribution.
