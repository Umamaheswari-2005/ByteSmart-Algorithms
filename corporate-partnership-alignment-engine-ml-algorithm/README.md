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

## Text representation and model selection

The engine supports two text similarity methods:

- **TF-IDF** represents profile text with word and two-word-phrase weights (`ngram_range=(1, 2)`) and compares vectors with cosine similarity. It is smaller and does not require a pretrained model download, but mostly rewards vocabulary overlap.
- **Sentence Transformers** uses `all-MiniLM-L6-v2` to create dense semantic embeddings. It can recognize related wording with fewer shared terms, at additional package, model-download, memory, and compute cost.

The training script tries Sentence Transformers by default and falls back to TF-IDF if it cannot import or load the encoder. Use `--tfidf` to explicitly select the lightweight path. The project dependency for `sentence-transformers` is currently commented out, so `uv sync` alone installs the required TF-IDF stack, not that optional package. The checked-in model and reported API health run use **TF-IDF**. Inference must use the method and fitted vectorizer/embedding configuration recorded in the model bundle; changing method can change scores and rankings.

## Skill normalization and graph features

Skill text is normalized to lowercase and parsed from the dataset's delimiter-separated fields. The engine maps requested skills to its vocabulary using exact matches, configured aliases, and character n-gram fuzzy matching. The graph connects company and university nodes to skill nodes; inverse-degree weights emphasize less-common shared skills. The response includes mapped and unmapped skills, shared skills, skill coverage, and graph score to make matching inspectable.

A score with no mapped shared skills may still be nonzero because of text similarity. It should not be interpreted as a strong skills match. Review the returned `skill_mapping`, `unmapped_skills`, and component scores, especially when supplying custom profiles.

## Data

The project includes generated company, university, and partnership-history CSVs, plus source/cleaning files for skills and university data. The generator creates 120 synthetic company profiles, 60 synthetic university profiles, and 250 synthetic partnership-history records using a fixed seed. Generated descriptions and outcome labels are for prototyping and functional checks; they are not verified institutional/company profiles or observed partnership outcomes.

The training workflow uses company and university profile fields to construct text representations, skill sets, the graph, and pairwise score matrices. Synthetic partnership labels are not used to fit the three component weights. O*NET-derived skill vocabulary and HERD research context may inform profile preparation, but their source fields require interpretation and do not validate the recommendations.

## Installation and training

From this project directory:

```bash
uv sync
```

Train the default model (Sentence Transformers when available, otherwise TF-IDF):

```bash
uv run python model/corporate-partnership-alignment-engine-ml-algorithm-train.py
```

Force TF-IDF:

```bash
uv run python model/corporate-partnership-alignment-engine-ml-algorithm-train.py --tfidf
```

Training reads the synthetic company and university CSVs and writes the pickle bundle to:

```text
model/corporate-partnership-alignment-engine-ml-algorithm-model.pkl
```

The bundle contains model metadata, precomputed score matrices, the skill vocabulary and graph-derived weights, and the fitted TF-IDF vectorizer when applicable. Pickle files can execute code when loaded; only load bundles from trusted sources.

The model check/recommendation script is:

```bash
uv run python model/corporate-partnership-alignment-engine-ml-algorithm-test.py
```

The supplied development notes reported 20 checks passed and 1 failed. The unknown-company-ID validation check failed because an exception was not raised; optional ranking evaluation was skipped when expected IDs were absent. Custom API responses also showed zero skill and graph overlap for the tested profile, and skill-vocabulary alignment remains to be verified. These checks establish that parts of the workflow execute, not that recommendations are accurate.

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

`/recommend` accepts `description`, `required_skills` (a list of strings), and `k` (default 5, maximum 60). The response contains ranked university recommendations with `score`, `text_similarity`, `skill_coverage`, `graph_score`, and `shared_skills`, together with skill mapping details.

`/match` accepts a university `description` and optional lists for `research_interests`, `faculty_expertise`, `graduate_skills`, and `academic_programs`, plus `k` (default 5, maximum 120). It returns company recommendations and skill-mapping diagnostics. Check `/health` after startup; the application reports a model-not-loaded status if its pickle or inference support files cannot be loaded.

## Limitations and responsible use

- Synthetic records and rule-generated labels do not establish real-world recommendation quality.
- The component weights are hand-set and fixed, not estimated from partnership outcomes.
- TF-IDF can miss semantic relationships when wording differs; fuzzy skill mapping can also create or miss matches. Audit mappings for consequential decisions.
- Initial tests noted that unknown company IDs were not rejected in one model-level validation check. Verify ID handling and keep API error responses under review.
- Initial custom-profile API checks returned zero skill coverage and graph score for the tested skills. Check the dataset's skill vocabulary and the bundle's provenance before relying on those components.
- Recommendation quality should be assessed with verified organization profiles, observed outcomes, expert review, and an evaluation design that separates development and evaluation data.
- Recommendations should support partnership discovery and human assessment, not make funding, hiring, or institutional decisions automatically.

## License

No license is specified in the project. Add a license before redistribution.
