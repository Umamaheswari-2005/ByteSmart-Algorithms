# Proactive Mental Health Resource Router

A small FastAPI service that helps a student find wellbeing **resources** from what they say they need.
It gives supportive information only. It does **not** diagnose, predict clinical conditions, score risk, or act as a crisis service.

Legend: **[Verified]** = checked in this build; **[Assumption]** = a design choice; **[Pending]** = still needs a human check.

## 1. Approach: Hybrid Recommendation Engine

| Part | What it does | Is it a trained ML model? |
|---|---|---|
| **A. Rule-based matching** | Maps the student's answers to resource *categories* using rules in `data/...-matching-rules.json` | No. Hand-written, provisional rules |
| **B. Content-based ranking** | TF-IDF + cosine similarity between the student's words / category topics and each catalogue resource's text | No labels needed. TF-IDF is fitted on the catalogue text only |
| **C. Combination** | `relevance = 0.7 * rule_score + 0.3 * text_similarity (+0.05 if the resource's home region matches)` | No. **[Assumption]** weights are hand-set and untuned |

- **Why not a supervised classifier (Random Forest, XGBoost...)?** **[Verified]** No column in any of the three datasets is a "recommended resource category" label. A classifier would learn symptom or stress patterns, not good recommendations.
- **Why it suits low-latency use:** the TF-IDF index is built once and saved in `model/`; a request is a few dictionary lookups and one small sparse-matrix dot product.
- **What "build" means here:** nothing is *trained*. The build step fits TF-IDF on the catalogue text and saves that index as a `.pkl`. There is no accuracy to report.
- **Not claimed:** that the hybrid is better than any alternative. It has not been evaluated against baselines or with real students.

## 2. Folder structure

```
Proactive-Mental-Health-Resource-Router/
├── app.py                      FastAPI app: GET / and POST /recommend (port 9112)
├── pyproject.toml              Dependencies (uv)
├── uv.lock                     Locked versions (created by uv)
├── README.md
├── data/
│   ├── mental_health2425v8in.csv, Data_cleaned.csv, StressLevelDataset.csv     original datasets (unchanged)
│   ├── codebook.docx, student-guidebook-for-mental-health-dataset.docx         documentation
│   ├── Proactive-Mental-Health-Resource-Router-dataset-preprocessing.py   cleans the survey data AND creates the two JSON files if missing
│   ├── Proactive-Mental-Health-Resource-Router-cleaned-dataset.csv             generated
│   ├── Proactive-Mental-Health-Resource-Router-preprocessing-report.txt        generated
│   ├── Proactive-Mental-Health-Resource-Router-resource-catalogue.json         verified resources (edit here)
│   └── Proactive-Mental-Health-Resource-Router-matching-rules.json             rules, weights, limits (edit here)
└── model/
    ├── Proactive-Mental-Health-Resource-Router-recommender.py   hybrid engine + build/check commands
    ├── Proactive-Mental-Health-Resource-Router-test.py          model tests + performance (loads the .pkl only)
    └── Proactive-Mental-Health-Resource-Router-model.pkl        saved TF-IDF index (generated)
```

Notes
- The recommender and test file names contain hyphens, so Python cannot `import` them normally. `app.py` loads the recommender by file path with `importlib`, and the test file reuses that.
- The survey data and the resource catalogue are separate things: survey rows are **never** treated as catalogue entries or recommendation labels.
- No `artifacts/` folder is used.

## 3. Setup and run (uv)

```bash
uv sync                                                                                # creates .venv (activate it, or prefix commands with `uv run`), installs from pyproject.toml / uv.lock
python data/Proactive-Mental-Health-Resource-Router-dataset-preprocessing.py --resource-files-only      # FIRST RUN: creates the catalogue + rules JSON if missing
python data/Proactive-Mental-Health-Resource-Router-dataset-preprocessing.py --profile-all               # optional: survey cleaning + report (also keeps existing JSON)
python model/Proactive-Mental-Health-Resource-Router-recommender.py                    # builds the .pkl, verifies it, prints a sample result
python model/Proactive-Mental-Health-Resource-Router-test.py                              # model tests + performance (no app.py needed)
uv run python app.py                                                                   # serves http://127.0.0.1:9112
```

- **Rebuild the model whenever you edit the catalogue or rules JSON.** The `.pkl` stores a SHA-256 of both files; if they changed, the app refuses to use it (see section 6).
- `python app.py` checks port 9112 first and **exits with an error if it is occupied**; it never switches ports silently. The server binds to `127.0.0.1` only.
- Interactive docs: http://127.0.0.1:9112/docs
- Tested with: Python 3.12, fastapi 0.162.0, uvicorn 0.54.0, pydantic 2.14.1, scikit-learn 1.8.0, numpy 2.4.4, scipy 1.17.1, pandas 3.0.2, httpx 0.28.1 (dev only).

## 4. API

### `GET /` (home and health)
Returns 200 with service info and load status, or **503** with `"status": "degraded"` and a `problem` message if the saved model could not be loaded. Actual output:

```json
{"service": "Proactive Mental Health Resource Router",
 "purpose": "Supportive resource navigation. Not a diagnosis, not a risk score, not a crisis service.",
 "status": "ok", "usage": "POST /recommend with a JSON body (see /docs for the fields).",
 "model_file_found": true, "catalogue_file_found": true, "rules_file_found": true,
 "model_loaded": true, "model_matches_catalogue": true, "ranking_ready": true,
 "ranking_source": "pickle", "resource_count": 11, "model_built_at_utc": "2026-10-29T08:52:21+00:00",
 "warnings": [], "problem": null, "cleaned_dataset_present": true,
 "note": "The cleaned survey dataset is not needed at runtime."}
```

### `POST /recommend`
JSON body. Every field is optional, but **at least one is required**. Unknown fields are rejected.

| Field | Allowed values |
|---|---|
| `needs` | list of `academic_workload`, `sleep_difficulties`, `stress_management`, `professional_support`, `general_wellbeing` |
| `free_text` | string, max 500 characters |
| `sleep_difficulty`, `academic_overwhelm`, `difficulty_relaxing`, `worry_control` | `not_at_all`, `several_days`, `more_than_half_the_days`, `nearly_every_day` |
| `wants_professional_support` | `true` / `false` (strict boolean) |
| `region` | `in`, `uk`, `us`, `au`, `other` |

Response fields: `status` (`matched`, `no_support_indicated`, `fallback_insufficient_input`, `fallback_no_strong_match`), `message`, `clarifying_question`, `matched_categories`, `recommendations` (name, description, URL, source, availability notes, `relevance_score`, `why_recommended`), `safety_notice`, `disclaimer`, `choice_note`, `score_note`.
Example result for `{"needs":["sleep_difficulties"],"sleep_difficulty":"more_than_half_the_days","region":"in"}` (actual): `matched`, `RES-001` (score 0.857), `RES-002` (0.737).

- `relevance_score` is match quality. It is **not** a risk score or a probability of anything.
- Errors: **422** for invalid input (submitted values are never echoed back), **503** if the model is not loaded.
- Request bodies are not logged and nothing is sent to external services.

**Linux / macOS (curl)**
```bash
curl http://127.0.0.1:9112/
curl -X POST http://127.0.0.1:9112/recommend -H "Content-Type: application/json" \
  -d '{"needs":["sleep_difficulties"],"sleep_difficulty":"more_than_half_the_days","region":"in"}'
```
**Windows PowerShell**
```powershell
Invoke-RestMethod http://127.0.0.1:9112/
$body = @{ needs = @("sleep_difficulties"); sleep_difficulty = "more_than_half_the_days"; region = "in" } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:9112/recommend -Method Post -ContentType "application/json" -Body $body
```
The curl calls were executed against the running server. The PowerShell commands were **not** run; they are written to match the same API.

## 5. Rules (provisional) and ranking

Rules live in `data/...-matching-rules.json`. No clinical thresholds are invented. Each rule maps an answer to a category with a weight of at most 1:

| Trigger | Category | Weight |
|---|---|---|
| Student chose a need (academic workload, sleep difficulties, stress management, professional support, general wellbeing) | matching category | 1.0 |
| `wants_professional_support = true` | professional_support | 1.0 |
| sleep / academic overwhelm / difficulty relaxing / worry control at "more than half the days" or more | sleep / academic / stress / stress | 0.7 |

**[Pending]** The "more than half the days" cut-off is a provisional choice, not a clinical threshold. Qualified student-wellbeing or counselling staff must review the rules before real use.

Behaviour worth knowing:
- **Regional eligibility:** a resource limited to one region (Tele-MANAS, India only) appears only if the student gives that region, because availability elsewhere is unconfirmed. Other resources can be shown anywhere; a matching home region adds a small bonus.
- **Fallback:** if no rule matches and the free text is not similar enough to any resource (cosine similarity below 0.20), the engine returns general-wellbeing resources with a clarifying question. If the catalogue has no general resources, the list is empty and the message says so.
- **No support indicated:** if the student answers **all four** check-in questions (`sleep_difficulty`, `academic_overwhelm`, `difficulty_relaxing`, `worry_control`) with `not_at_all`, ticks no need, writes no free text and does not ask for professional support, the result is `no_support_indicated`: no resources, no clarifying question, and a message saying none of this tool's support areas were triggered. It deliberately does **not** say the student is "well" or "healthy": it is not a clinical assessment, and the safety notice and disclaimer are still included. Partial answers (e.g. 3 of 4, or any `several_days`) are *not* treated this way and go through normal matching or the fallback. The condition lives in the recommender code (`NO_SUPPORT_*` constants), not in the rules JSON.
- **Duplicates:** resources with the same id or URL are removed at build time and again at output time.
- **Explanations:** each recommendation lists the rules that fired, up to 3 words from the student's own text that matched the resource, and the resource's intended use.
- **Ranking limits:** bag-of-words only, English only, no negation ("I sleep fine" still matches sleep resources) and no synonyms outside the catalogue text. Free-text-only matches score low by design.

## 6. The saved model (`.pkl`)

- **Contents:** plain data only (dicts, lists, numpy/scipy arrays): resources, rules, TF-IDF vocabulary, IDF weights, document matrix, build time, scikit-learn version, and SHA-256 hashes of the catalogue and rules files. No custom classes are pickled, so moving or renaming code cannot break loading.
- **Verification at load:** the app checks the file structure, internal consistency, and that both JSON hashes still match. A missing, corrupt, out-of-date or edited-after-build model is **rejected** (never silently used); `GET /` then returns 503 with the rebuild command.
- **Optional subcommands:** `... recommender.py build` (build only; accepts `--catalogue`, `--rules`, `--output`) and `... recommender.py check` (verify only).
- **Build self-check:** the build refuses to save if its own query maths differs from scikit-learn's `TfidfVectorizer` on sample texts.
- **Security:** only load `.pkl` files you built yourself. Unpickling an untrusted file can execute code.

## 7. Datasets

| File | Verified shape | Source / population | Used for |
|---|---|---|---|
| `mental_health2425v8in.csv` | 579 x 118 **[Verified]**, 0 duplicates | Braghieri, Levy & Makarin (2022), doi:10.3886/E175582V1. US college students (guidebook). Online survey, so correlations only | Provisional primary: which survey items the router's questions are adapted from, plus rule-coverage statistics |
| `Data_cleaned.csv` | 300 x 31 **[Verified]**, 0 duplicates, 0 missing | Matches Mendeley Data "Academic Stress, Sleep Quality, and Lifestyle Factors Among University Students", doi:10.17632/srd3wmjd4r. **Bangladesh undergraduates, not US.** No codebook | Profiled only |
| `StressLevelDataset.csv` | 1,100 x 21 **[Verified]**, 0 duplicates, 0 missing | Kaggle "Student Stress Factors". Population not confirmed by a primary source. Classes almost exactly balanced (373/358/369), suggesting curated or synthetic data. No codebook | Profiled only |

The three datasets are **not merged**: different populations, instruments and scales, and similar column names do not mean the same thing.

**Features used from the primary dataset** (meanings from `codebook.docx`):

| Router input | Dataset column | Meaning |
|---|---|---|
| `sleep_difficulty` | `phq9_3` / `phq9_3NUM` | Trouble falling/staying asleep, or sleeping too much (last 2 weeks) |
| `worry_control` | `gad7_2` / `gad7_2NUM` | Not being able to stop or control worrying |
| `difficulty_relaxing` | `gad7_4` / `gad7_4NUM` | Trouble relaxing |
| `academic_overwhelm` | `acha_12months_times_2` | Felt overwhelmed by all you had to do (**different scale**: counts over 12 months; the router's 4-level question is only an adaptation) |

Deliberately excluded: sex, race, state, birth year, international/full-time status, diagnosis and treatment history, composite severity scores, and the self-harm items (PHQ-9 item 9, ACHA suicide items).

**Documentation problems found [Verified]:** the guidebook says PHQ-9/GAD-7 are coded 1-4 but the data are 0-3 (item sums equal `phq9_COMP` in 100% of rows); the codebook has typos for PHQ-9 items 7 and 8; codebook Yes/No counts for `fulltime`, `acha_services_1` and `acha_services_2` are swapped relative to the data (`acha_depression` and `acha_services_3` differ by 1); one row of `acha_12months_any_comp` has 28 of 29 conditions (kept, flagged, unused); `acha_services_*` blanks mean "not applicable", not "No".

**Rule coverage (descriptive, not validation):** "more than half the days" or higher occurs in 40.8% (sleep), 36.1% (relaxing) and 35.2% (worry) of the 579 rows, so the frequency rules are broad rather than selective.

**Preprocessing:** `data/Proactive-Mental-Health-Resource-Router-dataset-preprocessing.py` reads the primary CSV, validates columns, text/number agreement and codebook counts, keeps 9 columns (`respondent_row_id` is a derived row number; `acha_12months_times_2_ordinal` is a derived 0-6 order), writes the cleaned CSV and a text report, and creates no labels. It also creates the catalogue and rules JSON files **only if they are missing** (`--overwrite-resource-files` replaces them and keeps a `.bak`; `--resource-files-only` skips the survey cleaning). Those JSON files are the source of truth once created: edit them in `data/`, not the copy inside the script. `--profile-all` also profiles the two other datasets without merging. The cleaned CSV is **not needed at runtime**.

## 8. Resource catalogue **[Pending manual click-through]**

11 resources, each with source organisation, URL, eligibility notes and verification date: NHS Every Mind Matters (2), NIMH (2), WHO (1), Government of India DGHS / Tele-MANAS (1), University of Sydney, Deakin, James Cook and Jefferson study-skills pages (4), Find A Helpline (1). Each URL appeared as a result source in a web search on 2026-10-28 with matching content, but **none was click-tested in a browser**. The Tele-MANAS official site could not be fetched, so the Ministry's DGHS page (which states the 14416 number) is used. No campus service is claimed for any specific university; university pages are public guidance only.

The catalogue is small and uneven (only one sleep-specific resource) and needs expansion by a domain reviewer. To add a resource, append it to the catalogue JSON, re-run the recommender command above, then restart the app.

**Safety:** every response carries a static notice pointing to the Find A Helpline directory. It is not a classifier and does not read the student's text for risk. If crisis disclosures are in scope, a separate, professionally reviewed safeguarding workflow is required.

## 9. Testing the model (actual run)

```bash
python model/Proactive-Mental-Health-Resource-Router-test.py     # works from any folder; no app.py or FastAPI needed
```

The test file **loads the saved `.pkl` only** (`ResourceRouter.load`), the same way the API will later. It does not import `app.py`. Result: **21/21 passed, 0 failures, 0 errors**. For each case it prints the input, expected behaviour, observed result and PASS/FAIL. Edge-case tests that need a different catalogue (duplicates, missing resources, bad files, stale pickle) build throw-away models in a temporary folder and never touch the real `.pkl`.

| # | Test | Covers |
|---|---|---|
| 01 | normal_input | normal student input |
| 02 | high_academic_workload | academic workload |
| 03 | sleep_difficulties | sleep difficulties |
| 04 | stress_management_request | stress-management request |
| 05 | professional_support_and_regional_eligibility | professional support; India-only service gated by region |
| 06 | missing_required_input | missing input |
| 07 | invalid_values | invalid values, unknown field, wrong types, too-long text |
| 08 | empty_or_ambiguous_input | ambiguous input, fallback, clarifying question |
| 09 | no_sufficiently_relevant_resource | no strong match; no general resources available |
| 10 | duplicates_removed | duplicate id and duplicate URL |
| 11 | catalogue_and_rules_build_failures | missing file, bad JSON, missing field, non-https URL, missing rules |
| 12 | catalogue_is_consistent | every need maps to a resource |
| 13 | output_has_required_fields_and_never_claims_risk | disclaimer, safety notice, score range |
| 14 | pickle_matches_catalogue_and_rules | saved model vs JSON files (ids and hashes) |
| 15 | pickle_gives_same_answers_as_fresh_build | saved model is not stale relative to the code |
| 16 | stale_missing_and_corrupt_pickle_are_rejected | model safety checks |
| 17 | text_ranking_sanity_checks | hand-written sentences (report only, see below) |
| 20 | no_support_indicated_when_all_answers_are_not_at_all | the "no help needed" outcome |
| 21 | no_support_outcome_is_not_triggered_by_other_signals | partial answers, free text, needs or a professional-support request do not trigger it |
| 18 | file_size_and_load_time | performance |
| 19 | recommendation_latency_and_throughput | performance |

**Text-ranking sanity checks (test 17).** 12 hand-written sentences with no needs ticked, so only the TF-IDF part decides. Observed: **hit@1 = 11/12, hit@3 = 11/12**. The one miss was "my exams are overwhelming me", which returned a stress resource (RES-003) instead of an academic one, because "exams" appears in no catalogue text. **This is not an accuracy estimate:** the expectations are my own, the set is tiny, and the catalogue has 11 resources. There are no ground-truth labels, so real accuracy cannot be measured yet. The test reports the hit rate; it does not assert one.

**API tests:** the FastAPI endpoint tests (home, `/recommend`, 422/503 responses) were removed from this file. They belong to a separate API test once `app.py` is in place.

## 10. Observed model performance (this sandbox only: 1 CPU, Python 3.12, single thread)

| Measure | Result |
|---|---|
| Saved model file size | 23.4 KB |
| Load time (includes SHA-256 check of both JSON files), 20 loads | median 2.38 ms, max 4.84 ms |
| Peak Python-tracked memory while loading | 0.12 MB |

| 1,000 calls of `recommend()` after 50 warm-up | median | p95 | p99 | max | calls/second |
|---|---|---|---|---|---|
| rules only (2 needs, 1 frequency answer, region) | 0.22 ms | 0.30 ms | 1.20 ms | 5.44 ms | ~4,100 |
| long free text (480 characters) | 0.68 ms | 1.21 ms | 1.30 ms | 1.82 ms | ~1,300 |
| fallback (`"hello"`) | 0.07 ms | 0.12 ms | 0.17 ms | 0.23 ms | ~13,300 |

Numbers vary between runs and machines (for example the load median was 0.44 ms in another run). They come from a tiny 11-resource catalogue and one thread, so they are **not** scalability figures. A larger catalogue, concurrent users and the HTTP layer will add time; load testing is still needed before production.

## 11. Limitations and future work
- Rules, weights and thresholds are provisional and unvalidated. They need review by counselling staff and a user study. No effectiveness or accuracy is claimed.
- Catalogue URLs need manual click-testing; the catalogue needs more verified, region-specific and campus-specific resources with evidence of availability.
- Free text is English bag-of-words with no negation or synonym handling.
- The datasets only shaped question wording and coverage statistics. A real evaluation needs consented student-resource interaction data (what was opened and found helpful).
- A separate stress-classification experiment on `StressLevelDataset.csv` was **not** built: no codebook, unverified origin, and it must never drive resource decisions or diagnoses.
- Accessibility, other languages and a front end are not addressed.

## 12. References (checked via web search on 2026-10-28)
- Braghieri, L., Levy, R., & Makarin, A. (2022). Data and Code for: Social Media and Mental Health. https://doi.org/10.3886/E175582V1
- Academic Stress, Sleep Quality, and Lifestyle Factors Among University Students: A Cross-Sectional Dataset. Mendeley Data. https://doi.org/10.17632/srd3wmjd4r.1
- "Student Stress Factors" (StressLevelDataset), Kaggle, as listed at https://baselight.app/u/kaggle/dataset/rxnach_student_stress_factors_a_comprehensive_analysis
- Catalogue sources: see `data/Proactive-Mental-Health-Resource-Router-resource-catalogue.json`.

## 13. Error log

| # | Observed | Cause | Resolution |
|---|---|---|---|
| 1 | No project directory to inspect | Environment held only the 5 uploaded files | Created a new project and said so |
| 2 | Guidebook/codebook disagree with the data | Documentation errors | Verified against composite scores; recorded in the report; affected columns not used |
| 3 | Label-column scan flagged `awareness_of_recommended_sleep` | Keyword "recommend" matched a yes/no knowledge question | Narrowed keywords; scan is name-based and was also reviewed by hand |
| 4 | Report printed `np.int64(0)` | Numpy types in a set | Converted to `int` |
| 5 | Pydantic model defined `model_config` twice | Editing slip | Removed the duplicate |
| 6 | `web_fetch` refused `telemanas.mohfw.gov.in` | URL had not appeared in a fetched result | Used the DGHS page that states the 14416 number |
| 7 | `ss`/`netstat` not installed in the sandbox | Minimal environment | The port check uses a Python socket instead |
| 8 | `Connection refused` while measuring latency | Background server did not outlive the earlier tool call | Started the server, measured and stopped it in one command |
| 9 | Starlette deprecation warning about `httpx` in `TestClient` | Newer Starlette prefers `httpx2` | Observed only; tests pass; revisit when upgrading |
| 10 | A recommender file with hyphens in its name cannot be imported normally | Python identifiers cannot contain `-` | Load it by path with `importlib`; the `.pkl` holds plain data so no class path is pickled |
| 11 | `uv sync` failed: "failed to symlink ... Function not implemented (os error 38)" | The sandbox's output mount does not support symlinks, so `.venv` could not be created there | Sandbox-only: used `UV_PROJECT_ENVIRONMENT=/tmp/...` for the runs. Plain `uv sync` is expected to work on a normal machine but was not tried there |
