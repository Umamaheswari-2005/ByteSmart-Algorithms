# Contextual Medium Fatigue Compensator

The Contextual Medium Fatigue Compensator is a prototype for identifying session patterns associated with possible fatigue and, when the predicted risk is high enough, suggesting a different content format for the same learning material. Supported formats are video, text, audio, and interactive activities.

For example, after a session with low active time, frequent pauses, and low completion, the model may estimate elevated fatigue risk. If that estimate meets the configured threshold, a second model ranks the available formats and the service suggests the highest-scoring alternative to the current format.

> **Prototype scope:** The models and labels are trained on synthetic data. The generated fatigue label is a simulated target, not a clinically validated or directly observed measure of learner fatigue. The generated recommended format is also a simulation target, not evidence that changing formats will causally improve learning or engagement.

## How it works

1. Generate synthetic learner, course, and chronological session records.
2. Derive session-history features using earlier sessions only, and create simulated fatigue and format-recommendation labels.
3. Split data by student into training, validation, and test groups.
4. Train a binary fatigue classifier and a four-class medium recommender.
5. At inference, build the 25 model inputs from a session request. If fatigue probability reaches the saved validation threshold, suggest the best-scoring alternative format; otherwise, recommend continuing with the current format.

```mermaid
flowchart LR
    A[Student, course, session context] --> B[History features and validation]
    B --> C[CatBoost fatigue classifier]
    B --> D[CatBoost medium recommender]
    C --> E{Risk reaches threshold?}
    D --> F[Rank video, text, audio, interactive]
    E -->|No| G[Continue current format]
    E -->|Yes| H[Suggest highest-ranked alternative]
```

The service performs inference after it receives the session data. It does not itself collect playback events, monitor a live session, or switch a learner's content automatically.

The input timing is end of a completed learning segment. Current-segment telemetry is only usable after that segment and must not be described as an early warning during it. The existing request still accepts caller-supplied history aggregates; it is a development interface, not an authoritative institutional history service.

## Model features

Each model input is supplied by the request in development. Intended sources are
course metadata, learner preferences, completed-segment events, quiz results, and
authorized prior-session history. Session duration, activity, completion, and
quiz values are only available after the relevant segment or quiz completes.
`is_first_session` and `quiz_available` are derived by the API; other historical
aggregates are caller supplied. Numeric fields use seconds, counts, percentages,
or unit-interval scores as indicated below. The shared feature contract enforces
column order, categories, numeric bounds, and finite values. It does not verify
institutional source, collection timestamp, or caller provenance. No authoritative
identity/history provider is connected, so these request values are not production
evidence. Omitted quiz values use per-medium training medians; development history
defaults are not verified neutral values.

The trained models use **25 features**: seven categorical, 16 observed numeric values, and two derived flags. Identifier fields are kept for joining and student-level splits, but are not model predictors. The fatigue target, recommender target, and intermediate behavior proxy are also excluded from model inputs.

### Learner and course context

| Feature | Type | Meaning |
|---|---|---|
| `student_medium_preference` | Category | Learner's preferred format: `video`, `text`, `audio`, or `interactive`. Preference is a context signal, not proof that a format improves outcomes. |
| `subject_area` | Category | Subject: `mathematics`, `science`, `english`, or `computer_science`. |
| `content_difficulty` | Category | Expected difficulty: `easy`, `medium`, or `hard`. Difficulty may affect behavior but is not itself fatigue. |
| `course_type` | Category | Course activity style: `theory`, `practical`, or `mixed`. |
| `estimated_learning_minutes` | Number | Estimated duration needed for the course material. |
| `content_unit_count` | Number | Number of sections or units available in the course. |

### Current session and format

| Feature | Type | Meaning |
|---|---|---|
| `current_medium` | Category | Format used in the current session. |
| `previous_medium` | Category | Format used in the preceding session, or `none` for a learner's first session. |
| `local_time_of_day` | Category | Local session period: `morning`, `afternoon`, `evening`, or `night`. |
| `session_duration_seconds` | Number | Total elapsed session duration. |
| `active_time_seconds` | Number | Estimated active learning time; must not exceed session duration. |
| `pause_count` | Number | Number of pauses during the session. |
| `seek_count` | Number | Number of navigation events such as seeking or skipping. |
| `playback_speed_changes` | Number | Number of playback speed changes; use zero for formats without playback speed. |
| `content_completion_rate` | Number | Percentage of content units completed, from 0 to 100. |
| `interaction_count` | Number | Recorded learner actions such as clicks, answers, or submissions. |

### Performance and recent history

| Feature | Type | Meaning |
|---|---|---|
| `recent_quiz_accuracy` | Number or null | Percentage of recent quiz answers that were correct, from 0 to 100. Null when no quiz was available. |
| `response_time_seconds` | Number or null | Average answer response time in seconds; supplied together with quiz accuracy, or both fields are null. |
| `previous_session_engagement` | Number | Engagement score from the previous session, from 0 to 1. |
| `previous_same_medium_engagement` | Number | Historical engagement with the current format, from 0 to 1. |
| `previous_medium_switches` | Number | Number of earlier transitions between formats. |
| `previous_fatigue_rate` | Number | Mean of the learner's recent observable behavior-fatigue proxies, from 0 to 1; based on prior sessions, not prior target labels. |
| `same_medium_streak` | Number | Consecutive sessions using the current format. |
| `is_first_session` | Derived flag | Set to 1 when no previous format exists; otherwise 0. The API derives it from `previous_medium`. |
| `quiz_available` | Derived flag | Set to 1 when quiz data is supplied; otherwise 0. The API derives it before filling missing quiz fields. |

Session behavior can reflect fatigue, but may also reflect deliberate breaks, accessibility needs, content complexity, background playback, or tracking limitations. These features should be interpreted together and checked against learner feedback.

### Engineered session measures

The generator calculates several values from event-level information:

- `content_completion_rate = completed_content_units / total_content_units × 100`
- `recent_quiz_accuracy = correct_answers / answered_questions × 100`
- `response_time_seconds` summarizes time from question presentation to answer submission.
- `local_time_of_day` is derived from the session timestamp in a time category.
- `previous_medium_switches`, engagement history, fatigue-proxy history, and `same_medium_streak` are calculated in timestamp order from preceding sessions.

The fatigue model uses current-session measurements and historical context. The input `behaviour_fatigue_proxy` is not a direct model feature; the generator uses it to form a historical feature and for simulation/audit purposes.

## Targets and synthetic label design

The project trains two distinct targets:

| Target | Task | Meaning |
|---|---|---|
| `medium_fatigue_label` | Binary classification | `1` indicates the generator simulated fatigue for the session; `0` indicates it did not. |
| `recommended_medium` | Four-class classification | Simulated preferred alternative among `video`, `text`, `audio`, and `interactive`. |

The generator starts a fatigue logit at -2.15, then adds: 1.15 × hidden learner susceptibility; 0.60 × (difficulty index − 0.5); a time effect (night +0.45, evening +0.12, afternoon 0, morning −0.22); +0.30 when current medium differs from preference; +0.10 × same-medium streak capped at 6; +0.35 × clipped relative duration; +0.65 × (mean of up to five prior behavior proxies − 0.25); configured medium and course-type shifts; and Gaussian noise with standard deviation 0.65. A sigmoid gives a probability, then a Bernoulli draw creates `medium_fatigue_label`. Current-session duration, activity, pauses, seeks, completion, interactions, quiz accuracy, and response time are also simulated as functions of the same latent probability plus noise. These fields become available after a completed segment under the current API timing contract.

For each medium, the synthetic recommendation score is hidden learner-medium suitability +0.35 when it matches preference + a fixed subject adjustment + a fixed course-type adjustment + Gaussian noise (standard deviation 0.12). If the synthetic fatigue label is positive, the current medium receives a −0.65 penalty. The maximum is emitted as `recommended_medium`. The generator does not check real availability, accessibility, objective equivalence, learner authorization, or learning outcomes.

For future institutional validation, define medium-specific fatigue as a learner-reported, medium-attributed experience over a predeclared segment window, recorded after the segment and independently of model output. Capture the report source, instrument/version, timestamp, current medium, context, missingness reason, and consent basis. Do not infer the label from inactivity or quiz scores alone. Have two trained reviewers independently adjudicate ambiguous cases; report agreement and disagreements, and preserve unresolved labels as indeterminate. This protocol needs institutional ethics/privacy review and an approved instrument before collection. Evaluate recommendations prospectively against a no-change or preference baseline using objective completion, comprehension/assessment, learner-reported usefulness, accessibility fit, completion/continuity, rejection, and unwanted switching. Observational correlations alone do not establish causal benefit.

The recommender distribution in the checked-in dataset is imbalanced: `interactive` is the largest class at 38.3%, while `audio` is 13.3%. Macro-F1 is therefore reported alongside accuracy to show performance across all four formats.

## Model selection and validation

### Fatigue detection

The training script compares Logistic Regression, a constrained Decision Tree, a constrained Random Forest, and CatBoost on the same learner-level training and validation partitions. The synthetic-development candidate is chosen by validation F1, ROC-AUC as a tie-breaker, and Logistic Regression as the final simplicity tie-breaker. This simulator-only comparison is not model selection for institutional deployment. Categorical values are native inputs for CatBoost and one-hot encoded for the baselines.

The CatBoost decision threshold is selected on the validation set by searching for the threshold with the highest F1 score. The checked-in model uses a threshold of **0.22**. This is an operating point for the synthetic validation data; it is not a universal definition of fatigue.

| Validation metric | Logistic Regression baseline | CatBoost fatigue model |
|---|---:|---:|
| ROC-AUC | 0.681 | 0.679 |
| PR-AUC | 0.373 | 0.372 |
| Accuracy | 0.702 | 0.669 |
| Precision | 0.354 | 0.329 |
| Recall | 0.523 | 0.563 |
| F1 | 0.422 | 0.415 |

The table above records historical metrics from the previously checked-in CatBoost artifact. The revised training command generates a new candidate after comparing all four models. Its generated manifest records model/data digests and is explicitly unsigned. No synthetic candidate is production approved.

### Medium recommendation

A separate CatBoost multiclass classifier predicts the simulated `recommended_medium` target. On the validation split, the saved bundle reports **47.0% accuracy** and **0.428 macro-F1**. The model ranks the four formats using its predicted class probabilities. When fatigue risk is above threshold, the API selects the highest-scoring class other than the current format; otherwise it keeps the current format.

### Data split

Students are assigned to disjoint training, validation, and test groups (70% / 15% / 15%). The validation group is used to tune the synthetic fatigue threshold and monitor early stopping. The test script checks that learner IDs do not overlap across all three groups. It reports Brier score, documented 10-bin equal-width ECE, reliability bins, learner-cluster bootstrap intervals, and current-medium/preference recommendation baselines. All remain synthetic-only.

The displayed metrics are validation metrics saved in the model bundle. Run the test script for held-out test metrics. Neither result measures real-world validity because the labels and behavior are simulated.

## API

The project exposes a FastAPI service on **port 9108**. It loads the saved model bundle once at startup.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Service status, model threshold, request format, and example input/output. |
| `GET` | `/predict` | Request schema and example for the prediction endpoint. |
| `POST` | `/predict` | Request-driven fatigue estimate, recommendation or structured abstention; never performs a content switch. |
| `GET` | `/health` | Compatibility health summary. |
| `GET` | `/live` | Process liveness. |
| `GET` | `/ready` | Readiness; returns 503 until the model bundle passes startup checks. |
| `GET` | `/docs` | Interactive FastAPI documentation. |

### Request fields

The request requires the learner/course/session context in the example below. The API also accepts defaults for historical context, `previous_medium`, `playback_speed_changes`, and `target`-independent history values. It validates supported categories and numeric ranges. `recent_quiz_accuracy` and `response_time_seconds` must either both be provided or both be null. When both are null, the API fills them using training-set median values for the current medium and sets `quiz_available` to 0.

```json
{
  "student_medium_preference": "interactive",
  "subject_area": "computer_science",
  "content_difficulty": "hard",
  "course_type": "theory",
  "estimated_learning_minutes": 90,
  "content_unit_count": 12,
  "current_medium": "video",
  "previous_medium": "video",
  "local_time_of_day": "night",
  "session_duration_seconds": 2100,
  "active_time_seconds": 1150,
  "pause_count": 14,
  "seek_count": 9,
  "playback_speed_changes": 2,
  "content_completion_rate": 41.67,
  "interaction_count": 17,
  "recent_quiz_accuracy": 48.0,
  "response_time_seconds": 26.5,
  "previous_session_engagement": 0.52,
  "previous_same_medium_engagement": 0.55,
  "previous_medium_switches": 3,
  "previous_fatigue_rate": 0.4,
  "same_medium_streak": 4
}
```

`is_first_session` and `quiz_available` are added by the API. For a first session (`previous_medium: "none"`), the API sets neutral history defaults. The response returns a fatigue score, explicit decision and recommendation status, reason code, score vector, model version, and `automatic_switch_performed: false`. A suggested format is returned only when the request confirms that it is available, accessibility supported, and equivalent for the same objective. Otherwise the API abstains. A learner override must name an available format. These request fields are caller declarations, not independently verified content-platform facts.

The optional development fields `available_media`, `objective_equivalent_media`, and `accessibility_supported_media` are caller declarations. They are not accepted as production evidence. Production requests fail closed until identity, authoritative history, and content provider implementations are supplied by the deployment environment. Those provider contracts and validators are in `integrations.py`.

In `CMFC_ENV=production`, `POST /predict` requires `X-API-Key` matching `CMFC_API_KEY`, then fails closed while identity/history/content providers or a verified signed release are missing. A shared service key does not establish learner identity, institution authorization, rotation/revocation, or tenant isolation. Production readiness is intentionally impossible with the current repository configuration.

Local configuration: `CMFC_PORT` defaults to `9108`; `CMFC_MAX_REQUEST_BYTES` defaults to `65536` and is restricted to 1–1,048,576 bytes; `CMFC_ENV` defaults to `development`. Production also requires `CMFC_API_KEY`, but configuring that key alone is insufficient because the identity/history/content providers and signature verifier are not connected. Store the key in the deployment secret manager; never commit it.

The development pickle is deserialized only after its SHA-256 matches the digest pinned in `app.py` and the evaluation script, and its unsigned manifest agrees on digest, schema, threshold, and version. A source-pinned SHA-256 is not a digital signature. Production startup refuses to deserialize until a real signature verifier and trusted public key are configured. Retrained artifacts require a reviewed digest update in both scripts; that manual pin is not the production release process.

Run local development and check the service:

```bash
uv sync
uv run python app.py
curl http://localhost:9108/health
curl http://localhost:9108/live
curl http://localhost:9108/ready
```

FastAPI's interactive documentation is at `http://localhost:9108/docs`.

## Generate data, train, and test

The checked-in generator defaults to 1,500 students, 60 courses, 180 simulated days, and seed 42. The checked-in main dataset contains 39,012 sessions from 1,500 students. From the project root:

```bash
# Generate main and component CSV files under data/
uv run python data/contextual-medium-fatigue-compensator-synthetic-dataset-generator.py

# Train the fatigue classifier and format recommender
uv run python model/contextual-medium-fatigue-compensator-train.py

# Evaluate on the held-out student group
uv run python model/contextual-medium-fatigue-compensator-test.py
```

The generator supports `--students`, `--courses`, `--days`, `--start-date`, and `--seed` options. If you regenerate the data with different settings, retrain the model before using the API. The model is serialized with Python `pickle`; load only model files you trust.

## Project files

```text
.
├── app.py
├── pyproject.toml
├── uv.lock
├── data/
│   ├── contextual-medium-fatigue-compensator-synthetic-dataset-generator.py
│   ├── contextual-medium-fatigue-compensator-synthetic-dataset.csv
│   ├── students-synthetic.csv
│   ├── courses-synthetic.csv
│   └── sessions-synthetic.csv
└── model/
    ├── contextual-medium-fatigue-compensator-train.py
    ├── contextual-medium-fatigue-compensator-test.py
    └── contextual-medium-fatigue-compensator-model.pkl
```

## Responsible use and limitations

- Fatigue and recommendation labels are generated from programmed assumptions, not observations or a validated fatigue instrument.
- A high pause count, low completion, slower response, or low active time can have many explanations besides fatigue. Provide a way for learners to correct or dismiss a recommendation.
- The recommender learns a synthetic utility rule. Its predictions do not establish that switching formats improves learning.
- A model score or threshold should not be used to penalize learners or make high-stakes decisions.
- Before real deployment, validate labels with learner feedback and appropriate research, test calibration and per-format/per-group performance on authorized data, and assess whether format changes improve learning outcomes.
- The repository has no independent fatigue labels, prospective recommendation outcomes, approved consent process, authoritative learner-history provider, content availability/accessibility service, tenant identity provider, signed model releases, or operational alerting. These are production blockers; synthetic results cannot close them.
- The request-driven API returns a recommendation only. It does not switch content, and it cannot verify caller claims about availability, accessibility, or objective equivalence.
- Threshold selection, calibration metrics, confidence intervals, and baseline comparisons use synthetic data only. No approved threshold, independent calibration/subgroup/baseline evidence, or real-world performance estimate is available.

## Privacy, governance, and operations

The request schema contains medium preference, course context, segment interaction measures, quiz performance/response time, and caller-supplied history aggregates. The checked-in CSVs contain simulated learner/session identifiers and simulated values only. The service does not persist requests or learner-level audit data; it also has no deletion or retention service. Do not send real learner data until the institution establishes a lawful basis/consent process, data minimization and retention/deletion rules, access controls, TLS, and audit ownership. Local HTTP is not an encrypted production transport.

The application has no operational metrics exporter, alert destination, drift detector, dependency vulnerability scan, rate limiter, tenant store, or incident owner. Candidate measures include availability, latency, error rate, model-load failures, provider availability, abstentions, recommendation frequency, authentication failures, and resource use. Targets and alert routing require approval by the deploying organization.

Rollback and recovery are not implemented or tested. A production release needs signed artifacts, retained previous approved releases, compatibility checks, configuration restoration, health verification, and an organization-owned rollback runbook before deployment.

## Verification

Run deterministic software checks without loading the checked-in pickle:

```bash
uv run python -m unittest discover -s . -p 'test_*.py' -v
```

The model evaluation script loads the artifact only after checking its pinned hash. Its metrics remain `SYNTHETIC_SIMULATION_ONLY — NOT REAL-WORLD VALIDATION`, not evidence of real fatigue detection or educational benefit. Production deployment and rollback commands are not claimed as validated because identity, governance, tenant isolation, release signing, content integrations, monitoring, and independent validation remain unresolved. A local restart is not a production rollback procedure.
- The design notes reference Caliper, xAPI, CAST UDL, and cognitive-load research as schema and conceptual context. The generated files are synthetic and are not sourced from those systems.

The test command runs after `uv sync`; the repository's local virtual environment
and generated Python bytecode caches are not checked in. No production deployment,
rollback, or recovery run has been completed.

## License

No license is specified yet. Add a license before distributing the project.
