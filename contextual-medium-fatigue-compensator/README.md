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

## Model features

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

The simulated fatigue label is sampled from a latent probability influenced by student-specific susceptibility, course difficulty and type, current format, time of day, same-format streak, relative session duration, prior behavior proxy, and random variation. The recommender target uses simulated medium suitability, learner preference, subject and course context, and random variation; when the fatigue label is positive, the generator penalizes the current format. These rules create learnable targets, but they do not validate the concepts against observed reports of fatigue or real outcomes after switching formats.

The recommender distribution in the checked-in dataset is imbalanced: `interactive` is the largest class at 38.3%, while `audio` is 13.3%. Macro-F1 is therefore reported alongside accuracy to show performance across all four formats.

## Model selection and validation

### Fatigue detection

The training script fits a Logistic Regression baseline and a CatBoost binary classifier. CatBoost was used for the main fatigue model because it can work with mixed numeric and categorical tabular inputs, represent nonlinear relationships, and learn interactions between session behavior and context. Categorical values are passed to CatBoost natively. Logistic Regression uses one-hot encoding and standardization as a reference baseline.

The CatBoost decision threshold is selected on the validation set by searching for the threshold with the highest F1 score. The checked-in model uses a threshold of **0.22**. This is an operating point for the synthetic validation data; it is not a universal definition of fatigue.

| Validation metric | Logistic Regression baseline | CatBoost fatigue model |
|---|---:|---:|
| ROC-AUC | 0.681 | 0.679 |
| PR-AUC | 0.373 | 0.372 |
| Accuracy | 0.702 | 0.669 |
| Precision | 0.354 | 0.329 |
| Recall | 0.523 | 0.563 |
| F1 | 0.422 | 0.415 |

The saved results show a tradeoff: CatBoost finds more simulated fatigue cases (higher recall), while Logistic Regression has slightly higher validation F1, precision, accuracy, and ranking scores. The implementation still saves CatBoost as the production fatigue model; it does not claim that CatBoost wins every validation measure.

### Medium recommendation

A separate CatBoost multiclass classifier predicts the simulated `recommended_medium` target. On the validation split, the saved bundle reports **47.0% accuracy** and **0.428 macro-F1**. The model ranks the four formats using its predicted class probabilities. When fatigue risk is above threshold, the API selects the highest-scoring class other than the current format; otherwise it keeps the current format.

### Data split

Students are assigned to disjoint training, validation, and test groups (70% / 15% / 15%). The validation group is used to tune the fatigue threshold and monitor early stopping. The separate test script evaluates the held-out test students and checks that student IDs do not overlap with training IDs. The checked-in model bundle records 1,050 training students and 225 test students; validation students are a separate group.

The displayed metrics are validation metrics saved in the model bundle. Run the test script for held-out test metrics. Neither result measures real-world validity because the labels and behavior are simulated.

## API

The project exposes a FastAPI service on **port 9108**. It loads the saved model bundle once at startup.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Service status, model threshold, request format, and example input/output. |
| `GET` | `/predict` | Request schema and example for the prediction endpoint. |
| `POST` | `/predict` | Predict fatigue risk and, if above threshold, suggest an alternative format. |
| `GET` | `/health` | Report whether the model is loaded. |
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

`is_first_session` and `quiz_available` are added by the API. For a first session (`previous_medium: "none"`), the API sets neutral history defaults. The response currently returns `current_medium`, `medium_change_required`, and `suggested_medium` when a switch is indicated. It does not return the fatigue probability or the recommender's full score vector, even though those values are computed internally.

Run and check the service:

```bash
uv sync
uv run python app.py
curl http://localhost:9108/health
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
- The design notes reference Caliper, xAPI, CAST UDL, and cognitive-load research as schema and conceptual context. The generated files are synthetic and are not sourced from those systems.

## License

No license is specified yet. Add a license before distributing the project.
