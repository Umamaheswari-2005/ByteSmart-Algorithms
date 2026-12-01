# Dynamic Intention Alignment Mapping (DIAM)

DIAM is a learner-modeling prototype that estimates whether a student's current academic pathway will remain aligned with their educational goal in the next term. It is designed to help advisors identify cases that may need monitoring, a plan review, or a pathway adjustment after a learner changes goals.

For example, when a learner changes their goal from an IT certificate to a bachelor's degree, DIAM considers whether current courses count toward the new program, how many credits carry over, the learner's academic pace, and whether the academic plan has been updated.

## What the model predicts

The model predicts `next_term_alignment_status`, a three-class label:

| Prediction | Interpretation | Suggested follow-up |
|---|---|---|
| `Aligned` | The current pathway is expected to support progress toward the current goal next term. | Monitor progress. |
| `At Risk` | Some indicators suggest that the pathway may not support the goal without attention. | Review the course plan with the learner. |
| `Misaligned` | The current pathway is unlikely to support the learner's current goal. | Consider advising and re-planning. |

The predictor uses information available for a student-term to estimate the following term's alignment. It is a decision-support signal, not an automated advising decision. The implementation does not infer goals from free-text or perform live NLP; intention changes are represented as structured fields in the data.

## Workflow

1. Generate linked synthetic learner, program, course, enrollment, academic-progress, and advising records.
2. Process the records into student-term features, including course-to-program fit, credit carry-over, pace, and current alignment.
3. Train and compare classification pipelines using student-grouped splits and cross-validation.
4. Save the selected model bundle and evaluation artifacts.
5. Serve predictions through a FastAPI application. Each prediction includes class probabilities, a suggested advisor action, and data-quality notes.

```mermaid
flowchart LR
    A[Synthetic student and program records] --> B[Student-term feature processing]
    B --> C[Student-wise training and model comparison]
    C --> D[Selected model bundle]
    E[Current student-term features] --> F[FastAPI]
    D --> F
    F --> G[Next-term alignment class and probabilities]
    G --> H[Advisor review]
```

## Model inputs and feature explanations

The checked-in model expects **55 input features**: 44 numeric and 11 categorical. `student_id` is used for grouping and reporting, not as a predictor. The model bundle and `GET /features` endpoint are the source of truth for accepted values, numeric ranges seen during training, and a complete example input. Inputs omitted from a request are filled by the inference pipeline; supplied invalid values are reported.

### Learner, program, and term context

| Feature | Meaning |
|---|---|
| `term_index` | Position of the term in the modeled academic timeline. |
| `intended_program` | Current program goal, such as `BS-CS` or `CERT-IT`. |
| `degree_level` | Current program level: Certificate, Associate, or Bachelor. |
| `major_area` | Broad academic field, such as Computer Science, Data Science, IT, or Business. |
| `first_time_student` | Indicates whether the learner entered as a first-time student. |
| `transfer_student` | Indicates whether the learner transferred from another institution. |
| `prior_credits_accepted` | Credits accepted from prior education. |
| `institution_type` | Institution category, such as public two-year or four-year. |
| `enrollment_status` | Current status, such as Full-Time, Part-Time, or Stop-Out. |
| `registration_hold_flag` | Indicates whether a registration hold may prevent enrollment. |
| `class_level` | Current academic level: Freshman, Sophomore, Junior, or Senior. |
| `program_completion_flag` | Indicates whether the current program requirements are complete. |

### Academic progress and pace

| Feature | Meaning |
|---|---|
| `current_gpa` | Cumulative grade point average through the current term. |
| `term_gpa` | Grade point average earned in the current term. |
| `credits_attempted_term` | Credits attempted during the current term. |
| `credits_earned_term` | Credits successfully earned during the current term. |
| `cumulative_credits_attempted` | Total credits attempted to date. |
| `cumulative_credits_earned` | Total credits earned to date, including accepted prior credits. |
| `failed_courses_term` | Number of courses failed during the current term. |
| `withdrawn_courses_term` | Number of courses withdrawn from during the current term. |
| `remaining_program_credits` | Estimated credits still required for the current program. |
| `velocity_ratio` | Current credit completion pace relative to the expected pace. |
| `velocity_trend` | Change in learning pace compared with the preceding term. |
| `avg_velocity_2term` | Average pace over the two most recent terms. |
| `gpa_change_from_prior_term` | Change in term GPA compared with the preceding term. |
| `credits_earned_change` | Change in earned credits compared with the preceding term. |
| `credits_attempted_change` | Change in attempted credits compared with the preceding term. |

### Goal changes and intention history

| Feature | Meaning |
|---|---|
| `previous_intention` | Program goal held before the current goal. |
| `previous_degree_level` | Degree level associated with the previous goal. |
| `current_degree_level` | Degree level associated with the current goal. |
| `intention_transition_type` | Relationship between goals: Level Upgrade, Level Downgrade, or Lateral Change. |
| `major_area_changed` | Indicates whether the learner's academic field changed with the goal. |
| `intention_is_inferred` | Indicates whether the recorded intention was inferred rather than explicitly stated. |
| `intention_changed_this_term` | Indicates whether the goal changed during the current term. |
| `terms_since_intention_change` | Number of terms since the most recent goal change. |
| `intention_change_window` | Indicates a recent goal change within the configured time window. |

### Program fit and alignment

| Feature | Meaning |
|---|---|
| `credits_applicable_new_program` | Earned credits that count toward the current program goal. |
| `credits_applicable_old_program` | Earned credits that counted toward the previous program goal. |
| `credit_carryover_ratio` | Share of prior earned credits that apply to the current program. |
| `old_goal_course_match_ratio` | Share of current-term courses that fit the previous goal. |
| `goal_shift_course_gap` | Difference between course fit for the old and current goals. |
| `current_path_alignment_score` | Current-term diagnostic score for how well the path fits the current goal. |
| `current_path_alignment_status` | Current diagnostic category: Aligned, At Risk, or Misaligned. |
| `course_match_ratio` | Share of current-term courses that count toward the current goal. |
| `program_progress_ratio` | Share of the current program requirements already completed. |
| `major_core_credits_completed` | Completed credits in major or core requirements. |
| `general_ed_credits_completed` | Completed general education credits. |
| `elective_credits_completed` | Completed elective credits that count toward the program. |
| `gateway_completion_ratio` | Share of required gateway courses, such as math and English, completed. |

### Advising and plan behavior

| Feature | Meaning |
|---|---|
| `advising_visits_term` | Advising visits during the current term. |
| `recent_2term_advising_visits` | Advising visits across the two most recent terms. |
| `academic_plan_updates_term` | Academic-plan updates made during the current term. |
| `recent_2term_plan_updates` | Academic-plan updates across the two most recent terms. |
| `plan_updates_since_change` | Plan updates made since the latest intention change. |
| `program_change_requests_term` | Program or major change requests during the current term. |

The model-ready dataset uses current-term diagnostics to predict a **next-term** label. The processing pipeline excludes target columns and identifiers from the predictor inputs. The synthetic feature values and their relationships are assumptions encoded for this prototype, not verified student behavior.

## Model selection and evaluation

The training script compares three scikit-learn classifiers:

- **Logistic Regression** with class balancing and standardized numeric inputs.
- **Random Forest** with balanced subsampling and 300 trees.
- **Histogram-based Gradient Boosting** with class balancing and early stopping.

Records are split and cross-validated by student, so a student's terms do not appear in both training and evaluation folds. The selected model is the one with the highest mean **macro-F1** across five grouped cross-validation folds. Macro-F1 gives each of the three classes equal weight, which is useful when `At Risk` and `Misaligned` occur less often than `Aligned`.

The checked-in model bundle currently selects **Logistic Regression**. In the saved comparison, its grouped cross-validation macro-F1 is 0.4520 (±0.0082); Gradient Boosting is 0.4495 (±0.0084), and Random Forest is 0.4296 (±0.0122). On the held-out students, the selected model has macro-F1 0.4655, balanced accuracy 0.4728, and one-vs-rest ROC-AUC 0.6813. These values are for the current synthetic dataset split, not expected real-world performance. The notes describe an earlier experiment selecting Random Forest; the current serialized model and accompanying output files reflect the later Logistic Regression selection.

Evaluation files are in `outputs/`, including model comparison, classification report, confusion matrix, permutation importance, and test predictions. Re-running training may select a different model if the input data or software versions change.

## Repository structure

```text
.
├── app.py                                      # FastAPI prediction service (default port 9106)
├── data/
│   ├── dynamic-intention-alignment-mapping-synthetic_dataset.py
│   ├── dynamic-intention-alignment-mapping-data-processing.py
│   ├── diam_training_table.csv
│   ├── diam_student_term_features.csv
│   └── supporting synthetic source tables and reports
├── model/
│   ├── dynamic-intention-alignment-mapping-train.py
│   ├── dynamic-intention-alignment-mapping-test.py
│   └── dynamic-intention-alignment-mapping-model.pkl
├── outputs/                                    # Metrics, charts, reports, predictions
├── pyproject.toml
└── uv.lock
```

## Setup and run the API

Python 3.12 or later and `uv` are used by the project configuration. From this directory:

```bash
uv sync
uv run python app.py
```

The service listens on **port 9106** by default. Override it with `PORT`, for example:

```bash
PORT=8000 uv run python app.py
```

The API binds to `0.0.0.0`. The interactive OpenAPI documentation routes are disabled; use the endpoints below.

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service information, model status, endpoint descriptions, and an example request. |
| `GET` | `/health` | Model status, selected model name, target classes, training timestamp, and library versions. |
| `GET` | `/features` | Exact input columns, categories, numeric training ranges, and example inputs. |
| `POST` | `/predict` | Predict next-term alignment for one student-term or a batch. |

A prediction request may be a single JSON object, a list of objects, or an object containing a `students` list. Missing fields are imputed and noted in the response; invalid values return HTTP 422. Requests are limited to 1,000 rows by default (`MAX_ROWS`). See `GET /features` for a complete schema-conforming request.

```bash
curl http://localhost:9106/health
curl http://localhost:9106/features
```

Example batch request structure:

```json
{
  "students": [
    {
      "intended_program": "BS-CS",
      "degree_level": "Bachelor",
      "major_area": "CS",
      "current_gpa": 3.1,
      "term_gpa": 3.0,
      "current_path_alignment_status": "At Risk"
    }
  ]
}
```

The service will fill other model inputs using the fitted preprocessing pipeline and report those omissions as data-quality notes. This abbreviated example shows the accepted request shape; use `/features` for the model's full 55-field schema and training ranges.

A successful response contains one result per input row, including a predicted class, probabilities for all classes, an advisor action, and data-quality notes. The API is intended to support human review and does not automatically contact students or alter academic plans.

## Generate data, train, and evaluate

The repository includes the generated CSVs and trained model. To reproduce the pipeline, from the project directory run:

```bash
# Generate the linked synthetic source tables (default: 2,000 students; seed 42)
uv run python data/dynamic-intention-alignment-mapping-synthetic_dataset.py

# Create student-term feature and training tables
uv run python data/dynamic-intention-alignment-mapping-data-processing.py

# Compare models and save the selected model and evaluation outputs
uv run python model/dynamic-intention-alignment-mapping-train.py

# Evaluate the saved model on its held-out students and show example predictions
uv run python model/dynamic-intention-alignment-mapping-test.py
```

The training script defaults to a student-wise 80/20 holdout and five-fold `GroupKFold` cross-validation. It saves the selected model to `model/dynamic-intention-alignment-mapping-model.pkl` and reports to `outputs/`. The default saved bundle is fitted on the training students, preserving the held-out group for evaluation. Use `--refit-all` only when you intentionally want the final model retrained on all available students; evaluation metrics from that refitted model are no longer an untouched holdout estimate.

## Data and responsible use

The included datasets are synthetic and are not real institutional records or an external benchmark dataset. They encode constructed student histories, goals, course requirements, and outcomes. The next-term labels are derived from those synthetic scenarios and program-alignment rules. Model scores therefore measure how well a classifier learns the generated relationships; they do not establish that the model predicts real student outcomes.

Public learner analytics datasets such as OULAD and student-success datasets may offer proxy engagement or progression data, but they do not directly supply a student's evolving intention, advising history, or program-specific credit mapping. Those features require authorized institutional data and careful harmonization. The supplied research notes also state that some proposed references and dataset mappings need independent verification before formal citation.

Use DIAM as an exploratory advising aid only. Before any real deployment, validate with authorized longitudinal institutional data, assess calibration and performance across learner groups, review proxy and label assumptions with academic advisors, and ensure a human makes all consequential decisions. Protect learner records and comply with applicable privacy and institutional policies.

## License

No license is currently specified. Add a license before redistributing the project.
