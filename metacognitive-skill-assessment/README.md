# Metacognitive Skill Assessment

Predicts a student's **metacognitive skill score (0-100)** from the gap between
self-reported confidence and actual assessment accuracy, together with
self-regulation and study-strategy signals. A CatBoost Regressor is compared
against Random Forest and XGBoost, and the best model is served through FastAPI.

> **Important:** the model is trained on a fully **synthetic** dataset. It must
> be retrained and re-validated on real, consented data before any real-world use.

## Project structure

```
metacognitive-skill-assessment/
├── data/
│   ├── metacognitive-skill-assessment-dataset.csv
│   └── metacognitive-skill-assessment-synthetic-dataset-generator.py
├── model/
│   ├── metacognitive-skill-assessment-train.py
│   ├── metacognitive-skill-assessment-model.pkl
│   └── metacognitive-skill-assessment-test.py
├── app.py
├── pyproject.toml
└── README.md
```

## Setup

```bash
uv sync
```

## Usage

```bash
# 1. Generate the synthetic dataset (500 students x 6 sessions)
python data/metacognitive-skill-assessment-synthetic-dataset-generator.py

# 2. Train, tune, compare and save the best model (results print to the terminal)
python model/metacognitive-skill-assessment-train.py

# 3. Evaluate the saved model on five different payloads
python model/metacognitive-skill-assessment-test.py

# 4. Start the API (default port 9240, override with PORT)
python app.py
```

Interactive docs: `http://localhost:9114/docs`

### Example request

```bash
curl -X POST http://localhost:9114/predict -H "Content-Type: application/json" -d '{
  "subject": "Computer Science", "question_difficulty": "Medium",
  "assessment_question_count": 20, "correct_answers": 15,
  "confidence_score": 76, "expected_performance_score": 73,
  "average_response_time_seconds": 36, "average_attempt_count": 1.1,
  "answer_revision_count": 4, "study_duration_minutes": 105,
  "study_session_frequency_30d": 15, "revision_frequency_30d": 11,
  "hint_usage_count": 1, "practice_completion_rate": 92,
  "study_plan_adherence": 91, "break_frequency": 2,
  "incorrect_answer_review_count": 5
}'
```

Accuracy, confidence gap and self-assessment accuracy are computed on the server
from the raw inputs, so they can never be inconsistent with each other.

## How the data is generated

- Each student has persistent latent traits (knowledge, self-regulation, strategy
  quality, calibration skill); sessions are noisy repeated measurements.
- Over/under-confidence is driven by calibration skill, with a mild
  Dunning-Kruger effect and a question-difficulty effect.
- The target blends the student's latent trait with behaviour shown in the
  session plus measurement noise - it is not a closed-form function of the
  inputs, so there is no target leakage.
- About 1.5% of telemetry/self-report values are missing, handled by imputation.

## Training pipeline

1. **Student-level split** (80/20 `GroupShuffleSplit`) - no student appears in both sets.
2. **Feature engineering** from measurable inputs: accuracy, confidence gap, self-assessment
   accuracy, review/hint/revision rates, plus construct-level composite indices
   (calibration, self-regulation, study strategy) and a missing-input count. Indices are
   equal-weight, NaN-aware means; the models learn the weights.
3. **Preprocessing** - median imputation, scaling, one-hot encoding of subject.
4. **Feature selection** - correlation filter, then importance ranking with `GroupKFold`
   cross-validation judged on both a linear and a boosted model.
5. **Hyper-parameter tuning** - `RandomizedSearchCV` with `GroupKFold` (5 folds) for
   Ridge, CatBoost, XGBoost and Random Forest.
6. **Tail-aware weighting** - rows are weighted by distance from the mean score so that
   low and high performers matter more; the weight is chosen by a rule (largest value
   whose cross-validated RMSE stays within 1% of the best).
7. **Ensemble** - weights from non-negative least squares on out-of-fold predictions;
   members with negligible weight are dropped.
8. **Evaluation** - held-out students (MAE, RMSE, R2, per-level recall, macro-F1),
   paired student-level bootstrap against the previous model, repeated student-level CV,
   calibration by predicted band, and an empirical 80% prediction interval.
9. The best pipeline is saved to `model/metacognitive-skill-assessment-model.pkl`.

Nothing except the dataset CSV and the model pickle is written to disk; all other
results are printed in the terminal.

## Measured results (held-out students)

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Previous CatBoost | 5.483 | 6.807 | 0.407 |
| **Ensemble (Ridge + CatBoost)** | **5.407** | **6.742** | **0.419** |

Recall of true *Needs Improvement* students rises from 0.21 to 0.35 and of true *High*
students from 0.09 to 0.19. The overall gain is small and within sampling noise
(bootstrap 95% CI includes zero); the tail improvement is the substantive change.
A single session reveals only part of a stable trait, so use scores with their
uncertainty (about +/- 8.6 points for an 80% interval), not as a verdict.

## Skill levels

| Score | Level |
|-------|-------|
| >= 80 | High |
| 60 - 79.99 | Moderate |
| < 60 | Needs Improvement |

## Limitations before real deployment

- All relationships are generator assumptions, not observed behaviour.
- Real labels (validated metacognitive-awareness instruments, teacher ratings) are required.
- Reported metrics reflect recovery of synthetic structure, not real-world accuracy.
- Self-reports can be gamed; subgroup fairness and drift must be audited.
- Keep a human in the loop for any decision affecting students.
