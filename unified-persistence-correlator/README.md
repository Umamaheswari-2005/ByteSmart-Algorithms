# Unified Persistence Correlator

An early-warning model that estimates the probability that a student continues
enrollment next term. The estimate is produced at the end of month 3 of the
current term from engagement, academic, financial and support signals, and is
served through a FastAPI service.

The model is designed as decision support for advisors and student-success
teams. It highlights students who may benefit from outreach; it does not make
decisions about students.


---

## Contents

1. [Project structure](#1-project-structure)
2. [Quick start](#2-quick-start)
3. [Dataset](#3-dataset)
4. [Features: source, calculation and derivation](#4-features-source-calculation-and-derivation)
5. [Model architecture and training](#5-model-architecture-and-training)
6. [Model selection](#6-model-selection)
7. [Evaluation](#7-evaluation)
8. [API reference](#8-api-reference)
9. [Testing](#9-testing)
10. [Production integration notes](#10-production-integration-notes)
11. [Limitations and responsible use](#11-limitations-and-responsible-use)

---

## 1. Project structure

```
unified-persistence-correlator/
├── data/
│   ├── unified-persistence-correlator-dataset.csv
│   └── unified-persistence-correlator-synthetic-dataset-generator.py
├── model/
│   ├── unified-persistence-correlator-train.py
│   ├── unified-persistence-correlator-model.pkl
│   └── unified-persistence-correlator-test.py
├── app.py
├── pyproject.toml
└── README.md
```

| File | Purpose |
|------|---------|
| `data/...-synthetic-dataset-generator.py` | Simulates student-term-month records and writes the dataset CSV |
| `data/...-dataset.csv` | Generated records used for training and testing |
| `model/...-train.py` | Builds snapshot features, trains and calibrates the model, saves the pickle |
| `model/...-model.pkl` | Trained model parameters (plain data only) |
| `model/...-test.py` | Leakage audit, model checks, API tests, benchmark, drift and fairness reports |
| `app.py` | FastAPI service that loads the pickle and scores snapshots |

Scripts resolve paths relative to their own location, so they can be run from
any directory. Results are printed to the terminal; the only files written are
the dataset CSV and the model pickle.

---

## 2. Quick start

Requires Python 3.12 or later.

```bash
uv sync

# Optional: regenerate the data and retrain (artifacts are already included)
uv run python data/unified-persistence-correlator-synthetic-dataset-generator.py
uv run python model/unified-persistence-correlator-train.py

# Run the full test suite
uv run python model/unified-persistence-correlator-test.py

# Start the API (interactive docs at /docs)
uv run uvicorn app:app --host 0.0.0.0 --port 9220
```

Quick check:

```bash
curl http://127.0.0.1:9220/health
```

---

## 3. Dataset

### 3.1 Structure

| Property | Value |
|----------|-------|
| Records | 70,062 student-term-month rows |
| Students | 6,550 |
| Student-terms | 23,354 |
| Terms | 6 (2023-Fall to 2026-Spring) |
| Months recorded per term | 1 to 3 |
| Columns | 26 |
| Outcome | `Persistence_Next_Term` (1 = enrolled next term, 0 = did not) |

Each student-term has exactly one outcome, repeated on its three monthly rows.
Month 4 is simulated because it influences the outcome, but it is never
written, so a model scoring at month 3 cannot see it.

### 3.2 Columns

| Column | Description |
|--------|-------------|
| `Student_ID`, `Term`, `Term_Index`, `Month`, `Observation_Date` | Identifiers and timing |
| `Department`, `Gender` | Audit attributes. Used only for fairness reporting, never as features |
| `Study_Year`, `Current_GPA`, `Failed_Subject_Count`, `Credits_Enrolled` | Academic record |
| `LMS_Login_Count`, `Weekly_Active_Hours`, `Days_Since_Last_Login` | Learning-platform activity |
| `Assignment_Submission_Rate`, `Lecture_Attendance_Rate`, `Assessment_Average` | Coursework and attendance |
| `Feedback_Sentiment_Score`, `Academic_Stress_Survey_Score` | Feedback and survey responses |
| `Support_Request_Count`, `Counseling_Session_Count` | Support service usage |
| `Tuition_Fee`, `Scholarship_Amount`, `Outstanding_Fee`, `Fee_Payment_Delay_Days` | Financial position |
| `Persistence_Next_Term` | Target |

### 3.3 How the synthetic data is generated

The generator is a simple causal simulation rather than a set of formulas that
define the target.

- **Hidden student traits** (engagement, ability, financial stress, wellbeing)
  are drawn from a correlated distribution. They are never written to the file.
- **Observed metrics are noisy proxies** of those traits. For example, logins
  follow a log-normal distribution around an engagement-driven level, and
  attendance and assessment scores add Gaussian noise.
- **Engagement drifts through the term** with a student-specific slope, so
  declining engagement is visible in months 1 to 3.
- **Outcome.** A logistic model of the end-of-term state (engagement, ability,
  financial stress, wellbeing, department, study year, first-term status,
  scholarship coverage and a fee-hold indicator), plus an unobserved life event
  and random noise, produces the probability of persisting. The outcome is
  drawn once per student-term.
- **Realistic data quality.** Survey and feedback non-response is higher for
  disengaged students; new students have no GPA or failure history;
  early-term assessment averages are often absent; a small share of other
  fields is missing at random.
- **Population dynamics.** Students who do not persist leave the population;
  new cohorts enter each term; login volume drifts upward over time.
- **Result.** About 88% of student-terms persist, with lower persistence among
  first-year and first-term students.

---

## 4. Features: source, calculation and derivation

### 4.1 Prediction point

Features are computed from months 1 to 3 of a term only. The service therefore
operates as a **monthly batch**: the earliest score for a term is available at
the end of month 3. Any snapshot sent to the API must be a month-3 snapshot.

### 4.2 Snapshot construction

Monthly rows are converted to one snapshot per student-term:

1. Keep months 1 to 3 and discard any student-term that lacks all three months.
2. Carry the latest feedback and survey answers forward within the term
   (forward fill only; values are never filled backward).
3. Take month-3 values for cumulative measures and compute derived features
   from the month-1 to month-3 history.
4. Add missing-value indicators for fields that were absent.

### 4.3 Feature definitions

**Engagement group** (learning platform and attendance systems)

| Feature | Calculation | Typical source |
|---------|-------------|----------------|
| `Avg_Monthly_Logins` | Mean of monthly LMS login counts over months 1 to 3 | LMS activity logs |
| `Login_Trend` | `ln(1 + logins in month 3) - ln(1 + logins in month 1)`. A relative change, so it is not dominated by a student's activity level. Negative values indicate declining activity | LMS activity logs |
| `Weekly_Active_Hours` | Average weekly time on task, month-3 value | LMS activity logs |
| `Assignment_Submission_Rate` | Assignments submitted divided by assignments due so far, cumulative to month 3 (0 to 1) | LMS gradebook |
| `Lecture_Attendance_Rate` | Sessions attended divided by sessions held, cumulative to month 3 (0 to 100) | Attendance capture system |
| `Days_Since_Last_Login` | Days between the last login and the snapshot date | LMS activity logs |

**Academic group** (student information system and gradebook)

| Feature | Calculation | Typical source |
|---------|-------------|----------------|
| `Current_GPA` | Cumulative GPA from completed terms. Missing for students with no completed term | Student information system |
| `Failed_Subject_Count` | Subjects failed in completed terms. Missing for students with no completed term | Student information system |
| `Assessment_Average` | Mean score of graded work so far this term (0 to 100) | Gradebook |
| `Credits_Enrolled` | Credits registered this term | Student information system |
| `Study_Year` | Year of study | Student information system |
| `Gpa_Missing` | Indicator: 1 when `Current_GPA` is missing, otherwise 0 | Derived |

**Financial group** (finance or ERP system)

| Feature | Calculation | Typical source |
|---------|-------------|----------------|
| `Outstanding_Fee_Ratio` | `Outstanding_Fee / (Tuition_Fee - Scholarship_Amount)`, using month-3 values. The share of what the student owes that remains unpaid | Finance or ERP |
| `Scholarship_Ratio` | `Scholarship_Amount / Tuition_Fee` | Finance or ERP |
| `Fee_Payment_Delay_Days` | Days late on the most recent installment, month-3 value | Finance or ERP |

**Affect and support group** (surveys, feedback and service records)

| Feature | Calculation | Typical source |
|---------|-------------|----------------|
| `Feedback_Sentiment_Score` | Latest sentiment score (-1 to 1) from feedback received in months 1 to 3 | Feedback forms with a text-sentiment step |
| `Academic_Stress_Survey_Score` | Latest stress survey score (0 to 100) from months 1 to 3 | Survey instrument |
| `Support_Request_Count` | Support requests logged this term, cumulative to month 3 | Helpdesk or ticketing system |
| `Counseling_Session_Count` | Counseling sessions this term, cumulative to month 3 | Counseling records |
| `Feedback_Missing`, `Survey_Missing` | Indicators: 1 when the corresponding score is missing, otherwise 0 | Derived |

### 4.4 Preprocessing inside the model

Within each group the model applies, using statistics fitted on the training
rows only:

1. **Median imputation** of missing values.
2. **Standardization** to zero mean and unit variance.

At inference the same medians, means and scales are loaded from the model file
and applied identically.

### 4.5 Missing data

| Field | Missing share in snapshots |
|-------|----------------------------|
| `Current_GPA`, `Failed_Subject_Count` | 16% (new students) |
| `Feedback_Sentiment_Score` | 34% |
| `Academic_Stress_Survey_Score` | 29% |
| `Weekly_Active_Hours`, `Days_Since_Last_Login`, `Fee_Payment_Delay_Days` | about 2% |
| `Lecture_Attendance_Rate` | 3% |

Missingness is treated as information: the indicator features let the model
learn that, for example, survey non-response is associated with risk.

### 4.6 Data-sensitivity notes

- `Counseling_Session_Count` and survey scores are among the most sensitive
  inputs. Counseling records are typically confidential and should be joined
  to academic data only with explicit consent and a documented legal basis.
- In experiments on the bundled data, removing counseling, survey and feedback
  features left test ROC AUC unchanged (0.779 with all features, 0.780 without
  them), so the model can be operated without them if required.
- `Gender` and `Department` are excluded from the feature set.

---

## 5. Model architecture and training

### 5.1 Architecture

```
 engagement features ──► logistic regression ──┐
 academic features   ──► logistic regression ──┤
 financial features  ──► logistic regression ──┼──► meta logistic ──► sigmoid ──► persistence
 affect features     ──► logistic regression ──┘    regression       calibration   probability
```

- Four **group models** each score one family of signals. Each outputs the
  log-odds of persistence.
- A **meta model** (logistic regression) combines the four group scores into a
  single log-odds value. This is the "correlation" step that gives the model
  its name.
- A **sigmoid (Platt) calibration** maps the meta score to a probability that
  can be read directly as a likelihood.
- A **decision threshold** converts the probability into a flag for outreach.

### 5.2 Data splits

Evaluation is chronological, which mirrors deployment: the model is always
scored on a term that comes after everything used to build it.

| Split | Terms | Snapshots | Persistence rate | Used for |
|-------|-------|-----------|------------------|----------|
| Train | 1 to 4 | 14,764 | 87.6% | Fitting group and meta models |
| Validation | 5 | 4,471 | 86.5% | Calibration and threshold selection |
| Test | 6 | 4,119 | 89.5% | Final evaluation only |

### 5.3 Training procedure

1. **Build snapshots** from the monthly records (section 4.2).
2. **Out-of-fold group scores.** Split the training snapshots into five folds
   grouped by `Student_ID`, so a student never appears in both the fitting and
   scoring side of a fold. For each fold, fit each group model on the fitting
   side and score the held-out side.
3. **Fit the meta model** on the out-of-fold group scores. Using out-of-fold
   scores prevents the meta model from learning from scores produced by a model
   that has already seen the same row.
4. **Refit the group models** on all training snapshots. These are the models
   used at inference.
5. **Calibrate** by fitting a one-dimensional logistic regression on the
   validation term, mapping the meta score to a probability.
6. **Select the threshold.** Search risk thresholds from 0.05 to 0.59 and pick
   the value that maximizes the F2 score for the leaver class on validation
   data. F2 weights recall twice as heavily as precision, reflecting that
   missing a student who needs support is costlier than an extra outreach.
   The selected threshold is **0.13** (a student is flagged when the estimated
   chance of leaving is at least 13%).
7. **Evaluate once** on the untouched test term and save the model.

### 5.4 Hyperparameters

| Component | Setting |
|-----------|---------|
| Group models | L2-regularized logistic regression, C = 0.5, up to 2,000 iterations |
| Meta model | L2-regularized logistic regression, C = 1.0 |
| Calibration | Logistic regression on the meta score, effectively unregularized (C = 1e6) |
| Cross-fitting | 5 folds, grouped by student |
| Threshold search | 0.05 to 0.59, step 0.01, maximize F2 for leavers |

### 5.5 Model artifact

The pickle holds only plain Python types (dictionaries, lists, numbers and
strings): per-group medians, means, scales, coefficients and intercepts, the
meta weights, the calibration parameters, the threshold, feature bounds seen in
training, trained terms and evaluation metrics. The API loads it with an
unpickler that refuses to import any class or function, so a modified file
cannot execute code. Inference uses NumPy only; scikit-learn is needed for
training and testing, not for serving.

---

## 6. Model selection

### 6.1 Candidates

Every candidate was trained on the same training terms with the same imputation
and evaluated on the same future test term.

| Model | ROC AUC | PR AUC | Brier |
|-------|---------|--------|-------|
| Constant base rate (no features) | 0.500 | 0.105 | 0.094 |
| Engagement features only | 0.756 | - | - |
| Academic features only | 0.714 | - | - |
| Affect and support features only | 0.658 | - | - |
| Financial features only | 0.625 | - | - |
| Logistic regression, all features in one model | 0.780 | 0.358 | 0.082 |
| Gradient boosting (depth 3, 250 iterations), all features | 0.779 | 0.354 | 0.081 |
| **Correlator (stacked, calibrated) - selected** | **0.779** | **0.347** | **0.082** |

PR AUC is measured for the leaver class, whose base rate in the test term is
10.5%. Brier scores are lower-is-better.

### 6.2 Why the correlator was selected

**Accuracy is equivalent across the strong candidates.** The three
all-feature approaches are within 0.001 ROC AUC and 0.002 Brier score of each
other. The choice therefore rests on other criteria.

1. **Explainability by signal family.** Each group model produces its own risk
   score, so an advisor can see whether an at-risk flag is driven mainly by
   engagement, academics, finances or support signals, and act accordingly. A
   single flat model or a boosted ensemble does not expose this structure
   without additional explanation tooling.
2. **Modularity and data governance.** A signal family can be removed,
   replaced or retrained without redesigning the model. This matters because
   the affect group draws on sensitive sources that an institution may be
   unable to use. Removing it changed test ROC AUC by less than 0.005.
3. **Calibrated probabilities.** Calibration error on the test term is 0.007,
   so a score of 20% risk corresponds to about 20% of such students leaving.
   Calibrated output is necessary for choosing and defending a flagging
   threshold.
4. **Safe, lightweight deployment.** All parameters are plain numbers, so the
   artifact can be loaded without executing code, inspected by hand, and served
   with NumPy alone. Gradient boosting would require serializing library
   objects and shipping the full ML runtime to the service.
5. **Robustness to missing data.** Group-level imputation and missing
   indicators give predictable behavior when a source system is unavailable.

### 6.3 Why not the alternatives

- **Single logistic regression.** It matches the correlator's accuracy and is
  simpler. It was not chosen because it cannot provide group-level risk
  contributions or modular removal of sensitive sources. If those properties
  are not needed, it is a reasonable simpler baseline.
- **Gradient boosting.** It delivered no measurable gain. The bundled data is
  generated from additive, logistic relationships, so there is little
  non-linearity or interaction for trees to exploit. On real data this may
  differ, so the test script re-runs this comparison automatically and the
  selection should be revisited whenever the model is retrained on new data.
- **Feature groups alone.** No single group matches the combined model, and the
  strongest alone (engagement, 0.756) leaves roughly 0.02 ROC AUC unused.

---

## 7. Evaluation

All results below are on the synthetic test term (term 6), which was never used
for fitting, calibration or threshold selection, unless noted.

### 7.1 Headline metrics

| Metric | Validation (term 5) | Test (term 6) |
|--------|---------------------|---------------|
| ROC AUC (leavers) | 0.808 | **0.779** (95% bootstrap interval 0.756 to 0.801) |
| PR AUC (leavers) | 0.442 | 0.347 (base rate 0.105) |
| Brier score | 0.095 | 0.082 (constant predictor 0.094) |
| Log loss | 0.315 | 0.283 |
| Expected calibration error | 0.014 | 0.007 |
| Precision at threshold 0.13 | 0.296 | 0.244 |
| Recall at threshold 0.13 | 0.756 | 0.647 |
| F2 at threshold 0.13 | 0.577 | 0.486 |
| Share of students flagged | 34.3% | 27.9% |

**Reading the operating point.** At the selected threshold the model identifies
about 65% of students who go on to leave while flagging about 28% of all
students. Roughly one in four flagged students leaves; the remainder are false
alarms. Outreach should therefore be low-cost and supportive. A higher
threshold flags fewer students at the cost of lower recall.

### 7.2 Calibration (test term)

| Risk decile | Mean predicted risk | Observed leave rate |
|-------------|---------------------|---------------------|
| 1 (lowest) | 0.009 | 0.012 |
| 2 | 0.020 | 0.019 |
| 3 | 0.031 | 0.036 |
| 4 | 0.044 | 0.066 |
| 5 | 0.058 | 0.041 |
| 6 | 0.077 | 0.068 |
| 7 | 0.103 | 0.102 |
| 8 | 0.144 | 0.131 |
| 9 | 0.213 | 0.199 |
| 10 (highest) | 0.403 | 0.376 |

### 7.3 Relative weight of each group

The meta model assigns positive weights to all four group scores (engagement
0.68, academic 0.45, financial 0.73, affect 0.32), so each signal family
contributes to the final estimate.

### 7.4 Fairness audit

`Gender` and `Department` are not model inputs. They are used after scoring to
compare how the model behaves across groups (test term, groups with sufficient
size).

| Group | Students | Flag rate | Recall for leavers |
|-------|----------|-----------|--------------------|
| Female | 1,942 | 0.28 | 0.67 |
| Male | 2,112 | 0.28 | 0.62 |
| Arts & Humanities | 596 | 0.29 | 0.64 |
| Business | 847 | 0.28 | 0.62 |
| Computer Science | 940 | 0.27 | 0.62 |
| Engineering | 1,149 | 0.26 | 0.66 |
| Life Sciences | 587 | 0.31 | 0.69 |

Recall differs by at most 0.04 across gender groups and 0.07 across
departments. The test script reports a warning if either gap exceeds 0.10.
Parity on synthetic data does not guarantee parity on real data, so this audit
should be repeated on institutional data.

### 7.5 Data drift

Population stability index (PSI) compares training and test distributions;
values above 0.25 indicate major drift.

| Feature | PSI |
|---------|-----|
| `Avg_Monthly_Logins` | 0.277 |
| `Failed_Subject_Count` | 0.239 |
| `Study_Year` | 0.063 |
| `Lecture_Attendance_Rate` | 0.049 |

Login volume rises over time by design in the synthetic data, which makes the
drift check meaningful. In production, track PSI and calibration every term.

### 7.6 Leakage and validity controls

| Control | Result |
|---------|--------|
| One outcome per student-term | Passed |
| No data after month 3 in the dataset | Passed |
| No label-derived columns or identifiers used as features | Passed |
| Audit attributes excluded from features | Passed |
| Chronological split (train, then validation, then test) | Passed |
| Permutation control: labels shuffled in every split and the whole pipeline refit, 4 seeds | ROC AUC 0.477 to 0.510 (chance) |
| Single-feature scan: no lone feature predicts leavers suspiciously well | Strongest single feature reaches 0.74 |

About 74% of test-term students also appear in earlier terms, as they would in
a live system. Student identity is never a feature, and training folds are
grouped by student.

---

## 8. API reference

Start the service:

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 9220
```

Interactive documentation is served at `/docs`.

### 8.1 Endpoints

| Method | Path | Authentication | Description |
|--------|------|----------------|-------------|
| GET | `/health` | None | Reports whether the model loads |
| GET | `/model-info` | If configured | Trained terms, threshold, feature groups and evaluation metrics |
| POST | `/predict` | If configured | Scores one month-3 student snapshot |

### 8.2 Request fields

All fields are optional and may be omitted or `null`. At least 50% of the 18
fields must be supplied. Unknown fields and out-of-range values return HTTP 422.

| Field | Allowed range | Meaning |
|-------|---------------|---------|
| `Avg_Monthly_Logins` | 0 to 1000 | Mean LMS logins per month this term |
| `Login_Trend` | -10 to 10 | `ln((month-3 logins + 1) / (month-1 logins + 1))` |
| `Weekly_Active_Hours` | 0 to 100 | Average weekly time on task |
| `Assignment_Submission_Rate` | 0 to 1 | Cumulative share of due work submitted |
| `Lecture_Attendance_Rate` | 0 to 100 | Cumulative attendance percentage |
| `Days_Since_Last_Login` | 0 to 365 | Days since last LMS login |
| `Current_GPA` | 0 to 10 | Prior cumulative GPA (omit for new students) |
| `Failed_Subject_Count` | 0 to 50 | Prior failed subjects |
| `Assessment_Average` | 0 to 100 | Mean of graded work so far |
| `Credits_Enrolled` | 0 to 60 | Credits registered this term |
| `Study_Year` | 1 to 8 | Year of study |
| `Outstanding_Fee_Ratio` | 0 to 5 | Outstanding fee divided by (tuition minus scholarship) |
| `Scholarship_Ratio` | 0 to 1 | Scholarship divided by tuition |
| `Fee_Payment_Delay_Days` | 0 to 365 | Days late on the latest installment |
| `Feedback_Sentiment_Score` | -1 to 1 | Latest feedback sentiment this term |
| `Academic_Stress_Survey_Score` | 0 to 100 | Latest stress survey score this term |
| `Support_Request_Count` | 0 to 500 | Support requests this term |
| `Counseling_Session_Count` | 0 to 500 | Counseling sessions this term |

The missing-value indicators (`Gpa_Missing`, `Feedback_Missing`,
`Survey_Missing`) are derived by the service and must not be sent.

### 8.3 Response fields

| Field | Description |
|-------|-------------|
| `persistence_probability` | Calibrated probability of continuing next term |
| `persistence_score` | The probability on a 0 to 100 scale |
| `risk_of_leaving` | `1 - persistence_probability` |
| `at_risk` | `true` when `risk_of_leaving` is at least `risk_threshold` |
| `risk_threshold` | Flagging threshold selected on validation data (0.13) |
| `component_risk_scores` | Chance of leaving (0 to 100) implied by each feature group alone. Uncalibrated and intended for explanation |
| `missing_fields` | Fields that were absent and replaced by training medians |
| `data_completeness` | Share of the 18 fields supplied |
| `warnings` | Notes about low completeness or values outside the training range |
| `interpretation` | Reminder that the output supports human follow-up |

### 8.4 Example

Request:

```bash
curl -X POST http://127.0.0.1:9220/predict \
  -H "Content-Type: application/json" \
  -d '{"Avg_Monthly_Logins":20,"Login_Trend":-0.6,"Weekly_Active_Hours":5,"Assignment_Submission_Rate":0.55,"Lecture_Attendance_Rate":58,"Days_Since_Last_Login":9,"Current_GPA":5.4,"Failed_Subject_Count":3,"Assessment_Average":48,"Credits_Enrolled":22,"Study_Year":2,"Outstanding_Fee_Ratio":0.35,"Scholarship_Ratio":0.0,"Fee_Payment_Delay_Days":25,"Feedback_Sentiment_Score":-0.1,"Academic_Stress_Survey_Score":68,"Support_Request_Count":3,"Counseling_Session_Count":1}'
```

Response (abridged):

```json
{
  "persistence_probability": 0.505778,
  "persistence_score": 50.578,
  "risk_of_leaving": 0.494222,
  "at_risk": true,
  "risk_threshold": 0.13,
  "component_risk_scores": {"engagement": 35.43, "academic": 19.5, "financial": 15.21, "affect": 21.09},
  "missing_fields": [],
  "data_completeness": 1.0,
  "warnings": []
}
```

### 8.5 Behavior and errors

| Condition | Response |
|-----------|----------|
| Some fields missing | Accepted; absent fields are listed in `missing_fields` and a caution appears in `warnings` below 80% completeness |
| Fewer than 50% of fields supplied | 422 |
| Value outside its allowed range, or an unknown field | 422 |
| Value inside the allowed range but outside the training range | Accepted, with a warning |
| `API_KEY` set and header missing or wrong | 401 |
| Model file missing or invalid | 503 |

### 8.6 Configuration

| Variable | Effect |
|----------|--------|
| `API_KEY` | When set, `/predict` and `/model-info` require a matching `X-API-Key` header. `/health` stays open |
| `MODEL_PATH` | Loads a model file from another location |

Logs record request outcomes and completeness only; feature values and
identifiers are never logged.

---

## 9. Testing

```bash
uv run python model/unified-persistence-correlator-test.py
```

The script prints all results to the terminal and exits with a non-zero status
if any hard check fails. It has four stages:

1. **Data and leakage audit.** Outcome consistency, absence of future data,
   banned columns, chronological split, permutation control and single-feature
   scan.
2. **Saved model.** Pickle contains plain data only, structure matches the
   training definition, and the untouched test term is re-scored against
   quality gates (ROC AUC, PR AUC, Brier versus a constant predictor,
   calibration error and recall).
3. **API.** Parity with the training pipeline on 60 real rows, missing-value
   handling, rejection of invalid input, API-key protection, `/model-info`,
   range warnings and the missing-model case.
4. **Benchmark, drift and fairness.** Comparison with logistic regression and
   gradient boosting, PSI drift report and per-group recall and flag rates.

Current status: all hard checks pass, with two informational warnings
(precision for leavers is below 0.30, and `Avg_Monthly_Logins` shows PSI above
0.25).

---

## 10. Production integration notes

1. **Snapshot service.** A scheduled job must compute the month-3 snapshot
   exactly as described in section 4, including the log-ratio login trend and
   forward-filled survey values, then call `/predict`.
2. **Source mapping.** Map each feature to its system of record (section 4.3)
   and agree definitions, for example what counts as a login and which
   assignments count as due.
3. **Retraining.** Replace the synthetic dataset with institutional records
   that follow the same column definitions, run the training script, then run
   the test script. Revisit model selection (section 6) with the new benchmark.
4. **Monitoring.** Each term, review drift (PSI), calibration by decile,
   flag rate and subgroup recall. Retrain on a schedule or when drift is
   material.
5. **Gateway controls.** Place rate limiting, TLS and secret management in
   front of the service. Set `API_KEY` for any shared deployment.
6. **Graduation.** The generator does not model graduating students. Real data
   should exclude or censor students who complete their program.

---

## 11. Limitations and responsible use

- **Synthetic evidence only.** All reported performance comes from simulated
  data whose relationships were specified by the generator. The results show
  that the pipeline recovers those relationships, not how real students behave.
- **Modest precision.** About three in four flagged students would not have
  left. Use flags to prioritize supportive outreach, not to restrict or penalize
  students.
- **Human oversight.** Scores support advisors and are not automated decisions.
  Provide a way for staff to review and override them.
- **Sensitive data.** Counseling, survey and feedback data require consent, a
  data-protection review, and clear rules on who can see scores. The model
  performs equivalently without them on the bundled data.
- **Batch timing.** The model scores at month 3 only. It does not support
  weekly or real-time scoring, and snapshots from other points in a term are not
  valid inputs.
- **Fairness.** Audit attributes are excluded from the features, but other
  features can act as proxies. Repeat the subgroup audit on real data and on
  additional attributes relevant to the institution.
- **Drift.** Behavior patterns, grading practices and fee policies change over
  time. Monitor and retrain.