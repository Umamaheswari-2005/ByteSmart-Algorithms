# Psychometric Item-Response Assessment Evaluator

An assessment-analysis prototype that summarizes student responses for each question and predicts item-level psychometric characteristics. It produces estimates of question difficulty, discrimination, and guessing, plus a quality flag and a three-level validity label for educator review.

> **Data:** The model and reported metrics use synthetic response/item data. They are not evidence that the estimates or quality labels are valid for real assessments.

## What it reports

For each question, the evaluator returns five outputs:

| Output | Meaning |
|---|---|
| **Difficulty** | Predicted item difficulty parameter `b`, with an Easy / Moderate / Hard display label. |
| **Discrimination** | Predicted discrimination score, with a Low / Moderate / High display label. |
| **Guessing** | Predicted lower-asymptote parameter `c`, summarized as Low / Moderate / High. |
| **Quality audit** | Predicted flawed-item class and probability, with a `REVIEW` or `RETAIN` suggestion. |
| **Validity report** | Predicted `Valid`, `Questionable`, or `Invalid` class. |

These are statistical estimates and model predictions. A flag is a prompt for assessment-design review; it does not establish that an item is good, bad, biased, or invalid.

## MIRT 3PL concept and implemented estimator

The synthetic response generator models three skill dimensions. Its item-response probability is of the form:

```text
P(Y_ij = 1) = c_i + (1 - c_i) * sigmoid(a_i · theta_j + d_i - DIF_i)
```

where `theta_j` is a simulated learner ability vector, `a_i` is an item discrimination vector, `d_i` is an item intercept, and `c_i` is the lower asymptote. The generator maps a designed difficulty `b_i` to an intercept using its own parameterization (`d_i = -||a_i|| b_i`).

The training pipeline then follows a different step: it aggregates response rows into one feature row per item and trains Random Forests to predict known synthetic item parameters and labels. The saved bundle does not contain a jointly fitted MIRT model, estimated learner abilities, or item-level MIRT uncertainty intervals. The guessing estimate is predicted from features; it is not estimated by optimizing a 3PL likelihood on an institution's response matrix.

## Model inputs and feature explanations

The trained models use 21 aggregated item features. Student and item identifiers are used to join/group response data, not as numeric predictors. `first_attempt_correct` supplies the primary response outcome used to build item statistics. It is not fed as an individual response row to the fitted models; the model inputs are item-level summaries.

### Response volume and performance

| Feature | Meaning |
|---|---|
| `n_responses` | Number of eligible student responses used for the item summary. |
| `p_value` | Proportion correct on the first attempt; a classical item easiness statistic. Higher values mean more students answered correctly. |
| `final_correct_rate` | Proportion correct after retries. Kept separate from first-attempt performance. |
| `hint_first_rate` | Share of responses where the learner requested a hint before answering. |

### Response-time behavior

| Feature | Meaning |
|---|---|
| `mean_log_rt` | Mean natural-log response time in seconds. The log transformation reduces right skew. |
| `sd_log_rt` | Standard deviation of log response time for the item. |
| `rt_gap_wrong_minus_right` | Mean log response time for wrong answers minus the mean for correct answers. |

The training feature builder removes responses faster than one second and rows without a first-attempt outcome. Missing or unusable response-time summaries may be imputed by the training pipeline.

### Ability association and discrimination summaries

| Feature | Meaning |
|---|---|
| `item_rest_corr` | Correlation between item correctness and a student's accuracy on the other eligible items (a rest-score ability proxy). |
| `prior_score_corr` | Correlation between item correctness and prior-year mathematics score, when that information is available. |
| `p_lower` | Correct-response rate among students in the lower group of the rest-score or prior-score distribution. |
| `p_upper` | Correct-response rate among students in the upper group. |
| `discrimination_index` | `p_upper - p_lower`; larger positive values indicate greater separation between upper and lower groups in this sample. |

The trainer uses the bottom and top portions of the observed rest-score distribution to compute the lower and upper group summaries. These are empirical item statistics, not the latent discrimination vector `a_i` from a fitted MIRT model.

### Item metadata and skill dimensions

| Feature | Meaning |
|---|---|
| `text_length` | Character count of the question text. |
| `n_options` | Number of answer choices; set to zero for non-multiple-choice formats. |
| `is_choose_1` | Indicator for a multiple-choice question. |
| `is_fill_in_1` | Indicator for a fill-in-the-blank question. |
| `is_algebra` | Indicator for an algebra item. In the API this can also be inferred from question text. |
| `n_skill_dims` | Number of active skill-dimension indicators for the item. |
| `Q_dim1` | Item mapped to dimension 1: Dividing Fractions. |
| `Q_dim2` | Item mapped to dimension 2: Unit Rate with Fractions. |
| `Q_dim3` | Item mapped to dimension 3: Integer Word Problems – All Operations. |

The three `Q_dim` values represent a Q-matrix style item-to-skill mapping. They define item context in this feature set; the saved Random Forest bundle does not use them to estimate a learner's `theta` vector.

## Training targets and model selection

The training script uses the synthetic `truth_items.csv` file for labels only. Those values are targets, never model inputs.

| Target | Model type | Training target definition |
|---|---|---|
| `difficulty_b` | Random Forest regressor | Synthetic designed item difficulty `b_design`. |
| `discrimination_a` | Random Forest regressor | Sum of the synthetic item discrimination components across the three dimensions. |
| `guessing_c` | Random Forest regressor | Synthetic item lower-asymptote/guessing value `c`. |
| `flawed` | Random Forest classifier | Synthetic `flawed_item` indicator. |
| `validity` | Random Forest classifier | `Invalid` if synthetically flawed; otherwise `Questionable` below a configured discrimination threshold, else `Valid`. |

All five estimators are Random Forest pipelines with median imputation and 400 trees. Regressors use a minimum leaf size of two; classifiers use `balanced_subsample` class weighting. The flawed-item decision threshold is selected using five-fold stratified cross-validated predictions on the training items to maximize F1; the checked-in bundle uses **0.20**. The other classifications use the fitted class prediction.

The code does not compare Random Forest with a fitted MIRT estimator, logistic model, or other candidate family. Random Forest is the implemented estimator choice for predicting item-level target values from the 21 aggregates. Its use should not be described as fitting the MIRT 3PL likelihood.

### Saved held-out results

The checked-in model bundle was trained on 240 items and evaluated on 60 held-out items from a 300-item synthetic dataset:

| Held-out target | Metric values |
|---|---|
| Difficulty `b` | MAE 0.2663; R² 0.8500 |
| Discrimination `a` | MAE 0.3216; R² 0.4364 |
| Guessing `c` | MAE 0.0148; R² 0.9590 |
| Flawed-item audit | Accuracy 0.9833; macro-F1 0.9399; ROC-AUC 0.9911 |
| Validity class | Accuracy 0.8500; macro-F1 0.5786 |

These metrics measure recovery of labels generated by the simulator, on a held-out **item** split. They do not demonstrate performance on real response data. The validity metric in particular should be interpreted carefully because its classes are generated from the same synthetic flaw and discrimination rules used to create the targets.

## Data and validation files

The repository contains multiple data artifacts:

- `data/psychometric-item-response-assessment-evaluator-synthetic-dataset.csv`: checked-in 63,857 response rows for 1,500 synthetic learners and 300 items; this is the response table used by the current trainer.
- `data/truth_items.csv` and `data/truth_students.csv`: corresponding synthetic target/reference tables used for training and simulation validation.
- `data/skill_builder_data.csv`: an ASSISTments-format source file present in the repository. The current training script does not load this file.
- `data/synthetic/`: output location for the included newer MIRT-style simulation generator, including event data, an item-skill map, and validation-only truth files.

The included generator defaults to 3,000 students, 300 items, and 40 schools, writing to `data/synthetic/`. Its event schema differs from the root response CSV expected by the current trainer, and it does not write the matching root training table. Therefore, running that generator alone does not reproduce the exact input consumed by the current training script; an explicit schema-conversion step is needed to train on its output.

The model's item holdout is created by randomly splitting item rows (80% train / 20% test). Response-derived feature construction uses student response histories before that item split, so the result is an item holdout, not a student- or institution-independent validation. Further evaluation should split students or institutions before constructing item features and should use authorized real assessment data.

## API

The FastAPI service runs on **port 9109** when launched directly. It supports an old numeric-feature request and a real-world-style question plus response-list request.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Service identity and supported request formats. |
| `GET` | `/health` | Confirm the model file is available. |
| `POST` | `/predict` | Build item summaries, estimate parameters, and return quality labels and warnings. |
| `GET` | `/docs` | Interactive API documentation. |

### Response-list request

The response-list format requires `question_id`, `question_text`, `answer_choices`, `correct_answer`, and a non-empty `responses` array. Use `problem_type` values `choose_1`, `fill_in_1`, or `algebra`. Each response requires `submitted_answer`; optional fields include `first_attempt_answer`, `final_answer`, `hints_used`, `first_action`, `response_time_ms`, `prior_score`, and student total correct/item counts. Optional `Q_dim1`, `Q_dim2`, and `Q_dim3` fields provide skill mapping.

```json
{
  "question_id": "Q-104",
  "question_text": "What is 3/4 divided by 1/2?",
  "answer_choices": ["3/8", "3/2", "2/3", "1/4"],
  "correct_answer": "3/2",
  "problem_type": "choose_1",
  "Q_dim1": 1,
  "Q_dim2": 0,
  "Q_dim3": 0,
  "responses": [
    {"submitted_answer": "3/2", "first_attempt_answer": "3/2", "response_time_ms": 8200, "prior_score": 72},
    {"submitted_answer": "3/8", "first_attempt_answer": "3/8", "response_time_ms": 15300, "prior_score": 61},
    {"submitted_answer": "3/2", "first_attempt_answer": "3/2", "response_time_ms": 6100, "prior_score": 88},
    {"submitted_answer": "2/3", "first_attempt_answer": "2/3", "response_time_ms": 18300, "prior_score": 54}
  ]
}
```

This short example is only to illustrate the request structure; the API warns when fewer than 30 responses are supplied, and parameter estimates may be unstable with small samples. Include enough responses and ability/history information for useful item summaries. When first-attempt and final answers differ, the API currently derives its correctness aggregate from `final_answer` (or `submitted_answer` if no final answer is supplied); this differs from the trainer's first-attempt response feature and should be reconciled before operational use.

A successful response contains `response_statistics`, predictions for difficulty, discrimination, and guessing, a `quality_audit` with a `REVIEW`/`RETAIN` suggestion, a `validity_report`, and warnings. Missing correlations and response-time summaries use zero fallbacks; the response warns when those inputs cannot be estimated.

### Run locally

Python 3.9 or newer is declared in `pyproject.toml`. From the project directory:

```bash
uv sync
uv run python app.py
```

Check the service and open the API documentation:

```bash
curl http://localhost:9109/health
# Browse to http://localhost:9109/docs
```

## Train and evaluate

The checked-in response and truth files are available, so training and evaluation can be run from the project root:

```bash
uv run python model/psychometric-item-response-assessment-evaluator-train.py
uv run python model/psychometric-item-response-assessment-evaluator-test.py
```

Training writes `model/psychometric-item-response-assessment-evaluator-model.pkl`. The training and test scripts report the five output families and difficulty feature importance. The current generator writes its own MIRT-style data under `data/synthetic/`; as noted above, convert that schema before using it with the current trainer.

The model uses Python pickle serialization. Only load pickle files from trusted sources.

## Responsible interpretation and limitations

- A 3PL guessing parameter is a population-level model parameter, not evidence that a specific learner guessed.
- The current API's labels `Easy`, `Hard`, `Low`, and `High` are fixed display thresholds over Random Forest predictions. They are not validated cut scores.
- The quality audit and validity classes are learned from synthetic labels, not independent expert judgments or evidence of content validity.
- Item difficulty and discrimination depend on the sampled learner population, assessment content, scoring rules, and skill mapping.
- MIRT estimation needs sufficient response coverage and a defensible dimension/Q-matrix specification. The current predictor does not itself estimate student abilities or fit item parameters jointly.
- Course Outcome attainment requires valid question-to-outcome mappings and institution-defined attainment criteria; this evaluator alone does not establish CO attainment.
- Before real use, reconcile first-attempt scoring between training and API inference, create a compatible and auditable real-data pipeline, assess fit and uncertainty, test fairness/DIF, and have assessment experts review all flagged items.

## References and data context

The supplied notes identify ASSISTments response data as a schema reference, the `mirt` package as a MIRT reference, and response-time research as background for timing features. These references informed the project design; they do not mean the checked-in training data is real ASSISTments data or that this Random Forest bundle is an implementation of the `mirt` package.

## License

No license is specified. Add a license before redistributing the project.
