
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    APP_DIR
    / "model"
    / "psychometric-item-response-assessment-evaluator-model.pkl"
)

FEATURE_NAMES = [
    "n_responses",
    "p_value",
    "final_correct_rate",
    "hint_first_rate",
    "mean_log_rt",
    "sd_log_rt",
    "rt_gap_wrong_minus_right",
    "item_rest_corr",
    "prior_score_corr",
    "p_lower",
    "p_upper",
    "discrimination_index",
    "text_length",
    "n_options",
    "is_choose_1",
    "is_fill_in_1",
    "is_algebra",
    "n_skill_dims",
    "Q_dim1",
    "Q_dim2",
    "Q_dim3",
]

MULTIPLE_CHOICE_TYPES = {
    "choose_1",
    "choose1",
    "multiple_choice",
}

FILL_IN_TYPES = {
    "fill_in_1",
    "fill_in",
    "fill_in_blank",
}

ALGEBRA_TYPES = {"algebra"}

SUPPORTED_TYPES = (
    MULTIPLE_CHOICE_TYPES
    | FILL_IN_TYPES
    | ALGEBRA_TYPES
)

app = FastAPI(
    title="Psychometric Item-Response Assessment Evaluator",
    description=(
        "Supports old numeric input and real-world "
        "question/response input."
    ),
    version="2.1.0",
)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

with MODEL_PATH.open("rb") as f:
    MODEL_BUNDLE = pickle.load(f)


# ---------------- MODEL HELPERS ----------------

def norm_key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def collect_estimators(obj, prefix=""):
    found = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            name = f"{prefix}.{key}" if prefix else str(key)

            if hasattr(value, "predict"):
                found.append((name, value))

            if isinstance(value, dict):
                found.extend(collect_estimators(value, name))

    return found


ESTIMATORS = collect_estimators(MODEL_BUNDLE)


def get_estimator(aliases):
    keys = [
        (name, model, norm_key(name.split(".")[-1]))
        for name, model in ESTIMATORS
    ]

    for alias in aliases:
        alias = norm_key(alias)

        for _, model, key in keys:
            if key == alias:
                return model

    for alias in aliases:
        alias = norm_key(alias)

        for _, model, key in keys:
            if alias and alias in key:
                return model

    raise RuntimeError(
        f"Cannot find model for {aliases}. "
        f"Available estimator keys: "
        f"{[name for name, _ in ESTIMATORS]}"
    )


def as_float(value, default=0.0):
    try:
        number = float(value)
        return number if np.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def frame_for(features):
    return pd.DataFrame(
        [[features[name] for name in FEATURE_NAMES]],
        columns=FEATURE_NAMES,
    )


def predict_one(model, features):
    return model.predict(frame_for(features))[0]


def predict_proba(model, features):
    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(frame_for(features))[0]
    classes = getattr(model, "classes_", range(len(probabilities)))

    return {
        str(label): round(float(prob), 4)
        for label, prob in zip(classes, probabilities)
    }


def correlation(x, y):
    if len(x) < 2 or len(y) < 2 or len(x) != len(y):
        return None

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if np.std(x) == 0 or np.std(y) == 0:
        return None

    result = np.corrcoef(x, y)[0, 1]

    return float(result) if np.isfinite(result) else None


# ---------------- QUESTION TYPE VALIDATION ----------------

def validate_problem_type(problem_type):
    problem_type = str(problem_type).strip().lower()

    if problem_type not in SUPPORTED_TYPES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported problem_type: {problem_type}. "
                f"Supported types: {sorted(SUPPORTED_TYPES)}"
            ),
        )

    return problem_type


# ---------------- OLD NUMERIC INPUT FORMAT ----------------

def prepare_old_format(payload):
    missing = [
        key
        for key in ("p_value", "problem_type")
        if key not in payload
    ]

    if missing:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_fields": missing,
                "message": (
                    "Old format requires p_value and problem_type."
                ),
            },
        )

    problem_type = validate_problem_type(payload["problem_type"])

    features = {name: 0.0 for name in FEATURE_NAMES}

    for name in FEATURE_NAMES:
        if name in payload:
            features[name] = as_float(payload[name])

    # Derive question-type indicators from problem_type.
    features["is_choose_1"] = float(
        problem_type in MULTIPLE_CHOICE_TYPES
    )
    features["is_fill_in_1"] = float(
        problem_type in FILL_IN_TYPES
    )
    features["is_algebra"] = float(
        problem_type in ALGEBRA_TYPES
    )

    # Preserve explicitly supplied numeric indicators.
    for name in ("is_choose_1", "is_fill_in_1", "is_algebra"):
        if name in payload:
            features[name] = as_float(payload[name])

    # Non-choice items do not have answer options.
    if problem_type not in MULTIPLE_CHOICE_TYPES:
        features["n_options"] = 0.0

    return features, []


# -------- REAL-WORLD QUESTION + STUDENT RESPONSES FORMAT --------

def prepare_real_world_format(payload):
    required = [
        "question_id",
        "question_text",
        "answer_choices",
        "correct_answer",
        "responses",
    ]

    missing = [
        key for key in required
        if key not in payload
    ]

    if missing:
        raise HTTPException(
            status_code=422,
            detail={"missing_fields": missing},
        )

    question_text = str(payload["question_text"])
    choices = payload["answer_choices"]
    responses = payload["responses"]
    correct_answer = str(payload["correct_answer"]).strip()

    problem_type = validate_problem_type(
        payload.get("problem_type", "choose_1")
    )

    # answer_choices must always be a list.
    if not isinstance(choices, list):
        raise HTTPException(
            status_code=422,
            detail="answer_choices must be a list.",
        )

    # Multiple-choice questions require actual choices.
    if problem_type in MULTIPLE_CHOICE_TYPES and not choices:
        raise HTTPException(
            status_code=422,
            detail=(
                "answer_choices must be a non-empty list "
                "for choose_1 questions."
            ),
        )

    # Fill-in-the-blank questions must not have choices.
    if problem_type in FILL_IN_TYPES and choices:
        raise HTTPException(
            status_code=422,
            detail=(
                "answer_choices must be an empty list "
                "for fill_in_1 questions."
            ),
        )

    # Algebra questions use free-form answers in this API.
    if problem_type in ALGEBRA_TYPES and choices:
        raise HTTPException(
            status_code=422,
            detail=(
                "answer_choices must be an empty list "
                "for algebra questions."
            ),
        )

    if not isinstance(responses, list) or not responses:
        raise HTTPException(
            status_code=422,
            detail="responses must be a non-empty list.",
        )

    def is_correct(answer):
        return (
            str(answer).strip().casefold()
            == correct_answer.casefold()
        )

    rows = []

    for i, response in enumerate(responses):
        if not isinstance(response, dict):
            raise HTTPException(
                status_code=422,
                detail=f"responses[{i}] must be an object.",
            )

        if "submitted_answer" not in response:
            raise HTTPException(
                status_code=422,
                detail=f"responses[{i}] needs submitted_answer.",
            )

        final_answer = response.get(
            "final_answer",
            response["submitted_answer"],
        )

        first_answer = response.get(
            "first_attempt_answer",
            response["submitted_answer"],
        )

        row = dict(response)
        row["_correct"] = is_correct(final_answer)
        row["_first_correct"] = is_correct(first_answer)

        rows.append(row)

    n = len(rows)

    correct_flags = [
        float(row["_correct"])
        for row in rows
    ]

    p_value = float(np.mean(correct_flags))

    hints = [
        max(0.0, as_float(row.get("hints_used", 0)))
        for row in rows
    ]

    has_first_action = any(
        row.get("first_action") is not None
        for row in rows
    )

    if has_first_action:
        hint_rate = sum(
            str(row.get("first_action", "")).strip().lower()
            in {"hint", "show_hint", "request_hint"}
            for row in rows
        ) / n
    else:
        hint_rate = sum(
            value > 0 for value in hints
        ) / n

    # Input time is milliseconds; model feature is ln(seconds).
    timed = []

    for row in rows:
        ms = as_float(row.get("response_time_ms"), -1)

        if ms > 0:
            timed.append(
                (
                    float(np.log(ms / 1000.0)),
                    bool(row["_correct"]),
                )
            )

    log_times = [item[0] for item in timed]

    mean_rt = (
        float(np.mean(log_times))
        if log_times else None
    )

    sd_rt = (
        float(np.std(log_times))
        if len(log_times) >= 2 else None
    )

    correct_times = [
        t for t, ok in timed if ok
    ]

    wrong_times = [
        t for t, ok in timed if not ok
    ]

    rt_gap = (
        float(
            np.mean(wrong_times)
            - np.mean(correct_times)
        )
        if correct_times and wrong_times else None
    )

    # Correlation with previous student scores, if provided.
    prior_scores = []
    prior_correct = []

    for row in rows:
        if row.get("prior_score") is not None:
            prior_scores.append(
                as_float(row["prior_score"])
            )
            prior_correct.append(
                float(row["_correct"])
            )

    prior_corr = correlation(
        prior_scores,
        prior_correct,
    )

    # Estimate rest-score association when student history is provided.
    rest_scores = []
    rest_correct = []

    for row in rows:
        total_correct = row.get("student_total_correct")
        total_items = row.get("student_total_items")

        if total_correct is None or total_items is None:
            continue

        total_correct = as_float(total_correct, -1)
        total_items = as_float(total_items, -1)

        if total_items > 1 and total_correct >= 0:
            # Assumes totals include this item.
            rest_scores.append(
                (
                    total_correct - float(row["_correct"])
                ) / (total_items - 1)
            )

            rest_correct.append(
                float(row["_correct"])
            )

    item_rest_corr = correlation(
        rest_scores,
        rest_correct,
    )

    # Lower/upper group accuracy requires prior scores.
    scored = [
        (
            as_float(row["prior_score"]),
            float(row["_correct"]),
        )
        for row in rows
        if row.get("prior_score") is not None
    ]

    p_lower = None
    p_upper = None

    if len(scored) >= 4:
        scored.sort(key=lambda item: item[0])

        group_n = max(
            1,
            int(np.ceil(len(scored) * 0.27)),
        )

        p_lower = float(
            np.mean([
                item[1] for item in scored[:group_n]
            ])
        )

        p_upper = float(
            np.mean([
                item[1] for item in scored[-group_n:]
            ])
        )

    disc_index = (
        p_upper - p_lower
        if p_lower is not None and p_upper is not None
        else None
    )

    q1 = as_float(payload.get("Q_dim1", 0))
    q2 = as_float(payload.get("Q_dim2", 0))
    q3 = as_float(payload.get("Q_dim3", 0))

    is_algebra_text = bool(
        re.search(
            r"\b(solve|equation|algebra|variable|polynomial)\b"
            r"|[=+\-*/]",
            question_text,
            flags=re.IGNORECASE,
        )
    )

    features = {
        "n_responses": float(n),
        "p_value": p_value,
        "final_correct_rate": p_value,
        "hint_first_rate": float(hint_rate),

        "mean_log_rt": (
            mean_rt if mean_rt is not None else 0.0
        ),

        "sd_log_rt": (
            sd_rt if sd_rt is not None else 0.0
        ),

        "rt_gap_wrong_minus_right": (
            rt_gap if rt_gap is not None else 0.0
        ),

        "item_rest_corr": (
            item_rest_corr
            if item_rest_corr is not None else 0.0
        ),

        "prior_score_corr": (
            prior_corr if prior_corr is not None else 0.0
        ),

        "p_lower": (
            p_lower if p_lower is not None else 0.0
        ),

        "p_upper": (
            p_upper if p_upper is not None else 0.0
        ),

        "discrimination_index": (
            disc_index if disc_index is not None else 0.0
        ),

        "text_length": float(len(question_text)),

        # Only multiple-choice questions have options.
        "n_options": (
            float(len(choices))
            if problem_type in MULTIPLE_CHOICE_TYPES
            else 0.0
        ),

        "is_choose_1": float(
            problem_type in MULTIPLE_CHOICE_TYPES
        ),

        "is_fill_in_1": float(
            problem_type in FILL_IN_TYPES
        ),

        "is_algebra": float(
            problem_type in ALGEBRA_TYPES
            or is_algebra_text
        ),

        "n_skill_dims": float(
            sum(value != 0 for value in (q1, q2, q3))
        ),

        "Q_dim1": q1,
        "Q_dim2": q2,
        "Q_dim3": q3,
    }

    warnings = []

    if n < 30:
        warnings.append(
            "Fewer than 30 responses: estimates may be unstable; "
            "this is a practical warning, not a universal "
            "sample-size rule."
        )

    if prior_corr is None and item_rest_corr is None:
        warnings.append(
            "Student ability/history data is unavailable or "
            "insufficient. Some features cannot be calculated; "
            "zero fallbacks are used for model input and are "
            "not measured values."
        )

    if not timed:
        warnings.append(
            "No valid response times supplied; response-time "
            "features use zero fallbacks."
        )

    if (
        not has_first_action
        and any(value > 0 for value in hints)
    ):
        warnings.append(
            "first_action was not supplied. hint_first_rate "
            "uses hints_used as a proxy and cannot establish "
            "that a hint was the first action."
        )

    warnings.append(
        "Models were trained on synthetic item parameters. "
        "Real-world use requires evaluation and calibration "
        "on suitable real student data."
    )

    return features, warnings


# ---------------- PREDICTION LABELS ----------------

def difficulty_level(value):
    if value < -0.5:
        return "Easy"

    if value > 0.5:
        return "Hard"

    return "Moderate"


def discrimination_level(value):
    if value >= 1.0:
        return "High"

    if value >= 0.5:
        return "Moderate"

    return "Low"


def guessing_level(value):
    if value <= 0.10:
        return "Low"

    if value <= 0.25:
        return "Moderate"

    return "High"


# ---------------- BUILD PREDICTIONS ----------------

def build_predictions(features):
    difficulty_model = get_estimator([
        "difficulty_model",
        "difficulty_b_model",
        "difficulty_b",
        "difficulty",
    ])

    discrimination_model = get_estimator([
        "discrimination_model",
        "discrimination_a_model",
        "discrimination_a",
        "discrimination",
    ])

    guessing_model = get_estimator([
        "guessing_model",
        "guessing_c_model",
        "guessing_c",
        "guessing",
    ])

    quality_model = get_estimator([
        "flawed_classifier",
        "quality_classifier",
        "quality_model",
        "flawed_model",
        "flawed",
    ])

    validity_model = get_estimator([
        "validity_classifier",
        "validity_model",
        "validity",
    ])

    difficulty = float(
        predict_one(difficulty_model, features)
    )

    discrimination = float(
        predict_one(discrimination_model, features)
    )

    guessing = float(
        predict_one(guessing_model, features)
    )

    quality_class = predict_one(
        quality_model, features
    )

    validity_class = predict_one(
        validity_model, features
    )

    quality_probs = predict_proba(
        quality_model, features
    )

    validity_probs = predict_proba(
        validity_model, features
    )

    flawed_probability = None

    if quality_probs:
        for label, probability in quality_probs.items():
            if label.strip().lower() in {
                "1", "true", "flawed"
            }:
                flawed_probability = probability
                break

    if flawed_probability is None:
        flawed_probability = (
            1.0
            if str(quality_class).strip().lower()
            in {"1", "true", "flawed"}
            else 0.0
        )

    quality_class_text = (
        str(quality_class).strip().lower()
    )

    quality_label = (
        "Flawed"
        if quality_class_text in {"1", "true", "flawed"}
        else "0"
        if quality_class_text in {
            "0", "false", "not flawed"
        }
        else str(quality_class)
    )

    validity_labels = {
        "0": "Invalid",
        "1": "Questionable",
        "2": "Valid",
    }

    validity_label = validity_labels.get(
        str(validity_class),
        str(validity_class),
    )

    return {
        "difficulty": {
            "predicted_b": round(difficulty, 4),
            "level": difficulty_level(difficulty),
        },

        "discrimination": {
            "predicted_a": round(discrimination, 4),
            "level": discrimination_level(discrimination),
        },

        "guessing": {
            "predicted_c": round(guessing, 4),
            "level": guessing_level(guessing),
        },

        "quality_audit": {
            "predicted_class": quality_label,
            "flawed_probability": round(
                float(flawed_probability), 4
            ),
            "decision_threshold": 0.20,
            "recommendation": (
                "REVIEW"
                if flawed_probability >= 0.20
                else "RETAIN"
            ),
            "class_probabilities": quality_probs,
        },

        "validity_report": {
            "predicted_class": validity_label,
            "validity": validity_label,
            "class_probabilities": validity_probs,
        },
    }


# ---------------- API ROUTES ----------------

@app.get("/")
def root():
    return {
        "algorithm": (
            "Psychometric Item-Response Assessment Evaluator"
        ),
        "status": "running",
        "endpoint": "/predict",
        "supported_formats": [
            "old_numeric_features",
            "real_world_question_responses",
        ],
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_file_exists": MODEL_PATH.is_file(),
        "endpoint": "/predict",
    }


@app.post("/predict")
def predict(payload: dict):
    real_world_keys = {
        "question_id",
        "question_text",
        "answer_choices",
        "correct_answer",
        "responses",
    }

    try:
        if real_world_keys.intersection(payload.keys()):
            features, warnings = prepare_real_world_format(
                payload
            )

            responses = payload.get("responses", [])
            n = int(features["n_responses"])

            input_summary = {
                "input_format": (
                    "real_world_question_responses"
                ),
                "question_id": payload.get("question_id"),
                "question_text": payload.get("question_text"),
                "answer_choices": payload.get("answer_choices"),
                "correct_answer": payload.get("correct_answer"),
                "problem_type": payload.get(
                    "problem_type", "choose_1"
                ),
            }

            response_statistics = {
                "response_count": n,
                "correct_count": int(
                    round(features["p_value"] * n)
                ),
                "p_value": round(
                    features["p_value"], 4
                ),
                "final_correct_rate": round(
                    features["final_correct_rate"], 4
                ),
                "hint_rate": round(
                    features["hint_first_rate"], 4
                ),

                "has_ability_data": any(
                    row.get("prior_score") is not None
                    or (
                        row.get("student_total_correct")
                        is not None
                        and row.get("student_total_items")
                        is not None
                    )
                    for row in responses
                ),

                "has_response_time_data": any(
                    as_float(
                        row.get("response_time_ms"), -1
                    ) > 0
                    for row in responses
                ),
            }

        else:
            features, warnings = prepare_old_format(
                payload
            )

            input_summary = {
                "input_format": "old_numeric_features",
                "problem_type": payload.get("problem_type"),
            }

            response_statistics = {
                "response_count": int(
                    features["n_responses"]
                ),
                "p_value": round(
                    features["p_value"], 4
                ),
            }

        return {
            "status": "success",
            "algorithm": (
                "Psychometric Item-Response Assessment Evaluator"
            ),
            "input_summary": input_summary,
            "response_statistics": response_statistics,
            "predictions": build_predictions(features),
            "warnings": warnings,
        }

    except HTTPException:
        raise

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Prediction failed. Check the model bundle's "
                "estimator keys and trained feature names. "
                f"{type(exc).__name__}: {exc}"
            ),
        ) from exc


# ---------------- MAIN FUNCTION ----------------

def main():
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=9109,
        reload=False,
    )


if __name__ == "__main__":
    main()
