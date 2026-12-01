
"""
Exploratory Cold-Start Recommender Engine
Model testing and evaluation

Run from the recommender-system directory:
python3 Exploratory_Cold-Star_Recommender_Engine-test.py

Note:
Keyword relevance is a lightweight proxy, not a human-validated
recommendation accuracy metric.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE = (
    BASE_DIR
    / "exploratory-cold-star-recommender-engine-recommender-system-model.pkl"
)

TOP_N = 5


# Test cases include new courses that do not need ratings or history.
TEST_CASES = [
    {
        "name": "Generative AI",
        "title": "Introduction to Generative AI",
        "subject": "CS",
        "description": (
            "Learn artificial intelligence, generative models, "
            "large language models, and AI applications."
        ),
        "keywords": [
            "artificial intelligence", "generative ai",
            "machine learning", "language model",
        ],
    },
    {
        "name": "Climate Change",
        "title": "Climate Change and Sustainability",
        "subject": "ENVS",
        "description": (
            "Study climate systems, environmental impacts, "
            "sustainability, conservation, and global warming."
        ),
        "keywords": [
            "climate change", "sustainability",
            "global warming", "environmental",
        ],
    },
    {
        "name": "Cybersecurity",
        "title": "Introduction to Cybersecurity",
        "subject": "CS",
        "description": (
            "Learn network security, cryptography, information "
            "security, cyber threats, and secure computing."
        ),
        "keywords": [
            "security", "cryptography", "cyber",
            "information assurance", "network security",
        ],
    },
    {
        "name": "Data Science",
        "title": "Applied Data Science",
        "subject": "STAT",
        "description": (
            "Explore statistical analysis, data visualization, "
            "data mining, and extracting insights from datasets."
        ),
        "keywords": [
            "data science", "data analysis", "statistics",
            "data visualization", "data mining",
        ],
    },
    {
        "name": "Machine Learning",
        "title": "Machine Learning Fundamentals",
        "subject": "CS",
        "description": (
            "Study supervised learning, unsupervised learning, "
            "predictive models, classification, and regression."
        ),
        "keywords": [
            "machine learning", "supervised learning",
            "unsupervised learning", "classification", "regression",
        ],
    },
]


def stop(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def flatten_objects(obj):
    """Collect objects from a model bundle, including nested dictionaries."""
    objects = []
    seen = set()

    def visit(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        objects.append(value)

        if isinstance(value, dict):
            for child in value.values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    visit(obj)
    return objects


def load_model_components():
    if not MODEL_FILE.exists():
        stop(f"Model file not found: {MODEL_FILE}")

    print("=" * 68)
    print("EXPLORATORY COLD-START RECOMMENDER ENGINE - MODEL EVALUATION")
    print("=" * 68)
    print(f"Loading model: {MODEL_FILE.name}")

    try:
        with open(MODEL_FILE, "rb") as file:
            bundle = pickle.load(file)
    except Exception as exc:
        stop(f"Could not load the saved model: {exc}")

    objects = flatten_objects(bundle)

    vectorizers = [
        obj for obj in objects
        if callable(getattr(obj, "transform", None))
        and hasattr(obj, "vocabulary_")
    ]

    dataframes = [
        obj for obj in objects
        if isinstance(obj, pd.DataFrame)
        and len(obj) > 0
    ]

    if not vectorizers:
        stop("Could not find a fitted text vectorizer in the saved model.")

    if not dataframes:
        stop("Could not find the indexed course DataFrame in the saved model.")

    vectorizer = vectorizers[0]

    # Locate the course DataFrame using its title column.
    course_df = None
    title_col = None

    title_candidates = [
        "course_title", "Name", "Title", "Course Title", "course_title"
    ]

    for df in dataframes:
        for col in title_candidates:
            if col in df.columns:
                course_df = df
                title_col = col
                break
        if course_df is not None:
            break

    if course_df is None:
        stop("Could not identify the course title column in the model.")

    # Locate the stored document matrix using its row count and feature count.
    expected_features = len(vectorizer.vocabulary_)
    matrix = None

    for obj in objects:
        shape = getattr(obj, "shape", None)

        if shape is None or len(shape) != 2:
            continue

        if shape[0] == len(course_df) and shape[1] == expected_features:
            matrix = obj
            break

    if matrix is None:
        stop(
            "Could not identify the saved course TF-IDF matrix. "
            "Check the objects stored in the model pickle."
        )

    print("Model loaded successfully.")
    print(f"Indexed courses: {len(course_df)}")
    print(f"TF-IDF features: {expected_features}")
    print(f"Course matrix shape: {matrix.shape}")
    print("Model loading test: PASS")

    return vectorizer, course_df.reset_index(drop=True), matrix, title_col


def get_column(df, candidates):
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None


def prepare_course_text(title, subject, description):
    # Keep the same text-weighting approach used by the recommender:
    # title repeated three times and subject repeated twice.
    return " ".join(
        [title] * 3
        + [subject] * 2
        + [description]
    )


def evaluate_case(test, vectorizer, course_df, matrix, title_col):
    title = test["title"]
    subject = test["subject"]
    description = test["description"]

    query_text = prepare_course_text(title, subject, description)
    query_vector = vectorizer.transform([query_text])

    scores = cosine_similarity(query_vector, matrix).ravel()

    results = course_df.copy()
    results["similarity_score"] = scores

    # Do not recommend the exact same course title.
    results = results[
        results[title_col].astype(str).str.strip().str.casefold()
        != title.strip().casefold()
    ]

    # Only return courses with positive content similarity.
    results = results[results["similarity_score"] > 0]
    results = results.sort_values(
        "similarity_score", ascending=False
    ).head(TOP_N)

    if results.empty:
        return {
            "name": test["name"],
            "passed": False,
            "reason": "No related courses returned.",
            "results": results,
            "precision_proxy": 0.0,
        }

    # Build searchable text from the returned course information.
    text_columns = [
        col for col in [
            title_col,
            get_column(course_df, ["subject", "Subject"]),
            get_column(course_df, ["description", "Description"]),
        ]
        if col is not None
    ]

    searchable = results[text_columns].fillna("").astype(str).agg(
        " ".join, axis=1
    ).str.casefold()

    # Lightweight proxy: whether each result contains one or more
    # topic-related keywords. This is not ground-truth relevance.
    relevant_flags = searchable.apply(
        lambda text: any(
            keyword.casefold() in text
            for keyword in test["keywords"]
        )
    )

    relevance_proxy = float(relevant_flags.mean())
    scores_valid = bool(
        np.isfinite(results["similarity_score"]).all()
        and (results["similarity_score"] >= 0).all()
        and (results["similarity_score"] <= 1.000001).all()
    )

    count_valid = len(results) == TOP_N
    title_valid = not (
        results[title_col].astype(str).str.strip().str.casefold()
        == title.strip().casefold()
    ).any()

    passed = scores_valid and title_valid and len(results) > 0

    return {
        "name": test["name"],
        "passed": passed,
        "count_valid": count_valid,
        "scores_valid": scores_valid,
        "title_valid": title_valid,
        "results": results,
        "relevance_proxy": relevance_proxy,
        "relevant_flags": relevant_flags.tolist(),
    }


def main():
    vectorizer, course_df, matrix, title_col = load_model_components()

    total_passed = 0
    relevance_values = []

    print("\n" + "=" * 68)
    print("TEST RESULTS")
    print("=" * 68)

    for test in TEST_CASES:
        result = evaluate_case(
            test, vectorizer, course_df, matrix, title_col
        )

        print(f"\nTest: {result['name']}")
        print("-" * 50)

        if not result["passed"]:
            print(f"Status: FAIL - {result['reason']}")
            continue

        total_passed += 1
        print("Status: PASS")
        print(f"Requested recommendations: {TOP_N}")
        print(f"Recommendations returned: {len(result['results'])}")
        print(f"Scores valid (0 to 1): {result['scores_valid']}")
        print(f"Exact input title excluded: {result['title_valid']}")

        relevance = result["relevance_proxy"]
        relevance_values.append(relevance)
        print(
            "Keyword-based relevance proxy: "
            f"{relevance:.2%}"
        )

        for rank, (_, row) in enumerate(
            result["results"].iterrows(), start=1
        ):
            course_title = str(row[title_col])
            score = float(row["similarity_score"])

            print(f"  {rank}. {course_title}")
            print(f"     Similarity score: {score:.4f}")

    print("\n" + "=" * 68)
    print("OVERALL SUMMARY")
    print("=" * 68)
    print(f"Test scenarios: {len(TEST_CASES)}")
    print(f"Functional tests passed: {total_passed}/{len(TEST_CASES)}")
    print(
        "Functional pass rate: "
        f"{total_passed / len(TEST_CASES):.2%}"
    )

    if relevance_values:
        print(
            "Average keyword-based relevance proxy: "
            f"{np.mean(relevance_values):.2%}"
        )

    print("\nEvaluation notes:")
    print("- Similarity scores are not accuracy percentages.")
    print("- The keyword-based relevance proxy is a rough heuristic.")
    print("- Human-labelled relevance data is needed for stronger")
    print("  Precision@K, Recall@K, or NDCG evaluation.")
    print("- No student ratings or interaction history are required.")


if __name__ == "__main__":
    main()



# ============================================================
# EVALUATION METRICS STATUS
# ============================================================

def report_evaluation_metrics_status():
    print("\n" + "=" * 70)
    print("EVALUATION METRICS STATUS")
    print("=" * 70)

    print("\n1. RANKING EVALUATION METRICS")
    print("-" * 70)

    ranking_metrics = {
        "Precision@5": (
            "NOT EVALUATED",
            "Human-labelled relevance data is not yet available."
        ),
        "Recall@5": (
            "NOT EVALUATED",
            "Human-labelled relevance data is not yet available."
        ),
        "NDCG@5": (
            "NOT EVALUATED",
            "Human-labelled relevance data is not yet available."
        ),
    }

    for metric, (status, reason) in ranking_metrics.items():
        print(f"{metric:<18}: {status}")
        print(f"{'':18}  Reason: {reason}")

    print("\n2. CLASSIFICATION METRICS")
    print("-" * 70)

    classification_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
    ]

    for metric in classification_metrics:
        print(f"{metric:<18}: NOT APPLICABLE")

    print(
        "\nReason: The current system is a ranking-only recommender "
        "using TF-IDF and cosine similarity. It does not perform a "
        "defined classification task."
    )

    print("\n3. INTERPRETATION")
    print("-" * 70)
    print("- Functional tests check whether recommendations are returned correctly.")
    print("- Cosine similarity scores measure text similarity, not probabilities.")
    print("- Ranking metrics require human-labelled relevant and irrelevant courses.")
    print("- Classification metrics require a defined classification target and labels.")

    print("\nEvaluation status reported successfully.")
    print("=" * 70)


# Display evaluation status after the existing test results.
report_evaluation_metrics_status()
