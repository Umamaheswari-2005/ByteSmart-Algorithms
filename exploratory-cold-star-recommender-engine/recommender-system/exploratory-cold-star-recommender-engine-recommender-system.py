"""TF-IDF + cosine-similarity course recommender."""
from pathlib import Path
import pickle
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "exploratory-cold-star-recommender-engine-dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / "exploratory-cold-star-recommender-engine-recommender-system-model.pkl"

def clean(value: Any) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).strip().split())

def find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    cols = {str(c).strip().casefold(): str(c) for c in df.columns}
    for candidate in candidates:
        if candidate.casefold() in cols:
            return cols[candidate.casefold()]
    return None

def prepare_courses(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV not found: {csv_path}. Put your preprocessed course catalog in the data/ folder."
        )
    raw = pd.read_csv(csv_path)
    raw.columns = [str(c).strip() for c in raw.columns]
    title_col = find_col(raw, ("Name", "Title", "Course Title", "course_title"))
    subject_col = find_col(raw, ("Subject", "subject"))
    description_col = find_col(raw, ("Description", "description"))
    if title_col is None:
        raise ValueError(f"CSV needs a course title column such as 'Name'. Found: {list(raw.columns)}")

    courses = pd.DataFrame({
        "course_title": raw[title_col].map(clean),
        "subject": raw[subject_col].map(clean) if subject_col else "",
        "description": raw[description_col].map(clean) if description_col else "",
    })
    for field in ("Year", "Term", "YearTerm", "Number", "Credit Hours", "Type", "Degree Attributes"):
        col = find_col(raw, (field,))
        if col:
            courses[field] = raw[col]

    courses = courses[courses["course_title"].ne("")].copy()
    courses = courses.drop_duplicates(
        subset=["course_title", "subject", "description"], keep="first"
    ).reset_index(drop=True)
    if courses.empty:
        raise ValueError("No usable course titles were found in the CSV.")

    # Heuristic weighting: repeat title and subject to give them more influence.
    courses["combined_text"] = (
        (courses["course_title"] + " ") * 3
        + (courses["subject"] + " ") * 2
        + courses["description"]
    ).str.strip()
    return courses

def train_recommender(csv_path: Path = DATA_PATH, model_path: Path = MODEL_PATH) -> dict:
    courses = prepare_courses(csv_path)
    vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2),
        max_features=50000, sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(courses["combined_text"])
    bundle = {
        "model_type": "tfidf_cosine_similarity",
        "vectorizer": vectorizer,
        "course_matrix": matrix,
        "courses": courses,
        "dataset_path": str(csv_path),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    return {
        "model_path": str(model_path),
        "courses_indexed": len(courses),
        "vocabulary_size": len(vectorizer.vocabulary_),
    }

def load_recommender(model_path: Path = MODEL_PATH, csv_path: Path = DATA_PATH) -> dict:
    if model_path.exists():
        try:
            with model_path.open("rb") as f:
                bundle = pickle.load(f)
            if {"vectorizer", "course_matrix", "courses"}.issubset(bundle):
                return bundle
        except (pickle.UnpicklingError, EOFError, AttributeError, ValueError):
            pass
    train_recommender(csv_path, model_path)
    with model_path.open("rb") as f:
        return pickle.load(f)

def recommend_courses(
    course_title: str, subject: str = "", description: str = "",
    top_n: int = 5, model_bundle: dict | None = None
) -> dict:
    if not course_title or not course_title.strip():
        raise ValueError("course_title must not be empty.")
    if not 1 <= top_n <= 20:
        raise ValueError("top_n must be between 1 and 20.")

    bundle = model_bundle or load_recommender()
    courses = bundle["courses"]
    query = (
        (clean(course_title) + " ") * 3
        + (clean(subject) + " ") * 2
        + clean(description)
    ).strip()
    query_vec = bundle["vectorizer"].transform([query])
    scores = cosine_similarity(query_vec, bundle["course_matrix"]).ravel()
    ranked = scores.argsort()[::-1]
    results = []
    for idx in ranked:
        row = courses.iloc[int(idx)]
        title = clean(row["course_title"])
        if title.casefold() == clean(course_title).casefold() or scores[idx] <= 0:
            continue
        item = {
            "course_title": title,
            "subject": clean(row.get("subject", "")),
            "description": clean(row.get("description", "")),
            "similarity_score": round(float(scores[idx]), 4),
        }
        for field in ("Year", "Term", "YearTerm", "Number", "Credit Hours", "Type", "Degree Attributes"):
            if field in courses.columns and pd.notna(row.get(field)):
                value = row[field]
                item[field] = value.item() if hasattr(value, "item") else value
        results.append(item)
        if len(results) >= top_n:
            break

    return {
        "new_course": {
            "course_title": clean(course_title),
            "subject": clean(subject),
            "description": clean(description),
        },
        "recommendation_method": "TF-IDF vectorization with cosine similarity",
        "recommendations_found": len(results),
        "related_courses": results,
        "message": "Related courses ranked by content similarity." if results
                   else "No sufficiently similar courses were found in the catalog.",
    }

if __name__ == "__main__":
    print("Recommender model trained and saved:")
    for key, value in train_recommender().items():
        print(f"{key}: {value}")
