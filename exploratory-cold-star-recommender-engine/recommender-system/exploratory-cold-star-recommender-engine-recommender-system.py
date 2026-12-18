"""Validated, in-memory TF-IDF course recommender. No executable model files are loaded."""
from __future__ import annotations

from collections import Counter
from html import unescape
import hashlib
import json
import re
from pathlib import Path
import os
import time
from typing import Any

import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "exploratory-cold-star-recommender-engine-dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / "exploratory-cold-star-recommender-engine-recommender-system-model.pkl"  # legacy artifact; never loaded
MIN_SIMILARITY = float(os.getenv("RECOMMENDER_MIN_SIMILARITY", "0.04"))
MODERATE_STRENGTH_THRESHOLD = float(os.getenv("RECOMMENDER_MODERATE_THRESHOLD", "0.12"))
STRONG_STRENGTH_THRESHOLD = float(os.getenv("RECOMMENDER_STRONG_THRESHOLD", "0.25"))
if not 0 <= MIN_SIMILARITY <= 1 or not 0 <= MODERATE_STRENGTH_THRESHOLD <= STRONG_STRENGTH_THRESHOLD <= 1:
    raise ValueError("Recommendation threshold configuration must satisfy 0 <= minimum <= 1 and 0 <= moderate <= strong <= 1.")
SYNONYMS = {
    "ai": "artificial intelligence", "ml": "machine learning", "cs": "computer science",
    "comp sci": "computer science", "cybersecurity": "cyber security", "cyber": "cyber security",
    "informatics": "information science", "stats": "statistics", "envs": "environmental studies",
    "climate change": "global warming climate", "bio": "biology", "chem": "chemistry",
}


def clean(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", unescape(str(value)).replace("\xa0", " ")).strip()


def normalize_text(value: Any) -> str:
    text = clean(value).casefold()
    for alias, normalized in sorted(SYNONYMS.items(), key=lambda pair: -len(pair[0])):
        text = re.sub(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized, text)
    text = re.sub(r"&", " and ", text)
    # Lightweight plural normalization keeps the dependency footprint small.
    tokens = re.findall(r"[a-z0-9]+", text)
    def singular(token: str) -> str:
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
            return token[:-1]
        return token
    return " ".join(singular(token) for token in tokens)


def find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    cols = {str(c).strip().casefold(): str(c) for c in df.columns}
    return next((cols[c.casefold()] for c in candidates if c.casefold() in cols), None)


def prepare_courses(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    raw.columns = [str(c).strip() for c in raw.columns]
    title_col = find_col(raw, ("Name", "Title", "Course Title", "course_title"))
    subject_col = find_col(raw, ("Subject",))
    desc_col = find_col(raw, ("Description",))
    if title_col is None:
        raise ValueError(f"CSV needs a course title column. Found: {list(raw.columns)}")
    fields = {"course_title": raw[title_col].map(clean), "subject": raw[subject_col].map(clean) if subject_col else "", "description": raw[desc_col].map(clean) if desc_col else ""}
    for target, candidates in {"Year": ("Year",), "Term": ("Term",), "YearTerm": ("YearTerm",), "Number": ("Number", "Course Number"), "Credit Hours": ("Credit Hours",), "Type": ("Type", "Delivery Type"), "Degree Attributes": ("Degree Attributes",), "Prerequisites": ("Prerequisites", "Prerequisite")}.items():
        col = find_col(raw, candidates)
        if col:
            fields[target] = raw[col].map(clean)
    courses = pd.DataFrame(fields)
    courses = courses[courses.course_title.ne("")].copy()
    courses["subject"] = courses.subject.str.upper().str.replace(r"\s+", "", regex=True)
    # Aggregate section rows and delivery modes. Normalized keys also collapse
    # capitalization-only variations while retaining distinct same-title courses.
    courses["_title_key"] = courses.course_title.map(normalize_text)
    courses["_description_key"] = courses.description.map(normalize_text)
    identity = [c for c in ("subject", "Number", "_title_key", "_description_key", "Year", "Term") if c in courses.columns]
    aggregate = {}
    for column in courses.columns:
        if column in identity:
            continue
        if column in {"course_title", "description"}:
            aggregate[column] = "first"
        else:
            aggregate[column] = lambda values: "; ".join(sorted({clean(value) for value in values if clean(value)}))
    courses = courses.groupby(identity, dropna=False, as_index=False).agg(aggregate)
    def make_course_id(row):
        identity_fields = ["subject", "Number", "_title_key", "Year", "Term"]
        # Number-less catalogs need description to distinguish same-title courses.
        if not clean(row.get("Number", "")):
            identity_fields.append("_description_key")
        identity_value = "|".join(clean(row.get(field, "")).casefold() for field in identity_fields)
        return "course:" + hashlib.sha256(identity_value.encode()).hexdigest()[:16]
    courses["course_id"] = courses.apply(make_course_id, axis=1)
    courses["combined_text"] = courses.apply(lambda r: normalize_text(" ".join([r.course_title] * 3 + [r.subject] * 2 + [r.description, r.get("Degree Attributes", ""), r.get("Prerequisites", "")])), axis=1)
    courses = courses.drop(columns=["_title_key", "_description_key"]).reset_index(drop=True)
    if courses.empty or not courses.combined_text.str.strip().any():
        raise ValueError("No usable course records found in the catalog.")
    return courses


def train_recommender(csv_path: Path = DATA_PATH, model_path: Path | None = None) -> dict:
    courses = prepare_courses(csv_path)
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=50000, sublinear_tf=True)
    matrix = vectorizer.fit_transform(courses.combined_text)
    catalog_hash = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()
    version_inputs = {"algorithm": "tfidf-cosine-v2", "catalog_sha256": catalog_hash, "sklearn_version": sklearn.__version__, "vectorizer": vectorizer.get_params(), "minimum_similarity": MIN_SIMILARITY, "moderate_threshold": MODERATE_STRENGTH_THRESHOLD, "strong_threshold": STRONG_STRENGTH_THRESHOLD, "synonyms": SYNONYMS}
    version_hash = hashlib.sha256(json.dumps(version_inputs, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return {"model_type": "tfidf_cosine_similarity", "model_version": f"tfidf-cosine-v2:{version_hash}", "vectorizer": vectorizer, "course_matrix": matrix, "courses": courses, "dataset_path": str(csv_path), "catalog_sha256": catalog_hash}


def load_recommender(model_path: Path = MODEL_PATH, csv_path: Path = DATA_PATH) -> dict:
    # Pickle can execute arbitrary code; always build from the validated CSV.
    manifest_path = Path(csv_path).with_suffix(".manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()
        if manifest.get("catalog_sha256") != actual:
            raise ValueError("Catalog integrity check failed: checksum does not match its manifest.")
    elif Path(csv_path) == DATA_PATH:
        raise ValueError("Catalog manifest is missing; run the catalog preprocessing command.")
    return train_recommender(csv_path)


def recommend_courses(course_title: str, subject: str = "", description: str = "", top_n: int = 5, model_bundle: dict | None = None, min_similarity: float = MIN_SIMILARITY, delivery_type: str | None = None, timeout_seconds: float | None = None) -> dict:
    course_title, subject, description = clean(course_title), clean(subject), clean(description)
    if not course_title or len(course_title) > 200 or len(subject) > 100 or len(description) > 5000:
        raise ValueError("course_title is required (max 200 chars); subject max 100 and description max 5000 chars.")
    if not isinstance(top_n, int) or not 1 <= top_n <= 20:
        raise ValueError("top_n must be between 1 and 20.")
    if not 0 <= min_similarity <= 1:
        raise ValueError("min_similarity must be between 0 and 1.")
    if delivery_type is not None and (not delivery_type.strip() or len(delivery_type) > 64):
        raise ValueError("delivery_type must be non-empty and at most 64 characters.")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")
    deadline = time.monotonic() + timeout_seconds if timeout_seconds is not None else None

    def check_deadline():
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("Recommendation exceeded its execution time limit.")

    bundle = model_bundle or load_recommender()
    courses = bundle["courses"]
    query = normalize_text(" ".join([course_title] * 3 + [subject] * 2 + [description]))
    query_vector = bundle["vectorizer"].transform([query])
    check_deadline()
    scores = cosine_similarity(query_vector, bundle["course_matrix"]).ravel()
    check_deadline()
    course_ids = courses["course_id"].tolist()
    # Sort using the compact ID list; materializing one pandas row per catalog
    # item here dominated local request time despite only returning a few rows.
    candidate_rows = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), course_ids[i]))
    check_deadline()
    selected, seen_ids, per_subject = [], set(), Counter()
    known_types = {t.casefold() for value in courses.get("Type", pd.Series(dtype=str)) for t in clean(value).split(";") if t.strip()}
    if delivery_type and delivery_type.casefold() not in known_types:
        raise ValueError("delivery_type is not present in the catalog.")
    title_norm, query_tokens = normalize_text(course_title), set(query.split())
    for idx in candidate_rows:
        if len(selected) % 16 == 0:
            check_deadline()
        row = courses.iloc[idx]
        if float(scores[idx]) < min_similarity:
            break
        identity = course_ids[idx]
        if identity in seen_ids or normalize_text(row.course_title) == title_norm:
            continue
        row_types = [x.strip() for x in clean(row.get("Type", "")).split(";") if x.strip()]
        if delivery_type and delivery_type.casefold() not in {x.casefold() for x in row_types}:
            continue
        dept = clean(row.get("subject", "")).upper()
        # Exposure cap reduces a single large department dominating a short list.
        if dept and per_subject[dept] >= max(2, (top_n + 1) // 2):
            continue
        row_tokens = set(clean(row.combined_text).split())
        overlap = sorted(query_tokens & row_tokens)
        score = float(scores[idx])
        strength = "strong" if score >= STRONG_STRENGTH_THRESHOLD else "moderate" if score >= MODERATE_STRENGTH_THRESHOLD else "weak"
        item = {"course_id": identity, "course_title": clean(row.course_title), "subject": dept, "description": clean(row.description), "similarity_score": round(score, 4), "strength": strength, "explanation": "Shared course concepts: " + ", ".join(overlap[:8]) if overlap else "Related catalog wording", "delivery_types": row_types}
        if clean(row.get("Number", "")):
            match = re.search(r"\d+", clean(row.get("Number", "")))
            if match:
                level_number = int(match.group())
                item["course_level"] = "introductory" if level_number < 200 else "intermediate" if level_number < 300 else "advanced"
        for field in ("Year", "Term", "YearTerm", "Number", "Credit Hours", "Degree Attributes", "Prerequisites"):
            if field in courses.columns and clean(row.get(field, "")):
                item[field] = clean(row[field])
        selected.append(item); seen_ids.add(identity)
        if dept: per_subject[dept] += 1
        if len(selected) == top_n: break
    return {"new_course": {"course_title": course_title, "subject": subject, "description": description}, "model_version": bundle.get("model_version", "unknown"), "recommendation_method": "TF-IDF cosine similarity with normalized aliases and department exposure cap", "similarity_threshold": min_similarity, "delivery_type_filter": delivery_type, "recommendations_found": len(selected), "related_courses": selected, "message": "Related courses ranked by content similarity." if selected else "No courses met the minimum similarity threshold."}


def precision_at_k(rankings: list[str], relevant: set[str], k: int) -> float:
    if k < 1: raise ValueError("k must be positive")
    return sum(item in relevant for item in rankings[:k]) / k


def recall_at_k(rankings: list[str], relevant: set[str], k: int) -> float:
    if k < 1: raise ValueError("k must be positive")
    return sum(item in relevant for item in rankings[:k]) / len(relevant) if relevant else 0.0


def ndcg_at_k(rankings: list[str], relevant: set[str], k: int) -> float:
    if k < 1: raise ValueError("k must be positive")
    import math
    dcg = sum(1 / math.log2(position + 2) for position, item in enumerate(rankings[:k]) if item in relevant)
    ideal = sum(1 / math.log2(position + 2) for position in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def evaluate_labels(labels_path: Path, k: int = 5) -> dict:
    """Evaluate human-judged JSONL rows: {query, ranked_ids, relevant_ids, bm25_ranked_ids?}."""
    rows = [json.loads(line) for line in Path(labels_path).read_text().splitlines() if line.strip()]
    if not rows: raise ValueError("No human relevance labels found")
    for row in rows:
        if "ranked_ids" not in row or "relevant_ids" not in row:
            raise ValueError("Each relevance row needs ranked_ids and relevant_ids")
    relevant = [set(row["relevant_ids"]) for row in rows]
    metrics = {"labelled_queries": len(rows), "k": k,
               "precision_at_k": sum(precision_at_k(row["ranked_ids"], rel, k) for row, rel in zip(rows, relevant)) / len(rows),
               "recall_at_k": sum(recall_at_k(row["ranked_ids"], rel, k) for row, rel in zip(rows, relevant)) / len(rows),
               "ndcg_at_k": sum(ndcg_at_k(row["ranked_ids"], rel, k) for row, rel in zip(rows, relevant)) / len(rows),
               "label_source": "provided human relevance judgments"}
    if all("bm25_ranked_ids" in row for row in rows):
        metrics["bm25_precision_at_k"] = sum(precision_at_k(row["bm25_ranked_ids"], rel, k) for row, rel in zip(rows, relevant)) / len(rows)
        metrics["bm25_recall_at_k"] = sum(recall_at_k(row["bm25_ranked_ids"], rel, k) for row, rel in zip(rows, relevant)) / len(rows)
        metrics["bm25_ndcg_at_k"] = sum(ndcg_at_k(row["bm25_ranked_ids"], rel, k) for row, rel in zip(rows, relevant)) / len(rows)
    return metrics


def bm25_rank(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[int]:
    """Small dependency-free BM25 baseline, returning document indices by rank."""
    tokenized = [normalize_text(doc).split() for doc in documents]
    qterms = set(normalize_text(query).split())
    if not tokenized: return []
    lengths = [len(doc) for doc in tokenized]
    avg_len = sum(lengths) / len(lengths) or 1
    doc_freq = Counter(term for doc in tokenized for term in set(doc))
    scores = []
    import math
    for i, doc in enumerate(tokenized):
        counts = Counter(doc); score = 0.0
        for term in qterms:
            tf = counts[term]
            if not tf: continue
            idf = math.log(1 + (len(tokenized) - doc_freq[term] + .5) / (doc_freq[term] + .5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / avg_len))
        scores.append(score)
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))

def compare_bm25(query: str, bundle: dict, top_n: int = 5) -> dict:
    courses = bundle["courses"]
    order = bm25_rank(query, courses["combined_text"].tolist())
    return {"baseline": "BM25", "ranked_course_ids": [courses.iloc[i].course_id for i in order[:top_n]], "human_quality": "not measured without relevance labels"}
