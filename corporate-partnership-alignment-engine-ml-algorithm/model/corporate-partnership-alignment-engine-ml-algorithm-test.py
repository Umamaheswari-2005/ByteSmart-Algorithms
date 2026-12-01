"""Standalone tests for the Corporate Partnership Alignment Engine.

Loads the saved pickle directly. This file does NOT import train.py.
Run from the project root:
    python3 model/Corporate-Partnership-Alignment-Engine-ML-Algorithm-test.py
"""
import pickle
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(__file__).resolve().parent / "corporate-partnership-alignment-engine-ml-algorithm-model.pkl"
PREFIX = "corporate-partnership-alignment-engine-ml-algorithm-"
CONFIG = {
    "partnerships_csv": ROOT / "data" / (PREFIX + "synthetic-partnership-history.csv"),
    "p_company": "company_id",
    "p_uni": "university_id",
    "p_outcome": "synthetic_outcome_label",
}
ABBREVIATIONS = {
    r"\bai\b": "artificial intelligence", r"\bml\b": "machine learning",
    r"\bdl\b": "deep learning", r"\bnlp\b": "natural language processing",
    r"\bllms?\b": "large language models",
}


def normalize_text(value):
    result = str(value or "")
    for pattern, replacement in ABBREVIATIONS.items():
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def cosine_to_unit(values, kind):
    if kind == "sentence-transformer":
        values = (values + 1.0) / 2.0
    return np.clip(values, 0.0, 1.0)


# The class name is intentionally present in this file so pickle files created
# by running `python3 model/train.py` (where the class is __main__.MatchingModel)
# can be loaded without importing train.py.
class MatchingModel:
    """Inference methods needed by tests; model parameters come from the pickle."""

    @staticmethod
    def _check_k(k):
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")

    def _row(self, company_index, university_index):
        return {
            "university_id": self.uids[university_index],
            "university_name": self.unames[university_index],
            "score": round(float(self.score[company_index, university_index]), 4),
            "text_similarity": round(float(self.sim[company_index, university_index]), 4),
            "skill_coverage": round(float(self.cov[company_index, university_index]), 4),
            "graph_score": round(float(self.aa[company_index, university_index]), 4),
            "shared_skills": sorted(self.c_skills[company_index] & self.u_skills[university_index]),
        }

    def recommend(self, company_id, k=5):
        self._check_k(k)
        company_id = str(company_id)
        if company_id not in self._cindex:
            raise KeyError(f"Unknown company_id: {company_id}")
        i = self._cindex[company_id]
        order = np.argsort(-self.score[i], kind="stable")[:min(k, len(self.uids))]
        return [self._row(i, int(j)) for j in order]

    def _embed_query(self, text):
        if not text.strip():
            return np.zeros(len(self.uids), dtype=np.float32)
        if self.meta["embedder"] == "tfidf":
            query_vector = self.vectorizer.transform([text]).toarray().astype(np.float32)
        else:
            if getattr(self, "_st", None) is None:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(self.meta["st_model"])
            query_vector = np.asarray(self._st.encode([text], normalize_embeddings=True), dtype=np.float32)
        return cosine_to_unit(query_vector @ self.uni_emb.T, self.meta["embedder"])[0]

    def map_skills(self, skills, fuzzy_threshold=0.6):
        vocab = set(self._vocab_list)
        mapping = {}
        for skill in skills:
            skill = str(skill).strip().lower()
            if skill in vocab:
                mapping[skill] = {"method": "exact", "matched": [skill]}
            elif skill in self.meta["skill_aliases"]:
                mapping[skill] = {"method": "alias", "matched": list(self.meta["skill_aliases"][skill])}
            else:
                best = None
                if getattr(self, "_vocab_mat", None) is not None:
                    similarities = (self.skill_vectorizer.transform([skill]) @ self._vocab_mat.T).toarray()[0]
                    if len(similarities):
                        index = int(np.argmax(similarities))
                        if similarities[index] >= fuzzy_threshold:
                            best = (self._vocab_list[index], float(similarities[index]))
                mapping[skill] = (
                    {"method": "fuzzy", "matched": [best[0]], "similarity": round(best[1], 3)}
                    if best else {"method": "none", "matched": []}
                )
        return mapping

    def recommend_custom(self, description="", required_skills=(), k=5):
        self._check_k(k)
        description = normalize_text(description or "")
        skills = sorted({str(s).strip().lower() for s in required_skills if s and str(s).strip()})
        if not skills and not description.strip():
            raise ValueError("Provide a description and/or required_skills")
        similarities = self._embed_query(description)
        mapping = self.map_skills(skills)
        target_skills = {target for item in mapping.values() for target in item["matched"]}
        coverage = np.zeros(len(self.uids), dtype=np.float32)
        graph_scores = np.zeros(len(self.uids), dtype=np.float32)
        shared_all = []
        for j, university_skills in enumerate(self.u_skills):
            if skills:
                covered_count = sum(
                    1 for skill in skills
                    if mapping[skill]["matched"] and set(mapping[skill]["matched"]) & university_skills
                )
                coverage[j] = covered_count / len(skills)
            shared = target_skills & university_skills
            shared_all.append(sorted(shared))
            graph_scores[j] = sum(self.meta["skill_weight"].get(skill, 0.0) for skill in shared)
        graph_scores = np.clip(graph_scores / self.meta["aa_max"], 0.0, 1.0)
        weights = self.meta["weights"]
        scores = weights["embed"] * similarities + weights["skill"] * coverage + weights["graph"] * graph_scores
        order = np.argsort(-scores, kind="stable")[:min(k, len(self.uids))]
        return {
            "skill_mapping": mapping,
            "unmapped_skills": [skill for skill, result in mapping.items() if not result["matched"]],
            "recommendations": [{
                "university_id": self.uids[j], "university_name": self.unames[j],
                "score": round(float(scores[j]), 4),
                "text_similarity": round(float(similarities[j]), 4),
                "skill_coverage": round(float(coverage[j]), 4),
                "graph_score": round(float(graph_scores[j]), 4),
                "shared_skills": shared_all[j],
            } for j in map(int, order)],
        }


def print_recommendations(title, recommendations):
    print(f"\n{title}")
    if not recommendations:
        print("  No recommendations returned.")
        return False
    previous_score = float("inf")
    for rank, item in enumerate(recommendations, 1):
        score = float(item["score"])
        if not 0.0 <= score <= 1.0 or score > previous_score + 1e-8:
            raise AssertionError("Scores must be between 0 and 1 and sorted descending.")
        previous_score = score
        print(f"  {rank}. {item['university_name']} | ID={item['university_id']} | Score={score:.4f}")
        print(f"     Text={item['text_similarity']:.4f} | Skill coverage={item['skill_coverage']:.4f} | Graph={item['graph_score']:.4f}")
        print(f"     Shared skills: {item.get('shared_skills', [])}")
    print(f"  [PASS] {len(recommendations)} recommendations; scores valid and sorted.")
    return True


def main():
    if not MODEL_PATH.exists():
        print(f"Model pickle not found: {MODEL_PATH}")
        print("Train the model first, then run this test script again.")
        return 1

    # Load the pickle directly here. No import from train.py.
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)

    print("=" * 76)
    print("CORPORATE PARTNERSHIP ALIGNMENT ENGINE - TESTS")
    print(f"Loaded model embedder: {model.meta['embedder']}")
    print(f"Companies: {len(model.cids)} | Universities: {len(model.uids)}")
    print("=" * 76)
    passed = failed = 0

    company_strength = model.score.max(axis=1)
    ordered = list(company_strength.argsort())
    chosen = [("LOWEST-SCORE COMPANY", int(ordered[0])),
              ("AVERAGE COMPANY", int(ordered[len(ordered) // 2])),
              ("BEST-SCORE COMPANY", int(ordered[-1]))]
    for label, index in chosen:
        company_id = model.cids[index]
        started = time.perf_counter()
        try:
            recs = model.recommend(company_id, k=5)
            print(f"\n{label}: {model.cnames[index]} (ID={company_id})")
            print(f"  Response time: {time.perf_counter() - started:.6f} seconds")
            print_recommendations("  Top recommendations", recs)
            passed += 1
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {label}: {type(exc).__name__}: {exc}")

    custom_cases = [
        ("BEST-ALIGNED PROFILE", "AI and machine learning research, data science, software development and analytics", ["python", "machine learning", "data science", "statistics"]),
        ("AVERAGE PROFILE", "Corporate training and applied research collaboration for business analytics and programming", ["programming", "data analysis", "sql"]),
        ("UNRELATED SKILLS", "Specialized collaboration needs in unrelated fields", ["underwater basket weaving", "ancient manuscript restoration"]),
        ("MINIMAL VALID PROFILE", "University partnership for research and workforce training", []),
    ]
    for label, description, skills in custom_cases:
        started = time.perf_counter()
        try:
            result = model.recommend_custom(description=description, required_skills=skills, k=5)
            print(f"\nCUSTOM PROFILE: {label}")
            print(f"  Response time: {time.perf_counter() - started:.6f} seconds")
            print(f"  Skill mapping: {result['skill_mapping']}")
            print(f"  Unmapped skills: {result['unmapped_skills']}")
            print_recommendations("  Top recommendations", result["recommendations"])
            passed += 1
        except Exception as exc:
            failed += 1
            print(f"[FAIL] CUSTOM PROFILE: {label}: {type(exc).__name__}: {exc}")

    for description, skills, k, expected, label in [
        (None, None, 5, KeyError, "unknown company ID rejected"),
        ("", [], 5, ValueError, "empty custom profile rejected"),
    ]:
        try:
            if label.startswith("unknown"):
                model.recommend("__UNKNOWN_COMPANY_ID__", k=k)
            else:
                model.recommend_custom(description=description, required_skills=skills, k=k)
            raise AssertionError("Expected validation error was not raised")
        except expected:
            print(f"[PASS] {label}")
            passed += 1
        except Exception as exc:
            print(f"[FAIL] {label}: {exc}")
            failed += 1

    try:
        model.recommend(model.cids[0], k=0)
        raise AssertionError("k=0 should be rejected")
    except ValueError:
        print("[PASS] invalid k rejected")
        passed += 1
    except Exception as exc:
        print(f"[FAIL] invalid k check: {exc}")
        failed += 1

    partnership_path = CONFIG["partnerships_csv"]
    if partnership_path.exists():
        history = pd.read_csv(partnership_path)
        required = [CONFIG["p_company"], CONFIG["p_uni"]]
        missing = [column for column in required if column not in history.columns]
        if missing:
            print(f"[WARN] Partnership-history sanity check skipped; missing columns: {missing}")
        else:
            valid = history[CONFIG["p_company"]].astype(str).isin(set(model.cids)) & history[CONFIG["p_uni"]].astype(str).isin(set(model.uids))
            print(f"\nPartnership history rows: {len(history)}; rows referencing known IDs: {int(valid.sum())}")
            if CONFIG["p_outcome"] in history.columns:
                print("Note: outcome labels are synthetic, not real-world predictive accuracy.")
    else:
        print(f"\n[INFO] Partnership-history CSV not found; skipped: {partnership_path}")

    print("\n" + "=" * 76)
    print(f"TEST SUMMARY: {passed} passed, {failed} failed")
    print("These tests check code behavior and ranking consistency, not real-world partnership success.")
    print("=" * 76)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
