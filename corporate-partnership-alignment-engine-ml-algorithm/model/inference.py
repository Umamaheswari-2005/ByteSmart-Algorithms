"""Model inference only: safe artifact loading and recommendation scoring."""
from __future__ import annotations

import re
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.artifacts import load_bundle
from model.scoring import OBJECTIVE_DESCRIPTIONS, OBJECTIVE_WEIGHTS, objective_weights, score_pair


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


class MatchingModel:
    def __init__(self, meta, arrays, vectorizer=None):
        self.meta = meta
        self.sim = arrays["sim"]
        self.cov = arrays["cov"]
        self.aa = arrays["aa"]
        self.score = arrays["score"]
        self.uni_emb = arrays["uni_emb"]
        self.vectorizer = vectorizer
        self._st = None
        self._vocab_list = meta["skill_vocab"]
        self._skill_context = meta.get("skill_context", {})
        self._software_example_lookup = meta.get("software_example_lookup", {})
        self._verified_aliases = meta.get("skill_aliases", {})
        self._alias_provenance = meta.get("alias_provenance", {})
        self._vocab_mat = None
        self.skill_vectorizer = None
        self.cids, self.uids = meta["company_ids"], meta["university_ids"]
        self.cnames, self.unames = meta["company_names"], meta["university_names"]
        self.c_skills = [set(skills) for skills in meta["company_skills"]]
        self.u_skills = [set(skills) for skills in meta["university_skills"]]
        self._cindex = {company_id: i for i, company_id in enumerate(self.cids)}

    @classmethod
    def load_safe(cls, metadata_path: Path, arrays_path: Path):
        metadata, arrays, vectorizer = load_bundle(metadata_path, arrays_path)
        model = cls(metadata, arrays, vectorizer)
        expected = model.meta["weights"]["embed"] * model.sim + model.meta["weights"]["skill"] * model.cov + model.meta["weights"]["graph"] * model.aa
        if not np.allclose(model.score, expected, atol=1e-6, rtol=0):
            raise ValueError("Stored pair scores do not match their component arrays")
        return model

    @staticmethod
    def _check_k(k):
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")

    def score_pair(self, company_index, university_index, text_similarity=None, company_skills=None, university_skills=None, coverage_denominator=None):
        if text_similarity is None:
            text_similarity = float(self.sim[company_index, university_index])
        return score_pair(
            text_similarity,
            self.c_skills[company_index] if company_skills is None else company_skills,
            self.u_skills[university_index] if university_skills is None else university_skills,
            self.meta["skill_weight"], self.meta["weights"], coverage_denominator,
        )

    def _score_objective_pair(self, text_similarity, company_skills, university_skills, objective, coverage_denominator=None):
        return score_pair(
            text_similarity, company_skills, university_skills,
            self.meta["skill_weight"], objective_weights(objective), coverage_denominator,
        )

    def _objective_text(self, role, objective, index):
        profiles = self.meta.get(f"{role}_objective_texts", {})
        if objective not in profiles or index >= len(profiles[objective]):
            raise ValueError(f"Objective-specific {role} profile text is not present in this model artifact; retrain the model.")
        return profiles[objective][index]

    def _row(self, company_index, university_index, objective="balanced", text_similarity=None):
        if objective == "balanced":
            components = self.score_pair(company_index, university_index)
        else:
            components = self._score_objective_pair(
                text_similarity if text_similarity is not None else 0.0,
                self.c_skills[company_index], self.u_skills[university_index], objective,
            )
        result = {
            "university_id": self.uids[university_index],
            "university_name": self.unames[university_index],
            **{key: round(float(components[key]), 8) for key in ("score", "text_similarity", "skill_coverage", "graph_score")},
            "shared_skills": components["shared_skills"],
        }
        evidence = self.meta.get("university_research_evidence", [])
        if university_index < len(evidence):
            result["research_expenditure_evidence"] = evidence[university_index]
        result["partnership_objective"] = objective
        result["explanation"] = {
            "objective_rationale": OBJECTIVE_DESCRIPTIONS[objective],
            "components": {key: result[key] for key in ("text_similarity", "skill_coverage", "graph_score")},
            "weights": self.meta["weights"] if objective == "balanced" else objective_weights(objective),
            "shared_skills": result["shared_skills"],
            "confidence": "uncalibrated; ranking alignment is not partnership-success probability",
        }
        return result

    def recommend(self, company_id, k=5, objective="balanced"):
        self._check_k(k)
        objective_weights(objective)
        company_id = str(company_id)
        if company_id not in self._cindex:
            raise KeyError(f"Unknown company_id: {company_id}")
        i = self._cindex[company_id]
        if objective == "balanced":
            order = sorted(range(len(self.uids)), key=lambda j: (-float(self.score[i, j]), str(self.uids[j])))[:min(k, len(self.uids))]
            return [self._row(i, int(j), objective) for j in order]
        company_text = self._objective_text("company", objective, i)
        similarities = self._similarity_to_texts(company_text, [self._objective_text("university", objective, j) for j in range(len(self.uids))])
        scored = [self._score_objective_pair(float(similarities[j]), self.c_skills[i], self.u_skills[j], objective) for j in range(len(self.uids))]
        order = sorted(range(len(self.uids)), key=lambda j: (-scored[j]["score"], str(self.uids[j])))[:min(k, len(self.uids))]
        return [self._row(i, int(j), objective, float(similarities[j])) for j in order]

    def _embed_query(self, text):
        if not text.strip():
            return np.zeros(len(self.uids), dtype=np.float32)
        if self.meta["embedder"] == "tfidf":
            query_vector = self.vectorizer.transform([text]).toarray().astype(np.float32)
        else:
            if self._st is None:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(self.meta["st_model"])
            query_vector = np.asarray(self._st.encode([text], normalize_embeddings=True), dtype=np.float32)
        return cosine_to_unit(query_vector @ self.uni_emb.T, self.meta["embedder"])[0]

    def _similarity_to_texts(self, text, candidate_texts):
        if not text.strip():
            return np.zeros(len(candidate_texts), dtype=np.float32)
        if self.meta["embedder"] == "tfidf":
            query_vector = self.vectorizer.transform([text])
            candidate_vectors = self.vectorizer.transform(candidate_texts)
            return np.clip(np.asarray((candidate_vectors @ query_vector.T).toarray()).ravel(), 0.0, 1.0)
        if self._st is None:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(self.meta["st_model"])
        query_vector = np.asarray(self._st.encode([text], normalize_embeddings=True), dtype=np.float32)[0]
        candidate_vectors = np.asarray(self._st.encode(candidate_texts, normalize_embeddings=True), dtype=np.float32)
        return np.clip((candidate_vectors @ query_vector + 1.0) / 2.0, 0.0, 1.0)

    def map_skills(self, skills):
        vocabulary = set(self._vocab_list)
        mapping = {}
        for value in skills:
            skill = str(value).strip().casefold()
            if not skill:
                continue
            if skill in vocabulary:
                mapping[skill] = {"method": "exact", "confidence": "exact_lexical_not_probability", "matched": [skill], "onet_context": self._skill_context.get(skill, {})}
            elif skill in self._verified_aliases:
                targets = self._verified_aliases[skill]
                mapping[skill] = {"method": "alias", "confidence": "verified_alias_not_probability", "matched": targets, "provenance": self._alias_provenance.get(skill, {})}
            elif skill in self._software_example_lookup:
                mapping[skill] = {"method": "none", "confidence": "occupation_context_required", "matched": [], "contextual_candidates": self._software_example_lookup[skill]}
            else:
                mapping[skill] = {"method": "none", "confidence": "unmapped", "matched": []}
        return mapping

    def recommend_custom(self, description="", required_skills=(), k=5, objective="balanced", objective_fields=None):
        self._check_k(k)
        objective_weights(objective)
        description = normalize_text(description or "")
        skills = sorted({str(value).strip().casefold() for value in required_skills if str(value).strip()})
        if len(skills) > 200:
            raise ValueError("At most 200 distinct skills may be supplied")
        objective_fields = objective_fields or {}
        if objective == "balanced":
            if not skills and not description.strip():
                raise ValueError("Provide a description and/or required_skills")
            similarities = self._embed_query(description)
            candidate_texts = None
            query = description
        else:
            feature_keys = {
                "research_sponsorship": ("industry", "research_areas", "research_projects", "collaboration_interests"),
                "corporate_training": ("industry", "training_needs", "job_titles", "collaboration_interests"),
                "hiring_pipeline": ("industry", "required_skills", "job_titles", "technology_stack"),
            }[objective]
            query = " . ".join([description] + [str(objective_fields.get(key, "")) for key in feature_keys if objective_fields.get(key) and str(objective_fields.get(key)).strip()])
            query = normalize_text(query).strip(" .")
            candidate_texts = [self._objective_text("university", objective, j) for j in range(len(self.uids))]
            similarities = self._similarity_to_texts(query, candidate_texts)
            if not query and not skills:
                raise ValueError(f"Provide company profile features relevant to {objective}")
        mapping = self.map_skills(skills)
        mapped = {skill for item in mapping.values() for skill in item["matched"]}
        recommendations = []
        for j, university_skills in enumerate(self.u_skills):
            weights = self.meta["weights"] if objective == "balanced" else objective_weights(objective)
            components = score_pair(float(similarities[j]), mapped, university_skills, self.meta["skill_weight"], weights, coverage_denominator=len(skills))
            item = {
                "university_id": self.uids[j], "university_name": self.unames[j],
                **{key: round(float(components[key]), 8) for key in ("score", "text_similarity", "skill_coverage", "graph_score")},
                "shared_skills": components["shared_skills"],
                "partnership_objective": objective,
                "explanation": {
                    "objective_rationale": OBJECTIVE_DESCRIPTIONS[objective],
                    "components": {key: round(float(components[key]), 8) for key in ("text_similarity", "skill_coverage", "graph_score")},
                    "weights": weights,
                    "shared_skills": components["shared_skills"],
                    "confidence": "uncalibrated; ranking alignment is not partnership-success probability",
                },
            }
            evidence = self.meta.get("university_research_evidence", [])
            if j < len(evidence):
                item["research_expenditure_evidence"] = evidence[j]
            recommendations.append(item)
        recommendations.sort(key=lambda item: (-item["score"], str(item["university_id"])))
        return {
            "skill_mapping": mapping,
            "mapped_skills": sorted(skill for skill, item in mapping.items() if item["matched"]),
            "unmapped_skills": sorted(skill for skill, item in mapping.items() if not item["matched"]),
            "recommendations": recommendations[:min(k, len(recommendations))],
        }
