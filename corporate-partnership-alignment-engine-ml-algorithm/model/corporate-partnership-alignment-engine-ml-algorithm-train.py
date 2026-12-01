"""Corporate Partnership Alignment Engine training script.

Reads the three project CSV files from ../data and saves ONE pickle model directly
inside this model/ directory. No artifacts directory is created or used.

Scoring remains fixed and explainable:
    0.5 * text similarity + 0.3 * skill coverage + 0.2 * graph score
Synthetic partnership labels are not used to train these weights.
"""
import argparse
import pickle
import re
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PREFIX = "corporate-partnership-alignment-engine-ml-algorithm-"
MODEL_PATH = MODEL_DIR / (PREFIX + "model.pkl")

CONFIG = {
    "companies_csv": DATA_DIR / (PREFIX + "synthetic-company-dataset.csv"),
    "universities_csv": DATA_DIR / (PREFIX + "synthetic-university-dataset.csv"),
    "partnerships_csv": DATA_DIR / (PREFIX + "synthetic-partnership-history.csv"),
    "company_id": "company_id", "company_name": "company_name",
    "company_text_cols": ["industry", "company_description", "research_areas", "training_needs", "collaboration_interests"],
    "company_skill_col": "required_skills",
    "uni_id": "university_id", "uni_name": "university_name",
    "uni_text_cols": ["research_areas", "faculty_expertise", "academic_programs", "research_capability_summary"],
    "uni_skill_col": "graduate_skills",
    "p_company": "company_id", "p_uni": "university_id", "p_outcome": "synthetic_outcome_label",
    "p_positive_values": ["positive", "success", "successful", "1", "true", "high"],
    "w_embed": 0.5, "w_skill": 0.3, "w_graph": 0.2,
    "st_model": "all-MiniLM-L6-v2",
}

ABBREVIATIONS = {
    r"\bai\b": "artificial intelligence", r"\bml\b": "machine learning",
    r"\bdl\b": "deep learning", r"\bnlp\b": "natural language processing",
    r"\bllms?\b": "large language models",
}
SKILL_ALIASES = {
    "python": ["programming", "development environment software", "object or component oriented development software"],
    "java": ["programming", "development environment software", "object or component oriented development software"],
    "c++": ["programming", "development environment software", "object or component oriented development software"],
    "javascript": ["programming", "web platform development software", "development environment software"],
    "machine learning": ["data mining software", "analytical or scientific software", "programming"],
    "deep learning": ["data mining software", "analytical or scientific software", "programming"],
    "artificial intelligence": ["data mining software", "analytical or scientific software", "programming"],
    "data science": ["data mining software", "analytical or scientific software", "mathematics", "programming"],
    "data analysis": ["data mining software", "analytical or scientific software", "mathematics"],
    "statistics": ["analytical or scientific software", "mathematics"],
    "sql": ["database management system software", "database user interface and query software"],
    "cloud computing": ["cloud-based data access and sharing software", "operating system software"],
    "cybersecurity": ["information retrieval or search software", "operating system software", "network monitoring software"],
    "web development": ["web platform development software", "development environment software"],
}


def normalize_text(value):
    result = str(value or "")
    for pattern, replacement in ABBREVIATIONS.items():
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def check_columns(df, columns, name):
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns {missing}. Available columns: {list(df.columns)}")


def validate_ids(df, id_col, name):
    if df.empty:
        raise ValueError(f"{name} dataset is empty: {id_col}")
    if df[id_col].isna().any():
        raise ValueError(f"{name} dataset contains missing {id_col} values")
    if df[id_col].astype(str).duplicated().any():
        raise ValueError(f"{name} dataset contains duplicate {id_col} values")


def detect_sep(series):
    sample = series.dropna().astype(str).head(2000)
    for sep in ("|", ";", ","):
        if sample.str.contains(re.escape(sep)).any():
            return sep
    return ";"


def parse_skills(value, sep):
    if pd.isna(value):
        return set()
    return {item.strip().lower() for item in str(value).split(sep) if item.strip()}


def make_text(df, columns):
    combined = df[columns].fillna("").astype(str).agg(" . ".join, axis=1)
    return [normalize_text(value).strip(" .") for value in combined]


def cosine_to_unit(values, kind):
    if kind == "sentence-transformer":
        values = (values + 1.0) / 2.0
    return np.clip(values, 0.0, 1.0)


def build_embeddings(company_texts, university_texts, use_sentence_transformers):
    if use_sentence_transformers:
        try:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(CONFIG["st_model"])
            company_vectors = encoder.encode(company_texts, normalize_embeddings=True, show_progress_bar=False)
            university_vectors = encoder.encode(university_texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(company_vectors, dtype=np.float32), np.asarray(university_vectors, dtype=np.float32), "sentence-transformer", None
        except Exception as exc:
            print(f"[info] Sentence Transformers unavailable ({type(exc).__name__}); using TF-IDF instead.")
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    nonempty = [text for text in company_texts + university_texts if text.strip()]
    if not nonempty:
        raise ValueError("Both company and university text fields are empty; TF-IDF cannot be fitted.")
    vectorizer.fit(nonempty)
    company_vectors = vectorizer.transform(company_texts).toarray().astype(np.float32)
    university_vectors = vectorizer.transform(university_texts).toarray().astype(np.float32)
    return company_vectors, university_vectors, "tfidf", vectorizer


class MatchingModel:
    """In-memory model saved as one pickle file in model/."""
    def __init__(self, meta, arrays, vectorizer=None, skill_vectorizer=None):
        self.meta = meta
        self.sim = arrays["sim"]
        self.cov = arrays["cov"]
        self.aa = arrays["aa"]
        self.uni_emb = arrays["uni_emb"]
        self.vectorizer = vectorizer
        self.skill_vectorizer = skill_vectorizer
        self._st = None
        self._vocab_list = meta["skill_vocab"]
        self._vocab_mat = skill_vectorizer.transform(self._vocab_list) if skill_vectorizer is not None and self._vocab_list else None
        self.cids, self.uids = meta["company_ids"], meta["university_ids"]
        self.cnames, self.unames = meta["company_names"], meta["university_names"]
        self.c_skills = [set(skills) for skills in meta["company_skills"]]
        self.u_skills = [set(skills) for skills in meta["university_skills"]]
        weights = meta["weights"]
        self.score = weights["embed"] * self.sim + weights["skill"] * self.cov + weights["graph"] * self.aa
        self._cindex = {company_id: i for i, company_id in enumerate(self.cids)}

    @classmethod
    def fit(cls, use_st=True):
        for path in (CONFIG["companies_csv"], CONFIG["universities_csv"]):
            if not path.exists():
                raise FileNotFoundError(f"Required dataset not found: {path}")
        companies = pd.read_csv(CONFIG["companies_csv"])
        universities = pd.read_csv(CONFIG["universities_csv"])
        check_columns(companies, [CONFIG["company_id"], CONFIG["company_name"], CONFIG["company_skill_col"]] + CONFIG["company_text_cols"], "companies CSV")
        check_columns(universities, [CONFIG["uni_id"], CONFIG["uni_name"], CONFIG["uni_skill_col"]] + CONFIG["uni_text_cols"], "universities CSV")
        validate_ids(companies, CONFIG["company_id"], "companies")
        validate_ids(universities, CONFIG["uni_id"], "universities")

        cids = companies[CONFIG["company_id"]].astype(str).tolist()
        uids = universities[CONFIG["uni_id"]].astype(str).tolist()
        sep_c = detect_sep(companies[CONFIG["company_skill_col"]])
        sep_u = detect_sep(universities[CONFIG["uni_skill_col"]])
        company_skills = [parse_skills(value, sep_c) for value in companies[CONFIG["company_skill_col"]]]
        university_skills = [parse_skills(value, sep_u) for value in universities[CONFIG["uni_skill_col"]]]

        company_texts = make_text(companies, CONFIG["company_text_cols"])
        university_texts = make_text(universities, CONFIG["uni_text_cols"])
        ce, ue, kind, vectorizer = build_embeddings(company_texts, university_texts, use_st)
        sim = cosine_to_unit(ce @ ue.T, kind)
        empty_company = np.array([not text for text in company_texts])
        empty_university = np.array([not text for text in university_texts])
        sim[empty_company, :] = 0.0
        sim[:, empty_university] = 0.0

        vocab = sorted(set().union(*company_skills, *university_skills))
        skill_index = {skill: i for i, skill in enumerate(vocab)}
        company_matrix = np.zeros((len(cids), len(vocab)), dtype=np.float32)
        university_matrix = np.zeros((len(uids), len(vocab)), dtype=np.float32)
        graph = nx.Graph()
        for i, skills in enumerate(company_skills):
            company_node = ("C", cids[i])
            graph.add_node(company_node)
            for skill in skills:
                skill_node = ("S", skill)
                graph.add_edge(company_node, skill_node)
                company_matrix[i, skill_index[skill]] = 1.0
        for i, skills in enumerate(university_skills):
            university_node = ("U", uids[i])
            graph.add_node(university_node)
            for skill in skills:
                skill_node = ("S", skill)
                graph.add_edge(university_node, skill_node)
                university_matrix[i, skill_index[skill]] = 1.0
        degree = np.array([graph.degree(("S", skill)) for skill in vocab], dtype=np.float32)
        skill_weights = 1.0 / np.log(degree + 1.5) if len(vocab) else np.array([], dtype=np.float32)
        cov = (company_matrix @ university_matrix.T) / np.maximum(company_matrix.sum(axis=1, keepdims=True), 1.0)
        aa = (company_matrix * skill_weights) @ university_matrix.T if len(vocab) else np.zeros((len(cids), len(uids)), dtype=np.float32)
        aa_max = float(aa.max()) if aa.size and aa.max() > 0 else 1.0
        aa = aa / aa_max
        skill_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(vocab) if vocab else None
        aliases = {key: [term for term in values if term in skill_index] for key, values in SKILL_ALIASES.items()}
        aliases = {key: values for key, values in aliases.items() if values}

        meta = {
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "embedder": kind, "st_model": CONFIG["st_model"],
            "weights": {"embed": CONFIG["w_embed"], "skill": CONFIG["w_skill"], "graph": CONFIG["w_graph"]},
            "company_ids": cids, "university_ids": uids,
            "company_names": companies[CONFIG["company_name"]].astype(str).tolist(),
            "university_names": universities[CONFIG["uni_name"]].astype(str).tolist(),
            "company_skills": [sorted(skills) for skills in company_skills],
            "university_skills": [sorted(skills) for skills in university_skills],
            "skill_weight": {skill: float(skill_weights[i]) for skill, i in skill_index.items()},
            "aa_max": aa_max, "skill_vocab": vocab, "skill_aliases": aliases,
            "aliases_defined": len(SKILL_ALIASES), "graph_nodes": graph.number_of_nodes(),
            "graph_edges": graph.number_of_edges(), "skill_separators": {"company": sep_c, "university": sep_u},
            "companies_without_text": int(empty_company.sum()), "universities_without_text": int(empty_university.sum()),
        }
        arrays = {"sim": sim.astype(np.float32), "cov": cov.astype(np.float32), "aa": aa.astype(np.float32), "uni_emb": ue}
        return cls(meta, arrays, vectorizer, skill_vectorizer)

    def save(self):
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with MODEL_PATH.open("wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved model directly to: {MODEL_PATH}")

    @classmethod
    def load(cls):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Saved model not found: {MODEL_PATH}. Run: python model/train.py --tfidf")
        with MODEL_PATH.open("rb") as file:
            model = pickle.load(file)
        if not isinstance(model, cls):
            raise TypeError("The pickle file does not contain a compatible MatchingModel.")
        return model

    @staticmethod
    def _check_k(k):
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")

    def _row(self, company_index, university_index):
        return {
            "university_id": self.uids[university_index], "university_name": self.unames[university_index],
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
            if self._st is None:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(self.meta["st_model"])
            query_vector = np.asarray(self._st.encode([text], normalize_embeddings=True), dtype=np.float32)
        return cosine_to_unit(query_vector @ self.uni_emb.T, self.meta["embedder"])[0]

    def map_skills(self, skills, fuzzy_threshold=0.6):
        vocab = set(self._vocab_list)
        mapping = {}
        for skill in skills:
            if skill in vocab:
                mapping[skill] = {"method": "exact", "matched": [skill]}
            elif skill in self.meta["skill_aliases"]:
                mapping[skill] = {"method": "alias", "matched": list(self.meta["skill_aliases"][skill])}
            else:
                best = None
                if self._vocab_mat is not None:
                    similarities = (self.skill_vectorizer.transform([skill]) @ self._vocab_mat.T).toarray()[0]
                    if len(similarities):
                        index = int(np.argmax(similarities))
                        if similarities[index] >= fuzzy_threshold:
                            best = (self._vocab_list[index], float(similarities[index]))
                mapping[skill] = ({"method": "fuzzy", "matched": [best[0]], "similarity": round(best[1], 3)}
                                  if best else {"method": "none", "matched": []})
        return mapping

    def recommend_custom(self, description="", required_skills=(), k=5):
        self._check_k(k)
        description = normalize_text(description or "")
        skills = sorted({str(skill).strip().lower() for skill in required_skills if skill and str(skill).strip()})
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
                covered_count = sum(1 for skill in skills if mapping[skill]["matched"] and set(mapping[skill]["matched"]) & university_skills)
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
                "score": round(float(scores[j]), 4), "text_similarity": round(float(similarities[j]), 4),
                "skill_coverage": round(float(coverage[j]), 4), "graph_score": round(float(graph_scores[j]), 4),
                "shared_skills": shared_all[j],
            } for j in map(int, order)],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Corporate Partnership Alignment Engine")
    parser.add_argument("--tfidf", action="store_true", help="Use TF-IDF and avoid loading Sentence Transformers")
    args = parser.parse_args()
    started = time.time()
    trained_model = MatchingModel.fit(use_st=not args.tfidf)
    trained_model.save()
    info = trained_model.meta
    print(f"Embedder        : {info['embedder']}")
    print(f"Companies       : {len(info['company_ids'])} ({info['companies_without_text']} without text)")
    print(f"Universities    : {len(info['university_ids'])} ({info['universities_without_text']} without text)")
    print(f"Skill separators: {info['skill_separators']}")
    print(f"Graph           : {info['graph_nodes']} nodes, {info['graph_edges']} edges")
    print(f"Weights         : {info['weights']}")
    print(f"Skill vocabulary: {len(info['skill_vocab'])}")
    print(f"Skill aliases   : {len(info['skill_aliases'])}/{info['aliases_defined']} resolved")
    print(f"Training time   : {time.time() - started:.2f} seconds")
    print("Note: scores use fixed weights; synthetic outcome labels are not proof of real-world success.")
