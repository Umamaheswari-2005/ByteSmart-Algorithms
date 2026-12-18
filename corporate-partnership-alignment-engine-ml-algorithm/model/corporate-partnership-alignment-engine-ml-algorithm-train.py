"""Corporate Partnership Alignment Engine training script.

Reads the profile, O*NET, and HERD features and saves a safe JSON/NPZ bundle.

Scoring remains fixed and explainable:
    0.5 * text similarity + 0.3 * skill coverage + 0.2 * graph score
Synthetic partnership labels are not used to train these weights.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from model.scoring import OBJECTIVE_WEIGHTS, occupation_idf_weights, score_pair
from model.artifacts import load_bundle, save_bundle
PREFIX = "corporate-partnership-alignment-engine-ml-algorithm-"
MODEL_METADATA_PATH = MODEL_DIR / (PREFIX + "model.json")
MODEL_ARRAYS_PATH = MODEL_DIR / (PREFIX + "model.npz")
ONET_CATALOG_PATH = DATA_DIR / "onet-matching-catalog.csv"
SKILL_ALIAS_PATH = DATA_DIR / "verified-skill-aliases.csv"
SYNTHETIC_COMPANIES_PATH = DATA_DIR / (PREFIX + "synthetic-company-dataset.csv")
ACTIVE_COMPANIES_PATH = DATA_DIR / "company-profiles-active.csv"
COMPANIES_PATH = ACTIVE_COMPANIES_PATH if ACTIVE_COMPANIES_PATH.is_file() else SYNTHETIC_COMPANIES_PATH

CONFIG = {
    "companies_csv": COMPANIES_PATH,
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
FEATURE_SCHEMA_VERSION = "2.1.0"

ABBREVIATIONS = {
    r"\bai\b": "artificial intelligence", r"\bml\b": "machine learning",
    r"\bdl\b": "deep learning", r"\bnlp\b": "natural language processing",
    r"\bllms?\b": "large language models",
}
SKILL_ALIASES = {}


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


def make_objective_texts(frame, role):
    """Create objective-specific corpus text from source profile columns only."""
    if role == "company":
        columns = {
            "research_sponsorship": ["industry", "company_description", "research_areas", "research_projects", "collaboration_interests"],
            "corporate_training": ["industry", "company_description", "training_needs", "job_titles", "collaboration_interests"],
            "hiring_pipeline": ["industry", "company_description", "required_skills", "job_titles", "technology_stack"],
        }
        return {objective: make_text(frame, [column for column in cols if column in frame]) for objective, cols in columns.items()}
    columns = {
        "research_sponsorship": ["research_areas", "faculty_expertise", "research_capability_summary"],
        "corporate_training": ["academic_programs", "graduate_skills", "research_capability_summary"],
        "hiring_pipeline": ["graduate_skills", "academic_programs", "graduation_outcomes", "graduation_related_information"],
    }
    out = {objective: make_text(frame, [column for column in cols if column in frame]) for objective, cols in columns.items()}
    out["research_sponsorship"] = [
        " . ".join(part for part in (text, herd_research_field_text(row)) if part)
        for text, (_, row) in zip(out["research_sponsorship"], frame.iterrows())
    ]
    return out


def herd_research_field_text(row):
    """Represent verified HERD fields in fixed-vocabulary university text."""
    raw = row.get("herd_research_expenditures_by_field")
    if not isinstance(raw, str) or not raw.strip():
        return ""
    try:
        records = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("University HERD research-field feature is invalid JSON") from exc
    fields = []
    for item in records:
        amount = item.get("total_usd")
        status = str(item.get("total_status", ""))
        if amount is None or status not in {"reported", "imputed", "estimated", "partial"}:
            continue
        if float(amount) <= 0:
            continue
        fields.append(str(item.get("field", "")).strip())
    return " . ".join(sorted(set(field for field in fields if field)))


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
            raise RuntimeError("Sentence Transformers was explicitly requested but could not be loaded") from exc
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    nonempty = [text for text in company_texts + university_texts if text.strip()]
    if not nonempty:
        raise ValueError("Both company and university text fields are empty; TF-IDF cannot be fitted.")
    vectorizer.fit(nonempty)
    company_vectors = vectorizer.transform(company_texts).toarray().astype(np.float32)
    university_vectors = vectorizer.transform(university_texts).toarray().astype(np.float32)
    return company_vectors, university_vectors, "tfidf", vectorizer


def _research_evidence(universities):
    evidence = []
    for _, row in universities.iterrows():
        fields = []
        raw = row.get("herd_research_expenditures_by_field")
        if isinstance(raw, str) and raw.strip():
            try:
                fields = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError("University HERD field expenditure JSON is invalid") from exc
        evidence.append({
            "source": str(row.get("herd_source_attribution", "not_available")),
            "source_version": str(row.get("herd_source_version", "not_available")),
            "verification_status": str(row.get("herd_verification_status", "not_available")),
            "total_expenditure_usd": _optional_number(row.get("herd_research_expenditures_total_usd")),
            "fields": fields,
        })
    return evidence


def _company_data_status(companies):
    if "record_type" not in companies:
        return "unknown_source_status"
    kinds = set(companies["record_type"].astype(str).str.upper())
    if kinds == {"SYNTHETIC"}:
        return "synthetic_development"
    if kinds == {"VERIFIED_SOURCE_ATTRIBUTED"}:
        return "verified_source_attributed_pending_manual_review"
    return "mixed_synthetic_and_source_attributed"


def _company_provenance(companies):
    result = []
    for _, row in companies.iterrows():
        result.append({
            "record_type": str(row.get("record_type", "unknown")),
            "verification_status": str(row.get("verification_status", "unknown")),
            "source_attribution": str(row.get("source_attribution", row.get("source_name", "not_available"))),
            "source_url": str(row.get("source_url", "not_available")),
            "source_license": str(row.get("source_license", "not_available")),
            "source_version": str(row.get("source_version", "not_available")),
            "collection_date": str(row.get("source_collection_date", row.get("collection_date", "not_available"))),
            "verification_scope": str(row.get("verification_scope", "not_available")),
        })
    return result


def _optional_number(value):
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_verified_skill_aliases(vocabulary, path: Path = SKILL_ALIAS_PATH):
    required = {"alias", "canonical_skill", "source_name", "source_url", "source_version", "verification_status", "reviewer_id"}
    if not path.is_file():
        return {}, {}, 0
    frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    if missing := required - set(frame.columns):
        raise ValueError(f"Verified skill alias file is missing columns: {sorted(missing)}")
    frame["alias_normalized"] = frame["alias"].str.strip().str.casefold()
    frame["canonical_normalized"] = frame["canonical_skill"].str.strip().str.casefold()
    pending = frame[~frame["verification_status"].str.casefold().eq("verified")]
    approved = frame[frame["verification_status"].str.casefold().eq("verified")]
    if approved["alias_normalized"].duplicated().any():
        raise ValueError("A normalized skill alias may have only one reviewed target")
    aliases, provenance = {}, {}
    for _, row in approved.iterrows():
        if row["canonical_normalized"] not in vocabulary:
            raise ValueError(f"Verified alias target is absent from O*NET catalog: {row['canonical_skill']}")
        if not row["alias_normalized"] or any(not str(row[column]).strip() for column in ("source_name", "source_url", "source_version", "reviewer_id")):
            raise ValueError("Verified aliases require a source citation, version, and reviewer")
        if not str(row["source_url"]).startswith(("https://", "http://")):
            raise ValueError("Verified alias source_url must be an HTTP(S) citation")
        aliases[row["alias_normalized"]] = [row["canonical_normalized"]]
        provenance[row["alias_normalized"]] = {
            "source_name": row["source_name"], "source_url": row["source_url"],
            "source_version": row["source_version"], "verification_status": "verified",
            "reviewer_id": row["reviewer_id"],
        }
    return aliases, provenance, int(len(pending))


class MatchingModel:
    """In-memory training model serialized through the safe bundle writer."""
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
        self._skill_context = meta.get("skill_context", {})
        self._software_example_lookup = meta.get("software_example_lookup", {})
        self._verified_aliases = meta.get("skill_aliases", {})
        self._alias_provenance = meta.get("alias_provenance", {})
        self._vocab_mat = skill_vectorizer.transform(self._vocab_list) if skill_vectorizer is not None and self._vocab_list else None
        self.cids, self.uids = meta["company_ids"], meta["university_ids"]
        self.cnames, self.unames = meta["company_names"], meta["university_names"]
        self.c_skills = [set(skills) for skills in meta["company_skills"]]
        self.u_skills = [set(skills) for skills in meta["university_skills"]]
        weights = meta["weights"]
        self.score = weights["embed"] * self.sim + weights["skill"] * self.cov + weights["graph"] * self.aa
        self._cindex = {company_id: i for i, company_id in enumerate(self.cids)}

    @classmethod
    def fit(cls, use_st=False):
        for path in (CONFIG["companies_csv"], CONFIG["universities_csv"]):
            if not path.exists():
                raise FileNotFoundError(f"Required dataset not found: {path}")
        companies = pd.read_csv(CONFIG["companies_csv"])
        universities = pd.read_csv(CONFIG["universities_csv"])
        if not ONET_CATALOG_PATH.is_file():
            raise FileNotFoundError(f"Required O*NET matching catalog not found: {ONET_CATALOG_PATH}. Run the O*NET preprocessing pipeline.")
        onet_catalog = pd.read_csv(ONET_CATALOG_PATH, dtype={"occupation_code": "string", "skill_name_normalized": "string"})
        check_columns(onet_catalog, ["occupation_code", "skill_name_normalized", "skill_category", "matching_surface"], "O*NET matching catalog")
        check_columns(companies, [CONFIG["company_id"], CONFIG["company_name"], CONFIG["company_skill_col"]] + CONFIG["company_text_cols"], "companies CSV")
        check_columns(universities, [CONFIG["uni_id"], CONFIG["uni_name"], CONFIG["uni_skill_col"]] + CONFIG["uni_text_cols"], "universities CSV")
        validate_ids(companies, CONFIG["company_id"], "companies")
        validate_ids(universities, CONFIG["uni_id"], "universities")

        cids = companies[CONFIG["company_id"]].astype(str).tolist()
        uids = universities[CONFIG["uni_id"]].astype(str).tolist()
        sep_c = detect_sep(companies[CONFIG["company_skill_col"]])
        sep_u = detect_sep(universities[CONFIG["uni_skill_col"]])
        vocabulary = set(onet_catalog.loc[onet_catalog["matching_surface"].isin(["canonical_element_only", "exact_canonical_element_only"]), "skill_name_normalized"].dropna().str.casefold())
        verified_aliases, alias_provenance, pending_alias_count = load_verified_skill_aliases(vocabulary)
        raw_company_skills = [parse_skills(value, sep_c) for value in companies[CONFIG["company_skill_col"]]]
        raw_university_skills = [parse_skills(value, sep_u) for value in universities[CONFIG["uni_skill_col"]]]
        unknown_profile_skill_count = sum(len(skills - vocabulary) for skills in raw_company_skills + raw_university_skills)
        company_skills = [skills & vocabulary for skills in raw_company_skills]
        university_skills = [skills & vocabulary for skills in raw_university_skills]

        company_texts = make_text(companies, CONFIG["company_text_cols"])
        university_texts = [
            " . ".join(part for part in (base, herd_research_field_text(row)) if part)
            for base, (_, row) in zip(make_text(universities, CONFIG["uni_text_cols"]), universities.iterrows())
        ]
        ce, ue, kind, vectorizer = build_embeddings(company_texts, university_texts, use_st)
        company_objective_texts = make_objective_texts(companies, "company")
        university_objective_texts = make_objective_texts(universities, "university")
        sim = cosine_to_unit(ce @ ue.T, kind)
        empty_company = np.array([not text for text in company_texts])
        empty_university = np.array([not text for text in university_texts])
        sim[empty_company, :] = 0.0
        sim[:, empty_university] = 0.0

        vocab = sorted(vocabulary)
        skill_weights = occupation_idf_weights(onet_catalog)
        cov = np.zeros((len(cids), len(uids)), dtype=np.float32)
        aa = np.zeros_like(cov)
        score_matrix = np.zeros_like(cov)
        for i, company_skill_set in enumerate(company_skills):
            for j, university_skill_set in enumerate(university_skills):
                components = score_pair(float(sim[i, j]), company_skill_set, university_skill_set, skill_weights, {"embed": CONFIG["w_embed"], "skill": CONFIG["w_skill"], "graph": CONFIG["w_graph"]})
                cov[i, j] = components["skill_coverage"]
                aa[i, j] = components["graph_score"]
                score_matrix[i, j] = components["score"]
        skill_vectorizer = None
        aliases = verified_aliases
        catalog_grouped = onet_catalog.groupby("skill_name_normalized", sort=True)
        skill_context = {}
        for skill, rows in catalog_grouped:
            skill_context[str(skill)] = {
                "categories": sorted(rows["skill_category"].dropna().astype(str).unique().tolist()),
                "occupation_count": int(rows["occupation_code"].nunique()),
                "occupation_examples": rows["occupation_title"].dropna().astype(str).drop_duplicates().head(5).tolist(),
                "importance_rating_occupations": int(rows.loc[rows["skill_category"].isin(["essential_skill", "transferable_skill"]), "occupation_code"].nunique()),
                "hot_technology_occupations": int(rows.loc[rows["hot_technology"].astype(str).str.upper().eq("Y"), "occupation_code"].nunique()),
                "in_demand_occupations": int(rows.loc[rows["in_demand"].astype(str).str.upper().eq("Y"), "occupation_code"].nunique()),
            }
        software_examples = onet_catalog[
            onet_catalog["skill_category"].eq("software_skill")
            & onet_catalog["workplace_example"].notna()
        ].copy()
        software_examples["example_normalized"] = software_examples["workplace_example"].astype(str).str.strip().str.casefold()
        software_example_lookup = {}
        for example, rows in software_examples.groupby("example_normalized", sort=True):
            software_example_lookup[str(example)] = {
                "canonical_elements": sorted(rows["skill_name_normalized"].dropna().astype(str).unique().tolist()),
                "occupation_examples": rows["occupation_title"].dropna().astype(str).drop_duplicates().head(5).tolist(),
                "hot_technology": bool(rows["hot_technology"].astype(str).str.upper().eq("Y").any()),
                "in_demand": bool(rows["in_demand"].astype(str).str.upper().eq("Y").any()),
                "mapping_note": "O*NET links examples by occupation; no generic alias is applied without an occupation context.",
            }

        meta = {
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "model_version": "2.1.0",
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "dataset_lineage": {
                "companies": {"path": CONFIG["companies_csv"].name, "status": _company_data_status(companies), "sha256": hashlib.sha256(CONFIG["companies_csv"].read_bytes()).hexdigest()},
                "universities": {"path": CONFIG["universities_csv"].name, "status": "synthetic_development", "sha256": hashlib.sha256(CONFIG["universities_csv"].read_bytes()).hexdigest()},
                "partnership_history": {"path": CONFIG["partnerships_csv"].name, "status": "synthetic_not_ground_truth", "used_for_scoring": False, "sha256": hashlib.sha256(CONFIG["partnerships_csv"].read_bytes()).hexdigest()},
            },
            "onet_catalog": {"path": ONET_CATALOG_PATH.name, "sha256": hashlib.sha256(ONET_CATALOG_PATH.read_bytes()).hexdigest(), "matching_policy": "exact canonical element names and explicitly sourced/reviewed aliases only; workplace examples remain context-scoped", "importance_filter": {"scale_id": "IM", "threshold_inclusive": 3.0, "not_relevant": "excluded when Y", "recommend_suppress": "excluded when Y"}},
            "skill_alias_source": {"path": SKILL_ALIAS_PATH.name, "sha256": hashlib.sha256(SKILL_ALIAS_PATH.read_bytes()).hexdigest(), "verified_alias_count": len(aliases), "pending_unverified_alias_count": int(pending_alias_count)},
            "skill_context": skill_context,
            "software_example_lookup": software_example_lookup,
            "university_research_evidence": _research_evidence(universities),
            "embedder": kind, "st_model": CONFIG["st_model"],
            "weights": {"embed": CONFIG["w_embed"], "skill": CONFIG["w_skill"], "graph": CONFIG["w_graph"]},
            "company_ids": cids, "university_ids": uids,
            "company_data_provenance": _company_provenance(companies),
            "company_names": companies[CONFIG["company_name"]].astype(str).tolist(),
            "university_names": universities[CONFIG["uni_name"]].astype(str).tolist(),
            "company_objective_texts": company_objective_texts,
            "university_objective_texts": university_objective_texts,
            "objective_policy": {"version": "heuristic-v1-unvalidated", "weights": OBJECTIVE_WEIGHTS, "labels_are_not_outcome_probabilities": True},
            "company_skills": [sorted(skills) for skills in company_skills],
            "university_skills": [sorted(skills) for skills in university_skills],
            "skill_weight": {skill: float(skill_weights[skill]) for skill in vocab if skill in skill_weights},
            "aa_max": 1.0, "skill_vocab": vocab, "skill_aliases": aliases,
            "aliases_defined": len(aliases), "alias_provenance": alias_provenance,
            "pending_unverified_alias_count": pending_alias_count,
            "graph_nodes": len(cids) + len(uids) + len(vocab),
            "graph_edges": sum(len(skills) for skills in company_skills + university_skills), "skill_separators": {"company": sep_c, "university": sep_u},
            "unknown_profile_skill_count": int(unknown_profile_skill_count),
            "companies_without_text": int(empty_company.sum()), "universities_without_text": int(empty_university.sum()),
        }
        arrays = {"sim": sim.astype(np.float32), "cov": cov.astype(np.float32), "aa": aa.astype(np.float32), "score": score_matrix.astype(np.float32), "uni_emb": ue}
        return cls(meta, arrays, vectorizer, skill_vectorizer)

    def save(self):
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        save_bundle(MODEL_METADATA_PATH, MODEL_ARRAYS_PATH, self.meta, {
            "sim": self.sim, "cov": self.cov, "aa": self.aa,
            "score": self.score, "uni_emb": self.uni_emb,
        }, self.vectorizer)
        print(f"Saved safe model bundle: {MODEL_METADATA_PATH.name}, {MODEL_ARRAYS_PATH.name}")

    @classmethod
    def load(cls):
        if not MODEL_METADATA_PATH.exists() or not MODEL_ARRAYS_PATH.exists():
            raise FileNotFoundError("Safe model bundle is missing; run the training command")
        meta, arrays, vectorizer = load_bundle(MODEL_METADATA_PATH, MODEL_ARRAYS_PATH)
        return cls(meta, arrays, vectorizer)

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
        order = sorted(range(len(self.uids)), key=lambda j: (-float(self.score[i, j]), str(self.uids[j])))[:min(k, len(self.uids))]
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
            normalized = str(skill).strip().casefold()
            if not normalized:
                continue
            if normalized in vocab:
                mapping[normalized] = {"method": "exact", "confidence": "exact_lexical_not_probability", "matched": [normalized], "onet_context": self._skill_context.get(normalized, {})}
            elif normalized in self._verified_aliases:
                mapping[normalized] = {"method": "alias", "confidence": "verified_alias_not_probability", "matched": self._verified_aliases[normalized], "provenance": self._alias_provenance.get(normalized, {})}
            elif normalized in self._software_example_lookup:
                mapping[normalized] = {"method": "none", "confidence": "occupation_context_required", "matched": [], "contextual_candidates": self._software_example_lookup[normalized]}
            else:
                mapping[normalized] = {"method": "none", "confidence": "unmapped", "matched": []}
        return mapping

    def recommend_custom(self, description="", required_skills=(), k=5):
        self._check_k(k)
        description = normalize_text(description or "")
        skills = sorted({str(skill).strip().lower() for skill in required_skills if skill and str(skill).strip()})
        if len(skills) > 200:
            raise ValueError("At most 200 distinct skills may be supplied")
        if not skills and not description.strip():
            raise ValueError("Provide a description and/or required_skills")
        similarities = self._embed_query(description)
        mapping = self.map_skills(skills)
        target_skills = {target for item in mapping.values() for target in item["matched"]}
        coverage = np.zeros(len(self.uids), dtype=np.float32)
        shared_all = []
        graph_scores = np.zeros(len(self.uids), dtype=np.float32)
        skill_coverages = np.zeros(len(self.uids), dtype=np.float32)
        scores = np.zeros(len(self.uids), dtype=np.float32)
        weights = self.meta["weights"]
        for j, university_skills in enumerate(self.u_skills):
            shared = target_skills & university_skills
            shared_all.append(sorted(shared))
            components = score_pair(
                float(similarities[j]), target_skills, university_skills,
                self.meta["skill_weight"], weights,
                coverage_denominator=len(skills),
            )
            skill_coverages[j] = components["skill_coverage"]
            graph_scores[j] = components["graph_score"]
            scores[j] = components["score"]
        order = sorted(range(len(self.uids)), key=lambda j: (-float(scores[j]), str(self.uids[j])))[:min(k, len(self.uids))]
        return {
            "skill_mapping": mapping,
            "mapped_skills": sorted(skill for skill, result in mapping.items() if result["matched"]),
            "unmapped_skills": [skill for skill, result in mapping.items() if not result["matched"]],
            "recommendations": [{
                "university_id": self.uids[j], "university_name": self.unames[j],
                "score": round(float(scores[j]), 4), "text_similarity": round(float(similarities[j]), 4),
                "skill_coverage": round(float(skill_coverages[j]), 4), "graph_score": round(float(graph_scores[j]), 4),
                "shared_skills": shared_all[j],
            } for j in map(int, order)],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Corporate Partnership Alignment Engine")
    parser.add_argument("--tfidf", action="store_true", help="Use the reproducible local TF-IDF model (default)")
    parser.add_argument("--sentence-transformers", action="store_true", help="Explicitly use the configured Sentence Transformers model")
    args = parser.parse_args()
    if args.tfidf and args.sentence_transformers:
        parser.error("--tfidf and --sentence-transformers are mutually exclusive")
    started = time.time()
    trained_model = MatchingModel.fit(use_st=args.sentence_transformers)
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
