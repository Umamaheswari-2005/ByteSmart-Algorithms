"""Hybrid recommendation engine for the Proactive Mental Health Resource Router.

Hybrid = A. rule-based matching (data/...-matching-rules.json)
       + B. content-based ranking (TF-IDF + cosine similarity over the resource catalogue).

NOTHING here is a trained diagnosis or risk model. "Build" below only fits TF-IDF on the
11-or-so catalogue texts and saves that index, so the API can load it quickly. The rules
are hand-written and provisional. relevance_score is NOT a risk score or probability.

Run from the project root, inside the uv environment:
    python model/Proactive-Mental-Health-Resource-Router-recommender.py
        -> builds model/...-model.pkl from the catalogue + rules, verifies it, and prints a sample result.
Optional extras:
    ... recommender.py build    (build only, with --catalogue / --rules / --output options)
    ... recommender.py check    (only verify that the existing .pkl matches the catalogue and rules)

This file name contains hyphens, so it cannot be used with a normal `import`.
app.py and the test file load it by path with importlib.

Security note: only load .pkl files you built yourself; unpickling untrusted files can run code.
The pickle holds plain data only (dicts, lists, numpy/scipy arrays), no custom classes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# ---------------------------------------------------------------- paths
MODEL_DIR = Path(__file__).resolve().parent
ROOT = MODEL_DIR.parent
DATA_DIR = ROOT / "data"
PREFIX = "proactive-mental-health-resource-router-"
CATALOGUE_PATH = DATA_DIR / f"{PREFIX}resource-catalogue.json"
RULES_PATH = DATA_DIR / f"{PREFIX}matching-rules.json"
MODEL_PATH = MODEL_DIR / f"{PREFIX}model.pkl"
MODEL_FORMAT_VERSION = 1
BUILD_COMMAND = "python model/proactive-mental-health-pesource-router-recommender.py"

# ---------------------------------------------------------------- constants
FREQUENCY_LEVELS = ("not_at_all", "several_days", "more_than_half_the_days", "nearly_every_day")
FREQUENCY_FIELDS = ("sleep_difficulty", "academic_overwhelm", "difficulty_relaxing", "worry_control")
FLAG_FIELDS = ("wants_professional_support",)
SUPPORTED_NEEDS = ("academic_workload", "sleep_difficulties", "stress_management",
                   "professional_support", "general_wellbeing")
SUPPORTED_REGIONS = ("in", "uk", "us", "au", "other")
ALL_INPUT_FIELDS = ("needs", "free_text", "region") + FREQUENCY_FIELDS + FLAG_FIELDS
MAX_FREE_TEXT_CHARS = 500
MAX_NEEDS = len(SUPPORTED_NEEDS)

DISCLAIMER = ("This is supportive information to help you find resources. It is not a diagnosis, "
              "not medical advice, and not a measure of your risk.")
CHOICE_NOTE = "These are suggestions only. You decide whether to use any of them."
SCORE_NOTE = "relevance_score shows how well a resource matches what you told us. It is not a risk score."

REQUIRED_RESOURCE_FIELDS = ("resource_id", "name", "category", "description", "intended_use", "url",
                            "source_organisation", "eligible_regions", "origin_region")
REQUIRED_MODEL_KEYS = ("format_version", "built_at_utc", "sklearn_version", "source_sha256", "rules_cfg",
                       "resources", "load_warnings", "vocabulary", "idf", "doc_matrix", "doc_terms")


class ResourceLoadError(Exception):
    """The catalogue, rules or saved model is missing, invalid or out of date."""


class InputValidationError(ValueError):
    """The student's input is invalid. `.problems` is a list of readable messages."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


# ---------------------------------------------------------------- text helpers
def _stem(tok: str) -> str:
    """Very small suffix stripper so 'sleeping'/'sleeps' match 'sleep'. Not a full stemmer."""
    if len(tok) <= 3:
        return tok
    if tok.endswith("ied") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    for suffix in ("ing", "ed"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            tok = tok[: -len(suffix)]
            if len(tok) > 3 and tok[-1] == tok[-2] and tok[-1] not in "sl":
                tok = tok[:-1]  # planning -> plann -> plan
            return tok
    if tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def analyze(text: str) -> list[str]:
    """Lower-case, split into words, drop stop words and tiny tokens, then stem."""
    words = re.findall(r"[a-z]+", text.lower())
    return [_stem(w) for w in words if len(w) > 1 and w not in ENGLISH_STOP_WORDS]


def _clean_text(text: str) -> str:
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)  # remove control characters
    return re.sub(r"\s+", " ", text).strip()


def _query_vector(text: str, vocabulary: dict[str, int], idf: np.ndarray) -> np.ndarray:
    """TF-IDF vector of a query, same maths as sklearn's TfidfVectorizer(sublinear_tf=True):
    weight = (1 + ln(count)) * idf, then L2-normalised. Words not in the catalogue are ignored.
    Because both vectors are L2-normalised, cosine similarity = dot product."""
    vec = np.zeros(len(vocabulary), dtype=float)
    for term, count in Counter(analyze(text)).items():
        idx = vocabulary.get(term)
        if idx is not None:
            vec[idx] = (1.0 + math.log(count)) * idf[idx]
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


# ---------------------------------------------------------------- input
@dataclass(frozen=True)
class StudentInput:
    """Validated, normalised student input. Missing answers stay None (never guessed)."""
    needs: tuple = ()
    free_text: str = ""
    sleep_difficulty: str | None = None
    academic_overwhelm: str | None = None
    difficulty_relaxing: str | None = None
    worry_control: str | None = None
    wants_professional_support: bool | None = None
    region: str | None = None


def validate_input(raw: Any) -> StudentInput:
    """Check and normalise a raw dict. Raises InputValidationError with readable messages."""
    problems: list[str] = []
    if not isinstance(raw, dict):
        raise InputValidationError(["Input must be a JSON object (dictionary)."])
    for key in raw:
        if key not in ALL_INPUT_FIELDS:
            problems.append(f"Unsupported field '{key}'. Supported fields: {', '.join(ALL_INPUT_FIELDS)}.")

    needs: list[str] = []
    raw_needs = raw.get("needs")
    if raw_needs is not None:
        if not isinstance(raw_needs, (list, tuple)):
            problems.append("'needs' must be a list.")
        else:
            for n in raw_needs:
                n_norm = n.strip().lower() if isinstance(n, str) else None
                if n_norm not in SUPPORTED_NEEDS:
                    problems.append(f"Invalid need. Allowed values: {', '.join(SUPPORTED_NEEDS)}.")
                elif n_norm not in needs:
                    needs.append(n_norm)
            if len(raw_needs) > MAX_NEEDS:
                problems.append(f"'needs' can contain at most {MAX_NEEDS} items.")

    free_text = ""
    raw_text = raw.get("free_text")
    if raw_text is not None:
        if not isinstance(raw_text, str):
            problems.append("'free_text' must be a string.")
        elif len(raw_text) > MAX_FREE_TEXT_CHARS:
            problems.append(f"'free_text' must be at most {MAX_FREE_TEXT_CHARS} characters.")
        else:
            free_text = _clean_text(raw_text)

    freq: dict[str, str | None] = {}
    for field in FREQUENCY_FIELDS:
        val = raw.get(field)
        if val is None:
            freq[field] = None
        elif isinstance(val, str) and val.strip().lower() in FREQUENCY_LEVELS:
            freq[field] = val.strip().lower()
        else:
            problems.append(f"Invalid '{field}'. Allowed values: {', '.join(FREQUENCY_LEVELS)}.")
            freq[field] = None

    wants = raw.get("wants_professional_support")
    if wants is not None and not isinstance(wants, bool):
        problems.append("'wants_professional_support' must be true or false.")
        wants = None

    region = raw.get("region")
    if region is not None:
        region = region.strip().lower() if isinstance(region, str) else None
        if region not in SUPPORTED_REGIONS:
            problems.append(f"Invalid 'region'. Allowed values: {', '.join(SUPPORTED_REGIONS)}.")
            region = None

    if not problems:
        informative = bool(needs or free_text or wants is not None or any(v is not None for v in freq.values()))
        if not informative:
            problems.append("Provide at least one of: needs, free_text, wants_professional_support, "
                            "or a frequency answer (sleep_difficulty, academic_overwhelm, "
                            "difficulty_relaxing, worry_control).")
    if problems:
        raise InputValidationError(problems)
    return StudentInput(needs=tuple(needs), free_text=free_text, wants_professional_support=wants,
                        region=region, **freq)


# ---------------------------------------------------------------- reading + checking the JSON files
def _normalised_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")  # so Windows/Linux line endings give the same hash


def file_sha256(path: Path) -> str:
    return hashlib.sha256(_normalised_bytes(Path(path))).hexdigest()


def _read_json(path: Path, what: str) -> dict:
    if not path.is_file():
        raise ResourceLoadError(f"The {what} file was not found: {path.name}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ResourceLoadError(f"The {what} file is not valid JSON: {exc.msg} (line {exc.lineno})") from exc
    if not isinstance(data, dict):
        raise ResourceLoadError(f"The {what} file must contain a JSON object.")
    return data


def _check_rules(cfg: dict) -> None:
    for key in ("categories", "needs", "rules", "combination", "safety_notice"):
        if key not in cfg:
            raise ResourceLoadError(f"Rules file is missing the '{key}' section.")
    categories = cfg["categories"]
    for need, info in cfg["needs"].items():
        if need not in SUPPORTED_NEEDS or info.get("category") not in categories:
            raise ResourceLoadError(f"Rules file: need '{need}' is unsupported or has an unknown category.")
    for rule in cfg["rules"]:
        rid = rule.get("id", "?")
        if rule.get("category") not in categories:
            raise ResourceLoadError(f"Rule {rid}: unknown category.")
        if not 0 < float(rule.get("weight", 0)) <= 1:
            raise ResourceLoadError(f"Rule {rid}: weight must be between 0 (exclusive) and 1.")
        rtype = rule.get("type")
        if rtype == "need" and rule.get("need") not in SUPPORTED_NEEDS:
            raise ResourceLoadError(f"Rule {rid}: unknown need.")
        elif rtype == "flag" and rule.get("field") not in FLAG_FIELDS:
            raise ResourceLoadError(f"Rule {rid}: unknown flag field.")
        elif rtype == "frequency" and (rule.get("field") not in FREQUENCY_FIELDS
                                       or rule.get("min_level") not in FREQUENCY_LEVELS):
            raise ResourceLoadError(f"Rule {rid}: unknown frequency field or level.")
        elif rtype not in ("need", "flag", "frequency"):
            raise ResourceLoadError(f"Rule {rid}: unknown rule type '{rtype}'.")
    for key in ("w_rule", "w_text", "text_only_min_similarity", "max_resources", "max_per_category"):
        if key not in cfg["combination"]:
            raise ResourceLoadError(f"Rules file: combination.{key} is missing.")


def _read_catalogue(path: Path, categories: dict) -> tuple[list[dict], list[str]]:
    data = _read_json(path, "resource catalogue")
    items = data.get("resources")
    if not isinstance(items, list) or not items:
        raise ResourceLoadError("Resource catalogue has no 'resources' list or it is empty.")
    warnings: list[str] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    resources: list[dict] = []
    for i, res in enumerate(items):
        missing = [f for f in REQUIRED_RESOURCE_FIELDS if not res.get(f)]
        if missing:
            raise ResourceLoadError(f"Catalogue entry #{i + 1} is missing: {', '.join(missing)}.")
        if not str(res["url"]).startswith("https://"):
            raise ResourceLoadError(f"{res['resource_id']}: url must start with https://")
        cats = [res["category"], *res.get("also_categories", [])]
        if any(c not in categories for c in cats):
            raise ResourceLoadError(f"{res['resource_id']}: unknown category in {cats}.")
        url_key = res["url"].rstrip("/").lower()
        if res["resource_id"] in seen_ids or url_key in seen_urls:
            warnings.append(f"Duplicate resource ignored: {res['resource_id']}")
            continue
        seen_ids.add(res["resource_id"])
        seen_urls.add(url_key)
        res = dict(res)
        res["_categories"] = cats
        resources.append(res)
    return resources, warnings


def _resource_text(res: dict) -> str:
    return " ".join([res["name"], res["description"], res["intended_use"], " ".join(res.get("keywords", []))])


# ---------------------------------------------------------------- build the saved model (.pkl)
def build_model(catalogue_path: Path | str = CATALOGUE_PATH, rules_path: Path | str = RULES_PATH,
                output_path: Path | str = MODEL_PATH) -> dict:
    """Fit TF-IDF on the catalogue and save a plain-data pickle. Returns a small summary."""
    catalogue_path, rules_path, output_path = Path(catalogue_path), Path(rules_path), Path(output_path)
    rules_cfg = _read_json(rules_path, "rules")
    _check_rules(rules_cfg)
    resources, warnings = _read_catalogue(catalogue_path, rules_cfg["categories"])
    docs = [_resource_text(r) for r in resources]

    vectorizer = TfidfVectorizer(analyzer=analyze, sublinear_tf=True)
    matrix = vectorizer.fit_transform(docs).tocsr()
    vocabulary = {str(t): int(i) for t, i in vectorizer.vocabulary_.items()}
    idf = np.asarray(vectorizer.idf_, dtype=float)

    # Self-check: my query maths must equal sklearn's, otherwise refuse to save.
    for sample in [*docs[:3], "I cannot sleep because of exams", "time management planner"]:
        if not np.allclose(_query_vector(sample, vocabulary, idf), vectorizer.transform([sample]).toarray()[0], atol=1e-9):
            raise ResourceLoadError("Self-check failed: query vectors differ from scikit-learn's. Model not saved.")

    artifact = {
        "format_version": MODEL_FORMAT_VERSION,
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "source_sha256": {"catalogue": file_sha256(catalogue_path), "rules": file_sha256(rules_path)},
        "rules_cfg": rules_cfg,
        "resources": resources,
        "load_warnings": warnings,
        "vocabulary": vocabulary,
        "idf": idf,
        "doc_matrix": matrix,
        "doc_terms": [sorted(set(analyze(d))) for d in docs],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=output_path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_name, output_path)  # atomic: never leaves a half-written model
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
    return {"output": str(output_path), "resources": len(resources), "vocabulary_size": len(vocabulary),
            "warnings": warnings, "source_sha256": artifact["source_sha256"]}


# ---------------------------------------------------------------- engine
class ResourceRouter:
    """Answers requests from the saved model. Create it with ResourceRouter.load()."""

    def __init__(self, artifact: dict):
        self.artifact = artifact
        self.rules_cfg: dict = artifact["rules_cfg"]
        self.resources: list[dict] = artifact["resources"]
        self.load_warnings: list[str] = list(artifact["load_warnings"])
        self._vocab: dict[str, int] = artifact["vocabulary"]
        self._idf_array: np.ndarray = artifact["idf"]
        self._idf = {t: float(self._idf_array[i]) for t, i in self._vocab.items()}
        self._doc_matrix = artifact["doc_matrix"]
        self._doc_terms = [set(t) for t in artifact["doc_terms"]]

    @classmethod
    def load(cls, model_path: Path | str = MODEL_PATH, catalogue_path: Path | str = CATALOGUE_PATH,
             rules_path: Path | str = RULES_PATH) -> "ResourceRouter":
        """Load the .pkl and verify it still matches the catalogue and rules files."""
        model_path = Path(model_path)
        if not model_path.is_file():
            raise ResourceLoadError(f"Saved model not found: {model_path.name}. Build it with: {BUILD_COMMAND}")
        try:
            with model_path.open("rb") as f:
                artifact = pickle.load(f)  # noqa: S301 - local file built by this project
        except Exception as exc:  # noqa: BLE001 - any failure means an unusable file
            raise ResourceLoadError(f"Saved model could not be read (corrupt?). Rebuild with: {BUILD_COMMAND}") from exc
        if not isinstance(artifact, dict) or any(k not in artifact for k in REQUIRED_MODEL_KEYS):
            raise ResourceLoadError(f"Saved model has an unexpected structure. Rebuild with: {BUILD_COMMAND}")
        if artifact["format_version"] != MODEL_FORMAT_VERSION:
            raise ResourceLoadError(f"Saved model format is outdated. Rebuild with: {BUILD_COMMAND}")
        if (not sp.issparse(artifact["doc_matrix"]) or artifact["doc_matrix"].shape[0] != len(artifact["resources"])
                or len(artifact["idf"]) != len(artifact["vocabulary"])):
            raise ResourceLoadError(f"Saved model is internally inconsistent. Rebuild with: {BUILD_COMMAND}")
        for what, path in (("catalogue", Path(catalogue_path)), ("rules", Path(rules_path))):
            if not path.is_file():
                raise ResourceLoadError(f"The {what} file was not found: {path.name}")
            if file_sha256(path) != artifact["source_sha256"][what]:
                raise ResourceLoadError(f"The saved model is out of date: the {what} file changed after the model was "
                                        f"built. Rebuild with: {BUILD_COMMAND}")
        return cls(artifact)

    # ---- info
    @property
    def categories(self) -> dict:
        return self.rules_cfg["categories"]

    def info(self) -> dict:
        return {"resource_count": len(self.resources), "rules_count": len(self.rules_cfg["rules"]),
                "rules_version": self.rules_cfg.get("rules_version"), "warnings": list(self.load_warnings),
                "ranking_source": "pickle", "model_matches_catalogue": True,
                "model_built_at_utc": self.artifact["built_at_utc"]}

    # ---- Component A: rules
    def match_rules(self, student: StudentInput) -> dict[str, dict]:
        """Return {category: {"score": float, "reasons": [...], "rule_ids": [...]}}."""
        matched: dict[str, dict] = {}
        for rule in self.rules_cfg["rules"]:
            fired = False
            if rule["type"] == "need":
                fired = rule["need"] in student.needs
            elif rule["type"] == "flag":
                fired = getattr(student, rule["field"]) is True
            elif rule["type"] == "frequency":
                level = getattr(student, rule["field"])
                fired = level is not None and FREQUENCY_LEVELS.index(level) >= FREQUENCY_LEVELS.index(rule["min_level"])
            if fired:
                entry = matched.setdefault(rule["category"], {"score": 0.0, "reasons": [], "rule_ids": []})
                entry["score"] = max(entry["score"], float(rule["weight"]))
                entry["reasons"].append(rule["reason"])
                entry["rule_ids"].append(rule["id"])
        return matched

    # ---- Component B: content ranking
    def _text_similarity(self, student: StudentInput, matched: dict[str, dict]) -> list[float]:
        topic_phrases = [self.categories[c]["query_text"] for c in matched]
        query = " ".join([student.free_text, *topic_phrases]).strip()
        if not query:
            return [0.0] * len(self.resources)
        q = _query_vector(query, self._vocab, self._idf_array)
        return [float(s) for s in self._doc_matrix.dot(q)]  # cosine similarity (both sides L2-normalised)

    def _shared_words(self, student: StudentInput, idx: int) -> list[str]:
        """Words from the student's own text that also appear in resource idx (for explanations)."""
        if not student.free_text:
            return []
        shown: dict[str, str] = {}
        for word in re.findall(r"[a-z]+", student.free_text.lower()):
            for stem in analyze(word):
                shown.setdefault(stem, word)
        shared = [s for s in shown if s in self._doc_terms[idx]]
        shared.sort(key=lambda s: -self._idf.get(s, 0))
        return [shown[s] for s in shared[:3]]

    # ---- Component C: combine
    def recommend(self, student: StudentInput | dict) -> dict:
        if not isinstance(student, StudentInput):
            student = validate_input(student)
        comb = self.rules_cfg["combination"]
        matched = self.match_rules(student)
        sims = self._text_similarity(student, matched)

        candidates = []
        for i, res in enumerate(self.resources):
            allowed = res["eligible_regions"]
            if "any" not in allowed and (student.region is None or student.region not in allowed):
                continue  # availability not confirmed for this student
            cats_hit = [c for c in res["_categories"] if c in matched]
            rule_component = max((matched[c]["score"] for c in cats_hit), default=0.0)
            sim = sims[i]
            if rule_component == 0.0 and not (student.free_text and sim >= comb["text_only_min_similarity"]):
                continue
            bonus = comb.get("region_match_bonus", 0.0) if student.region and res["origin_region"] == student.region else 0.0
            final = min(1.0, comb["w_rule"] * rule_component + comb["w_text"] * sim + bonus)
            candidates.append((final, i, cats_hit, rule_component, sim, bonus))

        candidates.sort(key=lambda c: (-c[0], self.resources[c[1]]["resource_id"]))
        chosen, per_cat, used_ids, used_urls = [], {}, set(), set()
        for final, i, cats_hit, rule_c, sim, bonus in candidates:
            res = self.resources[i]
            url_key = res["url"].rstrip("/").lower()
            if res["resource_id"] in used_ids or url_key in used_urls:
                continue  # duplicate removal
            group = max(cats_hit, key=lambda c: matched[c]["score"]) if cats_hit else res["category"]
            if per_cat.get(group, 0) >= comb["max_per_category"]:
                continue
            per_cat[group] = per_cat.get(group, 0) + 1
            used_ids.add(res["resource_id"])
            used_urls.add(url_key)
            chosen.append(self._format(res, i, final, cats_hit, matched, student, bonus))
            if len(chosen) >= comb["max_resources"]:
                break

        base = {"safety_notice": self.rules_cfg["safety_notice"], "disclaimer": DISCLAIMER,
                "choice_note": CHOICE_NOTE, "score_note": SCORE_NOTE}
        if chosen:
            cats_out = [{"category": c, "label": self.categories[c]["label"], "match_strength": round(m["score"], 2),
                         "triggered_by": m["reasons"]} for c, m in sorted(matched.items(), key=lambda kv: -kv[1]["score"])]
            return {**base, "status": "matched", "matched_categories": cats_out, "recommendations": chosen,
                    "message": "Here are resources that match what you told us.", "clarifying_question": None}
        return {**base, **self._fallback(student, matched)}

    def _format(self, res, idx, final, cats_hit, matched, student, bonus) -> dict:
        reasons = [r for c in cats_hit for r in matched[c]["reasons"]]
        words = self._shared_words(student, idx)
        if words:
            reasons.append("Your own description shares these words with this resource: " + ", ".join(words) + ".")
        if bonus:
            reasons.append("This resource comes from the region you selected.")
        if not reasons:
            reasons.append("The wording of this resource is similar to your description.")
        reasons.append("Intended use: " + res["intended_use"])
        return {"resource_id": res["resource_id"], "name": res["name"], "category": res["category"],
                "description": res["description"], "intended_use": res["intended_use"], "url": res["url"],
                "source_organisation": res["source_organisation"], "availability_notes": res.get("availability_notes", ""),
                "relevance_score": round(final, 3), "why_recommended": reasons}

    def _fallback(self, student: StudentInput, matched: dict) -> dict:
        """Safe fallback: general resources from the catalogue, plus a clarifying question."""
        comb = self.rules_cfg["combination"]
        fb_cat = comb.get("fallback_category")
        general = [r for r in self.resources if fb_cat in r["_categories"]
                   and ("any" in r["eligible_regions"] or student.region in r["eligible_regions"])]
        general = general[: comb.get("fallback_max_resources", 2)]
        recs = []
        for r in general:
            rec = self._format(r, self.resources.index(r), 0.0, [], {}, student, 0.0)
            rec["why_recommended"] = ["General resource offered because we could not match a specific need.",
                                      rec["why_recommended"][-1]]
            rec["relevance_score"] = None
            recs.append(rec)
        if matched:
            status, msg = "fallback_no_strong_match", "No catalogue resource matched your needs closely."
        elif student.free_text:
            status, msg = "fallback_no_strong_match", "We could not find a close match for what you described."
        else:
            status, msg = "fallback_insufficient_input", "There was not enough information to pick specific resources."
        if not recs:
            msg += " No general resources are currently available in the catalogue."
        return {"status": status, "matched_categories": [], "recommendations": recs, "message": msg,
                "clarifying_question": "Which of these is closest: academic workload, sleep, stress, "
                                       "or wanting to talk to a professional?"}


# ---------------------------------------------------------------- command line
SAMPLE_INPUT = {"needs": ["sleep_difficulties"], "sleep_difficulty": "more_than_half_the_days", "region": "in"}


def _print_build(summary: dict) -> None:
    print(f"Saved model: {summary['output']}")
    print(f"  resources: {summary['resources']}, vocabulary: {summary['vocabulary_size']} terms")
    print(f"  catalogue sha256: {summary['source_sha256']['catalogue'][:16]}...")
    print(f"  rules sha256:     {summary['source_sha256']['rules'][:16]}...")
    for w in summary["warnings"]:
        print("  WARNING:", w)


def _print_check_and_sample() -> None:
    engine = ResourceRouter.load()  # loads the .pkl exactly like app.py does
    info = engine.info()
    print(f"Verified: saved model matches the catalogue and rules ({info['resource_count']} resources, "
          f"built {info['model_built_at_utc']}).")
    result = engine.recommend(SAMPLE_INPUT)
    print(f"Sample input:  {SAMPLE_INPUT}")
    print(f"Sample result: status={result['status']}")
    for item in result["recommendations"]:
        print(f"  {item['resource_id']}  score={item['relevance_score']}  {item['name']}")
    print("(relevance_score is match quality, not a risk score. This is supportive information, not a diagnosis.)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="With no arguments: build the saved model, verify it, and print a sample result.")
    sub = parser.add_subparsers(dest="command", required=False)
    build = sub.add_parser("build", help="only fit TF-IDF on the catalogue and save the .pkl")
    build.add_argument("--catalogue", type=Path, default=CATALOGUE_PATH)
    build.add_argument("--rules", type=Path, default=RULES_PATH)
    build.add_argument("--output", type=Path, default=MODEL_PATH)
    sub.add_parser("check", help="only verify the existing .pkl against the catalogue and rules")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            _print_check_and_sample()
        elif args.command == "build":
            _print_build(build_model(args.catalogue, args.rules, args.output))
        else:  # plain: python model/...-recommender.py
            _print_build(build_model())
            _print_check_and_sample()
    except ResourceLoadError as exc:
        sys.exit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
