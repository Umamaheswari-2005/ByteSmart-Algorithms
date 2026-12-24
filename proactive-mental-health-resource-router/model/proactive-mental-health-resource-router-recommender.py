"""Hybrid recommendation engine for the Proactive Mental Health Resource Router.

Hybrid = A. rule-based matching (data/...-matching-rules.json)
       + B. content-based ranking (TF-IDF + cosine similarity over the resource catalogue).

NOTHING here is a trained diagnosis or risk model. "Build" below only fits TF-IDF on the
11-or-so catalogue texts and saves that index, so the API can load it quickly. The rules
are hand-written and provisional. relevance_score is NOT a risk score or probability.

Run from the project root, inside the uv environment:
    python model/proactive-mental-health-resource-router-recommender.py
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
import http.client
import hashlib
import json
import math
import os
import pickle
import re
import sys
import tempfile
import ipaddress
import socket
import ssl
from urllib.parse import urlsplit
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
BUILD_COMMAND = "python model/proactive-mental-health-resource-router-recommender.py"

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
RESOURCE_FIELDS = set(REQUIRED_RESOURCE_FIELDS) | {
    "also_categories", "availability_notes", "keywords", "verified_on", "verification_method",
    "resource_type", "intended_audience", "resource_owner", "source_url", "source_authority",
    "source_authority_status", "verification_status", "content_verification_status",
    "owner_verification_status", "url_reachability_status", "availability_status",
    "regional_eligibility_status", "institutional_availability", "individual_eligibility", "service_availability",
    "last_verified_at", "last_content_reviewed_at", "expires_at", "verification_evidence_ref",
    "availability_checked_at", "availability_evidence_ref", "url_checked_at", "owner_verified_at",
    "source_authority_checked_at", "authority_evidence_ref", "institutional_evidence_ref",
    "eligibility_evidence_ref", "service_evidence_ref",
}
STATUS_VALUES = {
    "verification_status": {"unknown", "unverified", "verified", "expired"},
    "content_verification_status": {"unknown", "unverified", "verified", "expired"},
    "owner_verification_status": {"unknown", "unverified", "verified"},
    "source_authority_status": {"unknown", "unverified", "verified"},
    "url_reachability_status": {"unknown", "reachable", "unreachable"},
    "availability_status": {"unknown", "available", "unavailable"},
    "regional_eligibility_status": {"unknown", "configured", "verified", "unverified"},
    "institutional_availability": {"unknown", "available", "unavailable"},
    "individual_eligibility": {"unknown", "eligible", "ineligible"},
    "service_availability": {"unknown", "available", "unavailable"},
}
REQUIRED_MODEL_KEYS = ("format_version", "built_at_utc", "sklearn_version", "source_sha256", "rules_cfg",
                       "resources", "load_warnings", "vocabulary", "idf", "doc_matrix", "doc_terms")


class ResourceLoadError(Exception):
    """The catalogue, rules or saved model is missing, invalid or out of date."""


class InputValidationError(ValueError):
    """The student's input is invalid. `.problems` is a list of readable messages."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def _verify_resource_url(url: str, timeout: float = 3.0, max_bytes: int = 65536,
                         max_redirects: int = 3) -> dict:
    """Safely inspect a public HTTPS destination without trusting HTTP success as approval.

    DNS results are checked and the TLS connection is pinned to one checked address;
    every redirect is revalidated. Only a bounded prefix is read. This does not assess
    whether a page is current, appropriate, or represents its claimed service.
    """
    if timeout <= 0 or max_bytes < 1 or max_redirects < 0:
        raise ValueError("timeout and max_bytes must be positive; max_redirects cannot be negative")
    def checked_target(target: str):
        parsed = urlsplit(target)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("only credential-free HTTPS destinations are allowed")
        port = 443 if parsed.port is None else parsed.port
        if port != 443:
            raise ValueError("only HTTPS port 443 is allowed")
        addresses = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
        public = []
        for entry in addresses:
            address = ipaddress.ip_address(entry[4][0])
            if not address.is_global:
                raise ValueError("destination resolves to a non-public network address")
            public.append((entry[4][0], entry[0]))
        if not public:
            raise ValueError("destination did not resolve")
        return parsed, public[0]

    target = url
    for redirect_count in range(max_redirects + 1):
        parsed, (ip, family) = checked_target(target)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        conn = http.client.HTTPSConnection(parsed.hostname, 443, timeout=timeout,
                                           context=ssl.create_default_context())
        try:
            conn.sock = sock
            sock.connect((ip, 443, 0, 0) if family == socket.AF_INET6 else (ip, 443))
            conn.sock = conn._context.wrap_socket(sock, server_hostname=parsed.hostname)
            conn.request("GET", path, headers={"User-Agent": "ResourceRouter-URL-Check/1.0", "Range": f"bytes=0-{max_bytes - 1}"})
            response = conn.getresponse()
            if response.status in {301, 302, 303, 307, 308}:
                location = response.getheader("Location")
                if not location or redirect_count >= max_redirects:
                    return {"status": "redirect_limit_or_missing_location", "http_status": response.status}
                from urllib.parse import urljoin
                target = urljoin(target, location)
                continue
            body_prefix = response.read(max_bytes + 1)
            return {"status": "reachable" if 200 <= response.status < 400 else "http_error",
                    "http_status": response.status, "final_url": target,
                    "content_type": response.getheader("Content-Type"),
                    "body_truncated": len(body_prefix) > max_bytes,
                    "verification_scope": "HTTP reachability only; content and service identity require human review"}
        finally:
            conn.close()
    return {"status": "redirect_limit", "http_status": None}


def verify_resource_url(url: str, timeout: float = 3.0, max_bytes: int = 65536,
                        max_redirects: int = 3) -> dict:
    """Return a controlled unreachable result for DNS, TLS, or HTTP connection errors."""
    try:
        return _verify_resource_url(url, timeout, max_bytes, max_redirects)
    except (OSError, http.client.HTTPException, ssl.SSLError, TimeoutError):
        return {"status": "unreachable", "http_status": None, "error": "dns_or_connection_failure"}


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


def _ambiguous_text(text: str) -> bool:
    """Flag literal negative, hypothetical, and third-party phrasing for abstention.

    This conservative cue check is not semantic understanding or a crisis classifier.
    """
    value = text.lower().replace("’", "'")
    cues = (
        r"\b(?:hypothetically|what if|imagine|in theory|suppose)\b",
        r"\b(?:my friend|my roommate|my sibling|someone i know|a friend of mine)\b",
        r"\b(?:i|we)\s+(?:sleep|am sleeping)\s+(?:fine|well|okay|ok|normally)\b",
        r"\b(?:no|not|never|don't|do not|doesn't|does not|without)\b(?:\W+\w+){0,3}\W+"
        r"\b(?:trouble|difficulty|problem|issue|need|struggle)\b(?:\W+\w+){0,3}\W+"
        r"\b(?:sleep|stress|worry|workload|relax|support)\w*\b",
        r"\b(?:not|no|never|don't|do not|doesn't|does not)\b(?:\W+\w+){0,2}\W+"
        r"\b(?:stressed|anxious|worried|overwhelmed|struggling)\b",
    )
    return any(re.search(pattern, value) for pattern in cues)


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
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ResourceLoadError(f"The {what} file contains duplicate key {key!r}.")
            result[key] = value
        return result
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    except ResourceLoadError:
        raise
    except json.JSONDecodeError as exc:
        raise ResourceLoadError(f"The {what} file is not valid JSON: {exc.msg} (line {exc.lineno})") from exc
    if not isinstance(data, dict):
        raise ResourceLoadError(f"The {what} file must contain a JSON object.")
    return data


def _check_rules(cfg: dict) -> None:
    allowed_root = {"rules_version", "status_note", "categories", "needs", "rules", "combination", "safety_notice"}
    if set(cfg) - allowed_root:
        raise ResourceLoadError("Rules file contains unsupported top-level fields.")
    for key in ("categories", "needs", "rules", "combination", "safety_notice"):
        if key not in cfg:
            raise ResourceLoadError(f"Rules file is missing the '{key}' section.")
    categories = cfg["categories"]
    if not isinstance(categories, dict) or not categories:
        raise ResourceLoadError("Rules file: 'categories' must be a non-empty object.")
    for category, info in categories.items():
        if (not isinstance(category, str) or not category or not isinstance(info, dict)
                or set(info) - {"label", "query_text"}
                or not isinstance(info.get("label"), str) or not info["label"].strip()
                or not isinstance(info.get("query_text"), str) or not info["query_text"].strip()):
            raise ResourceLoadError(f"Rules file: category {category!r} must have a label and query_text.")
    if not isinstance(cfg["needs"], dict) or not isinstance(cfg["rules"], list) or not isinstance(cfg["combination"], dict):
        raise ResourceLoadError("Rules file: needs, rules and combination have invalid types.")
    if set(cfg["needs"]) != set(SUPPORTED_NEEDS):
        raise ResourceLoadError("Rules file: needs must define every supported need exactly once.")
    for need, info in cfg["needs"].items():
        if (need not in SUPPORTED_NEEDS or not isinstance(info, dict)
                or set(info) - {"category", "label"}
                or info.get("category") not in categories
                or not isinstance(info.get("label"), str) or not info["label"].strip()):
            raise ResourceLoadError(f"Rules file: need '{need}' is unsupported or has an unknown category.")
    rule_ids: set[str] = set()
    rule_signatures: set[tuple] = set()
    need_rules: set[str] = set()
    for rule in cfg["rules"]:
        if not isinstance(rule, dict):
            raise ResourceLoadError("Rules file: every rule must be an object.")
        rid = rule.get("id")
        if not isinstance(rid, str) or not rid.strip() or rid in rule_ids:
            raise ResourceLoadError(f"Rules file: rule id {rid!r} is missing or duplicated.")
        rule_ids.add(rid)
        if not isinstance(rule.get("reason"), str) or not rule["reason"].strip():
            raise ResourceLoadError(f"Rule {rid}: reason must be a non-empty string.")
        if rule.get("category") not in categories:
            raise ResourceLoadError(f"Rule {rid}: unknown category.")
        weight = rule.get("weight")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 < weight <= 1:
            raise ResourceLoadError(f"Rule {rid}: weight must be between 0 (exclusive) and 1.")
        rtype = rule.get("type")
        allowed_rule_fields = {
            "need": {"id", "type", "need", "category", "weight", "reason"},
            "flag": {"id", "type", "field", "category", "weight", "reason"},
            "frequency": {"id", "type", "field", "min_level", "category", "weight", "reason", "source_item"},
        }
        if rtype not in allowed_rule_fields or set(rule) - allowed_rule_fields[rtype]:
            raise ResourceLoadError(f"Rule {rid}: contains unsupported fields for its rule type.")
        if rtype == "need" and rule.get("need") not in SUPPORTED_NEEDS:
            raise ResourceLoadError(f"Rule {rid}: unknown need.")
        elif rtype == "need" and cfg["needs"].get(rule["need"], {}).get("category") != rule["category"]:
            raise ResourceLoadError(f"Rule {rid}: category conflicts with the configured need mapping.")
        if rtype == "need":
            need_rules.add(rule["need"])
        elif rtype == "flag" and rule.get("field") not in FLAG_FIELDS:
            raise ResourceLoadError(f"Rule {rid}: unknown flag field.")
        elif rtype == "frequency" and (rule.get("field") not in FREQUENCY_FIELDS
                                       or rule.get("min_level") not in FREQUENCY_LEVELS):
            raise ResourceLoadError(f"Rule {rid}: unknown frequency field or level.")
        elif rtype not in ("need", "flag", "frequency"):
            raise ResourceLoadError(f"Rule {rid}: unknown rule type '{rtype}'.")
        signature = (rtype, rule.get("need"), rule.get("field"), rule.get("min_level"), rule["category"])
        if signature in rule_signatures:
            raise ResourceLoadError(f"Rule {rid}: duplicates an existing trigger/category mapping.")
        rule_signatures.add(signature)
    if need_rules != set(SUPPORTED_NEEDS):
        raise ResourceLoadError("Rules file: each supported need must have exactly one need rule.")
    combination = cfg["combination"]
    if set(combination) - {"w_rule", "w_text", "region_match_bonus", "text_only_min_similarity",
                           "max_resources", "max_per_category", "fallback_category", "fallback_max_resources", "weights_note"}:
        raise ResourceLoadError("Rules file: combination contains unsupported fields.")
    for key in ("w_rule", "w_text", "text_only_min_similarity"):
        value = combination.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ResourceLoadError(f"Rules file: combination.{key} must be a finite number in [0, 1].")
    if not math.isclose(combination["w_rule"] + combination["w_text"], 1.0, abs_tol=1e-9):
        raise ResourceLoadError("Rules file: w_rule and w_text must sum to 1.")
    bonus = combination.get("region_match_bonus", 0.0)
    if isinstance(bonus, bool) or not isinstance(bonus, (int, float)) or not math.isfinite(bonus) or not 0 <= bonus <= 1:
        raise ResourceLoadError("Rules file: combination.region_match_bonus must be in [0, 1].")
    for key in ("max_resources", "max_per_category", "fallback_max_resources"):
        value = combination.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ResourceLoadError(f"Rules file: combination.{key} must be a positive integer.")
    if combination.get("fallback_category") not in categories:
        raise ResourceLoadError("Rules file: fallback_category must name a configured category.")
    notice = cfg["safety_notice"]
    if not isinstance(notice, dict) or not isinstance(notice.get("text"), str) or not notice["text"].strip():
        raise ResourceLoadError("Rules file: safety_notice must contain non-empty text.")
    if set(notice) - {"text", "directory_name", "directory_url"}:
        raise ResourceLoadError("Rules file: safety_notice contains unsupported fields.")
    if "directory_url" in notice:
        try:
            directory = urlsplit(notice["directory_url"])
        except (TypeError, ValueError):
            directory = None
        if directory is None or directory.scheme != "https" or not directory.hostname or directory.username or directory.password:
            raise ResourceLoadError("Rules file: safety_notice.directory_url must be a credential-free HTTPS URL.")


def _read_catalogue(path: Path, categories: dict) -> tuple[list[dict], list[str]]:
    data = _read_json(path, "resource catalogue")
    if set(data) - {"schema_version", "catalogue_note", "resources"}:
        raise ResourceLoadError("Resource catalogue contains unsupported top-level fields.")
    if not isinstance(data.get("schema_version"), str) or not data["schema_version"].strip():
        raise ResourceLoadError("Resource catalogue requires a non-empty schema_version.")
    items = data.get("resources")
    if not isinstance(items, list) or not items:
        raise ResourceLoadError("Resource catalogue has no 'resources' list or it is empty.")
    warnings: list[str] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    resources: list[dict] = []
    for i, res in enumerate(items):
        if not isinstance(res, dict):
            raise ResourceLoadError(f"Catalogue entry #{i + 1} must be an object.")
        extra = set(res) - RESOURCE_FIELDS
        if extra:
            raise ResourceLoadError(f"Catalogue entry #{i + 1} contains unsupported fields: {', '.join(sorted(extra))}.")
        missing = [f for f in REQUIRED_RESOURCE_FIELDS if not res.get(f)]
        if missing:
            raise ResourceLoadError(f"Catalogue entry #{i + 1} is missing: {', '.join(missing)}.")
        try:
            parsed_url = urlsplit(res["url"]) if isinstance(res["url"], str) else None
            parsed_port = parsed_url.port if parsed_url is not None else None
        except ValueError:
            parsed_url, parsed_port = None, -1
        if (parsed_url is None or parsed_url.scheme != "https" or not parsed_url.hostname
                or parsed_url.username is not None or parsed_url.password is not None
                or parsed_port not in (None, 443)):
            raise ResourceLoadError(f"{res['resource_id']}: url must be a valid HTTPS URL without embedded credentials.")
        for field in ("resource_id", "name", "category", "description", "intended_use", "url", "source_organisation", "origin_region"):
            if not isinstance(res[field], str) or not res[field].strip():
                raise ResourceLoadError(f"Catalogue entry #{i + 1}: {field} must be a non-empty string.")
        if not isinstance(res.get("keywords", []), list) or any(not isinstance(word, str) for word in res.get("keywords", [])):
            raise ResourceLoadError(f"{res['resource_id']}: keywords must be a list of strings.")
        if res["origin_region"] not in (*SUPPORTED_REGIONS, "global"):
            raise ResourceLoadError(f"{res['resource_id']}: origin_region is unsupported.")
        for field in ("verified_on", "last_verified_at", "last_content_reviewed_at", "expires_at",
                      "availability_checked_at", "url_checked_at", "owner_verified_at", "source_authority_checked_at"):
            if field in res:
                try:
                    if field == "verified_on":
                        datetime.strptime(res[field], "%Y-%m-%d")
                    else:
                        datetime.fromisoformat(res[field].replace("Z", "+00:00"))
                except (TypeError, ValueError, AttributeError):
                    raise ResourceLoadError(f"{res['resource_id']}: {field} must be a valid ISO date or timestamp.") from None
        for field in ("verification_method", "resource_owner", "source_url", "source_authority",
                      "verification_evidence_ref", "availability_evidence_ref", "institutional_evidence_ref",
                      "eligibility_evidence_ref", "service_evidence_ref", "authority_evidence_ref"):
            if field in res and (not isinstance(res[field], str) or not res[field].strip()):
                raise ResourceLoadError(f"{res['resource_id']}: {field} must be a non-empty string when provided.")
        for field in ("resource_type", "intended_audience"):
            if field in res and (not isinstance(res[field], str) or not res[field].strip()):
                raise ResourceLoadError(f"{res['resource_id']}: {field} must be a non-empty string when provided.")
        for field in ("verification_status", "content_verification_status", "owner_verification_status",
                      "source_authority_status", "url_reachability_status", "availability_status", "regional_eligibility_status", "institutional_availability",
                      "individual_eligibility", "service_availability"):
            if field in res and (not isinstance(res[field], str) or res[field] not in STATUS_VALUES[field]):
                raise ResourceLoadError(f"{res['resource_id']}: {field} has an unsupported status.")
        if res.get("verification_status") == "verified" and res.get("content_verification_status") != "verified":
            raise ResourceLoadError(f"{res['resource_id']}: verified requires content_verification_status=verified.")
        if res.get("verification_status") == "verified" and not all(
                res.get(key) for key in ("last_verified_at", "verification_method", "verification_evidence_ref")):
            raise ResourceLoadError(f"{res['resource_id']}: verified status requires timestamp, method, and evidence reference.")
        if res.get("availability_status") == "available" and not all(
                res.get(key) for key in ("availability_checked_at", "availability_evidence_ref")):
            raise ResourceLoadError(f"{res['resource_id']}: available status requires a check timestamp and evidence reference.")
        if res.get("availability_status") == "available" and res.get("service_availability") != "available":
            raise ResourceLoadError(f"{res['resource_id']}: available status conflicts with service_availability.")
        if res.get("service_availability") == "available" and res.get("availability_status") != "available":
            raise ResourceLoadError(f"{res['resource_id']}: service_availability conflicts with availability_status.")
        if res.get("url_reachability_status") == "reachable" and not res.get("url_checked_at"):
            raise ResourceLoadError(f"{res['resource_id']}: reachable status requires url_checked_at.")
        if res.get("url_reachability_status") == "unreachable" and not res.get("url_checked_at"):
            raise ResourceLoadError(f"{res['resource_id']}: unreachable status requires url_checked_at.")
        if res.get("owner_verification_status") == "verified" and not all(
                res.get(key) for key in ("resource_owner", "owner_verified_at")):
            raise ResourceLoadError(f"{res['resource_id']}: verified owner status requires owner and timestamp.")
        if res.get("source_authority_status") == "verified" and not all(
                res.get(key) for key in ("source_authority", "source_authority_checked_at", "authority_evidence_ref")):
            raise ResourceLoadError(f"{res['resource_id']}: verified source authority requires source, timestamp, and evidence reference.")
        if res.get("institutional_availability") in {"available", "unavailable"} and not res.get("institutional_evidence_ref"):
            raise ResourceLoadError(f"{res['resource_id']}: institutional status requires institutional_evidence_ref.")
        if res.get("individual_eligibility") in {"eligible", "ineligible"} and not res.get("eligibility_evidence_ref"):
            raise ResourceLoadError(f"{res['resource_id']}: individual eligibility requires eligibility_evidence_ref.")
        if res.get("service_availability") in {"available", "unavailable"} and not res.get("service_evidence_ref"):
            raise ResourceLoadError(f"{res['resource_id']}: service status requires service_evidence_ref.")
        if res.get("source_url"):
            try:
                source = urlsplit(res["source_url"])
                source_port = source.port
            except ValueError:
                source, source_port = None, -1
            if source is None or source.scheme != "https" or not source.hostname or source.username or source.password or source_port not in (None, 443):
                raise ResourceLoadError(f"{res['resource_id']}: source_url must be a credential-free HTTPS URL.")
        if not isinstance(res["eligible_regions"], list) or not res["eligible_regions"] or any(
                region not in (*SUPPORTED_REGIONS, "any") for region in res["eligible_regions"]):
            raise ResourceLoadError(f"{res['resource_id']}: eligible_regions must be a non-empty list of supported regions.")
        if "any" in res["eligible_regions"] and len(res["eligible_regions"]) != 1:
            raise ResourceLoadError(f"{res['resource_id']}: 'any' cannot be combined with restricted regions.")
        more = res.get("also_categories", [])
        if not isinstance(more, list) or any(not isinstance(c, str) for c in more):
            raise ResourceLoadError(f"{res['resource_id']}: also_categories must be a list of category names.")
        cats = [res["category"], *more]
        if any(c not in categories for c in cats):
            raise ResourceLoadError(f"{res['resource_id']}: unknown category in {cats}.")
        url_key = res["url"].rstrip("/").lower()
        if res["resource_id"] in seen_ids or url_key in seen_urls:
            raise ResourceLoadError(f"Catalogue entry #{i + 1} conflicts with an earlier resource identifier or URL.")
        seen_ids.add(res["resource_id"])
        seen_urls.add(url_key)
        res = dict(res)
        # The legacy verified_on field describes a search-result observation, not a checked live endpoint.
        res["verification_status"] = res.get("verification_status", "unverified")
        res["content_verification_status"] = res.get("content_verification_status", "unverified")
        res["owner_verification_status"] = res.get("owner_verification_status", "unknown")
        res["source_authority_status"] = res.get("source_authority_status", "unknown")
        res["url_reachability_status"] = res.get("url_reachability_status", "unknown")
        res["availability_status"] = res.get("availability_status", "unknown")
        res["regional_eligibility_status"] = res.get("regional_eligibility_status", "configured")
        res["institutional_availability"] = res.get("institutional_availability", "unknown")
        res["individual_eligibility"] = res.get("individual_eligibility", "unknown")
        res["service_availability"] = res.get("service_availability", "unknown")
        if res.get("expires_at"):
            expiry = datetime.fromisoformat(res["expires_at"].replace("Z", "+00:00"))
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
            if expiry <= datetime.now(timezone.utc):
                res["verification_status"] = "expired"
                res["content_verification_status"] = "expired"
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
        verified_count = sum(r.get("verification_status") == "verified"
                             and r.get("content_verification_status") == "verified" for r in self.resources)
        verified_available = sum(r.get("verification_status") == "verified"
                                 and r.get("content_verification_status") == "verified"
                                 and r.get("availability_status") == "available"
                                 and r.get("service_availability") == "available" for r in self.resources)
        category_counts = {
            category: sum(category in resource["_categories"] for resource in self.resources)
            for category in self.categories
        }
        region_counts = {
            region: sum("any" in resource["eligible_regions"] or region in resource["eligible_regions"]
                        for resource in self.resources)
            for region in SUPPORTED_REGIONS
        }
        return {"resource_count": len(self.resources), "rules_count": len(self.rules_cfg["rules"]),
                "rules_version": self.rules_cfg.get("rules_version"), "warnings": list(self.load_warnings),
                "ranking_source": "pickle", "model_matches_catalogue": True,
                "model_built_at_utc": self.artifact["built_at_utc"],
                "ranking_ready": bool(self.resources), "verified_resource_count": verified_count,
                "verified_service_resource_count": verified_available,
                "verified_resource_ready": verified_available > 0,
                "unverified_resource_count": len(self.resources) - verified_count,
                "catalogue_coverage": {"category_resource_counts": category_counts,
                                       "categories_without_resources": [c for c, n in category_counts.items() if n == 0],
                                       "single_resource_categories": [c for c, n in category_counts.items() if n == 1],
                                       "region_eligible_resource_counts": region_counts,
                                       "verified_resource_count": verified_count,
                                       "unverified_resource_count": len(self.resources) - verified_count,
                                       "unknown_availability_count": sum(r.get("availability_status") == "unknown" for r in self.resources),
                                       "unknown_regional_eligibility_count": sum(r.get("regional_eligibility_status", "configured") in {"unknown", "unverified"} for r in self.resources),
                                       "basis": "Counts from the loaded catalogue and configured region lists; not an estimate of student need or equivalent access."}}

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

    # ---- Component C: combine
    def recommend(self, student: StudentInput | dict) -> dict:
        if not isinstance(student, StudentInput):
            student = validate_input(student)
        comb = self.rules_cfg["combination"]
        safety_notice = {**self.rules_cfg["safety_notice"], "verification_status": "unverified",
                         "availability_status": "unknown",
                         "note": "This directory link has not been checked by this service; local support information may differ."}
        base = {"safety_notice": safety_notice, "disclaimer": DISCLAIMER,
                "choice_note": CHOICE_NOTE, "score_note": SCORE_NOTE}
        neutral_checkin = (all(getattr(student, field) == "not_at_all" for field in FREQUENCY_FIELDS)
                           and not student.needs and not student.free_text
                           and student.wants_professional_support is not True)
        if neutral_checkin:
            return {**base, "status": "no_support_indicated", "resource_state": "not_applicable", "matched_categories": [], "recommendations": [],
                    "message": "Your answers did not indicate a support area covered by this tool. This is not an assessment of wellbeing.",
                    "clarifying_question": None}
        if student.free_text and _ambiguous_text(student.free_text):
            return {**base, "status": "fallback_ambiguous_input", "resource_state": "not_applicable", "matched_categories": [], "recommendations": [],
                    "message": "I couldn't tell whether you are describing a support need for yourself. This text matcher can miss context, so it has not selected a resource.",
                    "clarifying_question": "Are you looking for support for yourself? If so, choose a topic or describe the support you want."}
        matched = self.match_rules(student)
        sims = self._text_similarity(student, matched)

        candidates = []
        for i, res in enumerate(self.resources):
            if res.get("verification_status") == "expired" or res.get("availability_status") == "unavailable" or res.get("service_availability") == "unavailable":
                continue
            if res.get("regional_eligibility_status", "configured") in {"unknown", "unverified"}:
                continue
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
            chosen.append(self._format(res, i, final, cats_hit, matched, student, bonus, rule_c, sim))
            if len(chosen) >= comb["max_resources"]:
                break

        if chosen:
            cats_out = [{"category": c, "label": self.categories[c]["label"], "match_strength": round(m["score"], 2),
                         "triggered_by": m["reasons"]} for c, m in sorted(matched.items(), key=lambda kv: -kv[1]["score"])]
            ready_count = sum(r.get("verification_status") == "verified"
                              and r.get("content_verification_status") == "verified"
                              and r.get("availability_status") == "available"
                              and r.get("service_availability") == "available" for r in chosen)
            if ready_count == len(chosen):
                status, message, resource_state = "matched", "Here are resources that match what you told us.", "verified_available"
            elif ready_count:
                status, message, resource_state = "matched_unverified", "Some matching links have not had current availability confirmed.", "mixed"
            else:
                status = "no_available_verified_resources"
                message = "No matching resource is currently verified as available. The listed links are unverified informational matches."
                resource_state = "unverified"
            return {**base, "status": status, "resource_state": resource_state, "matched_categories": cats_out, "recommendations": chosen,
                    "message": message, "clarifying_question": None}
        return {**base, **self._fallback(student, matched)}

    def _format(self, res, idx, final, cats_hit, matched, student, bonus, rule_component=0.0, similarity=0.0) -> dict:
        reasons = [r for c in cats_hit for r in matched[c]["reasons"]]
        if similarity > 0:
            basis = "your description and the selected topic" if student.free_text else "the selected topic"
            reasons.append(f"Word-based text similarity from {basis} contributed to this match; it is not semantic or clinical understanding.")
        if bonus:
            reasons.append("This resource comes from the region you selected.")
        if not reasons:
            reasons.append("The wording of this resource is similar to your description.")
        reasons.append("Intended use: " + res["intended_use"])
        reasons.append("Regional display follows the catalogue region list; individual and institutional eligibility are unknown unless separately confirmed.")
        comb = self.rules_cfg["combination"]
        score_parts = {"rule": round(comb["w_rule"] * rule_component, 6),
                       "text_similarity": round(comb["w_text"] * similarity, 6),
                       "regional_bonus": round(bonus, 6)}
        score_parts["raw_total"] = round(sum(score_parts.values()), 6)
        score_parts["final_score"] = round(final, 6)
        availability_notes = res.get("availability_notes", "")
        availability_notes = (availability_notes + " " if availability_notes else "") + (
            "Catalogue status is unverified; current service availability and individual access have not been checked.")
        return {"resource_id": res["resource_id"], "name": res["name"], "category": res["category"],
                "description": res["description"], "intended_use": res["intended_use"], "url": res["url"],
                "source_organisation": res["source_organisation"], "availability_notes": availability_notes,
                "verification_status": res.get("verification_status", "unknown"),
                "content_verification_status": res.get("content_verification_status", "unknown"),
                "owner_verification_status": res.get("owner_verification_status", "unknown"),
                "source_authority_status": res.get("source_authority_status", "unknown"),
                "url_reachability_status": res.get("url_reachability_status", "unknown"),
                "availability_status": res.get("availability_status", "unknown"),
                "regional_eligibility_status": res.get("regional_eligibility_status", "configured"),
                "institutional_availability": res.get("institutional_availability", "unknown"),
                "individual_eligibility": res.get("individual_eligibility", "unknown"),
                "service_availability": res.get("service_availability", "unknown"),
                "resource_type": res.get("resource_type", "unknown"),
                "intended_audience": res.get("intended_audience", "unknown"),
                "scoring_details": score_parts,
                "relevance_score": round(final, 3), "why_recommended": reasons}

    def _fallback(self, student: StudentInput, matched: dict) -> dict:
        """Safe fallback: general resources from the catalogue, plus a clarifying question."""
        comb = self.rules_cfg["combination"]
        fb_cat = comb.get("fallback_category")
        raw_general = [r for r in self.resources if fb_cat in r["_categories"]]
        configured_general = [r for r in raw_general
                              if r.get("regional_eligibility_status", "configured") not in {"unknown", "unverified"}]
        region_general = [r for r in configured_general
                          if "any" in r["eligible_regions"] or student.region in r["eligible_regions"]]
        general = [r for r in region_general
                   if r.get("verification_status") != "expired"
                   and r.get("availability_status") != "unavailable"
                   and r.get("service_availability") != "unavailable"]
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
        if recs:
            ready = [r for r in recs if r["verification_status"] == "verified"
                     and r["availability_status"] == "available" and r["service_availability"] == "available"]
            if not ready:
                msg += " The offered links are not verified as currently available."
        elif not raw_general:
            msg += " No general-wellbeing resources are configured in the catalogue."
        elif not configured_general or not region_general:
            status = "no_eligible_resources"
            msg += " No general resource has confirmed eligibility for this region."
        else:
            status = "no_available_verified_resources"
            msg += " No general resource is verified as currently available."
        resource_state = ("verified_available" if recs and all(
            r["verification_status"] == "verified" and r["availability_status"] == "available"
            and r["service_availability"] == "available" for r in recs)
                          else "unverified" if recs else "none_configured" if not raw_general
                          else "ineligible" if not region_general else "unavailable_or_unverified")
        return {"status": status, "resource_state": resource_state, "matched_categories": [], "recommendations": recs, "message": msg,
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
