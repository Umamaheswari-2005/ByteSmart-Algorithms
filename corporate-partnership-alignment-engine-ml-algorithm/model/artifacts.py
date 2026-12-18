"""Non-executable JSON/NPZ model bundle persistence with integrity checking."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer


ARTIFACT_SCHEMA_VERSION = "2.0.0"
ARRAY_NAMES = {"sim", "cov", "aa", "score", "uni_emb", "vectorizer_idf"}


def checksum_path(metadata_path: Path) -> Path:
    return metadata_path.with_suffix(metadata_path.suffix + ".checksums.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_bundle(metadata_path: Path, arrays_path: Path, metadata: dict, arrays: dict, vectorizer=None) -> None:
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    arrays_to_save = {name: np.asarray(arrays[name]) for name in ("sim", "cov", "aa", "score", "uni_emb")}
    safe_meta = dict(metadata)
    safe_meta["artifact_schema_version"] = ARTIFACT_SCHEMA_VERSION
    if vectorizer is not None:
        safe_meta["vectorizer_vocabulary"] = vectorizer.vocabulary_
        arrays_to_save["vectorizer_idf"] = np.asarray(vectorizer.idf_, dtype=np.float64)
    else:
        safe_meta["vectorizer_vocabulary"] = None

    temp_json = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    temp_npz = arrays_path.with_suffix(arrays_path.suffix + ".tmp")
    temp_manifest = checksum_path(metadata_path).with_suffix(".tmp")
    with temp_npz.open("wb") as destination:
        np.savez_compressed(destination, **arrays_to_save)
    temp_json.write_text(json.dumps(safe_meta, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp_npz, arrays_path)
    os.replace(temp_json, metadata_path)
    manifest = {
        "format": "corporate-alignment-sha256-v1",
        "metadata_sha256": _sha256(metadata_path),
        "arrays_sha256": _sha256(arrays_path),
    }
    temp_manifest.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="ascii")
    os.replace(temp_manifest, checksum_path(metadata_path))


def load_bundle(metadata_path: Path, arrays_path: Path, supported_model_versions=("2.0.0", "2.1.0")):
    manifest_path = checksum_path(metadata_path)
    if not metadata_path.is_file() or not arrays_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Safe model JSON, NPZ arrays, or checksum manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="ascii"))
        metadata_bytes = metadata_path.read_bytes()
        metadata_hash = hashlib.sha256(metadata_bytes).hexdigest()
        arrays_hash = _sha256(arrays_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("Model artifact checksum manifest is invalid") from exc
    if manifest.get("format") != "corporate-alignment-sha256-v1":
        raise ValueError("Unsupported model checksum manifest format")
    if not hmac.compare_digest(str(manifest.get("metadata_sha256", "")), metadata_hash):
        raise ValueError("Model metadata checksum verification failed")
    if not hmac.compare_digest(str(manifest.get("arrays_sha256", "")), arrays_hash):
        raise ValueError("Model array checksum verification failed")
    try:
        metadata = json.loads(metadata_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Model metadata JSON is invalid") from exc
    if metadata.get("artifact_schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ValueError("Incompatible model artifact schema version")
    if metadata.get("model_version") not in supported_model_versions:
        raise ValueError(f"Incompatible model version; expected one of {', '.join(supported_model_versions)}")
    required_meta = ("company_ids", "university_ids", "company_names", "university_names", "company_skills", "university_skills", "skill_vocab", "skill_weight", "weights", "embedder")
    if any(key not in metadata for key in required_meta):
        raise ValueError("Model metadata is missing required fields")

    try:
        with np.load(arrays_path, allow_pickle=False) as archive:
            if not set(archive.files).issubset(ARRAY_NAMES):
                raise ValueError("Model array bundle contains unknown arrays")
            arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
    except (OSError, ValueError) as exc:
        raise ValueError("Model NPZ array bundle is invalid") from exc
    required_arrays = {"sim", "cov", "aa", "score", "uni_emb"}
    if not required_arrays.issubset(arrays):
        raise ValueError("Model array bundle is missing required arrays")
    shape = (len(metadata["company_ids"]), len(metadata["university_ids"]))
    if any(arrays[name].shape != shape for name in ("sim", "cov", "aa", "score")):
        raise ValueError("Model score arrays have incompatible dimensions")
    if arrays["uni_emb"].ndim != 2 or arrays["uni_emb"].shape[0] != shape[1]:
        raise ValueError("Model university embedding array has incompatible dimensions")
    if any(not np.isfinite(arrays[name]).all() for name in required_arrays):
        raise ValueError("Model arrays contain non-finite values")
    if len(set(metadata["company_ids"])) != len(metadata["company_ids"]) or len(set(metadata["university_ids"])) != len(metadata["university_ids"]):
        raise ValueError("Model organization IDs must be unique")

    vectorizer = None
    vocabulary = metadata.get("vectorizer_vocabulary")
    if metadata["embedder"] == "tfidf":
        if not isinstance(vocabulary, dict) or "vectorizer_idf" not in arrays:
            raise ValueError("TF-IDF artifact is missing its fitted vocabulary or IDF vector")
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        vectorizer.vocabulary_ = {str(token): int(index) for token, index in vocabulary.items()}
        vectorizer.fixed_vocabulary_ = True
        vectorizer._tfidf = TfidfTransformer(
            norm=vectorizer.norm,
            use_idf=vectorizer.use_idf,
            smooth_idf=vectorizer.smooth_idf,
            sublinear_tf=vectorizer.sublinear_tf,
        )
        idf = np.asarray(arrays["vectorizer_idf"], dtype=np.float64)
        if idf.shape != (len(vectorizer.vocabulary_),) or not np.isfinite(idf).all():
            raise ValueError("TF-IDF IDF vector has incompatible dimensions")
        vectorizer._tfidf.idf_ = idf
    return metadata, arrays, vectorizer
