"""Safe model artifact save/load (remediation A-06).

The model is stored as XGBoost's native JSON format, which cannot execute code
when loaded, together with a manifest JSON. Loading verifies the artifact's
SHA-256 against the manifest AND against an independently supplied expected
hash, and refuses pickle files outright.
"""
import hashlib
import json
import os

import sklearn
import xgboost
from xgboost import XGBClassifier

ARTIFACT_FORMAT = "xgboost-json"
PICKLE_SUFFIXES = (".pkl", ".pickle", ".joblib")


class ModelArtifactError(RuntimeError):
    """Raised when a model artifact is missing, unsafe or does not match its manifest."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_manifest_path(model_path):
    base, _ = os.path.splitext(model_path)
    return base + "-manifest.json"


def save_model(classifier, feature_names, model_path, metadata):
    """Write the fitted XGBClassifier as JSON plus a manifest; return the manifest."""
    feature_names = [str(c) for c in feature_names]
    classifier.get_booster().feature_names = feature_names
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    classifier.save_model(model_path)
    manifest = {
        "artifact_format": ARTIFACT_FORMAT,
        "artifact_file": os.path.basename(model_path),
        "artifact_sha256": sha256_file(model_path),
        "feature_names": feature_names,
        "xgboost_version": xgboost.__version__,
        "sklearn_version": sklearn.__version__,
    }
    manifest.update(metadata)
    with open(default_manifest_path(model_path), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def load_model(model_path, manifest_path, expected_sha256):
    """Load a JSON model after integrity checks. Raises ModelArtifactError on any problem."""
    if not model_path or model_path.lower().endswith(PICKLE_SUFFIXES):
        raise ModelArtifactError(f"Refusing to load {model_path!r}: pickle-based artifacts are not accepted")
    if not expected_sha256:
        raise ModelArtifactError("MODEL_SHA256 is not set: the expected artifact hash must be supplied by deployment configuration")
    if not os.path.isfile(model_path):
        raise ModelArtifactError(f"Model artifact not found: {model_path}")
    if not os.path.isfile(manifest_path):
        raise ModelArtifactError(f"Model manifest not found: {manifest_path}")
    with open(manifest_path) as f:
        manifest = json.load(f)
    if manifest.get("artifact_format") != ARTIFACT_FORMAT:
        raise ModelArtifactError(f"Unsupported artifact format: {manifest.get('artifact_format')!r}")
    actual = sha256_file(model_path)
    if actual != manifest.get("artifact_sha256"):
        raise ModelArtifactError(f"Artifact hash {actual} does not match manifest {manifest.get('artifact_sha256')}")
    if actual != expected_sha256.strip().lower():
        raise ModelArtifactError(f"Artifact hash {actual} does not match MODEL_SHA256 {expected_sha256}")
    model = XGBClassifier()
    model.load_model(model_path)
    booster_names = model.get_booster().feature_names
    if list(booster_names or []) != list(manifest["feature_names"]):
        raise ModelArtifactError("Feature names stored in the artifact do not match the manifest")
    return model, manifest
