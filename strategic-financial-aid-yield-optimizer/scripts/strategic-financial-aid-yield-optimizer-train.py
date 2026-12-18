"""
Trains the Strategic Financial Aid Yield XGBoost classifier on the synthetic
model-ready dataset and saves the fitted scikit-learn pipeline as a pickle,
plus a manifest:

    model/strategic-financial-aid-yield-model-pipeline.pkl
    model/strategic-financial-aid-yield-model-pipeline-manifest.json

The preprocessing, model configuration (n_estimators, max_depth, learning_rate,
subsample, colsample_bytree), split and evaluation are unchanged from the
original script, and the pickle is byte-identical to the originally reviewed
artifact. Because a pickle can execute code when loaded, the service checks the
artifact SHA-256 against the manifest and MODEL_SHA256 BEFORE opening it, and
opens it with a restricted unpickler that only allows the classes the model
contains.

The label is SYNTHETIC and CIRCULAR (generated from the inputs by the dataset
generator; Prompt A LB-01). The printed metrics are a software sanity check
only, not evidence of real-world performance.

Usage (from the project root):
    python scripts/strategic-financial-aid-yield-optimizer-synthetic-dataset-generator.py
    python scripts/strategic-financial-aid-yield-optimizer-train.py
    python scripts/strategic-financial-aid-yield-optimizer-train.py --evaluate-baselines [--folds 5 --repeats 5]
        (baseline comparison, reporting only; does not train or save a model)

Self-contained: the shared feature specification (also present, identically, in
the generator and app.py) is included below. Training refuses to run if the
data was generated under a different specification.
"""
import argparse
import os
import pickle

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

import sklearn
import xgboost
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# =============================================================================
# BEGIN SHARED FEATURE SPECIFICATION (v3.1.0)
# This block is copied IDENTICALLY into the dataset generator, the training
# script and app.py so that each file is self-contained. Do not edit one copy
# alone: feature_spec_fingerprint() hashes the constants AND sample outputs of
# derive() and encode(). The generator records the fingerprint next to the data,
# training refuses to run and the service refuses to start if their copy gives a
# different fingerprint (remediation A-05 safeguard for the single-file layout).
# =============================================================================
import hashlib
import json

import numpy as np
import pandas as pd

# Ordinal tier codes used by the trained model. Prompt A (CL-10) found the
# ordering unjustified; it is kept unchanged here because changing it requires
# retraining and a human decision (see remediation report).
TIER_MAPPING = {
    "Community College": 0,
    "Regional Comprehensive": 1,
    "R2 Doctoral": 2,
    "R1 Research": 3,
    "Liberal Arts College": 4,
}

LOCALE_CATEGORIES = ["City", "Suburb", "Town", "Rural"]
# pandas.get_dummies(drop_first=True) drops the alphabetically first category
# and appends the remaining dummies in alphabetical order.
LOCALE_BASELINE = "City"
LOCALE_DUMMY_CATEGORIES = sorted(c for c in LOCALE_CATEGORIES if c != LOCALE_BASELINE)

# Training-time aid rules (original generator L110-115, L506-519).
# PROVISIONAL at serving time pending reviewer decision Q3.
MAX_AID_SHARE_OF_COA = 0.95
NPIR_INCOME_FLOOR = 1000
NPIR_CLIP_MAX = 5.0

# Ordered model inputs, by name. Serving aligns to the model manifest by name.
MODEL_FEATURES = [
    "is_in_state", "student_aid_index", "adjusted_gross_income", "first_gen", "pell_eligible",
    "hs_gpa", "sat_act_percentile", "institutional_tier", "cost_of_attendance", "miles_from_campus",
    "fafsa_month_sin", "fafsa_month_cos", "demonstrated_interest", "merit_scholarship_amt",
    "need_grant_amt", "net_price", "net_price_to_income_ratio", "financial_aid_discount_rate",
    "unmet_financial_need_gap", "engagement_velocity",
] + [f"urban_centric_locale_{c}" for c in LOCALE_DUMMY_CATEGORIES]

DERIVED_FIELDS = ["net_price", "net_price_to_income_ratio", "financial_aid_discount_rate", "unmet_financial_need_gap"]


class FeatureAlignmentError(ValueError):
    """Raised when produced features and expected model features differ by name."""


def derive(cost_of_attendance, merit, need, sai, agi):
    """Derived aid quantities, computed exactly as in training.

    Works on scalars or numpy arrays. Returns a dict with total_aid_package,
    net_price, net_price_to_income_ratio (raw, before log1p),
    financial_aid_discount_rate and unmet_financial_need_gap.
    """
    coa = np.asarray(cost_of_attendance, dtype=float)
    total = np.clip(np.asarray(merit, dtype=float) + np.asarray(need, dtype=float), 0,
                    coa * MAX_AID_SHARE_OF_COA).round(0)
    net_price = np.clip(coa - total, 0, None).round(0)
    npir = (coa - total) / np.clip(np.asarray(agi, dtype=float), NPIR_INCOME_FLOOR, None)
    npir = np.clip(npir, 0, NPIR_CLIP_MAX).round(4)
    fadr = (total / coa).round(4)
    ufng = np.clip(coa - (np.asarray(sai, dtype=float) + total), 0, None).round(0)
    out = {"total_aid_package": total, "net_price": net_price, "net_price_to_income_ratio": npir,
           "financial_aid_discount_rate": fadr, "unmet_financial_need_gap": ufng}
    if np.ndim(coa) == 0:
        out = {k: float(v) for k, v in out.items()}
    return out


def encode(df):
    """Encode raw applicant columns into model columns (tier code, locale dummies, log1p NPIR).

    Only transforms the columns present; never adds placeholder values.
    """
    out = df.copy()
    if "institutional_tier" in out.columns:
        out["institutional_tier"] = out["institutional_tier"].map(TIER_MAPPING)
    if "urban_centric_locale" in out.columns:
        locale = out.pop("urban_centric_locale")
        for cat in LOCALE_DUMMY_CATEGORIES:
            out[f"urban_centric_locale_{cat}"] = (locale == cat).astype(int)
    if "net_price_to_income_ratio" in out.columns:
        out["net_price_to_income_ratio"] = np.log1p(out["net_price_to_income_ratio"])
    return out


def check_alignment(produced_columns, expected_columns):
    """Raise FeatureAlignmentError unless both name sets are identical."""
    produced, expected = list(produced_columns), list(expected_columns)
    missing = [c for c in expected if c not in produced]
    extra = [c for c in produced if c not in expected]
    if missing or extra:
        raise FeatureAlignmentError(
            f"Feature mismatch between preprocessing and model: missing={missing} unexpected={extra}")


def align(df, expected_columns):
    """Return df with columns in the expected order, after an exact name check."""
    check_alignment(df.columns, expected_columns)
    return df[list(expected_columns)]


ARTIFACT_FORMAT = "sklearn-pipeline-pickle"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_manifest_path(model_path):
    base, _ = os.path.splitext(model_path)
    return base + "-manifest.json"


def feature_spec_fingerprint():
    """SHA-256 over the feature constants and sample outputs of derive()/encode()."""
    probe_derive = derive([63000.0, 8000.0, 19000.0], [22000.0, 0.0, 1500.0], [18000.0, 9000.0, 6000.0],
                          [3200.0, -1500.0, 3200.0], [61000.0, 0.0, 58000.0])
    probe_raw = pd.DataFrame({
        "institutional_tier": list(TIER_MAPPING),
        "urban_centric_locale": ["City", "Suburb", "Town", "Rural", "City"],
        "net_price_to_income_ratio": [0.0, 0.377, 1.0, 5.0, 0.1],
    })
    encoded = encode(probe_raw)
    spec = {
        "TIER_MAPPING": TIER_MAPPING, "LOCALE_CATEGORIES": LOCALE_CATEGORIES, "LOCALE_BASELINE": LOCALE_BASELINE,
        "MODEL_FEATURES": MODEL_FEATURES, "DERIVED_FIELDS": DERIVED_FIELDS,
        "MAX_AID_SHARE_OF_COA": MAX_AID_SHARE_OF_COA, "NPIR_INCOME_FLOOR": NPIR_INCOME_FLOOR,
        "NPIR_CLIP_MAX": NPIR_CLIP_MAX, "ARTIFACT_FORMAT": ARTIFACT_FORMAT,
        "derive_probe": {k: [float(x) for x in v] for k, v in probe_derive.items()},
        "encode_probe": {"columns": list(encoded.columns),
                         "values": encoded.astype(float).round(12).to_numpy().tolist()},
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
# =============================================================================
# END SHARED FEATURE SPECIFICATION
# =============================================================================


# =============================================================================
# Model saving: pickle + manifest (formerly yield_model_io.py)
# =============================================================================
def save_model(pipeline, model_path, metadata):
    """Write the fitted pipeline as a pickle plus a manifest; return the manifest.

    The manifest records the artifact SHA-256 and feature names; the service
    verifies both before and after loading (see app.py load_model).
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    manifest = {
        "artifact_format": ARTIFACT_FORMAT,
        "artifact_file": os.path.basename(model_path),
        "artifact_sha256": sha256_file(model_path),
        "feature_names": [str(c) for c in pipeline.feature_names_in_],
        "xgboost_version": xgboost.__version__,
        "sklearn_version": sklearn.__version__,
    }
    manifest.update(metadata)
    with open(default_manifest_path(model_path), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest

RANDOM_STATE = 42

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, "data", "strategic-financial-aid-yield-dataset-model-ready.csv")
MODEL_PATH = os.path.join(ROOT_DIR, "model", "strategic-financial-aid-yield-model-pipeline.pkl")
HOLDOUT_PATH = os.path.join(ROOT_DIR, "data", "yield_test_holdout.csv")

TARGET_COL = "enrolled"


# =============================================================================
# Baseline comparison (formerly evaluate_baselines.py)
# =============================================================================
# Baseline comparison for the yield classifier (remediation A-12; Prompt B TC-061,
# Prompt C TC-C-002).
#
# Runs the prior, a logistic regression, a depth-3 tree and the production
# XGBoost configuration on IDENTICAL repeated stratified folds, and reports
# AUC, log-loss, Brier score, the XGBoost generalisation gap and a
# Nadeau-Bengio corrected repeated-CV t-test of (XGBoost - logistic regression).
#
# This script does NOT choose, tune or retrain the production model. On the
# current synthetic data the label is CIRCULAR (Prompt A LB-01), so every number
# it prints is a software sanity check, not performance evidence. Acceptance
# margins must be pre-registered before it is run on real data (TC-C-005).
BANNER = ("SYNTHETIC LABEL - software sanity check, not performance evidence "
          "(label generated from the inputs; Prompt A LB-01 CIRCULAR). No model is selected by this script.")


def make_models():
    return {
        "prior": DummyClassifier(strategy="prior"),
        "logistic_regression": Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=5000))]),
        "tree_depth3": Pipeline([("impute", SimpleImputer(strategy="median")),
                                 ("clf", DecisionTreeClassifier(max_depth=3, random_state=0))]),
        # Must match the production configuration in strategic-financial-aid-yield-optimizer-train.py.
        "xgboost_production_config": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                                                   colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=2),
    }


def corrected_t_test(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated CV."""
    diffs = np.asarray(diffs, dtype=float)
    j = len(diffs)
    var = diffs.var(ddof=1)
    if var == 0:
        return float(diffs.mean()), float("nan"), float("nan")
    t = diffs.mean() / np.sqrt((1.0 / j + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=j - 1)
    return float(diffs.mean()), float(t), float(p)


def run_baseline_comparison(data_path, folds, repeats, seed):
    """Baseline comparison (remediation A-12). Reporting only; never trains the production artifact."""

    print(BANNER)
    df = pd.read_csv(data_path)
    X, y = df.drop(columns=[TARGET_COL]), df[TARGET_COL]
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    rows, n_train, n_test = [], None, None
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        n_train, n_test = len(tr), len(te)
        for name, model in make_models().items():
            model.fit(X.iloc[tr], y.iloc[tr])
            p = model.predict_proba(X.iloc[te])[:, 1]
            row = {"fold": fold, "model": name, "auc": roc_auc_score(y.iloc[te], p),
                   "log_loss": log_loss(y.iloc[te], p), "brier": brier_score_loss(y.iloc[te], p)}
            if name == "xgboost_production_config":
                row["train_auc"] = roc_auc_score(y.iloc[tr], model.predict_proba(X.iloc[tr])[:, 1])
            rows.append(row)
    res = pd.DataFrame(rows)
    summary = res.groupby("model")[["auc", "log_loss", "brier"]].agg(["mean", "std"]).round(4)
    print(f"\nFolds: {folds} x {repeats} repeats (seed {seed}); n_train={n_train}, n_test={n_test}")
    print(summary.to_string())
    xgb = res[res.model == "xgboost_production_config"].sort_values("fold")
    lr = res[res.model == "logistic_regression"].sort_values("fold")
    gap = (xgb["train_auc"] - xgb["auc"]).to_numpy()
    print(f"\nXGBoost generalisation gap (train AUC - test AUC): mean {gap.mean():.4f}, sd {gap.std(ddof=1) if len(gap) > 1 else float('nan'):.4f}")
    mean_diff, t, p = corrected_t_test(xgb["auc"].to_numpy() - lr["auc"].to_numpy(), n_train, n_test)
    print(f"AUC difference XGBoost - logistic regression: mean {mean_diff:.4f}, corrected t {t:.3f}, p {p:.4f}")
    print("\n" + BANNER)



def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--evaluate-baselines", action="store_true",
                        help="run the baseline comparison (reporting only) instead of training")
    parser.add_argument("--data", default=DATA_PATH, help="model-ready CSV for --evaluate-baselines")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.evaluate_baselines:
        run_baseline_comparison(args.data, args.folds, args.repeats, args.seed)
        return

    # Refuse to train if the data was produced under a different feature specification.
    spec_path = os.path.join(os.path.dirname(DATA_PATH), "feature_spec.json")
    if not os.path.isfile(spec_path):
        raise SystemExit(f"{spec_path} not found: run the dataset generator first")
    with open(spec_path) as f:
        data_spec = json.load(f).get("feature_spec_sha256")
    if data_spec != feature_spec_fingerprint():
        raise SystemExit("Feature specification mismatch: the generator and training script copies of the "
                         "shared feature specification differ (data " + str(data_spec) + ", training "
                         + feature_spec_fingerprint() + ")")

    df = pd.read_csv(DATA_PATH)
    print("Loaded model-ready dataset:", df.shape)
    print("Target distribution:")
    print(df[TARGET_COL].value_counts())
    print("Missing values in sat_act_percentile:", df["sat_act_percentile"].isna().sum())

    # The dataset has already been processed by build_model_ready_dataset()
    # in scripts/strategic-financial-aid-yield-optimizer-synthetic-dataset-generator.py:
    #   - institutional_tier has been converted to numeric values.
    #   - urban_centric_locale has already been one-hot encoded.
    # So no additional categorical encoding is needed in this training step.
    # XGBoost can use the remaining numeric/binary columns directly and
    # natively handles the NaNs present in sat_act_percentile.
    numerical_features = [c for c in df.columns if c != TARGET_COL]
    # Fail loudly if the dataset columns differ from the shared feature list.
    check_alignment(numerical_features, MODEL_FEATURES)
    print("Number of features:", len(numerical_features))

    X = df[numerical_features]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print("Train shape:", X_train.shape, "| Test shape:", X_test.shape)
    print("Train enrollment rate:", round(y_train.mean(), 3))
    print("Test enrollment rate:", round(y_test.mean(), 3))

    preprocessor = ColumnTransformer(
        transformers=[("num", "passthrough", numerical_features)],
        remainder="drop",
    )

    xgb_classifier = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", xgb_classifier),
    ])

    pipeline.fit(X_train, y_train)
    print("Training complete.")

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print("SYNTHETIC LABEL - software sanity check, not performance evidence "
          "(label generated from the inputs; Prompt A LB-01 CIRCULAR).")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=["Declined (0)", "Enrolled (1)"]))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    feature_names = list(pipeline.feature_names_in_)

    with open(DATA_PATH, "rb") as f:
        training_data_sha256 = hashlib.sha256(f.read()).hexdigest()
    manifest = save_model(
        pipeline, MODEL_PATH,
        metadata={
            "model_name": "strategic-financial-aid-yield-model",
            "training_data_file": os.path.basename(DATA_PATH),
            "training_data_sha256": training_data_sha256,
            "training_data_origin": "SYNTHETIC",
            "label_status": "CIRCULAR (synthetic label generated from the inputs; Prompt A LB-01)",
            "random_state": RANDOM_STATE,
            "decision_threshold": 0.5,
            "feature_spec_sha256": feature_spec_fingerprint(),
        },
    )
    print(f"\nSaved trained model to {MODEL_PATH}")
    print(f"Artifact SHA-256 (set MODEL_SHA256 to this value): {manifest['artifact_sha256']}")
    print("Model input columns:", feature_names)

    # Save the held-out test split too, for reference/audit.
    holdout_df = X_test.copy()
    holdout_df[TARGET_COL] = y_test.values
    holdout_df.to_csv(HOLDOUT_PATH, index=False)
    print(f"Held-out test set saved -> {HOLDOUT_PATH}")


if __name__ == "__main__":
    main()
