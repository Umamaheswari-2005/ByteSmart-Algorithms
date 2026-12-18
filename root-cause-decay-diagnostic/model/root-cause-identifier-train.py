"""
Root Cause Identifier - model training
======================================
Run:  python model/root-cause-identifier-train.py

Pipeline
    1. load data/root-cause-identifier-dataset.csv and validate the schema
    2. STUDENT-GROUPED split 70/15/15 (a learner never appears in two splits ->
       the test set measures generalisation to NEW learners)
    3. baselines (majority class, logistic regression)
    4. small hyper-parameter search for XGBoost, early stopping on the validation split
    5. temperature scaling on the validation split (calibrated probabilities)
    6. one-shot evaluation on the untouched test split (+ calibration, selective prediction)
    7. leakage / shortcut checks, feature-group ablation, permutation importance
    8. stress test on a NEW cohort with a different population mix
    9. save model/root-cause-identifier-model.pkl

Nothing except the model bundle is written to disk; every result is printed.
"""
from __future__ import annotations

import importlib.util
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "root-cause-identifier-dataset.csv"
GENERATOR = ROOT / "data" / "root-cause-identifier-synthetic-dataset-generator.py"
MODEL_PKL = ROOT / "model" / "root-cause-identifier-model.pkl"
SEED = 42


def load_generator():
    spec = importlib.util.spec_from_file_location("rci_generator", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rci_generator"] = mod
    spec.loader.exec_module(mod)
    return mod


gen = load_generator()
NUMERIC = gen.NUMERIC_FEATURES
SKILLS = gen.SKILLS
MODEL_COLUMNS = gen.MODEL_COLUMNS
CLASSES = gen.CLASS_NAMES                      # alphabetical == label ids 0..3
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}


def to_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric features + fixed one-hot skill columns (same code path as app.py)."""
    X = df[NUMERIC].astype(float).copy()
    for s in SKILLS:
        X[f"skill_{s}"] = (df["skill_id"] == s).astype(float)
    return X[MODEL_COLUMNS]


def banner(t):
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def macro_f1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)


def ece_score(proba, y, bins=10):
    conf, pred = proba.max(1), proba.argmax(1)
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def brier(proba, y):
    onehot = np.eye(proba.shape[1])[y]
    return ((proba - onehot) ** 2).sum(1).mean()


def sqrt_balanced_weights(y):
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = (counts.sum() / (len(counts) * counts)) ** 0.5
    return w[y]


def report(name, y, proba):
    p = proba.argmax(1)
    print(f"{name:<26} acc={accuracy_score(y, p):.4f}  bal-acc={balanced_accuracy_score(y, p):.4f}  "
          f"macro-F1={macro_f1(y, p):.4f}  logloss={log_loss(y, proba, labels=range(len(CLASSES))):.4f}  "
          f"brier={brier(proba, y):.4f}  ECE={ece_score(proba, y):.4f}")


# --------------------------------------------------------------------------
banner("1. LOAD + VALIDATE DATA")
df = pd.read_csv(DATA_CSV)
required = gen.ID_COLUMNS[:2] + ["skill_id", "timestamp"] + NUMERIC + [gen.TARGET]
missing = [c for c in required if c not in df.columns]
assert not missing, f"missing columns: {missing}"
assert df[gen.TARGET].isin(CLASSES).all(), "unexpected label"
assert not df.duplicated().any(), "duplicate rows"
print(f"rows={len(df):,}  students={df.student_id.nunique():,}  features={len(MODEL_COLUMNS)}  classes={len(CLASSES)}")
print("class share:", df[gen.TARGET].value_counts(normalize=True).round(3).to_dict())

# --------------------------------------------------------------------------
banner("2. STUDENT-GROUPED SPLIT (70 / 15 / 15)")
rng = np.random.default_rng(SEED)
students = rng.permutation(df.student_id.unique())
n = len(students)
grp = {"train": set(students[: int(.70 * n)]), "val": set(students[int(.70 * n): int(.85 * n)]),
       "test": set(students[int(.85 * n):])}
assert not (grp["train"] & grp["val"]) and not (grp["train"] & grp["test"]) and not (grp["val"] & grp["test"])
parts = {k: df[df.student_id.isin(v)].reset_index(drop=True) for k, v in grp.items()}
X = {k: to_model_frame(v) for k, v in parts.items()}
y = {k: v[gen.TARGET].map(CLASS_ID).values for k, v in parts.items()}
for k in parts:
    print(f"{k:<5} students={len(grp[k]):>4}  rows={len(parts[k]):>6}  class share="
          f"{np.round(np.bincount(y[k], minlength=4) / len(y[k]), 3).tolist()}")

# --------------------------------------------------------------------------
banner("3. BASELINES (validation split)")
maj = np.bincount(y["train"]).argmax()
proba_major = np.tile(np.bincount(y["train"], minlength=4) / len(y["train"]), (len(y["val"]), 1))
report("majority (prior)", y["val"], proba_major)
lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                   LogisticRegression(max_iter=2000, class_weight="balanced"))
lr.fit(X["train"], y["train"])
report("logistic regression", y["val"], lr.predict_proba(X["val"]))

# --------------------------------------------------------------------------
banner("4. XGBOOST HYPER-PARAMETER SEARCH (early stopping on validation)")
GRID = [
    dict(max_depth=3, learning_rate=0.05, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0),
    dict(max_depth=4, learning_rate=0.05, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0),
    dict(max_depth=5, learning_rate=0.05, min_child_weight=30, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0),
    dict(max_depth=6, learning_rate=0.04, min_child_weight=40, subsample=0.7, colsample_bytree=0.7, reg_lambda=20.0),
    dict(max_depth=4, learning_rate=0.03, min_child_weight=50, subsample=0.7, colsample_bytree=0.6, reg_lambda=20.0),
]
w_train = sqrt_balanced_weights(y["train"])


def fit_xgb(params, Xtr, ytr, wtr, Xva, yva, n_estimators=1500, early=40):
    clf = XGBClassifier(objective="multi:softprob", n_estimators=n_estimators, tree_method="hist",
                        eval_metric="mlogloss", early_stopping_rounds=early if Xva is not None else None,
                        random_state=SEED, n_jobs=1, **params)
    clf.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xva, yva)] if Xva is not None else None, verbose=False)
    return clf


best, best_loss = None, 9e9
for i, params in enumerate(GRID, 1):
    t0 = time.time()
    clf = fit_xgb(params, X["train"], y["train"], w_train, X["val"], y["val"])
    pv = clf.predict_proba(X["val"])
    ll = log_loss(y["val"], pv, labels=range(4))
    print(f"config {i}: {params}\n          best_iter={clf.best_iteration:>4}  val logloss={ll:.4f}  "
          f"val macro-F1={macro_f1(y['val'], pv.argmax(1)):.4f}  ({time.time() - t0:.0f}s)")
    if ll < best_loss:
        best, best_loss, best_params = clf, ll, params
print("\nselected params:", best_params, "| trees:", best.best_iteration + 1)
model = best
N_TREES = best.best_iteration + 1

# --------------------------------------------------------------------------
banner("5. TEMPERATURE SCALING (fit on validation only)")
m_val = model.predict(X["val"], output_margin=True)
res = minimize_scalar(lambda T: log_loss(y["val"], softmax(m_val / T, axis=1), labels=range(4)),
                      bounds=(0.3, 5.0), method="bounded")
TEMPERATURE = float(res.x)
print(f"temperature T = {TEMPERATURE:.3f}  (T>1 softens over-confident probabilities)")


def predict_proba(Xf):
    return softmax(model.predict(Xf, output_margin=True) / TEMPERATURE, axis=1)


pv_raw, pv_cal = softmax(m_val, axis=1), predict_proba(X["val"])
report("val  uncalibrated", y["val"], pv_raw)
report("val  calibrated", y["val"], pv_cal)

# selective prediction: abstain ("needs more evidence") below a confidence threshold
chosen = 0.50
for thr in np.arange(0.40, 0.81, 0.05):
    m = pv_cal.max(1) >= thr
    if m.mean() >= 0.40 and (pv_cal.argmax(1)[m] == y["val"][m]).mean() >= 0.75:
        chosen = float(round(thr, 2))
        break
CONF_THRESHOLD = chosen
print(f"confidence threshold for 'confident diagnosis' (chosen on validation) = {CONF_THRESHOLD}")

# --------------------------------------------------------------------------
banner("6. FINAL EVALUATION ON UNTOUCHED TEST SPLIT (new students)")
p_test = predict_proba(X["test"])
report("majority (prior)", y["test"], np.tile(np.bincount(y["train"], minlength=4) / len(y["train"]), (len(y["test"]), 1)))
report("logistic regression", y["test"], lr.predict_proba(X["test"]))
report("XGBoost (calibrated)", y["test"], p_test)
pred_test = p_test.argmax(1)
print("\nPer-class report:")
print(classification_report(y["test"], pred_test, target_names=CLASSES, digits=3, zero_division=0))
cm = pd.DataFrame(confusion_matrix(y["test"], pred_test), index=[f"true:{c[:14]}" for c in CLASSES],
                  columns=[f"pred:{c[:10]}" for c in CLASSES])
print("Confusion matrix (rows = truth):\n", cm.to_string())
m = p_test.max(1) >= CONF_THRESHOLD
print(f"\nSelective prediction @ confidence >= {CONF_THRESHOLD}: coverage={m.mean():.3f}  "
      f"accuracy on covered={(pred_test[m] == y['test'][m]).mean():.4f}  "
      f"(accuracy on abstained={(pred_test[~m] == y['test'][~m]).mean():.4f})")
print("Reliability (calibrated, test):")
conf = p_test.max(1)
for lo in np.arange(0.3, 1.0, 0.1):
    mm = (conf > lo) & (conf <= lo + 0.1)
    if mm.sum() >= 50:
        print(f"  confidence ({lo:.1f},{lo + .1:.1f}]  n={mm.sum():>5}  predicted={conf[mm].mean():.3f}  observed accuracy={(pred_test[mm] == y['test'][mm]).mean():.3f}")
test_metrics = dict(accuracy=float(accuracy_score(y["test"], pred_test)),
                    macro_f1=float(macro_f1(y["test"], pred_test)),
                    balanced_accuracy=float(balanced_accuracy_score(y["test"], pred_test)),
                    log_loss=float(log_loss(y["test"], p_test, labels=range(4))),
                    ece=float(ece_score(p_test, y["test"])),
                    selective_coverage=float(m.mean()),
                    selective_accuracy=float((pred_test[m] == y["test"][m]).mean()))

# --------------------------------------------------------------------------
banner("7a. LEAKAGE / SHORTCUT CHECK - accuracy of each SINGLE feature (depth-2 trees)")
maj_acc = float((y["val"] == maj).mean())
single = {}
for c in NUMERIC + ["skill_id"]:
    cols = [f"skill_{s}" for s in SKILLS] if c == "skill_id" else [c]
    clf1 = XGBClassifier(n_estimators=60, max_depth=2, learning_rate=0.2, n_jobs=1, random_state=SEED)
    clf1.fit(X["train"][cols], y["train"])
    single[c] = accuracy_score(y["val"], clf1.predict(X["val"][cols]))
s = pd.Series(single).sort_values(ascending=False)
print(f"majority-class accuracy = {maj_acc:.3f}")
print(s.head(6).round(3).to_string())
print("-> max single-feature accuracy %.3f; a perfect-shortcut/leaky feature would be near 1.0: %s" %
      (s.max(), "NO SHORTCUT FOUND" if s.max() < 0.80 else "INVESTIGATE"))

banner("7b. FEATURE-GROUP ABLATION (validation macro-F1 when a group is REMOVED)")
GROUPS = {
    "current-response telemetry": ["response_time_ms", "time_to_first_action_ms", "reading_ms_per_word", "hints_used",
                                   "glossary_lookups", "answer_changes", "rt_ratio_to_own_median"],
    "session / fatigue signals": ["session_item_index", "session_minutes_elapsed", "session_error_rate",
                                  "rt_drift_in_session", "session_error_drift", "minutes_since_previous_item", "interaction_hour"],
    "prerequisite signals": ["prereq_error_rate", "prereq_window_n", "prereq_worst_skill_error_rate"] + [f"skill_{s}" for s in SKILLS],
    "language signals": ["is_word_problem", "question_word_count", "word_vs_symbolic_gap", "glossary_lookups", "reading_ms_per_word"],
    "performance history": ["historical_error_rate", "recent_error_rate_10", "error_rate_change", "same_skill_error_rate",
                            "same_skill_window_n", "total_prior_attempts", "days_since_skill_last_practiced", "question_attempt_number"],
}
full_f1 = macro_f1(y["val"], model.predict(X["val"]))
print(f"all features: macro-F1 = {full_f1:.4f}")
fixed = {**best_params}
for g, cols in GROUPS.items():
    keep = [c for c in MODEL_COLUMNS if c not in cols]
    abl = XGBClassifier(objective="multi:softprob", n_estimators=N_TREES, tree_method="hist", random_state=SEED, n_jobs=1, **fixed)
    abl.fit(X["train"][keep], y["train"], sample_weight=w_train)
    f1g = macro_f1(y["val"], abl.predict(X["val"][keep]))
    print(f"  without {g:<28} macro-F1 = {f1g:.4f}   (drop {full_f1 - f1g:+.4f})")

banner("7c. PERMUTATION IMPORTANCE on test split (macro-F1 drop, 3 repeats)")
pi = permutation_importance(model, X["test"], y["test"], scoring="f1_macro", n_repeats=3, random_state=SEED, n_jobs=1)
imp = pd.Series(pi.importances_mean, MODEL_COLUMNS).sort_values(ascending=False)
print(imp.head(12).round(4).to_string())

# --------------------------------------------------------------------------
banner("8. STRESS TEST - brand-new cohort with a DIFFERENT population mix")
print("45% second-language learners (train: 20%), 30% binge-studiers (15%), evening-heavy schedule (mean hour 21 vs 19)")
shift_df, _ = gen.generate_dataset(n_students=300, seed=991, ell_fraction=0.45, binge_fraction=0.30, pref_hour_mean=21.0)
Xs, ys = to_model_frame(shift_df), shift_df[gen.TARGET].map(CLASS_ID).values
ps = predict_proba(Xs)
report("shifted cohort", ys, ps)
rec = f1_score(ys, ps.argmax(1), average=None, zero_division=0)
print("per-class F1 :", {c[:12]: round(float(v), 3) for c, v in zip(CLASSES, rec)})
print("class share  :", {c[:12]: round(float(v), 3) for c, v in zip(CLASSES, np.bincount(ys, minlength=4) / len(ys))})
stress_f1 = float(macro_f1(ys, ps.argmax(1)))

# --------------------------------------------------------------------------
banner("9. SAVE MODEL BUNDLE")
bundle = dict(
    model=model, model_columns=MODEL_COLUMNS, numeric_features=NUMERIC, skills=SKILLS, class_names=CLASSES,
    temperature=TEMPERATURE, confidence_threshold=CONF_THRESHOLD, test_metrics=test_metrics,
    stress_test_macro_f1=stress_f1, params=best_params, n_trees=N_TREES,
    versions=dict(xgboost=xgboost.__version__, sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__),
    trained_on=dict(rows=int(len(df)), students=int(df.student_id.nunique()), data="synthetic"),
)
joblib.dump(bundle, MODEL_PKL)
check = joblib.load(MODEL_PKL)
assert np.allclose(check["model"].predict_proba(X["test"].head(200)), model.predict_proba(X["test"].head(200)))
print(f"saved {MODEL_PKL.name} ({MODEL_PKL.stat().st_size / 1e6:.2f} MB), reload check passed")
print("test metrics:", {k: round(v, 4) for k, v in test_metrics.items()})
print("\nREMINDER: all numbers above are measured on SIMULATED learners. They are NOT evidence of real-world accuracy.")
