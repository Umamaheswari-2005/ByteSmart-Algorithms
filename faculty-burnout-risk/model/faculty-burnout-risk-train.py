"""
Training script - Faculty Burnout Risk classifier (Low / Medium / High).

What this script does (everything is printed to the terminal; the ONLY file written
is the model artifact faculty-burnout-risk-model.pkl):

  1. Loads the dataset and enforces a strict feature contract
  2. Builds transparent engineered features (documented formulas, no fitted state)
  3. Runs leakage guards (forbidden columns, duplicates, shuffled-label test, probe)
  4. Compares candidate models with stratified 5-fold CV on the TRAIN split only
  5. Calibrates probabilities and tunes the High-risk alert threshold on
     out-of-fold predictions (the test set is never used for any choice)
  6. Reports honest hold-out metrics vs a majority-class baseline
  7. Saves one bundle: calibrated pipeline + feature contract + threshold + metrics

Other scripts (app.py, test) import `engineer_features` from this file.
"""

import importlib.util
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "faculty-burnout-risk-dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / "faculty-burnout-risk-model.pkl"

RANDOM_STATE = 42
CLASS_ORDER = ["Low", "Medium", "High"]  # ordinal: Low < Medium < High
WEEKLY_CAPACITY_HOURS = 50.0             # assumption: sustainable full-time week

# ----------------------------------------------------------------------------------
# FEATURE CONTRACT
# ----------------------------------------------------------------------------------
RAW_NUMERIC = [
    "Years_of_Service", "Sections_Taught", "Credit_Hours_Taught", "Course_Contact_Hours",
    "Student_Headcount", "Distinct_Course_Levels", "Course_Preparations",
    "New_Course_Preparations", "LMS_Instructor_Actions_Per_Week",
    "Assigned_Undergraduate_Advisees", "Committee_Leadership_Roles",
    "Overload_Semesters_Last_6", "TA_Support_Hours_Per_Week", "Active_Funded_Grants",
]
RAW_CATEGORICAL = ["Appointment_Type"]
RAW_FEATURES = RAW_NUMERIC + RAW_CATEGORICAL

ENGINEERED_NUMERIC = [
    "Estimated_Weekly_Hours", "Hours_Over_Capacity", "Teaching_Hours_Share",
    "Students_Per_Credit_Hour", "Overload_Rate", "Pretenure_Flag", "LMS_Missing",
]
MODEL_NUMERIC = RAW_NUMERIC + ENGINEERED_NUMERIC
MODEL_FEATURES = MODEL_NUMERIC + RAW_CATEGORICAL

TARGET = "Burnout_Risk"
# Columns that must NEVER reach the model:
#   Faculty_ID           identifier (memorisation risk)
#   Burnout_Survey_Score the number the label is cut from (direct target leakage)
#   Career_Stage         deterministic function of Years_of_Service (redundant)
FORBIDDEN_FEATURES = ["Faculty_ID", "Burnout_Survey_Score", "Career_Stage", TARGET]


def estimate_weekly_hours(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nominal weekly-hours model built ONLY from observable columns.
    Each term is hours per week; coefficients are planning assumptions that a
    department can tune (they are NOT learned from the label).

      contact   = Course_Contact_Hours
      prep      = 1.0 * contact + 6.0 * new_preps + 1.0 * repeat_preps
      grading   = max(0.10 * headcount - 0.7 * TA_hours, 0.03 * headcount)
      lms       = 0.03 * LMS actions/week          (missing LMS -> structural estimate)
      advising  = 0.20 * advisees
      committee = 3.0 * leadership roles + (2.0 if tenure-track else 0.5)
      research  = 12 + 4 * grants  if tenure-track else 1
      admin     = 4
    """
    tt = (df["Appointment_Type"] == "Tenure-Track").astype(float)
    lms_structural = 20 + 10 * df["Sections_Taught"] + 0.4 * df["Student_Headcount"]
    lms = df["LMS_Instructor_Actions_Per_Week"].astype(float).fillna(lms_structural)
    repeat_preps = (df["Course_Preparations"] - df["New_Course_Preparations"]).clip(lower=0)

    contact = df["Course_Contact_Hours"].astype(float)
    prep = 1.0 * contact + 6.0 * df["New_Course_Preparations"] + 1.0 * repeat_preps
    grading = np.maximum(0.10 * df["Student_Headcount"] - 0.7 * df["TA_Support_Hours_Per_Week"],
                         0.03 * df["Student_Headcount"])
    advising = 0.20 * df["Assigned_Undergraduate_Advisees"]
    committee = 3.0 * df["Committee_Leadership_Roles"] + np.where(tt == 1, 2.0, 0.5)
    research = np.where(tt == 1, 12 + 4.0 * df["Active_Funded_Grants"], 1.0)
    total = contact + prep + grading + 0.03 * lms + advising + committee + research + 4.0
    return pd.DataFrame({"total": total, "teaching": contact + prep + grading}, index=df.index)


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw operational columns -> model-ready frame (RAW_FEATURES + engineered)."""
    missing = [c for c in RAW_FEATURES if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = raw[RAW_FEATURES].copy()
    hours = estimate_weekly_hours(df)
    df["Estimated_Weekly_Hours"] = hours["total"]
    df["Hours_Over_Capacity"] = hours["total"] - WEEKLY_CAPACITY_HOURS
    df["Teaching_Hours_Share"] = hours["teaching"] / hours["total"]
    df["Students_Per_Credit_Hour"] = df["Student_Headcount"] / df["Credit_Hours_Taught"].clip(lower=1)
    df["Overload_Rate"] = df["Overload_Semesters_Last_6"] / np.minimum(
        6, np.maximum(2 * df["Years_of_Service"], 1))
    df["Pretenure_Flag"] = ((df["Appointment_Type"] == "Tenure-Track")
                            & (df["Years_of_Service"] <= 6)).astype(float)
    df["LMS_Missing"] = df["LMS_Instructor_Actions_Per_Week"].isna().astype(float)
    return df[MODEL_FEATURES]


def build_pipeline(classifier) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), MODEL_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), RAW_CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", classifier)])


def decide_risk(proba: np.ndarray, classes: list, high_threshold: float) -> np.ndarray:
    """High if P(High) >= threshold, else the more likely of Low / Medium."""
    ci = {c: i for i, c in enumerate(classes)}
    out = np.where(proba[:, ci["Medium"]] > proba[:, ci["Low"]], "Medium", "Low").astype(object)
    out[proba[:, ci["High"]] >= high_threshold] = "High"
    return out


def multiclass_brier(y_true, proba, classes) -> float:
    onehot = np.array([[1.0 if y == c else 0.0 for c in classes] for y in y_true])
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def ordinal_mae(y_true, y_pred) -> float:
    m = {c: i for i, c in enumerate(CLASS_ORDER)}
    return float(np.mean(np.abs(np.array([m[v] for v in y_true]) - np.array([m[v] for v in y_pred]))))


def section(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def load_dataset() -> pd.DataFrame:
    if not DATA_CSV.exists():
        raise SystemExit(f"{DATA_CSV} not found. Run data/faculty-burnout-risk-synthetic-dataset-generator.py first.")
    df = pd.read_csv(DATA_CSV)
    needed = RAW_FEATURES + [TARGET, "Faculty_ID", "Burnout_Survey_Score"]
    absent = [c for c in needed if c not in df.columns]
    if absent:
        raise SystemExit(f"Dataset is missing columns: {absent}")
    if df[TARGET].isna().any() or not set(df[TARGET]) <= set(CLASS_ORDER):
        raise SystemExit("Target contains missing/unknown labels")
    return df


def leakage_audit(X_tr, y_tr, X_te, y_te, best_pipe, df, cv) -> None:
    section("LEAKAGE AUDIT")
    leaked = [c for c in MODEL_FEATURES if c in FORBIDDEN_FEATURES]
    print(f"[1] Forbidden columns inside model features : {leaked or 'none'}  -> "
          f"{'PASS' if not leaked else 'FAIL'}")
    assert not leaked

    dup = pd.merge(X_tr.drop_duplicates(), X_te.drop_duplicates(), how="inner").shape[0]
    print(f"[2] Identical feature rows in train AND test  : {dup}  -> {'PASS' if dup == 0 else 'WARN'}")

    print("[3] Preprocessing (imputer / scaler / encoder) is fitted inside each CV fold via Pipeline -> PASS")

    rng = np.random.default_rng(RANDOM_STATE)
    shuffled = pd.Series(rng.permutation(y_tr.values), index=y_tr.index)
    base = cross_val_score(best_pipe, X_tr, shuffled, cv=cv, scoring="f1_macro").mean()
    real = cross_val_score(best_pipe, X_tr, y_tr, cv=cv, scoring="f1_macro").mean()
    print(f"[4] Shuffled-label macro-F1 = {base:.3f} (chance level) vs real labels = {real:.3f} -> "
          f"{'PASS' if real > base + 0.1 else 'WARN'}")

    probe_X = X_tr[MODEL_NUMERIC].fillna(0).assign(
        Burnout_Survey_Score=df.loc[X_tr.index, "Burnout_Survey_Score"])
    probe = cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=0), probe_X, y_tr,
                            cv=cv, scoring="accuracy").mean()
    print(f"[5] PROBE: adding Burnout_Survey_Score would give accuracy {probe:.3f} (a leaked column "
          f"looks 'perfect'); it is excluded")

    y_high = (y_tr == "High").astype(int)
    aucs = {c: roc_auc_score(y_high, X_tr[c].fillna(X_tr[c].median())) for c in MODEL_NUMERIC}
    aucs = {c: max(a, 1 - a) for c, a in aucs.items()}
    top = sorted(aucs.items(), key=lambda kv: -kv[1])[:3]
    print("[6] Best single-feature AUC for High risk     : " +
          ", ".join(f"{c}={a:.3f}" for c, a in top) +
          f"  -> {'PASS (no near-perfect single predictor)' if top[0][1] < 0.97 else 'WARN: investigate'}")
    print("    (A high AUC from Estimated_Weekly_Hours is expected: it is built from observable workload, "
          "never from the label.)")


def permutation_importance_raw(model, X_raw, y, classes, repeats=8) -> pd.Series:
    """Shuffle each RAW column, re-engineer, measure log-loss increase."""
    rng = np.random.default_rng(RANDOM_STATE)
    base = log_loss(y, model.predict_proba(engineer_features(X_raw)), labels=classes)
    res = {}
    for col in RAW_FEATURES:
        deltas = []
        for _ in range(repeats):
            shuffled = X_raw.copy()
            shuffled[col] = rng.permutation(shuffled[col].values)
            deltas.append(log_loss(y, model.predict_proba(engineer_features(shuffled)), labels=classes) - base)
        res[col] = float(np.mean(deltas))
    return pd.Series(res).sort_values(ascending=False)


def main() -> None:
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 200, "display.max_columns", 30)

    section("1. DATA")
    df = load_dataset()
    print(f"Rows: {len(df)} | model features: {len(MODEL_FEATURES)} "
          f"({len(RAW_FEATURES)} raw + {len(ENGINEERED_NUMERIC)} engineered)")
    print("Class balance %:", (df[TARGET].value_counts(normalize=True).reindex(CLASS_ORDER) * 100).round(1).to_dict())

    X_raw = df[RAW_FEATURES]
    y = df[TARGET]
    Xr_tr, Xr_te, y_tr, y_te = train_test_split(
        X_raw, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_tr, X_te = engineer_features(Xr_tr), engineer_features(Xr_te)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print(f"Train: {len(X_tr)} | Test (untouched until the final report): {len(X_te)}")

    section("2. MODEL COMPARISON (5-fold stratified CV on TRAIN only)")
    candidates = {
        "LogisticRegression": (LogisticRegression(max_iter=3000), {"clf__C": [0.1, 1.0, 10.0]}),
        "RandomForest": (RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
                         {"clf__min_samples_leaf": [5, 15, 30], "clf__max_depth": [6, 12]}),
        "HistGradientBoosting": (HistGradientBoostingClassifier(random_state=RANDOM_STATE),
                                 {"clf__max_depth": [2, 3], "clf__learning_rate": [0.03, 0.08],
                                  "clf__max_iter": [150, 300], "clf__l2_regularization": [1.0, 10.0]}),
    }
    rows, fitted = [], {}
    prior_ll = -cross_val_score(build_pipeline(DummyClassifier(strategy="prior")), X_tr, y_tr,
                                cv=cv, scoring="neg_log_loss").mean()
    prior_f1 = cross_val_score(build_pipeline(DummyClassifier(strategy="prior")), X_tr, y_tr,
                               cv=cv, scoring="f1_macro").mean()
    rows.append(["Majority baseline", prior_ll, prior_f1, "-"])
    for name, (clf, grid) in candidates.items():
        gs = GridSearchCV(build_pipeline(clf), grid, cv=cv, n_jobs=-1, refit="logloss",
                          scoring={"logloss": "neg_log_loss", "f1": "f1_macro"})
        gs.fit(X_tr, y_tr)
        i = gs.best_index_
        rows.append([name, -gs.cv_results_["mean_test_logloss"][i], gs.cv_results_["mean_test_f1"][i],
                     {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}])
        fitted[name] = gs.best_estimator_
    table = pd.DataFrame(rows, columns=["model", "cv_log_loss", "cv_macro_f1", "best_params"])
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    best_name = min(fitted, key=lambda n: table.set_index("model").loc[n, "cv_log_loss"])
    best_pipe = fitted[best_name]
    print(f"\nSelected by lowest CV log-loss (probability quality): {best_name}")

    leakage_audit(X_tr, y_tr, X_te, y_te, best_pipe, df, cv)

    section("3. PROBABILITY CALIBRATION + HIGH-RISK ALERT THRESHOLD (train only)")
    calibrated = CalibratedClassifierCV(best_pipe, method="sigmoid", cv=5)
    oof = cross_val_predict(calibrated, X_tr, y_tr, cv=cv, method="predict_proba")
    classes = sorted(y.unique())
    grid_t = np.arange(0.10, 0.70, 0.01)
    TARGET_HIGH_RECALL = 0.75  # policy choice: catch at least 3 of 4 truly High-risk faculty
    recalls = np.array([recall_score(y_tr, decide_risk(oof, classes, t), labels=["High"], average=None)[0]
                        for t in grid_t])
    ok = np.where(recalls >= TARGET_HIGH_RECALL)[0]
    threshold = float(grid_t[ok[-1]]) if len(ok) else float(grid_t[0])  # highest t that still meets recall
    print(f"High-risk alert threshold: {threshold:.2f} = highest P(High) cut-off with out-of-fold "
          f"High recall >= {TARGET_HIGH_RECALL:.0%} (chosen on TRAIN folds only)")
    calibrated.fit(X_tr, y_tr)

    section("4. HOLD-OUT EVALUATION (test split, used once)")
    proba = calibrated.predict_proba(X_te)
    classes = list(calibrated.classes_)
    pred_arg = np.array(classes, dtype=object)[proba.argmax(axis=1)]
    pred = decide_risk(proba, classes, threshold)
    base_pred = np.full(len(y_te), y_tr.value_counts().idxmax())

    metrics = {
        "accuracy": accuracy_score(y_te, pred),
        "balanced_accuracy": balanced_accuracy_score(y_te, pred),
        "macro_f1": f1_score(y_te, pred, average="macro"),
        "roc_auc_ovr_macro": roc_auc_score(y_te, proba, multi_class="ovr", average="macro", labels=classes),
        "log_loss": log_loss(y_te, proba, labels=classes),
        "brier": multiclass_brier(y_te, proba, classes),
        "ordinal_mae": ordinal_mae(y_te, pred),
        "high_recall": recall_score(y_te, pred, labels=["High"], average=None)[0],
        "high_precision": precision_score(y_te, pred, labels=["High"], average=None)[0],
    }
    comp = pd.DataFrame({
        "Majority baseline": [accuracy_score(y_te, base_pred), balanced_accuracy_score(y_te, base_pred),
                              f1_score(y_te, base_pred, average="macro")],
        "Model (argmax)": [accuracy_score(y_te, pred_arg), balanced_accuracy_score(y_te, pred_arg),
                           f1_score(y_te, pred_arg, average="macro")],
        "Model (+High threshold)": [metrics["accuracy"], metrics["balanced_accuracy"], metrics["macro_f1"]],
    }, index=["accuracy", "balanced_accuracy", "macro_f1"])
    print(comp.round(3).to_string())
    print("\nProbability quality :", {k: round(v, 3) for k, v in metrics.items()
                                      if k in ("roc_auc_ovr_macro", "log_loss", "brier", "ordinal_mae")})
    print(f"Prior-only log-loss for reference: {prior_ll:.3f}")
    print("\nClassification report (with High threshold):")
    print(classification_report(y_te, pred, labels=CLASS_ORDER, digits=3))
    cm = pd.DataFrame(confusion_matrix(y_te, pred, labels=CLASS_ORDER),
                      index=[f"actual {c}" for c in CLASS_ORDER],
                      columns=[f"pred {c}" for c in CLASS_ORDER])
    print("Confusion matrix:\n" + cm.to_string())

    rng = np.random.default_rng(RANDOM_STATE)
    yt, yp = y_te.values, pred
    boots = []
    for _ in range(300):
        idx = rng.integers(0, len(yt), len(yt))
        boots.append(f1_score(yt[idx], yp[idx], average="macro"))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\nMacro-F1 95% bootstrap CI: [{lo:.3f}, {hi:.3f}]")

    hi_idx = classes.index("High")
    q = pd.qcut(proba[:, hi_idx], 5, duplicates="drop")
    cal = pd.DataFrame({"p": proba[:, hi_idx], "obs": (y_te.values == "High").astype(int)}).groupby(
        q, observed=True).agg(mean_predicted=("p", "mean"), observed_rate=("obs", "mean"), n=("obs", "size"))
    print("\nCalibration of P(High) by quintile (mean_predicted should be close to observed_rate):")
    print(cal.round(3).to_string())

    section("5. WHAT DRIVES THE MODEL (permutation importance, log-loss increase)")
    imp = permutation_importance_raw(calibrated, Xr_te, y_te, classes)
    print(imp.round(4).to_string())

    section("6. SAVING MODEL")
    bundle = {
        "model": calibrated,
        "model_name": best_name,
        "classes": classes,
        "raw_features": RAW_FEATURES,
        "model_features": MODEL_FEATURES,
        "high_alert_threshold": threshold,
        "weekly_capacity_hours": WEEKLY_CAPACITY_HOURS,
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "trained_rows": int(len(X_tr)),
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__, "python": sys.version.split()[0]},
        "data_source": "SYNTHETIC - not validated on real faculty data",
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"Saved {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1024:.0f} KB) | model={best_name} | "
          f"sklearn={sklearn.__version__}")
    print("REMINDER: metrics above describe SYNTHETIC data. Re-train and re-validate on real, "
          "survey-labelled data before any decision about a person is informed by this model.")


if __name__ == "__main__":
    main()
