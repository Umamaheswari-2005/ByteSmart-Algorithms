#!/usr/bin/env python3
"""
classroom-asset-utilization-optimizer : train the CatBoost ASSET-utilisation model.

    Assets = teaching spaces (Classroom, Lecture Hall, Computer Lab, Science Lab, Seminar Hall)
    and their fitted equipment. The model forecasts how well each asset's seats will be used.

TASK
    Before a session starts, predict how crowded the room will be at PEAK:
    Underutilized (<40 % of seats) | Optimal (40-90 %) | Overcrowded (>90 %).
    The label comes from a people-counter measurement taken AFTER the session.

LEAKAGE CONTROLS (all printed / asserted below)
    * features exist before the session; outcome columns are never features
    * identifiers (Session/Section/Instructor/Course/Room/Building) are never features
    * history features only use earlier sessions of the same section
    * time-based split (weeks 1-10 train, 11-12 validation, 13-15 test)
    * early stopping uses the VALIDATION weeks, never the test weeks
    * second check on completely unseen sections (grouped hold-out)
    * every score is compared with non-ML baselines

Nothing is written except the model .pkl; all results are printed.
Run:  python classroom-asset-utilization-optimizer-train.py
"""
from __future__ import annotations

import datetime as dt
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss)
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "data" / "classroom-asset-utilization-optimizer-dataset.csv"
MODEL_PATH = HERE / "classroom-asset-utilization-optimizer-model.pkl"

# ---------------- label policy (must equal the one used to build the dataset) ----------------
UNDER_THRESHOLD = 0.40
OVER_THRESHOLD = 0.90
CLASSES = ["Underutilized", "Optimal", "Overcrowded"]
CLASSES_SORTED = sorted(CLASSES)   # probability columns must follow sklearn's sorted-label order
TARGET = "Utilization_Status"
NO_EQUIPMENT = "NO_EQUIPMENT"
EQ_SEP = "|"

# ---------------- feature schema ----------------
CATEGORICAL_FEATURES = ["Department", "Section_Type", "Room_Type", "Required_Room_Type", "Days_of_Week"]
NUMERIC_FEATURES = ["Course_Level", "Enrolled_Students", "Room_Capacity", "Planned_Utilization_Pct", "Seat_Surplus",
                    "Room_Type_Match", "Equipment_Shortfall", "Start_Hour", "Week_Of_Term",
                    "Prev_Sessions_Observed", "Prev_Mean_Occupancy_Rate", "Prev_Last_Occupancy_Rate"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
OUTCOME_COLUMNS = ["Peak_Occupancy", "Peak_Occupancy_Pct", "Utilization_Status"]
IDENTIFIER_COLUMNS = ["Session_ID", "Section_ID", "Instructor_ID", "Course_ID", "Course_Name",
                      "Building_Name", "Room_Number"]

TRAIN_WEEKS, VALID_WEEKS, TEST_WEEKS = range(1, 11), range(11, 13), range(13, 16)


# =====================================================================================
# Reusable pieces (the API imports these so training and serving can never drift)
# =====================================================================================
def parse_equipment(value) -> frozenset:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return frozenset()
    value = str(value).strip()
    if value in ("", NO_EQUIPMENT):
        return frozenset()
    return frozenset(x.strip() for x in value.split(EQ_SEP) if x.strip())


def status_from_ratio(ratio: float) -> str:
    if ratio < UNDER_THRESHOLD:
        return "Underutilized"
    if ratio > OVER_THRESHOLD:
        return "Overcrowded"
    return "Optimal"


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw session fields -> model features. Same code path in training and in the API."""
    out = pd.DataFrame(index=raw.index)
    parts = raw["Course_ID"].astype(str).str.upper().str.extract(r"^([A-Z]+)(\d)\d{2}$")
    out["Department"] = parts[0].fillna("UNKNOWN")
    out["Course_Level"] = pd.to_numeric(parts[1], errors="coerce") * 100
    out["Section_Type"] = raw["Section_Type"]
    out["Room_Type"] = raw["Room_Type"]
    out["Required_Room_Type"] = raw["Required_Room_Type"]
    out["Days_of_Week"] = raw["Days_of_Week"]
    capacity = raw["Room_Capacity"].astype(float)
    enrolled = raw["Enrolled_Students"].astype(float)
    out["Enrolled_Students"] = enrolled
    out["Room_Capacity"] = capacity
    out["Planned_Utilization_Pct"] = enrolled / capacity * 100          # formula: enrolled / seats * 100
    out["Seat_Surplus"] = capacity - enrolled                           # formula: seats - enrolled
    out["Room_Type_Match"] = (raw["Required_Room_Type"] == raw["Room_Type"]).astype(int)
    out["Equipment_Shortfall"] = [len(parse_equipment(r) - parse_equipment(a))
                                  for r, a in zip(raw["Required_Equipment"], raw["Room_Equipment"])]
    out["Start_Hour"] = raw["Time_Slot"].astype(str).str.slice(0, 2).astype(int)
    out["Week_Of_Term"] = raw["Week_Of_Term"].astype(int)
    for col in ["Prev_Sessions_Observed", "Prev_Mean_Occupancy_Rate", "Prev_Last_Occupancy_Rate"]:
        out[col] = pd.to_numeric(raw[col], errors="coerce")
    out = out[FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].fillna("UNKNOWN").astype(str).astype(object)
    return out


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"Dataset not found: {path}\nRun data/classroom-asset-utilization-optimizer-synthetic-dataset-generator.py first.")
    # keep_default_na=False: the text 'None' must never silently become NaN
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _metrics(y_true, y_pred, proba=None) -> dict:
    m = {"accuracy": accuracy_score(y_true, y_pred),
         "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
         "macro_f1": f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0)}
    if proba is not None:
        m["log_loss"] = log_loss(y_true, proba, labels=CLASSES_SORTED)
    return m


def _fmt(m: dict) -> str:
    return "  ".join(f"{k}={v:.3f}" for k, v in m.items())


def baseline_predictions(df: pd.DataFrame, global_rate: float, use_history: bool) -> np.ndarray:
    """Non-ML reference: predicted peak ratio = planned utilisation x expected attendance rate."""
    planned = df["Enrolled_Students"] / df["Room_Capacity"]
    rate = df["Prev_Mean_Occupancy_Rate"].fillna(global_rate) if use_history else global_rate
    return np.array([status_from_ratio(r) for r in (planned * rate)])


def new_model(iterations: int) -> CatBoostClassifier:
    return CatBoostClassifier(
        loss_function="MultiClass", iterations=iterations, depth=6, learning_rate=0.05, l2_leaf_reg=5,
        auto_class_weights="SqrtBalanced", random_seed=42, verbose=False, allow_writing_files=False)


# =====================================================================================
def main() -> None:
    print("=" * 78)
    print("CLASSROOM ASSET UTILIZATION OPTIMIZER - MODEL TRAINING")
    print("=" * 78)
    df = load_dataset()
    print(f"Loaded {len(df):,} sessions, {df['Section_ID'].nunique()} sections, {df.shape[1]} columns")

    # ---- 1. data audit ----
    assert df["Session_ID"].is_unique, "duplicate sessions"
    assert not df.duplicated(["Building_Name", "Room_Number", "Week_Of_Term", "Days_of_Week", "Time_Slot"]).any()
    unl = df[TARGET].isna()
    print(f"Rows without a measurement (sensor outage) dropped: {unl.sum()} ({unl.mean():.2%})")
    df = df[~unl].reset_index(drop=True)
    pct = df["Peak_Occupancy_Pct"] / 100
    assert (df[TARGET] == pct.map(status_from_ratio)).all(), "label policy in data != label policy in trainer"
    print("Label policy check: Utilization_Status == policy(Peak_Occupancy / Room_Capacity)  OK")

    # ---- 2. leakage guards ----
    assert not set(FEATURES) & set(OUTCOME_COLUMNS), "outcome column used as feature"
    assert not set(FEATURES) & set(IDENTIFIER_COLUMNS), "identifier used as feature"
    print(f"Leakage guard: {len(FEATURES)} features, none are outcomes or identifiers")

    X = build_features(df)
    y = df[TARGET]
    weeks = df["Week_Of_Term"]
    tr, va, te = weeks.isin(TRAIN_WEEKS), weeks.isin(VALID_WEEKS), weeks.isin(TEST_WEEKS)
    print(f"Time split -> train weeks 1-10: {tr.sum():,} | validation 11-12: {va.sum():,} | test 13-15: {te.sum():,}")
    print("Class share (all labelled rows): " + ", ".join(f"{c} {v:.1%}" for c, v in y.value_counts(normalize=True).items()))

    # ---- 3. single-feature leakage scan ----
    print("\nSingle-feature leakage scan (depth-4 tree on ONE feature, validation accuracy; >0.95 => suspicious)")
    coded = X.copy()
    for c in CATEGORICAL_FEATURES:
        coded[c] = coded[c].astype("category").cat.codes
    coded = coded.fillna(-1)
    scan = {}
    for f in FEATURES:
        stump = DecisionTreeClassifier(max_depth=4, random_state=0).fit(coded.loc[tr, [f]], y[tr])
        scan[f] = accuracy_score(y[va], stump.predict(coded.loc[va, [f]]))
    for f, a in sorted(scan.items(), key=lambda kv: -kv[1])[:5]:
        print(f"   {f:<28s} {a:.3f}")
    assert max(scan.values()) < 0.95, "a single feature almost determines the label -> leakage"

    # ---- 4. baselines ----
    global_rate = float((df.loc[tr, "Peak_Occupancy"].astype(float) / df.loc[tr, "Enrolled_Students"]).mean())
    print(f"\nBaselines on TEST weeks (global attendance rate from train = {global_rate:.3f})")
    majority = np.array([y[tr].mode()[0]] * te.sum())
    base = {"majority class": majority,
            "planned util x global rate": baseline_predictions(df[te], global_rate, False),
            "planned util x section history": baseline_predictions(df[te], global_rate, True)}
    for name, pred in base.items():
        print(f"   {name:<32s}{_fmt(_metrics(y[te], pred))}")

    # ---- 5. CatBoost with validation-based early stopping ----
    model = new_model(2000)
    model.fit(X[tr], y[tr], cat_features=CATEGORICAL_FEATURES, eval_set=(X[va], y[va]),
              early_stopping_rounds=80, use_best_model=True)
    best_iter = int(model.get_best_iteration()) + 1
    pred = pd.Series(model.predict(X[te]).ravel(), index=X[te].index)
    proba = pd.DataFrame(model.predict_proba(X[te]), columns=model.classes_)[CLASSES_SORTED].to_numpy()
    test_m = _metrics(y[te], pred, proba)
    print(f"\nCatBoost TEST weeks (early-stopped on validation weeks, best_iter={best_iter})")
    print("   " + _fmt(test_m))
    print("\nClassification report (test weeks)")
    print(classification_report(y[te], pred, labels=CLASSES, zero_division=0))
    cm = pd.DataFrame(confusion_matrix(y[te], pred, labels=CLASSES),
                      index=[f"actual {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
    print("Confusion matrix\n" + cm.to_string())

    # ---- 6. unseen-section generalisation ----
    rng = np.random.default_rng(0)
    sections = df["Section_ID"].unique()
    held = set(rng.choice(sections, size=int(0.2 * len(sections)), replace=False))
    g_te = df["Section_ID"].isin(held)
    g_model = new_model(best_iter)
    g_model.fit(X[~g_te], y[~g_te], cat_features=CATEGORICAL_FEATURES)
    g_pred = g_model.predict(X[g_te]).ravel()
    g_proba = pd.DataFrame(g_model.predict_proba(X[g_te]), columns=g_model.classes_)[CLASSES_SORTED].to_numpy()
    grouped_m = _metrics(y[g_te], g_pred, g_proba)
    print(f"\nUnseen-SECTION hold-out ({len(held)} sections never seen in training)\n   {_fmt(grouped_m)}")

    # ---- 6b. utilisation by ASSET TYPE (test weeks) ----
    t = df[te].assign(pred=pred.values)
    t["idle_seats"] = t["Room_Capacity"] - t["Peak_Occupancy"].astype(float).clip(upper=t["Room_Capacity"])
    rows = []
    for asset, g in t.groupby("Room_Type"):
        rows.append({"asset type": asset, "sessions": len(g),
                     "seat utilisation %": 100 * g["Peak_Occupancy"].astype(float).sum() / g["Room_Capacity"].sum(),
                     "idle seat share %": 100 * g["idle_seats"].sum() / g["Room_Capacity"].sum(),
                     "accuracy": accuracy_score(g[TARGET], g["pred"]),
                     "actual underutilised %": 100 * (g[TARGET] == "Underutilized").mean(),
                     "predicted underutilised %": 100 * (g["pred"] == "Underutilized").mean()})
    print("\nAsset-type utilisation and model accuracy (test weeks)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # ---- 7. feature importance ----
    imp = pd.Series(model.get_feature_importance(), index=FEATURES).sort_values(ascending=False)
    print("\nTop feature importances (%)\n" + imp.head(10).round(1).to_string())

    # ---- 8. final fit on all labelled data and save ----
    final = new_model(int(best_iter * 1.15) + 1)
    final.fit(X, y, cat_features=CATEGORICAL_FEATURES)
    package = {
        "model": final, "features": FEATURES, "categorical_features": CATEGORICAL_FEATURES,
        "classes": list(final.classes_),
        "thresholds": {"underutilized_below": UNDER_THRESHOLD, "overcrowded_above": OVER_THRESHOLD},
        "data_source": "synthetic", "schema_version": 2,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "n_training_rows": int(len(X)),
        "holdout_metrics": {"temporal_test": test_m, "unseen_sections": grouped_m,
                            "baseline_planned_x_history": _metrics(y[te], base["planned util x section history"])},
        "library_versions": {"python": sys.version.split()[0], "pandas": pd.__version__,
                             "scikit-learn": sklearn.__version__, "catboost": __import__("catboost").__version__},
    }
    joblib.dump(package, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)
    assert (reloaded["model"].predict(X.head(200)).ravel() == final.predict(X.head(200)).ravel()).all()
    print(f"\nModel saved and reload-verified: {MODEL_PATH}")
    print("NOTE: trained on SYNTHETIC data - retrain on real sensor data before real-world use.")


if __name__ == "__main__":
    main()
