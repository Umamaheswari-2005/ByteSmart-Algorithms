"""
Predictive Mentor Capacity Balancer - student risk model training

Target : is_at_risk = 1 if the student finally FAILS or WITHDRAWS (0 = Pass / Distinction),
         predicted from the data available at a snapshot (25 %, 50 %, 75 % of the course)
         for students who are still enrolled at that moment.

What changed compared with the original model_train.py
  * temporal split by presentation (train on the past, validate and test on the future)
    instead of a random 80/20 split of rows from the same courses
  * students that appear in a later presentation are removed from the training rows
  * several model families compared on a VALIDATION presentation; the TEST presentation
    is touched once
  * probabilities are calibrated (isotonic, grouped by student) so that 0.30 means ~30 %
  * the alert threshold is chosen on validation data (F-beta, beta = 1.5), not fixed at 0.65
  * capacity-relevant metrics: precision / recall when only the top k % are flagged
  * permutation importance on unseen data instead of impurity importance
  * leakage guards are printed (single-feature AUC, forbidden columns)
  * nothing is saved except the model bundle; all results are printed

Run:
  python model/predictive-mentor-capacity-balancer-train.py
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "predictive-mentor-capacity-balancer-dataset.csv"
PREPROCESSING = ROOT / "data" / "predictive-mentor-capacity-balancer-dataset-preprocessing.py"
MODEL_PATH = Path(__file__).resolve().parent / "predictive-mentor-capacity-balancer-model.pkl"

SEED = 42
BETA = 1.5                      # missing an at-risk student is costlier than one extra check-in
FORBIDDEN = {"id_student", "code_module", "code_presentation", "snapshot_day", "snapshot_fraction",
             "is_at_risk", "final_result", "date_unregistration"}


def load_preprocessing():
    spec = importlib.util.spec_from_file_location("mcb_preprocessing", PREPROCESSING)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mcb_preprocessing"] = mod
    spec.loader.exec_module(mod)
    return mod


def presentation_order(code: str) -> int:
    """2013B < 2013J < 2014B < 2014J"""
    return int(code[:4]) * 10 + (0 if code.endswith("B") else 1)


def make_candidates() -> dict:
    return {
        "LogisticRegression": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
            LogisticRegression(C=0.5, max_iter=3000)),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                                   n_jobs=-1, random_state=SEED)),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=24, min_samples_leaf=100,
            l2_regularization=1.0, random_state=SEED),
        "HistGradientBoosting-shallow": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, max_depth=3, min_samples_leaf=150,
            l2_regularization=2.0, random_state=SEED),
    }


def precision_at_top(y, p, share: float):
    k = max(1, int(round(len(y) * share)))
    order = np.argsort(-p)[:k]
    hit = y[order].sum()
    return hit / k, hit / max(y.sum(), 1)


def best_threshold(y, p, beta: float = BETA) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    scores = []
    for t in grid:
        pr, rc, f, _ = precision_recall_fscore_support(y, p >= t, beta=beta, average="binary", zero_division=0)
        scores.append(f)
    return round(float(grid[int(np.argmax(scores))]), 2)


def evaluate(y, p, threshold: float) -> dict:
    pr, rc, f1, _ = precision_recall_fscore_support(y, p >= threshold, average="binary", zero_division=0)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            "precision": pr, "recall": rc, "f1": f1, "flag_rate": float((p >= threshold).mean())}


def fit_calibrated(estimator, X, y, groups):
    cv = list(GroupKFold(n_splits=5).split(X, y, groups))
    model = CalibratedClassifierCV(estimator, method="isotonic", cv=cv)
    return model.fit(X, y)


def print_table(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def main(argv=None) -> None:
    argparse.ArgumentParser(description="Train the student risk model").parse_args(argv)
    pre = load_preprocessing()
    features = list(pre.FEATURES)

    print("=" * 78)
    print("1. DATA")
    print("=" * 78)
    df = pd.read_csv(DATASET)
    df["order"] = df["code_presentation"].map(presentation_order)
    pres = sorted(df["order"].unique())
    print(f"rows={len(df):,}  students={df.id_student.nunique():,}  features={len(features)}")
    print("presentations (chronological):", [df.loc[df.order == o, 'code_presentation'].iloc[0] for o in pres])
    print(f"at-risk rate: {df[pre.TARGET].mean():.1%}")

    leaked = FORBIDDEN & set(features)
    assert not leaked, f"forbidden columns used as features: {leaked}"
    print("guard 1/2 passed: no identifier / target / outcome column is a feature")

    train_o, val_o, test_o = pres[:-2], pres[-2], pres[-1]
    tr = df[df.order.isin(train_o)]
    va = df[df.order == val_o]
    te = df[df.order == test_o]
    tr = tr[~tr.id_student.isin(set(va.id_student) | set(te.id_student))]
    print(f"\ntemporal split  train={sorted(tr.code_presentation.unique())} ({len(tr):,} rows)  "
          f"validation={va.code_presentation.iloc[0]} ({len(va):,})  test={te.code_presentation.iloc[0]} ({len(te):,})")
    print("students shared between train and validation/test were removed from train (retakers)")

    # leakage guard 2: no single feature may be a near-perfect predictor
    med = tr[features].median()
    single = {f: roc_auc_score(tr[pre.TARGET], tr[f].fillna(med[f])) for f in features}
    single = pd.Series({k: max(v, 1 - v) for k, v in single.items()}).sort_values(ascending=False)
    print(f"guard 2/2 passed: strongest single feature AUC = {single.iloc[0]:.3f} ({single.index[0]}); "
          f"a leaked feature would be > 0.95")
    assert single.iloc[0] < 0.95

    print("\n" + "=" * 78)
    print("2. MODEL SELECTION (fit on train, scored on the VALIDATION presentation)")
    print("=" * 78)
    Xtr, ytr = tr[features], tr[pre.TARGET].to_numpy()
    Xva, yva = va[features], va[pre.TARGET].to_numpy()
    rows, fitted = [], {}
    for name, est in make_candidates().items():
        est.fit(Xtr, ytr)
        p = est.predict_proba(Xva)[:, 1]
        fitted[name] = est
        pk, rk = precision_at_top(yva, p, 0.25)
        rows.append({"model": name, "roc_auc": roc_auc_score(yva, p), "pr_auc": average_precision_score(yva, p),
                     "brier": brier_score_loss(yva, p), "precision@top25%": pk, "recall@top25%": rk})
    print_table("validation results", rows)
    best = max(rows, key=lambda r: r["roc_auc"])["model"]
    print(f"\nselected: {best}")

    print("\n" + "=" * 78)
    print("3. CALIBRATION AND ALERT THRESHOLD (validation presentation)")
    print("=" * 78)
    cal = fit_calibrated(make_candidates()[best], Xtr, ytr, tr.id_student.to_numpy())
    pva = cal.predict_proba(Xva)[:, 1]
    raw_brier = brier_score_loss(yva, fitted[best].predict_proba(Xva)[:, 1])
    print(f"Brier score  uncalibrated={raw_brier:.4f}  calibrated={brier_score_loss(yva, pva):.4f}")
    threshold = best_threshold(yva, pva)
    print(f"alert threshold (max F{BETA} on validation) = {threshold:.2f}")

    print("\n" + "=" * 78)
    print("4. FINAL TEST (presentation never used for fitting or selection)")
    print("=" * 78)
    trva = pd.concat([tr, va])
    cal_test = fit_calibrated(make_candidates()[best], trva[features], trva[pre.TARGET].to_numpy(),
                              trva.id_student.to_numpy())
    Xte, yte = te[features], te[pre.TARGET].to_numpy()
    pte = cal_test.predict_proba(Xte)[:, 1]
    m = evaluate(yte, pte, threshold)
    print_table("test metrics at the alert threshold", [m])
    base = yte.mean()
    print(f"\nbaseline (flag nobody / everybody): at-risk rate = {base:.1%}; "
          f"lift of top-20% flagged = {precision_at_top(yte, pte, 0.20)[0] / base:.2f}x")

    rows = []
    for share in (0.10, 0.20, 0.30, 0.40):
        pk, rk = precision_at_top(yte, pte, share)
        rows.append({"flag_top_share": f"{share:.0%}", "precision": pk, "recall": rk})
    print_table("capacity view: flag only the k % highest-risk students", rows)

    te = te.assign(p=pte)
    print_table("test AUC by snapshot (early warnings are harder)", [
        {"snapshot_fraction": f, "rows": len(g), "roc_auc": roc_auc_score(g[pre.TARGET], g.p),
         "pr_auc": average_precision_score(g[pre.TARGET], g.p)}
        for f, g in te.groupby("snapshot_fraction")])
    print_table("test AUC by module (generalisation across subjects)", [
        {"module": mod, "rows": len(g), "at_risk_rate": g[pre.TARGET].mean(),
         "roc_auc": roc_auc_score(g[pre.TARGET], g.p)} for mod, g in te.groupby("code_module")])

    bins = pd.qcut(te.p, 10, duplicates="drop")
    calib = te.groupby(bins, observed=True).agg(predicted=("p", "mean"), observed=(pre.TARGET, "mean"), n=("p", "size"))
    print("\ncalibration on test (predicted vs observed at-risk rate per risk decile)")
    print(calib.round(3).to_string(index=False))

    print("\n" + "=" * 78)
    print("5. WHAT DRIVES THE MODEL (permutation importance on the test presentation)")
    print("=" * 78)
    sample = te.sample(min(6000, len(te)), random_state=SEED)
    pi = permutation_importance(cal_test, sample[features], sample[pre.TARGET], scoring="roc_auc",
                                n_repeats=3, random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": features, "auc_drop": pi.importances_mean}).sort_values("auc_drop", ascending=False)
    print(imp.head(15).round(4).to_string(index=False))

    print("\n" + "=" * 78)
    print("6. FINAL MODEL (refit on every presentation, same recipe) AND SAVE")
    print("=" * 78)
    final = fit_calibrated(make_candidates()[best], df[features], df[pre.TARGET].to_numpy(), df.id_student.to_numpy())
    bundle = {
        "model": final,
        "features": features,
        "feature_catalog": {k: {"source": v[0], "calculation": v[1]} for k, v in pre.FEATURE_CATALOG.items()},
        "threshold": threshold,
        "algorithm": best,
        "test_metrics": {k: round(float(v), 4) for k, v in m.items()},
        "trained_on": {"rows": int(len(df)), "presentations": sorted(df.code_presentation.unique().tolist()),
                       "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "notes": "Probabilities are calibrated P(fail or withdraw) for students still enrolled at the snapshot. "
                 "Trained on OULAD (UK distance learning); recalibrate on local data before real use.",
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    reloaded = joblib.load(MODEL_PATH)
    chk = reloaded["model"].predict_proba(te[features].head(5))[:, 1]
    assert np.allclose(chk, final.predict_proba(te[features].head(5))[:, 1])
    print(f"saved {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB); reload check passed")
    print("done.")


if __name__ == "__main__":
    main()
