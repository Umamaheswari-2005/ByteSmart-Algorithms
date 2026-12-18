#!/usr/bin/env python3
"""
Federated Learning for Personalization - evaluation and audit (terminal output only).

1. Re-scores the held-out test term with the saved global and personalized models.
2. Leakage audit: forbidden columns, single-feature AUCs, temporal ordering,
   shuffled-label sanity check.
3. Baselines: local-only and centralized logistic regression, centralized
   gradient boosting (reference only - centralizing data violates the
   federated privacy constraint).
4. Calibration table, per-program subgroup metrics, sample predictions.
"""
from __future__ import annotations

import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "fl_train", ROOT / "model" / "federated-learning-for-personalization-train.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)


def main():
    with open(T.MODEL_PATH, "rb") as fh:
        art = pickle.load(fh)
    df, clients, split, term_names = T.load_clients(T.DATASET)
    prep = art["preprocessing"]
    for c in clients.values():
        for part in ("train", "val", "test"):
            c[part]["X"] = T.to_matrix(c[part]["feat"], prep)

    print("=" * 78)
    print("MODEL TEST & AUDIT")
    print("=" * 78)
    print(f"Model: {art['model_type']} | target: {art['target']}")
    print(f"Prediction point: {art['prediction_point']} | test terms: {art['test_terms']}")

    # ---------------- 1. re-score ----------------
    res_g, res_p = {}, {}
    for inst, c in clients.items():
        y = c["test"]["y"]
        res_g[inst] = T.evaluate(y, T.forward(art["global_params"], c["test"]["X"]), art["thresholds"]["global"])
        res_p[inst] = T.evaluate(y, T.forward(art["personalized_params"][inst], c["test"]["X"]), art["thresholds"][inst])
    T.print_metrics("Global model on test terms", res_g)
    T.print_metrics("Personalized models on test terms", res_p)

    # ---------------- 2. leakage audit ----------------
    print("\nLEAKAGE AUDIT")
    bad = set(art["feature_names"]) & set(T.LEAKAGE_COLUMNS + T.ID_COLUMNS)
    print(f"  [{'PASS' if not bad else 'FAIL'}] no outcome / identifier column used as feature {sorted(bad) or ''}")
    tr_max = max(split["train"])
    print(f"  [{'PASS' if tr_max < min(split['val']) <= max(split['val']) < min(split['test']) else 'FAIL'}] temporal order train < val < test")
    snap_ok = ((pd.to_datetime(df.snapshot_date) - pd.to_datetime(df.term_start_date)).dt.days == 41).all()
    print(f"  [{'PASS' if snap_ok else 'FAIL'}] every row is a week-6 snapshot (term_start + 41 days)")
    X_all = np.vstack([c["train"]["X"] for c in clients.values()])
    y_all = np.concatenate([c["train"]["y"] for c in clients.values()])
    print("  Single-feature ROC-AUC on train (|AUC-0.5| > 0.45 would indicate a proxy for the label):")
    aucs = []
    for j, name in enumerate(art["feature_names"]):
        a = roc_auc_score(y_all, X_all[:, j])
        aucs.append((name, max(a, 1 - a)))
    for name, a in sorted(aucs, key=lambda t: -t[1])[:8]:
        print(f"    {name:<34}{a:.3f}{'  <-- SUSPICIOUS' if a > 0.95 else ''}")
    print(f"  [{'PASS' if max(a for _, a in aucs) < 0.95 else 'FAIL'}] no single feature reproduces the label")
    Xt = np.vstack([c["test"]["X"] for c in clients.values()])
    yt = np.concatenate([c["test"]["y"] for c in clients.values()])
    # a single shuffle is noisy (random weights align with correlated real signals); average 20
    shuf = [roc_auc_score(yt, LogisticRegression(max_iter=300).fit(X_all, np.random.default_rng(s).permutation(y_all))
                          .predict_proba(Xt)[:, 1]) for s in range(20)]
    print(f"  [{'PASS' if abs(np.mean(shuf) - 0.5) < 0.05 else 'FAIL'}] shuffled-label AUC over 20 shuffles: "
          f"mean={np.mean(shuf):.3f} (expected ~0.5), range {min(shuf):.2f}-{max(shuf):.2f}")
    leak_cols = [c for c in T.LEAKAGE_COLUMNS if c not in ("grade", "outcome_status", "passed_course")]
    print(f"  Post-cutoff columns kept in CSV for auditing only (never features): {leak_cols}")

    # ---------------- 3. baselines ----------------
    print("\nBASELINES on the same test terms (ROC-AUC / PR-AUC)")
    rows = []
    for inst, c in clients.items():
        lr = LogisticRegression(max_iter=1000).fit(c["train"]["X"], c["train"]["y"])
        p = lr.predict_proba(c["test"]["X"])[:, 1]
        m = T.evaluate(c["test"]["y"], p, 0.5)
        rows.append((f"Local-only LogReg [{inst}]", m["roc_auc"], m["pr_auc"]))
    lr = LogisticRegression(max_iter=1000).fit(X_all, y_all)
    m = T.evaluate(yt, lr.predict_proba(Xt)[:, 1], 0.5)
    rows.append(("Centralized LogReg (reference)", m["roc_auc"], m["pr_auc"]))
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(X_all, y_all)
    m = T.evaluate(yt, gb.predict_proba(Xt)[:, 1], 0.5)
    rows.append(("Centralized GradientBoosting (reference)", m["roc_auc"], m["pr_auc"]))
    p_fed = np.concatenate([T.forward(art["global_params"], c["test"]["X"]) for c in clients.values()])
    m = T.evaluate(yt, p_fed, 0.5)
    rows.append(("Federated MLP - global", m["roc_auc"], m["pr_auc"]))
    for name, a, pr in rows:
        print(f"  {name:<44}{a:.3f} / {pr:.3f}")

    # ---------------- 4. calibration & subgroups ----------------
    p_all = np.concatenate([T.forward(art["personalized_params"][i], c["test"]["X"]) for i, c in clients.items()])
    print("\nCALIBRATION (personalized, test): predicted vs observed at-risk rate")
    bins = pd.cut(p_all, [0, .1, .2, .4, .6, .8, 1.0], include_lowest=True)
    cal = pd.DataFrame({"bin": bins, "p": p_all, "y": yt}).groupby("bin", observed=True).agg(
        n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
    print(cal.round(3).to_string())

    test_frame = pd.concat([c["test"]["frame"] for c in clients.values()])
    print("\nSUBGROUP ROC-AUC by program (test, personalized):")
    for prog, idx in test_frame.reset_index(drop=True).groupby("program").groups.items():
        idx = np.array(list(idx))
        print(f"  {prog:<28} n={len(idx):>5}  at-risk={yt[idx].mean():.3f}  AUC={roc_auc_score(yt[idx], p_all[idx]):.3f}")
    print("\nSUBGROUP by first-semester (cold-start, no prior CGPA):")
    for flag, idx in test_frame.reset_index(drop=True).groupby("is_first_semester").groups.items():
        idx = np.array(list(idx))
        print(f"  is_first_semester={flag}  n={len(idx):>5}  AUC={roc_auc_score(yt[idx], p_all[idx]):.3f}")

    print("\nSAMPLE PREDICTIONS (test term):")
    sample = test_frame.reset_index(drop=True).assign(p_at_risk=p_all).sample(6, random_state=1)
    cols = ["institution_id", "course_code", "classes_attended_to_date", "classes_held_to_date", "quiz1_pct",
            "quiz2_pct", "assignment1_pct", "p_at_risk", "outcome_status"]
    print(sample[cols].round(3).to_string(index=False))
    print("\nDone - nothing written to disk.")


if __name__ == "__main__":
    main()
