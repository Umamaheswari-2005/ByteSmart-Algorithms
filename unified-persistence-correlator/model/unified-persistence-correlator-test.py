"""Tests, leakage audits and benchmarks for the Unified Persistence Correlator.

Everything prints to the terminal; no CSV, Excel, image or report files are
written. Run from anywhere::

    python model/unified-persistence-correlator-test.py

Stages
------
1. **Data and leakage audit** - one label per student-term, no month-4 data,
   no label-derived columns, chronological split, a permutation control with
   shuffled labels (must score near chance), and a single-feature leakage scan.
2. **Saved model** - plain-data pickle (no globals), structure, re-scoring of
   the untouched future term, and quality gates against simple baselines.
3. **API** - parity with the training pipeline, missing-value handling,
   rejection of bad input, optional API-key protection, ``/model-info``.
4. **Benchmark, drift and fairness** - gradient boosting and all-feature
   logistic regression as references, population-stability drift, and
   flag/recall rates by gender and department (informational warnings).

Exits non-zero if any hard check fails. Results on synthetic data do not
establish performance on real students.
"""

from __future__ import annotations

import importlib.util
import io
import os
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "unified-persistence-correlator-dataset.csv"
MODEL_PATH = ROOT / "model" / "unified-persistence-correlator-model.pkl"
TRAIN_PATH = ROOT / "model" / "unified-persistence-correlator-train.py"

# The training file name contains hyphens, so it is loaded by path.
_spec = importlib.util.spec_from_file_location("persistence_train", TRAIN_PATH)
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)


class Checker:
    """Collect and print hard PASS/FAIL results and soft WARN notes."""

    def __init__(self) -> None:
        self.total = 0
        self.failures = 0
        self.warnings = 0

    def check(self, label: str, condition: bool, detail: str = "") -> None:
        """Record one hard check.

        Parameters
        ----------
        label : str
            Description of the check.
        condition : bool
            Whether it passed.
        detail : str, default=""
            Optional value shown beside the result.
        """
        self.total += 1
        self.failures += 0 if condition else 1
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))

    def warn(self, label: str, condition: bool, detail: str = "") -> None:
        """Record one informational check that does not fail the run.

        Parameters
        ----------
        label : str
            Description of the concern.
        condition : bool
            True when the concern is *not* present.
        detail : str, default=""
            Optional value shown beside the result.
        """
        if not condition:
            self.warnings += 1
        print(f"  [{'ok  ' if condition else 'WARN'}] {label}" + (f"  ({detail})" if detail else ""))


def load_artifact() -> dict:
    """Load the model pickle with an unpickler that forbids all globals.

    Returns
    -------
    dict
        Plain-Python model artifact.
    """
    class Plain(pickle.Unpickler):
        def find_class(self, module, name):
            raise pickle.UnpicklingError(f"{module}.{name}")
    with MODEL_PATH.open("rb") as handle:
        return Plain(handle).load()


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population stability index between two samples of one feature.

    Parameters
    ----------
    expected : pandas.Series
        Reference (training) values.
    actual : pandas.Series
        New (test) values.
    bins : int, default=10
        Number of quantile bins from the reference sample.

    Returns
    -------
    float
        PSI; below 0.1 is stable, 0.1-0.25 moderate drift, above 0.25 major.
    """
    e, a = expected.dropna(), actual.dropna()
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e) + 1e-4
    pa = np.histogram(a, edges)[0] / len(a) + 1e-4
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def impute_for_sklearn(train: pd.DataFrame, other: pd.DataFrame, features: list[str]):
    """Median-impute ``other`` using only ``train`` statistics.

    Parameters
    ----------
    train : pandas.DataFrame
        Reference rows used for medians.
    other : pandas.DataFrame
        Rows to transform.
    features : list[str]
        Feature columns.

    Returns
    -------
    numpy.ndarray
        Imputed matrix for ``other``.
    """
    medians = train[features].median()
    return other[features].fillna(medians).to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# Stage 1: data and leakage audit
# ---------------------------------------------------------------------------

def stage_data(ck: Checker, raw: pd.DataFrame, snaps: pd.DataFrame, parts) -> None:
    """Audit the dataset, split and feature construction for leakage.

    Parameters
    ----------
    ck : Checker
        Result collector.
    raw : pandas.DataFrame
        Raw student-term-month data.
    snaps : pandas.DataFrame
        Snapshot features.
    parts : tuple
        Train, validation and test snapshot frames.
    """
    print("\n== Stage 1: data and leakage audit ==")
    train, valid, test = parts
    per_term = raw.groupby(["Student_ID", "Term_Index"])[tr.TARGET].nunique().max()
    ck.check("exactly one outcome per student-term", per_term == 1)
    ck.check(f"no data after month {tr.PREDICTION_MONTH} in the dataset", raw["Month"].max() <= tr.PREDICTION_MONTH)
    ck.check("no duplicate student-term-month rows", not raw.duplicated(["Student_ID", "Term_Index", "Month"]).any())
    banned = {"Engagement_Risk_Score", "Withdrawal_Hazard_Score", "Affect_Risk_Score", tr.TARGET, "Student_ID"}
    ck.check("no label-derived or identifier columns used as features", not banned & set(tr.ALL_FEATURES))
    ck.check("sensitive audit columns are not features", not set(tr.AUDIT_COLUMNS) & set(tr.ALL_FEATURES))
    ck.check("split is chronological (train < validation < test)",
             train["Term_Index"].max() < valid["Term_Index"].min() < test["Term_Index"].min())
    overlap = len(set(test["Student_ID"]) & set(train["Student_ID"])) / test["Student_ID"].nunique()
    print(f"  Info: {overlap:.0%} of test-term students also appear in earlier terms (normal for a live "
          "system; identity is never a feature and training folds are grouped by student)")

    # Permutation control: shuffle labels in every split, refit the whole
    # stack, and score the shuffled test labels. Real signal is destroyed, so
    # AUC must hover around 0.5 on every seed. A consistent gap would mean the
    # pipeline uses label information somewhere it should not.
    aucs = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        s_train, s_test = train.copy(), test.copy()
        s_train[tr.TARGET] = rng.permutation(s_train[tr.TARGET].to_numpy())
        s_test[tr.TARGET] = rng.permutation(s_test[tr.TARGET].to_numpy())
        stack = tr.fit_stack(s_train)
        aucs.append(roc_auc_score(1 - s_test[tr.TARGET], -tr.meta_logit(stack, s_test)))
    ck.check("permutation control (shuffled labels, 4 seeds) scores near chance",
             max(abs(a - 0.5) for a in aucs) < 0.05, "AUCs=" + ", ".join(f"{a:.3f}" for a in aucs))

    # Single-feature scan: a near-perfect lone feature signals leakage.
    leave = 1 - test[tr.TARGET]
    scan = {f: abs(roc_auc_score(leave, test[f].fillna(test[f].median())) - 0.5) + 0.5 for f in tr.ALL_FEATURES}
    top = sorted(scan.items(), key=lambda kv: -kv[1])[:3]
    ck.check("no single feature predicts leavers suspiciously well (AUC < 0.85)", top[0][1] < 0.85,
             ", ".join(f"{k}={v:.2f}" for k, v in top))
    miss = snaps[tr.ALL_FEATURES].isna().mean().round(3)
    print("  Info: missing share in snapshots - " + ", ".join(f"{k}={v:.0%}" for k, v in miss[miss > 0].items()))


# ---------------------------------------------------------------------------
# Stage 2: saved model
# ---------------------------------------------------------------------------

def stage_model(ck: Checker, parts) -> dict:
    """Validate the pickle and re-score the untouched future term.

    Parameters
    ----------
    ck : Checker
        Result collector.
    parts : tuple
        Train, validation and test snapshot frames.

    Returns
    -------
    dict
        The loaded artifact.
    """
    print("\n== Stage 2: saved model ==")
    train, valid, test = parts
    ck.check("model file exists", MODEL_PATH.is_file())
    try:
        art = load_artifact()
        ck.check("pickle contains plain data only (no classes or functions)", True)
    except pickle.UnpicklingError as exc:
        ck.check("pickle contains plain data only (no classes or functions)", False, str(exc))
        raise SystemExit(1)
    ck.check("group features match the training definition",
             {n: g["features"] for n, g in art["groups"].items()} == tr.FEATURE_GROUPS)
    ck.check("meta model has one weight per group", len(art["meta"]["coef"]) == len(tr.FEATURE_GROUPS))
    ck.check("model was trained only on terms before validation/test",
             set(art["trained_terms"]) == set(train["Term"].unique()))

    stack = {"groups": art["groups"], "meta": art["meta"]}
    cal = (art["calibration"]["slope"], art["calibration"]["intercept"])
    p = tr.predict_probability(stack, cal, test)
    y = test[tr.TARGET].to_numpy()
    m = tr.leaver_metrics(y, p, art["risk_threshold"])
    tr.print_metrics("  Future-term test metrics:", m)
    leave = 1 - y
    boot = np.random.default_rng(1)
    aucs = []
    for _ in range(300):
        idx = boot.integers(0, len(y), len(y))
        if leave[idx].min() != leave[idx].max():
            aucs.append(roc_auc_score(leave[idx], 1 - p[idx]))
    print(f"  ROC AUC 95% bootstrap interval: [{np.percentile(aucs, 2.5):.3f}, {np.percentile(aucs, 97.5):.3f}]")

    base = leave.mean()
    ck.check("probabilities lie in [0, 1]", bool(((p >= 0) & (p <= 1)).all()))
    ck.check("ROC AUC at least 0.70", m["roc_auc"] >= 0.70, f"{m['roc_auc']:.3f}")
    ck.check("PR AUC well above leaver base rate (2x)", m["pr_auc"] >= 2 * base, f"{m['pr_auc']:.3f} vs {base:.3f}")
    ck.check("Brier beats constant base-rate predictor", m["brier"] < base * (1 - base),
             f"{m['brier']:.3f} vs {base * (1 - base):.3f}")
    ck.check("calibration error (ECE) below 0.05", m["ece"] < 0.05, f"{m['ece']:.3f}")
    ck.check("recall for leavers at least 0.55 at chosen threshold", m["recall"] >= 0.55, f"{m['recall']:.3f}")
    ck.warn("precision for leavers above 0.30 (many flags will be false alarms)", m["precision"] >= 0.30,
            f"{m['precision']:.3f}")
    print("  Calibration by predicted risk decile (test):")
    decile = pd.qcut(1 - p, 10, labels=False, duplicates="drop")
    table = pd.DataFrame({"decile": decile, "pred_risk": 1 - p, "actual_leave": leave}).groupby("decile").mean().round(3)
    print("    " + table.to_string().replace("\n", "\n    "))
    return art


# ---------------------------------------------------------------------------
# Stage 3: API
# ---------------------------------------------------------------------------

def stage_api(ck: Checker, parts) -> None:
    """Exercise the API and verify parity with the training pipeline.

    Parameters
    ----------
    ck : Checker
        Result collector.
    parts : tuple
        Train, validation and test snapshot frames.
    """
    print("\n== Stage 3: API ==")
    from fastapi.testclient import TestClient
    sys.path.insert(0, str(ROOT))
    import app as api

    api.load_model.cache_clear()
    os.environ.pop("API_KEY", None)
    client = TestClient(api.app)
    _, _, test = parts
    ck.check("GET /health is ok", client.get("/health").json() == {"status": "ok"})
    info = client.get("/model-info").json()
    ck.check("GET /model-info reports version and metrics", "metrics" in info and info["version"] == tr.MODEL_VERSION)

    art = load_artifact()
    stack = {"groups": art["groups"], "meta": art["meta"]}
    cal = (art["calibration"]["slope"], art["calibration"]["intercept"])
    sample = test.sample(60, random_state=3)
    expected = tr.predict_probability(stack, cal, sample)
    worst = 0.0
    for (_, row), exp in zip(sample.iterrows(), expected):
        payload = {f: (None if pd.isna(row[f]) else float(row[f])) for f in tr.RAW_FIELDS}
        body = client.post("/predict", json=payload).json()
        worst = max(worst, abs(body["persistence_probability"] - float(exp)))
    ck.check("API matches training pipeline on 60 real rows", worst < 1e-5, f"max diff={worst:.1e}")

    row = sample.iloc[0]
    full = {f: (None if pd.isna(row[f]) else float(row[f])) for f in tr.RAW_FIELDS}
    body = client.post("/predict", json=full).json()
    ck.check("response has probability, flag, components and notes",
             {"persistence_probability", "at_risk", "component_risk_scores", "missing_fields", "warnings"} <= set(body))

    partial = {k: v for k, v in full.items() if k not in ("Academic_Stress_Survey_Score", "Feedback_Sentiment_Score")}
    resp = client.post("/predict", json=partial)
    ck.check("missing survey/feedback is accepted and reported",
             resp.status_code == 200 and "Academic_Stress_Survey_Score" in resp.json()["missing_fields"])
    ck.check("fewer than half the fields is rejected (422)", client.post("/predict", json={"Current_GPA": 7}).status_code == 422)
    ck.check("out-of-range value is rejected (422)",
             client.post("/predict", json=dict(full, Assignment_Submission_Rate=1.7)).status_code == 422)
    ck.check("unknown field is rejected (422)", client.post("/predict", json=dict(full, Gendr="x")).status_code == 422)
    far = dict(full, Avg_Monthly_Logins=900.0)
    ck.check("value outside training range yields a warning",
             any("training range" in w for w in client.post("/predict", json=far).json()["warnings"]))

    os.environ["API_KEY"] = "secret-test-key"
    ck.check("API key required when API_KEY is set (401)", client.post("/predict", json=full).status_code == 401)
    ck.check("correct API key accepted",
             client.post("/predict", json=full, headers={"X-API-Key": "secret-test-key"}).status_code == 200)
    ck.check("/health stays open without a key", client.get("/health").status_code == 200)
    os.environ.pop("API_KEY", None)

    os.environ["MODEL_PATH"] = str(ROOT / "missing.pkl")
    api.load_model.cache_clear()
    ck.check("missing model returns 503", client.post("/predict", json=full).status_code == 503)
    os.environ.pop("MODEL_PATH", None)
    api.load_model.cache_clear()


# ---------------------------------------------------------------------------
# Stage 4: benchmark, drift, fairness
# ---------------------------------------------------------------------------

def stage_benchmark(ck: Checker, parts, art: dict) -> None:
    """Compare against reference models, check drift, and audit group gaps.

    Parameters
    ----------
    ck : Checker
        Result collector.
    parts : tuple
        Train, validation and test snapshot frames.
    art : dict
        Loaded model artifact.
    """
    print("\n== Stage 4: benchmark, drift and fairness ==")
    train, valid, test = parts
    leave_test = 1 - test[tr.TARGET].to_numpy()
    leave_train = 1 - train[tr.TARGET].to_numpy()
    xtr = impute_for_sklearn(train, train, tr.ALL_FEATURES)
    xte = impute_for_sklearn(train, test, tr.ALL_FEATURES)
    mean, std = xtr.mean(0), xtr.std(0) + 1e-9

    stack = {"groups": art["groups"], "meta": art["meta"]}
    cal = (art["calibration"]["slope"], art["calibration"]["intercept"])
    models = {
        "Correlator (stacked, calibrated)": 1 - tr.predict_probability(stack, cal, test),
        "Logistic, all features": LogisticRegression(max_iter=2000).fit((xtr - mean) / std, leave_train)
        .predict_proba((xte - mean) / std)[:, 1],
        "Gradient boosting, all features": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                                          max_iter=250, random_state=0)
        .fit(xtr, leave_train).predict_proba(xte)[:, 1],
    }
    print(f"  {'Model':<34}{'ROC AUC':>9}{'PR AUC':>9}{'Brier':>8}")
    results = {}
    for name, risk in models.items():
        results[name] = roc_auc_score(leave_test, risk)
        print(f"  {name:<34}{results[name]:>9.3f}{average_precision_score(leave_test, risk):>9.3f}"
              f"{brier_score_loss(leave_test, risk):>8.3f}")
    gap = results["Gradient boosting, all features"] - results["Correlator (stacked, calibrated)"]
    ck.check("correlator within 0.03 AUC of gradient boosting (no big accuracy left on the table)", gap < 0.03,
             f"gap={gap:+.3f}")

    print("  Drift (PSI, train vs test; >0.25 = major):")
    drift = {f: psi(train[f], test[f]) for f in tr.RAW_FIELDS}
    for f, v in sorted(drift.items(), key=lambda kv: -kv[1])[:4]:
        print(f"    {f:<30}{v:.3f}")
    ck.warn("no feature has major drift", max(drift.values()) < 0.25, f"max PSI={max(drift.values()):.3f}")

    print("  Fairness audit on test (flag = risk >= threshold; sensitive columns are not model inputs):")
    risk = 1 - tr.predict_probability(stack, cal, test)
    flagged = risk >= art["risk_threshold"]
    for column in tr.AUDIT_COLUMNS:
        rows = []
        for group, idx in test.groupby(column).groups.items():
            mask = test.index.isin(idx)
            if mask.sum() < 100 or leave_test[mask].sum() < 15:
                continue
            rows.append((group, int(mask.sum()), flagged[mask].mean(), flagged[mask & (leave_test == 1)].mean()
                         if (mask & (leave_test == 1)).any() else np.nan))
        for group, n, flag_rate, recall in rows:
            print(f"    {column:<11}{group:<18} n={n:<5} flag rate={flag_rate:.2f}  recall={recall:.2f}")
        recalls = [r[3] for r in rows]
        ck.warn(f"recall gap across {column} groups under 0.10", (max(recalls) - min(recalls)) < 0.10,
                f"gap={max(recalls) - min(recalls):.2f}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all four stages and exit non-zero on any hard failure."""
    if not DATA_PATH.is_file() or not MODEL_PATH.is_file():
        sys.exit("Dataset or model missing. Run the generator and training script first.")
    ck = Checker()
    raw = pd.read_csv(DATA_PATH)
    snaps = tr.build_snapshots(raw)
    parts = tr.split_by_term(snaps)
    stage_data(ck, raw, snaps, parts)
    art = stage_model(ck, parts)
    stage_api(ck, parts)
    stage_benchmark(ck, parts, art)
    print(f"\nHard checks passed: {ck.total - ck.failures}/{ck.total} | warnings: {ck.warnings}")
    if ck.failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
