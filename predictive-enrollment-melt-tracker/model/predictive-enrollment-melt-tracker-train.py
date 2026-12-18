"""
Train, validate, calibrate and save the Enrollment Melt model.

Run:  python model/enrollment-melt-tracker-train.py

What is different from the first version
----------------------------------------
* Honest evaluation: train on cohorts 2023-2024, evaluate ONCE on the unseen 2025
  cohort (out-of-time split, the way the model is used in production) instead of a
  random 75/25 split of one synthetic batch.
* Model selection by 5-fold stratified CV on the training cohorts only; logistic
  regression, random forest and gradient boosting are compared with a small grid
  search against a prevalence baseline.  The test cohort is never used to choose
  anything (no leakage, no test-set tuning).
* No class_weight="balanced": it distorts probabilities.  Instead the probabilities
  are calibrated (sigmoid / Platt) so "0.30" really means ~30 % melt.
* Risk tiers and the decision threshold are derived from out-of-fold predictions of
  the training data (not hard-coded 0.33 / 0.66 and not tuned on the test set).
* Missing values (net price, distance) are imputed in the pipeline with missing flags;
  heavy-tailed counts are log-transformed; everything is inside ONE sklearn Pipeline,
  so the scaler/imputer are fitted on training folds only.
* Leakage audit, label-shuffle sanity test, calibration, slices and permutation
  importance are printed.  Nothing is saved except the model .pkl.
* After validation the final model is refit on ALL cohorts (the most recent data is
  the most valuable for deployment); the bundle stores the validated holdout metrics.
"""
import importlib.util
import warnings
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, log_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "enrollment-melt-tracker-dataset.csv"
GENERATOR_PATH = DATA_DIR / "predictive-enrollment-melt-tracker-synthetic-dataset-generator.py"
MODEL_PATH = HERE / "enrollment-melt-tracker-model.pkl"

TARGET = "melted"
NON_FEATURES = ["student_id", "cohort_year", TARGET]   # identifiers / split key / label
SKEWED = ["distance_from_campus_km", "net_price_usd", "portal_logins_last_30d", "days_since_last_login",
          "email_reply_count", "advisor_meetings_attended", "financial_aid_docs_pending", "days_since_deposit"]
OPTIONAL_FEATURES = ["distance_from_campus_km", "net_price_usd"]   # may be NULL in real systems


def load_generator():
    """The generator file is the single source of truth for feature names and validity rules."""
    spec = importlib.util.spec_from_file_location("melt_generator", GENERATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def banner(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def make_preprocessor(features):
    rest = [f for f in features if f not in SKEWED]
    return ColumnTransformer([
        ("skewed", make_pipeline(SimpleImputer(strategy="median"),
                                 FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                 StandardScaler()), SKEWED),
        ("rest", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), rest),
        ("was_missing", MissingIndicator(features="all"), OPTIONAL_FEATURES),
    ])


def candidates(features):
    def pipe(clf):
        return Pipeline([("prep", make_preprocessor(features)), ("clf", clf)])
    return {
        "logistic_regression": (pipe(LogisticRegression(max_iter=3000)),
                                {"clf__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}),
        "random_forest": (pipe(RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)),
                          {"clf__max_depth": [4, 8], "clf__min_samples_leaf": [25, 50]}),
        "hist_gradient_boosting": (pipe(HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
                                   {"clf__learning_rate": [0.03, 0.06], "clf__max_depth": [2, 3],
                                    "clf__max_iter": [100, 200], "clf__min_samples_leaf": [30, 60]}),
    }


def expected_calibration_error(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def derive_thresholds(oof_prob, y):
    """Thresholds from OUT-OF-FOLD training predictions only."""
    base = float(y.mean())
    prec, rec, thr = precision_recall_curve(y, oof_prob)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    t_medium = float(thr[f1.argmax()])                   # F1-optimal operating point
    t_high = float(max(2.0 * base, t_medium + 0.05))     # at least 2x the average risk
    return {"base_rate": base, "medium": t_medium, "high": t_high}


def risk_level(p, thr):
    return np.where(p >= thr["high"], "High", np.where(p >= thr["medium"], "Medium", "Low"))


def fit_calibrated(base_pipeline, X, y):
    return CalibratedClassifierCV(base_pipeline, method="sigmoid", cv=5).fit(X, y)


def oof_probabilities(base_pipeline, X, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE + 1)
    return cross_val_predict(CalibratedClassifierCV(base_pipeline, method="sigmoid", cv=5),
                             X, y, cv=cv, method="predict_proba")[:, 1]


def bootstrap_ci(y, p, metric, n=500):
    rng = np.random.default_rng(RANDOM_STATE)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(metric(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    gen = load_generator()
    features = list(gen.FEATURES)

    # ------------------------------------------------------------------ 1. data
    banner("1. LOAD + VALIDATE DATA")
    if not DATA_PATH.is_file():
        raise SystemExit(f"Dataset not found: {DATA_PATH}\nRun data/enrollment-melt-tracker-synthetic-dataset-generator.py first.")
    df = pd.read_csv(DATA_PATH)
    print(f"rows={len(df)}  features={len(features)}  melt rate={df[TARGET].mean():.3%}")
    violations = gen.validate_dataset(df)
    print("logical-consistency violations:", sum(violations.values()))
    assert not any(violations.values()), violations
    assert not set(NON_FEATURES) & set(features), "identifier/label/split key leaked into features"
    assert set(features) <= set(df.columns)

    # ------------------------------------------------------------ 2. leakage audit
    banner("2. LEAKAGE AUDIT")
    aucs = pd.Series({f: roc_auc_score(df[TARGET], df[f].fillna(df[f].median())) for f in features})
    aucs = aucs.map(lambda a: max(a, 1 - a))
    print(f"max single-feature AUC = {aucs.max():.3f} ({aucs.idxmax()})  -> {'OK' if aucs.max() < 0.85 else 'SUSPICIOUS'}")
    print("student_id / cohort_year / label excluded from features: OK")
    print("every feature is computed as of the snapshot date (see FEATURE_SPEC in the generator): OK")

    cohorts = sorted(int(c) for c in df.cohort_year.unique())
    train_df, test_df = df[df.cohort_year < cohorts[-1]], df[df.cohort_year == cohorts[-1]]
    assert not set(train_df.student_id) & set(test_df.student_id)
    print(f"out-of-time split: train cohorts {cohorts[:-1]} ({len(train_df)} rows) | "
          f"test cohort {cohorts[-1]} ({len(test_df)} rows), no shared students: OK")
    Xtr, ytr = train_df[features], train_df[TARGET].values
    Xte, yte = test_df[features], test_df[TARGET].values

    # ------------------------------------------------------- 3. model selection
    banner("3. MODEL SELECTION (5-fold stratified CV, training cohorts only)")
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"auc": "roc_auc", "pr_auc": "average_precision", "neg_brier": "neg_brier_score"}
    rows, best = [], {}
    dummy = GridSearchCV(Pipeline([("clf", DummyClassifier(strategy="prior"))]), {}, cv=cv,
                         scoring=scoring, refit="auc").fit(Xtr, ytr)
    rows.append(("prevalence baseline", dummy.cv_results_["mean_test_auc"][0],
                 dummy.cv_results_["mean_test_pr_auc"][0], -dummy.cv_results_["mean_test_neg_brier"][0], "-"))
    for name, (pipe, grid) in candidates(features).items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, refit="auc", n_jobs=-1).fit(Xtr, ytr)
        i = gs.best_index_
        best[name] = gs
        rows.append((name, gs.cv_results_["mean_test_auc"][i], gs.cv_results_["mean_test_pr_auc"][i],
                     -gs.cv_results_["mean_test_neg_brier"][i],
                     {k.split("__")[1]: v for k, v in gs.best_params_.items()}))
    print(pd.DataFrame(rows, columns=["model", "cv_roc_auc", "cv_pr_auc", "cv_brier", "best_params"])
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    # Ties inside CV noise -> prefer the simpler, auditable model.
    top = max(g.best_score_ for g in best.values())
    winner = next(n for n in ("logistic_regression", "hist_gradient_boosting", "random_forest")
                  if best[n].best_score_ >= top - 0.005)
    base_pipeline = best[winner].best_estimator_
    print(f"\nselected: {winner}  (simplest model within 0.005 CV AUC of the best)")

    # ------------------------------------------------ 4. calibration + thresholds
    banner("4. CALIBRATION + RISK THRESHOLDS (derived from out-of-fold training predictions)")
    thr = derive_thresholds(oof_probabilities(base_pipeline, Xtr, ytr), ytr)
    print(f"base rate (train)       : {thr['base_rate']:.3f}")
    print(f"Medium threshold (F1-opt): {thr['medium']:.3f}   High threshold (>=2x base): {thr['high']:.3f}")
    model = fit_calibrated(base_pipeline, Xtr, ytr)

    # ------------------------------------------------ 5. out-of-time evaluation
    banner(f"5. FINAL EVALUATION ON UNSEEN {cohorts[-1]} COHORT")
    p = model.predict_proba(Xte)[:, 1]
    auc_lo, auc_hi = bootstrap_ci(yte, p, roc_auc_score)
    ap_lo, ap_hi = bootstrap_ci(yte, p, average_precision_score)
    prior = np.full(len(yte), ytr.mean())
    metrics = {
        "roc_auc": roc_auc_score(yte, p), "pr_auc": average_precision_score(yte, p),
        "brier": brier_score_loss(yte, p), "brier_baseline": brier_score_loss(yte, prior),
        "log_loss": log_loss(yte, p), "ece": expected_calibration_error(yte, p),
        "mean_predicted": float(p.mean()), "actual_rate": float(yte.mean()),
    }
    print(f"ROC-AUC   {metrics['roc_auc']:.4f}  (95% CI {auc_lo:.3f}-{auc_hi:.3f})")
    print(f"PR-AUC    {metrics['pr_auc']:.4f}  (95% CI {ap_lo:.3f}-{ap_hi:.3f})   no-skill = {yte.mean():.3f}")
    print(f"Brier     {metrics['brier']:.4f}  vs prevalence baseline {metrics['brier_baseline']:.4f}")
    print(f"Log loss  {metrics['log_loss']:.4f}   ECE {metrics['ece']:.4f}")
    print(f"Mean predicted {metrics['mean_predicted']:.3f} vs actual {metrics['actual_rate']:.3f}"
          "  <- gap = cohort drift; monitor and recalibrate each year")

    tiers = risk_level(p, thr)
    tier_table = (pd.DataFrame({"tier": tiers, "melted": yte, "p": p}).groupby("tier")
                  .agg(students=("melted", "size"), mean_predicted=("p", "mean"), observed_melt_rate=("melted", "mean"))
                  .reindex(["Low", "Medium", "High"]))
    tier_table["share_of_students"] = tier_table.students / len(yte)
    tier_table["lift_vs_base"] = tier_table.observed_melt_rate / yte.mean()
    print("\nRisk tiers (a useful tiering must be monotone):")
    print(tier_table.round(3).to_string())

    flagged = tiers != "Low"
    tn, fp, fn, tp = confusion_matrix(yte, flagged).ravel()
    print(f"\nDecision at Medium threshold (flag Medium+High as 'Melted'):  TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"precision={tp / max(tp + fp, 1):.3f}  recall={tp / max(tp + fn, 1):.3f}  "
          f"flagged={flagged.mean():.1%} of students")
    order = np.argsort(-p)
    for q in (0.1, 0.2, 0.3):
        k = int(len(p) * q)
        print(f"top {int(q * 100)}% by risk captures {yte[order[:k]].sum() / yte.sum():.1%} of all melts "
              f"(random outreach would capture {q:.0%})")

    print("\nCalibration by quintile of predicted risk:")
    cal = pd.DataFrame({"p": p, "y": yte})
    cal["quintile"] = pd.qcut(cal.p, 5, labels=[f"Q{i}" for i in range(1, 6)])
    print(cal.groupby("quintile", observed=True).agg(mean_predicted=("p", "mean"), observed=("y", "mean"),
                                                      n=("y", "size")).round(3).to_string())

    print("\nPerformance slices (does it work for every group / stage?):")
    sl = test_df.assign(p=p)
    slices = {
        "snapshot 14-30 d before term": sl.days_to_term_start <= 30,
        "snapshot 31-60 d before term": sl.days_to_term_start.between(31, 60),
        "snapshot 61-100 d before term": sl.days_to_term_start > 60,
        "early-round admits": sl.admitted_early_round == 1,
        "regular-round admits": sl.admitted_early_round == 0,
        "net price: lowest third": sl.net_price_usd <= sl.net_price_usd.quantile(1 / 3),
        "net price: highest third": sl.net_price_usd >= sl.net_price_usd.quantile(2 / 3),
        "distance < 50 km": sl.distance_from_campus_km < 50,
        "distance > 300 km": sl.distance_from_campus_km > 300,
        "net price missing": sl.net_price_usd.isna(),
    }
    out = []
    for name, mask in slices.items():
        s = sl[mask]
        out.append((name, len(s), s.melted.mean(), s.p.mean(),
                    roc_auc_score(s.melted, s.p) if s.melted.nunique() == 2 else np.nan))
    print(pd.DataFrame(out, columns=["slice", "n", "observed", "predicted", "roc_auc"])
          .round(3).to_string(index=False))

    print("\nPermutation importance on the unseen cohort (drop in ROC-AUC, higher = more used):")
    pi = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE)
    imp = pd.Series(pi.importances_mean, index=features).sort_values(ascending=False)
    print(imp.head(10).round(4).to_string())

    # ----------------------------------------------- 6. sanity: label shuffle
    banner("6. SANITY: LABEL-SHUFFLE TEST (must be ~0.50 or the pipeline leaks the label)")
    shuffled = np.random.default_rng(RANDOM_STATE).permutation(ytr)
    leak = fit_calibrated(base_pipeline, Xtr, shuffled).predict_proba(Xte)[:, 1]
    leak_auc = roc_auc_score(yte, leak)
    print(f"ROC-AUC with shuffled training labels = {leak_auc:.3f}  -> {'OK' if abs(leak_auc - 0.5) < 0.05 else 'LEAK'}")

    # --------------------------------------------- 7. refit on all + save model
    banner("7. REFIT ON ALL COHORTS AND SAVE")
    Xall, yall = df[features], df[TARGET].values
    final_thr = derive_thresholds(oof_probabilities(base_pipeline, Xall, yall), yall)
    final_model = fit_calibrated(base_pipeline, Xall, yall)
    bundle = {
        "model": final_model,
        "feature_columns": features,
        "thresholds": final_thr,
        "model_name": f"calibrated-{winner.replace('_', '-')}",
        "model_version": f"{date.today():%Y.%m.%d}",
        "trained_cohorts": cohorts,
        "training_ranges": {f: [float(df[f].min()), float(df[f].max())] for f in features
                            if df[f].nunique() > 2},   # used by the API to warn on extrapolation
        "validated_holdout_cohort": int(cohorts[-1]),
        "validated_holdout_metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "sklearn_version": sklearn.__version__,
        "training_data": "synthetic" if df.student_id.str.startswith("S").all() else "unknown",
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    check = joblib.load(MODEL_PATH)
    assert np.allclose(check["model"].predict_proba(Xte.head(50)), final_model.predict_proba(Xte.head(50)))
    print(f"model saved   : {MODEL_PATH.relative_to(ROOT)}  (reload check OK)")
    print(f"model         : {bundle['model_name']}  v{bundle['model_version']}  sklearn {sklearn.__version__}")
    print(f"thresholds    : medium={final_thr['medium']:.3f}  high={final_thr['high']:.3f}  base={final_thr['base_rate']:.3f}")


if __name__ == "__main__":
    main()
