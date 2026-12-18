#!/usr/bin/env python3
"""
Train, tune and compare regressors for Metacognitive Skill Assessment.

Target : metacognitive_skill_score (0-100)
Models : CatBoost (primary), XGBoost, Random Forest, Ridge, and a weighted
         ensemble of Ridge + CatBoost + XGBoost
Method : student-level split -> engineered composite indices -> CV feature
         selection -> GroupKFold tuning -> tail-aware weighting chosen by a
         validation rule -> ensemble weights from out-of-fold predictions
         -> held-out + repeated student-level CV + bootstrap evaluation
Output : only the best model pickle is saved. All results are printed.

Run:
    python model/metacognitive-skill-assessment-train.py
"""

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import nnls
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (f1_score, mean_absolute_error, mean_squared_error,
                             r2_score, recall_score)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit,
                                     RandomizedSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "metacognitive-skill-assessment-dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / "metacognitive-skill-assessment-model.pkl"

TARGET = "metacognitive_skill_score"
GROUP = "student_id"
LEVEL_CUTS = (60.0, 80.0)
LEVEL_NAMES = ["Needs Improvement", "Moderate", "High"]

RAW_INPUT_COLUMNS = [
    "subject", "question_difficulty", "assessment_question_count",
    "correct_answers", "confidence_score", "expected_performance_score",
    "average_response_time_seconds", "average_attempt_count",
    "answer_revision_count", "study_duration_minutes",
    "study_session_frequency_30d", "revision_frequency_30d",
    "hint_usage_count", "practice_completion_rate", "study_plan_adherence",
    "break_frequency", "incorrect_answer_review_count",
]
OPTIONAL_COLUMNS = ["average_response_time_seconds", "study_duration_minutes",
                    "practice_completion_rate", "study_plan_adherence"]
DIFFICULTY_MAP = {"Easy": 0, "Medium": 1, "Hard": 2}

# Baseline = the previously deployed configuration, re-trained on the same
# split purely so the improvement can be measured like-for-like.
BASELINE_FEATURES = [
    "study_plan_adherence", "practice_completion_rate", "abs_confidence_gap",
    "revision_frequency_30d", "self_assessment_accuracy",
    "study_session_frequency_30d", "study_duration_minutes",
    "incorrect_answer_review_count", "confidence_accuracy_gap", "review_rate"]
BASELINE_PARAMS = dict(iterations=300, depth=3, learning_rate=0.03,
                       l2_leaf_reg=5, subsample=1.0, bootstrap_type="Bernoulli")


# ----------------------------------------------------------------------------
# Feature engineering (mirrored in app.py and the test file)
# ----------------------------------------------------------------------------
def engineer_features_v1(raw):
    """Previous feature set (used only to rebuild the baseline)."""
    d = raw[RAW_INPUT_COLUMNS].copy()
    num = [c for c in d.columns if c not in ("subject", "question_difficulty")]
    d[num] = d[num].apply(pd.to_numeric, errors="coerce")
    q = d["assessment_question_count"].astype(float)
    incorrect = q - d["correct_answers"]
    d["actual_accuracy"] = 100.0 * d["correct_answers"] / q
    d["confidence_accuracy_gap"] = d["confidence_score"] - d["actual_accuracy"]
    d["abs_confidence_gap"] = d["confidence_accuracy_gap"].abs()
    d["expectation_gap"] = d["expected_performance_score"] - d["actual_accuracy"]
    d["self_assessment_accuracy"] = (100.0 - d["expectation_gap"].abs()).clip(0, 100)
    d["confidence_expectation_diff"] = d["confidence_score"] - d["expected_performance_score"]
    d["difficulty_level"] = d["question_difficulty"].map(DIFFICULTY_MAP)
    d["review_rate"] = d["incorrect_answer_review_count"] / incorrect.clip(lower=1)
    d["hint_rate"] = d["hint_usage_count"] / q
    d["revision_rate"] = d["answer_revision_count"] / q
    d["revision_ratio_30d"] = (d["revision_frequency_30d"]
                               / d["study_session_frequency_30d"].clip(lower=1))
    return d.drop(columns=["question_difficulty"])


def engineer_features(raw):
    """Current feature set: v1 features + construct-level composite indices.

    The indices follow the three constructs in the algorithm description
    (calibration / self-assessment, self-regulation, study strategy). Each is
    an equal-weight mean of 0-100 components, computed NaN-aware so a missing
    telemetry value does not wipe out the whole index. The models learn the
    weights; none are hard-coded.
    """
    d = engineer_features_v1(raw)
    q = d["assessment_question_count"].astype(float)

    def scaled(s, top):
        return (s / top * 100.0).clip(0, 100)

    def mean_of(*cols):
        return pd.concat(cols, axis=1).mean(axis=1)

    d["calibration_index"] = mean_of(
        (100.0 - d["abs_confidence_gap"]).clip(0, 100), d["self_assessment_accuracy"])
    d["self_regulation_index"] = mean_of(
        d["study_plan_adherence"], scaled(d["study_session_frequency_30d"], 20))
    d["strategy_index"] = mean_of(
        d["practice_completion_rate"],
        scaled(d["revision_frequency_30d"], 15),
        scaled(d["incorrect_answer_review_count"] / q, 1.0),
        scaled(d["study_duration_minutes"], 150))
    d["composite_index"] = mean_of(
        d["calibration_index"], d["self_regulation_index"], d["strategy_index"])
    d["n_missing_inputs"] = d[OPTIONAL_COLUMNS].isna().sum(axis=1)
    return d


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def to_level(score):
    return np.where(score >= LEVEL_CUTS[1], 2, np.where(score >= LEVEL_CUTS[0], 1, 0))


def level_report(y, p):
    ly, lp = to_level(y), to_level(p)
    rec = recall_score(ly, lp, average=None, labels=[0, 1, 2], zero_division=0)
    return {"recall_low": rec[0], "recall_mid": rec[1], "recall_high": rec[2],
            "macro_f1": f1_score(ly, lp, average="macro")}


def full_metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": rmse(y, p), "R2": r2_score(y, p),
            **level_report(y, p)}


def section(title):
    print("\n" + "=" * 86)
    print(title)
    print("=" * 86)


def student_folds(groups, n_splits, seed):
    """Random student-level folds (no student ever spans train and validation)."""
    students = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(students)
    for chunk in np.array_split(students, n_splits):
        val = np.isin(groups, chunk)
        yield np.where(~val)[0], np.where(val)[0]


def tail_weights(y, alpha):
    return 1.0 + alpha * np.abs(y - y.mean()) / y.std()


def build_preprocessor(numeric_cols, scale=True):
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    pre = ColumnTransformer(
        [("num", Pipeline(num_steps), numeric_cols),
         ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                           ("oh", OneHotEncoder(handle_unknown="ignore",
                                                sparse_output=False))]),
          ["subject"])],
        verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    return pre


def build_selector(selected):
    sel = ColumnTransformer([("keep", "passthrough", selected)],
                            remainder="drop", verbose_feature_names_out=False)
    sel.set_output(transform="pandas")
    return sel


def make_pipeline(numeric_cols, selected, model, scale=True):
    return Pipeline([("pre", build_preprocessor(numeric_cols, scale)),
                     ("select", build_selector(selected)),
                     ("model", model)])


def oof_predict(factory, X, y, groups, weights=None, n_splits=5, seed=None):
    """Out-of-fold predictions with student-level folds."""
    oof = np.zeros(len(y))
    splits = (GroupKFold(n_splits).split(X, y, groups) if seed is None
              else student_folds(groups, n_splits, seed))
    for tr, va in splits:
        pipe = factory()
        kw = {} if weights is None else {"model__sample_weight": weights[tr]}
        pipe.fit(X.iloc[tr], y[tr], **kw)
        oof[va] = pipe.predict(X.iloc[va])
    return oof


def cb(**params):
    return CatBoostRegressor(random_seed=SEED, verbose=0, allow_writing_files=False,
                             thread_count=-1, **params)


def main():
    t0 = time.time()
    df = pd.read_csv(DATA_PATH)

    section("1. DATA OVERVIEW")
    print(f"Rows: {len(df)} | Students: {df[GROUP].nunique()} | Columns: {df.shape[1]}")
    print(f"Target '{TARGET}': mean={df[TARGET].mean():.2f}, sd={df[TARGET].std():.2f}, "
          f"min={df[TARGET].min():.2f}, max={df[TARGET].max():.2f}")
    print("Missing values:", df.isna().sum()[lambda s: s > 0].to_dict())

    section("2. STUDENT-LEVEL TRAIN / TEST SPLIT")
    tr_idx, te_idx = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED)
                          .split(df, groups=df[GROUP]))
    train_df, test_df = df.iloc[tr_idx], df.iloc[te_idx]
    overlap = set(train_df[GROUP]) & set(test_df[GROUP])
    assert not overlap, "Student leakage between train and test!"
    print(f"Train: {len(train_df)} rows / {train_df[GROUP].nunique()} students")
    print(f"Test : {len(test_df)} rows / {test_df[GROUP].nunique()} students")
    print(f"Students shared between train and test: {len(overlap)}")

    y_train, y_test = train_df[TARGET].values, test_df[TARGET].values
    g_train, g_test = train_df[GROUP].values, test_df[GROUP].values
    X_train, X_test = engineer_features(train_df), engineer_features(test_df)
    numeric_cols = [c for c in X_train.columns if c != "subject"]

    # ------------------------------------------------------------------
    section("3. FEATURE ENGINEERING & SELECTION")
    corr = X_train[numeric_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    dropped = [c for c in upper.columns if (upper[c] > 0.95).any()]
    numeric_kept = [c for c in numeric_cols if c not in dropped]
    print(f"Candidate numeric features: {len(numeric_cols)} (incl. composite indices "
          f"and a missing-input count)")
    print(f"Dropped (|corr| > 0.95)    : {dropped or 'none'}")

    pre0 = build_preprocessor(numeric_kept)
    Xt = pre0.fit_transform(X_train)
    all_features = list(Xt.columns)

    ranker = cb(iterations=300, depth=3, learning_rate=0.05)
    ranker.fit(Xt, y_train)
    ranking = (pd.Series(ranker.get_feature_importance(), index=all_features)
               .sort_values(ascending=False))

    k_grid = [k for k in (6, 8, 10, 12, 15, 18) if k < len(all_features)] + [len(all_features)]
    k_scores = {}
    for k in k_grid:
        cols = list(ranking.index[:k])
        scores = []
        for mk in (lambda: Ridge(alpha=30.0), lambda: cb(iterations=300, depth=3, learning_rate=0.05)):
            oof = np.zeros(len(y_train))
            for tr, va in GroupKFold(5).split(Xt, y_train, g_train):
                m = mk().fit(Xt.iloc[tr][cols], y_train[tr])
                oof[va] = m.predict(Xt.iloc[va][cols])
            scores.append(rmse(y_train, oof))
        k_scores[k] = tuple(scores)
    avg = {k: np.mean(v) for k, v in k_scores.items()}
    best_avg = min(avg.values())
    best_k = min(k for k, s in avg.items() if s <= best_avg * 1.005)
    selected = list(ranking.index[:best_k])
    print("\nGroupKFold CV RMSE by feature count (Ridge | CatBoost | mean):")
    for k, (r, c) in k_scores.items():
        flag = "  <-- selected" if k == best_k else ""
        print(f"  top {k:>2}: {r:.3f} | {c:.3f} | {avg[k]:.3f}{flag}")
    print(f"\nSelected {len(selected)} features: {', '.join(selected)}")

    # ------------------------------------------------------------------
    section("4. HYPER-PARAMETER TUNING (GroupKFold 5 folds, scoring = RMSE)")
    spaces = {
        "Ridge": (Ridge(), {"model__alpha": list(np.logspace(0, 3.5, 12))}, 12, True),
        "CatBoost": (cb(bootstrap_type="Bernoulli"), {
            "model__iterations": [300, 500, 700],
            "model__depth": [2, 3, 4],
            "model__learning_rate": [0.02, 0.03, 0.05],
            "model__l2_leaf_reg": [3, 5, 10, 20],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__random_strength": [0.5, 1, 2]}, 24, True),
        "XGBoost": (XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0), {
            "model__n_estimators": [200, 400, 600],
            "model__max_depth": [2, 3],
            "model__learning_rate": [0.02, 0.03, 0.05],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
            "model__min_child_weight": [5, 10, 20],
            "model__reg_lambda": [5, 10, 20],
            "model__reg_alpha": [0, 0.5, 1]}, 24, True),
        "Random Forest": (RandomForestRegressor(random_state=SEED, n_jobs=-1), {
            "model__n_estimators": [150, 250],
            "model__max_depth": [8, None],
            "model__min_samples_leaf": [5, 10, 20],
            "model__max_features": [0.3, 0.5]}, 8, False),
    }
    best_params, estimators = {}, {}
    for name, (est, space, n_iter, scale) in spaces.items():
        t1 = time.time()
        pipe = make_pipeline(numeric_kept, selected, est, scale)
        search = RandomizedSearchCV(
            pipe, space, n_iter=min(n_iter, int(np.prod([len(v) for v in space.values()]))),
            cv=GroupKFold(5), scoring="neg_root_mean_squared_error",
            random_state=SEED, n_jobs=1, refit=False)
        search.fit(X_train, y_train, groups=g_train)
        params = {k.replace("model__", ""): (float(v) if isinstance(v, np.floating) else v)
                  for k, v in search.best_params_.items()}
        best_params[name] = params
        estimators[name] = (est.__class__, params, scale)
        shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in params.items()}
        print(f"{name:<14} CV RMSE {-search.best_score_:.3f}  ({time.time() - t1:.0f}s)  {shown}")

    def factory(name):
        cls, params, scale = estimators[name]
        base = spaces[name][0]
        model = base.__class__(**{**base.get_params(), **params})
        return lambda: make_pipeline(numeric_kept, selected, model, scale)

    # ------------------------------------------------------------------
    section("5. TAIL-AWARE TRAINING WEIGHT (reduces error for low/high students)")
    print("Rows are weighted 1 + alpha*|z| (z = standardised target) so extreme-score "
          "students count more.\nRule: pick the LARGEST alpha whose ensemble CV RMSE is "
          "within 1% of the best alpha.\n")
    blend_members = ["Ridge", "CatBoost", "XGBoost"]
    alpha_grid = [0.0, 0.25, 0.5, 0.75]
    alpha_oof, alpha_scores = {}, {}
    for a in alpha_grid:
        w = tail_weights(y_train, a)
        member_oof = np.column_stack([
            oof_predict(factory(m), X_train, y_train, g_train, w) for m in blend_members])
        pred = member_oof.mean(axis=1)
        alpha_oof[a] = member_oof
        alpha_scores[a] = (rmse(y_train, pred), level_report(y_train, pred))
    best_rmse_alpha = min(v[0] for v in alpha_scores.values())
    chosen_alpha = max(a for a, v in alpha_scores.items() if v[0] <= best_rmse_alpha * 1.01)
    print(f"{'alpha':>6} {'CV RMSE':>9} {'recall Low':>11} {'recall Mid':>11} "
          f"{'recall High':>12} {'macro-F1':>9}")
    for a, (r, lv) in alpha_scores.items():
        flag = "  <-- chosen" if a == chosen_alpha else ""
        print(f"{a:>6.2f} {r:>9.3f} {lv['recall_low']:>11.2f} {lv['recall_mid']:>11.2f} "
              f"{lv['recall_high']:>12.2f} {lv['macro_f1']:>9.3f}{flag}")

    w_train = tail_weights(y_train, chosen_alpha)
    member_oof = alpha_oof[chosen_alpha]

    # ------------------------------------------------------------------
    section("6. ENSEMBLE WEIGHTS (non-negative least squares on out-of-fold predictions)")
    raw_w, _ = nnls(member_oof, y_train)
    keep = raw_w / raw_w.sum() >= 0.01          # drop members with negligible weight
    active_members = [m for m, k in zip(blend_members, keep) if k]
    weights = raw_w[keep] / raw_w[keep].sum()
    for m, wt in zip(blend_members, raw_w / raw_w.sum()):
        note = "" if wt >= 0.01 else "  (dropped: negligible weight)"
        print(f"  {m:<10} weight = {wt:.3f}{note}")
    blend_oof = member_oof[:, keep] @ weights
    ens_label = "Ensemble (" + "+".join(active_members) + ")"

    # ------------------------------------------------------------------
    section("7. FINAL FIT & HELD-OUT EVALUATION (unseen students)")
    fitted, test_pred, oof_all = {}, {}, {}
    for idx, m in enumerate(blend_members):
        pipe = factory(m)()
        pipe.fit(X_train, y_train, model__sample_weight=w_train)
        fitted[m] = pipe
        test_pred[m] = pipe.predict(X_test)
        oof_all[m] = member_oof[:, idx]
    rf_factory = factory("Random Forest")
    rf = rf_factory()
    rf.fit(X_train, y_train, model__sample_weight=w_train)
    fitted["Random Forest"], test_pred["Random Forest"] = rf, rf.predict(X_test)
    oof_all["Random Forest"] = oof_predict(rf_factory, X_train, y_train, g_train, w_train)

    ens_model = VotingRegressor(
        [(m.lower(), estimators_to_plain(estimators, spaces, m)) for m in active_members],
        weights=list(weights))
    ens_pipe = Pipeline([("pre", build_preprocessor(numeric_kept, True)),
                         ("select", build_selector(selected)),
                         ("model", ens_model)])
    ens_pipe.fit(X_train, y_train, model__sample_weight=w_train)
    fitted["Ensemble"] = ens_pipe
    test_pred["Ensemble"] = np.clip(ens_pipe.predict(X_test), 0, 100)
    oof_all["Ensemble"] = blend_oof

    # Baseline = previously deployed configuration, same split.
    v1_train, v1_test = engineer_features_v1(train_df), engineer_features_v1(test_df)
    v1_numeric = [c for c in v1_train.columns if c != "subject"]
    base_pipe = make_pipeline(v1_numeric, BASELINE_FEATURES, cb(**BASELINE_PARAMS), scale=False)
    base_factory = lambda: make_pipeline(v1_numeric, BASELINE_FEATURES, cb(**BASELINE_PARAMS), scale=False)
    base_oof = oof_predict(base_factory, v1_train, y_train, g_train)
    base_pipe.fit(v1_train, y_train)
    base_test = base_pipe.predict(v1_test)

    rows = {"Previous model (CatBoost v1)": {"CV RMSE": rmse(y_train, base_oof),
                                              **full_metrics(y_test, base_test)}}
    order = ["CatBoost", "XGBoost", "Random Forest", "Ridge", "Ensemble"]
    for m in order:
        rows[m if m != "Ensemble" else ens_label] = {
            "CV RMSE": rmse(y_train, oof_all[m]), **full_metrics(y_test, test_pred[m])}
    table = pd.DataFrame(rows).T
    print(table[["CV RMSE", "MAE", "RMSE", "R2"]].round(4).to_string())
    print("\nLevel recognition on held-out students "
          "(recall of true Needs Improvement / Moderate / High):")
    print(table[["recall_low", "recall_mid", "recall_high", "macro_f1"]]
          .rename(columns={"recall_low": "NI recall", "recall_mid": "Mod recall",
                           "recall_high": "High recall", "macro_f1": "macro-F1"})
          .round(3).to_string())

    best_name = min(order, key=lambda m: rmse(y_train, oof_all[m]))
    best_pipe, best_pred = fitted[best_name], test_pred[best_name]
    label = ens_label if best_name == "Ensemble" else best_name
    print(f"\nBest model (lowest cross-validated RMSE on training students): {label}")
    print("CV RMSE for the ensemble uses weights fitted on the same out-of-fold "
          "predictions (3 parameters, negligible optimism).")

    # ------------------------------------------------------------------
    section("8. RELIABILITY CHECKS")
    # 8a. paired student-level bootstrap on held-out students
    students = np.unique(g_test)
    sidx = {s: np.where(g_test == s)[0] for s in students}
    se_new = np.array([np.sum((y_test[sidx[s]] - best_pred[sidx[s]]) ** 2) for s in students])
    se_old = np.array([np.sum((y_test[sidx[s]] - base_test[sidx[s]]) ** 2) for s in students])
    cnt = np.array([len(sidx[s]) for s in students])
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(2000):
        pick = rng.integers(0, len(students), len(students))
        diffs.append(np.sqrt(se_old[pick].sum() / cnt[pick].sum())
                     - np.sqrt(se_new[pick].sum() / cnt[pick].sum()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print("(a) Paired student-level bootstrap on held-out students (2000 resamples)")
    print(f"    RMSE improvement vs previous model: {np.mean(diffs):+.3f} points "
          f"(95% CI {lo:+.3f} to {hi:+.3f})")
    print(f"    Improvement > 0 in {np.mean(np.array(diffs) > 0) * 100:.0f}% of resamples")

    # 8b. repeated student-level CV on all 500 students, fixed hyper-parameters
    full_X, full_y, full_g = engineer_features(df), df[TARGET].values, df[GROUP].values
    full_v1 = engineer_features_v1(df)
    full_w = tail_weights(full_y, chosen_alpha)
    fold_new, fold_old = [], []
    for seed in (11, 12, 13):
        for trn, val in student_folds(full_g, 5, seed):
            preds = []
            for m in active_members:
                p = factory(m)()
                p.fit(full_X.iloc[trn], full_y[trn], model__sample_weight=full_w[trn])
                preds.append(p.predict(full_X.iloc[val]))
            blend_p = np.column_stack(preds) @ weights
            b = base_factory()
            b.fit(full_v1.iloc[trn], full_y[trn])
            fold_new.append((rmse(full_y[val], blend_p), r2_score(full_y[val], blend_p)))
            fold_old.append((rmse(full_y[val], b.predict(full_v1.iloc[val])),
                             r2_score(full_y[val], b.predict(full_v1.iloc[val]))))
    fn, fo = np.array(fold_new), np.array(fold_old)
    wins = int(np.sum(fn[:, 0] < fo[:, 0]))
    print("\n(b) Repeated student-level CV, 3 x 5 folds on all 500 students "
          "(fixed hyper-parameters)")
    print(f"    Ensemble : RMSE {fn[:, 0].mean():.3f} +/- {fn[:, 0].std():.3f} | "
          f"R2 {fn[:, 1].mean():.3f} +/- {fn[:, 1].std():.3f}")
    print(f"    Previous : RMSE {fo[:, 0].mean():.3f} +/- {fo[:, 0].std():.3f} | "
          f"R2 {fo[:, 1].mean():.3f} +/- {fo[:, 1].std():.3f}")
    print(f"    Ensemble beats previous model in {wins}/{len(fn)} folds")
    print("    (Hyper-parameters were tuned on the training split, so this is a "
          "stability check, not a fresh test.)")

    # 8c. calibration by predicted band
    print("\n(c) Calibration on held-out students (mean predicted vs mean actual)")
    bins = pd.cut(pd.Series(best_pred), [-1, 55, 62, 69, 76, 101],
                  labels=["<55", "55-62", "62-69", "69-76", ">76"])
    cal = (pd.DataFrame({"band": bins, "pred": best_pred, "actual": y_test})
           .groupby("band", observed=True).agg(rows=("pred", "size"),
                                               mean_pred=("pred", "mean"),
                                               mean_actual=("actual", "mean")))
    cal["gap"] = cal["mean_actual"] - cal["mean_pred"]
    print(cal.round(2).to_string())

    # 8d. empirical 80% prediction interval from out-of-fold residuals
    half_width = float(np.quantile(np.abs(y_train - oof_all[best_name]), 0.80))
    cover = float(np.mean(np.abs(y_test - best_pred) <= half_width))
    print(f"\n(d) 80% prediction interval from out-of-fold residuals: score +/- {half_width:.2f}")
    print(f"    Empirical coverage on held-out students: {cover * 100:.1f}% (target 80%)")

    section(f"9. DIAGNOSTICS FOR {label.upper()}")
    res = y_test - best_pred
    print(f"Mean residual (bias): {res.mean():+.3f} | residual SD: {res.std():.3f}")
    print(f"Within +/-5 points : {(np.abs(res) <= 5).mean() * 100:.1f}% of test rows")
    print(f"Within +/-10 points: {(np.abs(res) <= 10).mean() * 100:.1f}% of test rows")
    old_res = y_test - base_test
    band = pd.cut(pd.Series(y_test), [-0.1, 59.99, 79.99, 100], labels=LEVEL_NAMES)
    cmp = pd.DataFrame({"band": band, "new": np.abs(res), "old": np.abs(old_res)}) \
        .groupby("band", observed=True).agg(rows=("new", "size"),
                                           MAE_previous=("old", "mean"),
                                           MAE_new=("new", "mean"))
    print("\nMAE by TRUE skill level (previous vs new):")
    print(cmp.round(3).to_string())
    print("Note: error by true level is naturally higher at the extremes "
          "(regression toward the mean).")

    # ------------------------------------------------------------------
    metrics = {"CV RMSE": float(rmse(y_train, oof_all[best_name])),
               "MAE": float(mean_absolute_error(y_test, best_pred)),
               "RMSE": float(rmse(y_test, best_pred)),
               "R2": float(r2_score(y_test, best_pred))}
    bundle = {
        "pipeline": best_pipe,
        "best_model_name": label,
        "raw_input_columns": RAW_INPUT_COLUMNS,
        "selected_features": selected,
        "metrics": metrics,
        "target_range": (0.0, 100.0),
        "training_note": "Trained on SYNTHETIC data only.",
        "feature_version": 2,
        "tail_weight_alpha": chosen_alpha,
        "ensemble_weights": dict(zip(active_members, [float(x) for x in weights])),
        "prediction_interval_80_halfwidth": half_width,
    }
    joblib.dump(bundle, MODEL_PATH)
    reloaded = np.clip(joblib.load(MODEL_PATH)["pipeline"].predict(X_test), 0, 100)
    assert np.allclose(reloaded, np.clip(best_pred, 0, 100)), "Reloaded model mismatch"
    print(f"\nSaved best model ({label}) -> {MODEL_PATH}")
    print("Reload check: predictions identical.")

    section("10. SYNTHETIC-DATA LIMITATIONS (read before real deployment)")
    for line in [
        "Every row is simulated; relationships between confidence, accuracy and "
        "study habits are assumptions of the generator, not observed behaviour.",
        "The target is a simulated instrument score. Real labels (validated "
        "metacognitive-awareness questionnaires, teacher ratings) are needed.",
        "Gains reported here show better recovery of the generator's structure; "
        "they do not guarantee the same accuracy on real students.",
        "A single session reveals only part of a stable trait, so error at the "
        "extremes is expected; use the score with its interval, not as a verdict.",
        "Before deployment: retrain on real, consented data, re-validate with "
        "student-level splits, audit subgroup errors, and keep a human in the loop.",
    ]:
        print(f"- {line}")
    print(f"\nTotal runtime: {time.time() - t0:.0f}s")


def estimators_to_plain(estimators, spaces, name):
    """Un-fitted estimator with the tuned parameters, for the voting ensemble."""
    base = spaces[name][0]
    _, params, _ = estimators[name]
    return base.__class__(**{**base.get_params(), **params})


if __name__ == "__main__":
    main()
