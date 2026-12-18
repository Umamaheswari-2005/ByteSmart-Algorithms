#!/usr/bin/env python3
"""
Curriculum Effectiveness - causal ML training (v3).

    python model/curriculum-effectiveness-train.py            # train, select, print report, save the .pkl
    python model/curriculum-effectiveness-train.py --fast     # 5 candidate learners instead of 9

Question answered: how many post-assessment points does COMPLETING the focal learning asset add for a student,
after removing the fact that stronger / more engaged students are the ones who finish it?  This is an
observational causal-inference problem (binary treatment, continuous outcome), so a plain regressor of
score on "completed" would just learn the selection bias.

Pipeline (everything is printed; nothing except the model .pkl is written):
  1. Leakage-safe frame: features are pre-assignment only; post-assignment columns are refused.
  2. Nuisance learners (outcome regression, propensity) picked by CV and CROSS-FITTED (5 folds).
  3. Nine CATE learners compared by out-of-fold R-loss (needs no ground truth).
  4. Final model = average of all learners statistically tied with the best (model-confidence-set ensemble), then
     recalibrated with the best-linear-predictor slope so over-dispersed (noisy) individual effects are shrunk.
  5. AIPW ATE/ATT with influence-function CIs, subgroup effects, balance / overlap / placebo / robustness value.
  6. The saved .pkl holds ONLY plain numpy / scikit-learn objects (no custom classes), plus the propensity model and
     training feature ranges so the API can flag low-overlap / out-of-range students at prediction time.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_PATH = ROOT / "data" / "curriculum-effectiveness-dataset.csv"
MODEL_PATH = HERE / "curriculum-effectiveness-model.pkl"

SEED = 42
N_FOLDS = 5
PROPENSITY_CLIP = 0.025
MIN_PRACTICAL_EFFECT = 2.0          # points; below this "real but small"
MODEL_VERSION = "3.0"

TREATMENT_COL = "completed_focal_asset"
OUTCOME_COL = "post_assessment_score"

# Raw, pre-assignment columns a caller must supply (all measurable in the LMS / SIS at assignment time).
RAW_INPUT_COLUMNS = [
    "age", "education_level", "academic_year", "days_since_enrollment",
    "previous_academic_score", "previous_subject_score", "prior_attempts", "baseline_score",
    "previous_login_count", "previous_active_days", "previous_total_clicks",
    "previous_asset_access_count", "previous_asset_completion_count", "average_session_duration",
]
FEATURES = [
    "age", "is_university", "academic_year_num", "days_since_enrollment",
    "previous_academic_score", "previous_subject_score", "prior_attempts", "baseline_score",
    "previous_login_count", "previous_active_days", "previous_total_clicks",
    "previous_asset_access_count", "previous_asset_completion_count", "average_session_duration",
    "sessions_per_active_day", "clicks_per_session", "prior_completion_ratio",
]
# Anything observed AFTER the asset was assigned (or the outcome itself) is leakage.
FORBIDDEN_FEATURES = {
    TREATMENT_COL, OUTCOME_COL, "focal_asset_accessed", "focal_asset_progress_pct",
    "focal_asset_completion_day", "true_effect_points", "true_individual_treatment_effect",
}


# ------------------------------------------------------------------ features (shared with app.py)
def safe_ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    return np.divide(num, den, out=np.zeros(np.broadcast(num, den).shape), where=den > 0)


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw pre-assignment columns -> model features. Identical code for training and serving."""
    missing = [c for c in RAW_INPUT_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    f = pd.DataFrame(index=raw.index)
    f["age"] = raw["age"].astype(float)
    f["is_university"] = (raw["education_level"].astype(str) == "University").astype(float)
    f["academic_year_num"] = raw["academic_year"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    for c in ["days_since_enrollment", "previous_academic_score", "previous_subject_score", "prior_attempts",
              "baseline_score", "previous_login_count", "previous_active_days", "previous_total_clicks",
              "previous_asset_access_count", "previous_asset_completion_count", "average_session_duration"]:
        f[c] = raw[c].astype(float)
    f["sessions_per_active_day"] = safe_ratio(f["previous_login_count"], f["previous_active_days"])
    f["clicks_per_session"] = safe_ratio(f["previous_total_clicks"], f["previous_login_count"])
    f["prior_completion_ratio"] = safe_ratio(f["previous_asset_completion_count"], f["previous_asset_access_count"])
    return f[FEATURES]


def assert_no_leakage(feature_names):
    bad = set(feature_names) & FORBIDDEN_FEATURES
    if bad:
        raise ValueError(f"Leakage: post-assignment / outcome columns used as features: {sorted(bad)}")


def load_frame(path=DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run data/curriculum-effectiveness-synthetic-dataset-generator.py first.")
    return frame_from_dataframe(pd.read_csv(path))


def frame_from_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    need = RAW_INPUT_COLUMNS + [TREATMENT_COL, OUTCOME_COL]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"Dataset is missing columns: {miss}")
    if df[need].isna().any().any():
        raise ValueError("Missing values in required columns")
    X = engineer_features(df)
    assert_no_leakage(X.columns)
    frame = pd.concat([X, df[[TREATMENT_COL, OUTCOME_COL]]], axis=1)
    frame["education_level"] = df["education_level"].values
    return frame


def split_xty(frame):
    return (frame[FEATURES].to_numpy(float), frame[TREATMENT_COL].to_numpy(int),
            frame[OUTCOME_COL].to_numpy(float))


# ------------------------------------------------------------------ nuisance learners (pure scikit-learn)
def _ridge_linear():
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def _ridge_poly2():
    return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                         RidgeCV(alphas=np.logspace(0, 4, 9)))


def _gbm_reg():
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=40,
                                         l2_regularization=1.0, random_state=0)


def _logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def _logit_poly2():
    return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                         LogisticRegression(C=0.02, max_iter=3000))


def _gbm_clf():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=50,
                                          l2_regularization=1.0, random_state=0)


OUTCOME_CANDIDATES = {"ridge_linear": _ridge_linear, "ridge_poly2": _ridge_poly2, "gbm": _gbm_reg}
PROPENSITY_CANDIDATES = {"logit": _logit, "logit_poly2": _logit_poly2, "gbm": _gbm_clf}


class Spec:
    def __init__(self, outcome="ridge_poly2", propensity="logit", seed=SEED, clip=PROPENSITY_CLIP):
        self.outcome_name, self.propensity_name, self.seed, self.clip = outcome, propensity, seed, clip

    def make_outcome(self):
        return OUTCOME_CANDIDATES[self.outcome_name]()

    def make_propensity(self):
        return PROPENSITY_CANDIDATES[self.propensity_name]()


def cross_fit_nuisances(X, T, Y, spec, seed=None, n_splits=N_FOLDS):
    """Out-of-fold mu0(x), mu1(x), m(x)=E[Y|x], e(x)=P(T=1|x): no row is predicted by a model that saw it."""
    seed = spec.seed if seed is None else seed
    n = len(Y)
    mu0, mu1, m, e = (np.zeros(n) for _ in range(4))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, T):
        Xtr, Ttr, Ytr = X[tr], T[tr], Y[tr]
        mu1[te] = spec.make_outcome().fit(Xtr[Ttr == 1], Ytr[Ttr == 1]).predict(X[te])
        mu0[te] = spec.make_outcome().fit(Xtr[Ttr == 0], Ytr[Ttr == 0]).predict(X[te])
        m[te] = spec.make_outcome().fit(Xtr, Ytr).predict(X[te])
        e[te] = spec.make_propensity().fit(Xtr, Ttr).predict_proba(X[te])[:, 1]
    return {"mu0": mu0, "mu1": mu1, "m": m, "e": np.clip(e, spec.clip, 1 - spec.clip)}


def select_nuisance(X, T, Y, n_splits=N_FOLDS, seed=SEED):
    """Choose the outcome / propensity learner by cross-validated loss (no effect labels needed)."""
    folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=seed + 100).split(X, T))
    rows = []
    for name, make in OUTCOME_CANDIDATES.items():
        sse = 0.0
        for tr, te in folds:
            for arm in (0, 1):
                a, b = tr[T[tr] == arm], te[T[te] == arm]
                sse += float(((Y[b] - make().fit(X[a], Y[a]).predict(X[b])) ** 2).sum())
        rows.append(("outcome", name, sse / len(Y), "within-arm MSE"))
    for name, make in PROPENSITY_CANDIDATES.items():
        ll = 0.0
        for tr, te in folds:
            p = np.clip(make().fit(X[tr], T[tr]).predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6)
            ll += float(-(T[te] * np.log(p) + (1 - T[te]) * np.log(1 - p)).sum())
        rows.append(("propensity", name, ll / len(Y), "log-loss"))
    tbl = pd.DataFrame(rows, columns=["role", "learner", "cv_loss", "metric"])
    best = lambda r: tbl[tbl.role == r].sort_values("cv_loss").iloc[0].learner
    return Spec(best("outcome"), best("propensity"), seed), tbl


# ------------------------------------------------------------------ CATE learners (each exports plain objects)
def dr_scores(T, Y, nu):
    """AIPW pseudo-outcome: psi = mu1 - mu0 + T (Y - mu1)/e - (1-T)(Y - mu0)/(1-e);  E[psi|X] = tau(X)."""
    mu0, mu1, e = nu["mu0"], nu["mu1"], nu["e"]
    return mu1 - mu0 + T * (Y - mu1) / e - (1 - T) * (Y - mu0) / (1 - e)


def _final_poly():
    return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                         RidgeCV(alphas=np.logspace(0, 5, 11)))


def _final_gbm():
    return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.04, max_depth=2, min_samples_leaf=120,
                                         l2_regularization=5.0, random_state=0)


def _fit_final(kind, X, y, w=None):
    if kind == "linear":
        m = _final_poly()
        return m.fit(X, y) if w is None else m.fit(X, y, ridgecv__sample_weight=w)
    m = _final_gbm()
    return m.fit(X, y) if w is None else m.fit(X, y, sample_weight=w)


class DMLConstant:
    name = "DML-Constant"                     # Robinson partially-linear model: one constant effect

    def fit(self, X, T, Y, spec, nu):
        rt, ry = T - nu["e"], Y - nu["m"]
        self.tau_ = float((rt * ry).sum() / (rt ** 2).sum())
        return self

    def predict(self, X):
        return np.full(len(X), self.tau_)

    def export(self):
        return ("const", self.tau_)


class OLSInteraction:
    name = "OLS-Interaction"                  # Lin (2013): treatment x covariate interactions

    def fit(self, X, T, Y, spec=None, nu=None):
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        D = np.column_stack([np.ones(len(Y)), T, Z, T[:, None] * Z])
        coef = np.linalg.solve(D.T @ D + 1e-6 * np.eye(D.shape[1]), D.T @ Y)
        self.tau0_, self.tau_x_ = float(coef[1]), coef[2 + Z.shape[1]:]
        return self

    def predict(self, X):
        return self.tau0_ + ((X - self.mu_) / self.sd_) @ self.tau_x_

    def export(self):
        return ("ols", self.mu_, self.sd_, self.tau0_, self.tau_x_)


class SLearner:
    name = "S-Learner"

    def fit(self, X, T, Y, spec, nu):
        self.m_ = spec.make_outcome().fit(np.column_stack([X, T]), Y)
        return self

    def predict(self, X):
        return (self.m_.predict(np.column_stack([X, np.ones(len(X))]))
                - self.m_.predict(np.column_stack([X, np.zeros(len(X))])))

    def export(self):
        return ("s", self.m_)


class TLearner:
    name = "T-Learner"

    def fit(self, X, T, Y, spec, nu):
        self.m1_ = spec.make_outcome().fit(X[T == 1], Y[T == 1])
        self.m0_ = spec.make_outcome().fit(X[T == 0], Y[T == 0])
        return self

    def predict(self, X):
        return self.m1_.predict(X) - self.m0_.predict(X)

    def export(self):
        return ("t", self.m1_, self.m0_)


class XLearner:
    name = "X-Learner"                        # Kunzel et al.: impute effects from the opposite arm, blend by propensity

    def fit(self, X, T, Y, spec, nu):
        m1 = spec.make_outcome().fit(X[T == 1], Y[T == 1])
        m0 = spec.make_outcome().fit(X[T == 0], Y[T == 0])
        self.t1_ = spec.make_outcome().fit(X[T == 1], Y[T == 1] - m0.predict(X[T == 1]))
        self.t0_ = spec.make_outcome().fit(X[T == 0], m1.predict(X[T == 0]) - Y[T == 0])
        self.g_, self.clip_ = spec.make_propensity().fit(X, T), spec.clip
        return self

    def predict(self, X):
        g = np.clip(self.g_.predict_proba(X)[:, 1], self.clip_, 1 - self.clip_)
        return g * self.t0_.predict(X) + (1 - g) * self.t1_.predict(X)

    def export(self):
        return ("x", self.g_, self.clip_, self.t1_, self.t0_)


class DRLearner:
    def __init__(self, final):
        self.final = final
        self.name = f"DR-Learner ({'poly-ridge' if final == 'linear' else 'GBM'})"   # Kennedy (2020)

    def fit(self, X, T, Y, spec, nu):
        self.m_ = _fit_final(self.final, X, dr_scores(T, Y, nu))
        return self

    def predict(self, X):
        return self.m_.predict(X)

    def export(self):
        return ("reg", self.m_)


class RLearner:
    def __init__(self, final):
        self.final = final
        self.name = f"R-Learner ({'poly-ridge' if final == 'linear' else 'GBM'})"    # Nie & Wager (2021)

    def fit(self, X, T, Y, spec, nu):
        rt, ry = T - nu["e"], Y - nu["m"]
        self.m_ = _fit_final(self.final, X, ry / rt, rt ** 2)           # weighted regression of (Y-m)/(T-e)
        return self

    def predict(self, X):
        return self.m_.predict(X)

    def export(self):
        return ("reg", self.m_)


def candidate_estimators(kind="all"):
    full = {"DML-Constant": DMLConstant, "OLS-Interaction": OLSInteraction, "S-Learner": SLearner,
            "T-Learner": TLearner, "X-Learner": XLearner,
            "DR-Learner (poly-ridge)": lambda: DRLearner("linear"), "DR-Learner (GBM)": lambda: DRLearner("gbm"),
            "R-Learner (poly-ridge)": lambda: RLearner("linear"), "R-Learner (GBM)": lambda: RLearner("gbm")}
    if kind == "all":
        return full
    return {k: full[k] for k in ["DML-Constant", "OLS-Interaction", "T-Learner",
                                 "DR-Learner (poly-ridge)", "R-Learner (poly-ridge)"]}


def predict_exported(spec, X):
    """Predict with an exported member (plain numpy / sklearn objects only)."""
    kind = spec[0]
    if kind == "const":
        return np.full(len(X), spec[1])
    if kind == "ols":
        _, mu, sd, tau0, tau_x = spec
        return tau0 + ((X - mu) / sd) @ tau_x
    if kind == "reg":
        return spec[1].predict(X)
    if kind == "s":
        return (spec[1].predict(np.column_stack([X, np.ones(len(X))]))
                - spec[1].predict(np.column_stack([X, np.zeros(len(X))])))
    if kind == "t":
        return spec[1].predict(X) - spec[2].predict(X)
    if kind == "x":
        _, g, clip, t1, t0 = spec
        p = np.clip(g.predict_proba(X)[:, 1], clip, 1 - clip)
        return p * t0.predict(X) + (1 - p) * t1.predict(X)
    raise ValueError(f"unknown member kind {kind}")


# ------------------------------------------------------------------ ground-truth-free model selection
def _blp(psi, tau):
    """Best-linear-predictor calibration: regress psi on tau_hat; slope ~ 1 = well calibrated."""
    if np.std(tau) < 1e-9:
        return np.nan, np.nan
    D = np.column_stack([np.ones(len(psi)), tau])
    inv = np.linalg.inv(D.T @ D)
    beta = inv @ D.T @ psi
    r = psi - D @ beta
    V = inv @ ((D * r[:, None] ** 2).T @ D) @ inv
    return float(beta[1]), float(np.sqrt(V[1, 1]))


def calibrate_cate(psi, tau_oof):
    """Best-linear-predictor recalibration: psi = a + b * tau_oof.  b < 1 means the learners over-state heterogeneity
    (noise), so predictions are shrunk toward the doubly-robust mean; a re-centres them on the AIPW ATE.
    b is clipped to [0, 1] (never amplify).  Fitted on OUT-OF-FOLD predictions, so it is honest."""
    slope, se = _blp(psi, tau_oof)
    b = float(np.clip(slope if np.isfinite(slope) else 0.0, 0.0, 1.0))
    a = float(psi.mean() - b * tau_oof.mean())
    return {"intercept": a, "slope": b, "raw_slope": float(slope), "raw_slope_se": float(se)}


def cross_validated_cate(X, T, Y, spec, kind="all", seed=0, verbose=True):
    facs, n = candidate_estimators(kind), len(Y)
    oof = {k: np.zeros(n) for k in facs}
    for k, (tr, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed + 7).split(X, T)):
        nu = cross_fit_nuisances(X[tr], T[tr], Y[tr], spec, seed=seed + 11 + k)
        for name, make in facs.items():
            oof[name][te] = make().fit(X[tr], T[tr], Y[tr], spec, nu).predict(X[te])
        if verbose:
            print(f"    CV fold {k + 1}/{N_FOLDS} done", flush=True)
    glob = cross_fit_nuisances(X, T, Y, spec, seed=seed + 999)          # independent scoring nuisances
    psi, rt, ry = dr_scores(T, Y, glob), T - glob["e"], Y - glob["m"]
    const_loss = ((ry - rt * oof["DML-Constant"]) ** 2).mean()
    rows = []
    for name, tau in oof.items():
        r_rows = (ry - rt * tau) ** 2                               # R-loss (Nie & Wager)
        slope, slope_se = _blp(psi, tau)
        q = np.quantile(tau, [1 / 3, 2 / 3]) if np.std(tau) > 1e-9 else [np.inf, -np.inf]
        top, bot = psi[tau >= q[1]], psi[tau <= q[0]]
        rows.append({"model": name, "r_loss": r_rows.mean(),
                     "gain_vs_const_%": 100 * (1 - r_rows.mean() / const_loss),
                     "dr_loss": float(((psi - tau) ** 2).mean()), "blp_slope": slope, "blp_se": slope_se,
                     "top_minus_bottom_tercile": (top.mean() - bot.mean()) if len(top) and len(bot) else np.nan})
    tbl = pd.DataFrame(rows).sort_values("r_loss").reset_index(drop=True)
    best_rows = (ry - rt * oof[tbl.model.iloc[0]]) ** 2
    tbl["r_loss_diff"] = tbl.r_loss - tbl.r_loss.iloc[0]
    tbl["diff_se"] = [((ry - rt * oof[m]) ** 2 - best_rows).std(ddof=1) / np.sqrt(n) for m in tbl.model]
    return tbl, oof, glob


def equivalence_set(tbl, z=2.0):
    """Learners within z paired SEs of the best R-loss are statistically tied -> average them (variance cut, no bias)."""
    ok = tbl[tbl.r_loss_diff <= z * tbl.diff_se.clip(lower=1e-12)]
    return list(ok.model) or [tbl.model.iloc[0]]


# ------------------------------------------------------------------ effect estimation + diagnostics
def _row(method, est, se):
    z = stats.norm.ppf(0.975)
    return {"method": method, "estimate": est, "se": se, "ci_low": est - z * se, "ci_high": est + z * se}


def naive_ate(T, Y):
    y1, y0 = Y[T == 1], Y[T == 0]
    return _row("Naive difference-in-means", y1.mean() - y0.mean(),
                np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))


def ols_adjusted(X, T, Y):
    n = len(Y)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    D = np.column_stack([np.ones(n), T, Z])
    inv = np.linalg.inv(D.T @ D)
    beta = inv @ D.T @ Y
    res = Y - D @ beta
    V = inv @ ((D * res[:, None] ** 2).T @ D) @ inv * n / (n - D.shape[1])
    t_classic = float(beta[1] / np.sqrt(res @ res / (n - D.shape[1]) * inv[1, 1]))
    return _row("OLS regression adjustment (HC1)", float(beta[1]), float(np.sqrt(V[1, 1]))), t_classic, n - D.shape[1]


def ipw_ate(T, Y, e):
    w1, w0 = T / e, (1 - T) / (1 - e)
    mu1, mu0 = (w1 * Y).sum() / w1.sum(), (w0 * Y).sum() / w0.sum()
    psi = (w1 * (Y - mu1) - w0 * (Y - mu0)) / ((w1.sum() + w0.sum()) / (2 * len(Y)))
    return _row("IPW (Hajek)", mu1 - mu0, float(psi.std(ddof=1) / np.sqrt(len(Y))))


def aipw_ate(T, Y, nu):
    psi = dr_scores(T, Y, nu)
    return _row("AIPW / doubly robust (cross-fit)", float(psi.mean()), float(psi.std(ddof=1) / np.sqrt(len(Y)))), psi


def aipw_att(T, Y, nu):
    mu0, e = nu["mu0"], nu["e"]
    p, w = T.mean(), e / (1 - e)
    att = (T * (Y - mu0) - (1 - T) * w * (Y - mu0)).sum() / T.sum()
    ifn = (T * (Y - mu0 - att) - (1 - T) * w * (Y - mu0)) / p
    return _row("AIPW ATT (cross-fit)", float(att), float(ifn.std(ddof=1) / np.sqrt(len(Y))))


def group_effects(psi, labels, name):
    rows = []
    for g in pd.unique(labels):
        v = psi[labels == g]
        se = v.std(ddof=1) / np.sqrt(len(v))
        rows.append({"dimension": name, "group": str(g), "n": len(v), "effect": v.mean(),
                     "ci_low": v.mean() - 1.96 * se, "ci_high": v.mean() + 1.96 * se})
    return pd.DataFrame(rows)


def robustness_value(t, df, alpha=0.05):
    """Cinelli & Hazlett (2020): share of residual variance a hidden confounder needs in BOTH T and Y to null the effect."""
    f = abs(t) / np.sqrt(df)
    rv = 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
    fa = f - stats.t.ppf(1 - alpha / 2, df - 1) / np.sqrt(df - 1)
    rva = 0.5 * (np.sqrt(fa ** 4 + 4 * fa ** 2) - fa ** 2) if fa > 0 else 0.0
    return {"rv_estimate_to_zero": float(rv), "rv_ci_includes_zero": float(rva)}


def verdict(ate, lo, hi, min_practical=MIN_PRACTICAL_EFFECT):
    if hi < 0:
        return "HARMFUL: completing the asset lowers post-assessment scores"
    if lo <= 0 <= hi:
        return "NO DETECTABLE EFFECT: confidence interval includes zero"
    if lo >= min_practical:
        return f"EFFECTIVE: significant and >= {min_practical:g} points even at the CI lower bound"
    return f"POSITIVE BUT MODEST: significant, CI lower bound below the {min_practical:g}-point practical threshold"


def smd(X, T, w=None):
    w = np.ones(len(T)) if w is None else w
    out = []
    for j in range(X.shape[1]):
        x = X[:, j]
        m1, m0 = np.average(x[T == 1], weights=w[T == 1]), np.average(x[T == 0], weights=w[T == 0])
        out.append((m1 - m0) / (np.sqrt((x[T == 1].var() + x[T == 0].var()) / 2) + 1e-12))
    return np.array(out)


def balance_table(X, T, e):
    w = np.where(T == 1, 1 / e, 1 / (1 - e))
    tbl = pd.DataFrame({"feature": FEATURES, "smd_raw": smd(X, T), "smd_weighted": smd(X, T, w)})
    return tbl.reindex(tbl.smd_raw.abs().sort_values(ascending=False).index)


def overlap_summary(T, e):
    ess = lambda w: float(w.sum() ** 2 / (w ** 2).sum())
    return {"propensity_min": float(e.min()), "propensity_p01": float(np.quantile(e, .01)),
            "propensity_median": float(np.median(e)), "propensity_p99": float(np.quantile(e, .99)),
            "propensity_max": float(e.max()), "share_outside_0.05_0.95": float(((e < .05) | (e > .95)).mean()),
            "ess_treated": ess(1 / e[T == 1]), "ess_control": ess(1 / (1 - e[T == 0]))}


def placebo_test(frame, spec, outcome="previous_academic_score"):
    """Negative-control outcome: a pre-assignment variable cannot be changed by completion -> effect should be ~0."""
    cols = [c for c in FEATURES if c != outcome]
    X, T, Y = frame[cols].to_numpy(float), frame[TREATMENT_COL].to_numpy(int), frame[outcome].to_numpy(float)
    row, _ = aipw_ate(T, Y, cross_fit_nuisances(X, T, Y, spec))
    p = 2 * (1 - stats.norm.cdf(abs(row["estimate"] / row["se"])))
    return {"outcome": outcome, "estimate": row["estimate"], "se": row["se"], "p_value": float(p), "passes_at_0.01": bool(p > 0.01)}


# ------------------------------------------------------------------ pipeline
def run_analysis(frame, kind="all", seed=SEED, verbose=True):
    """Full workflow on an analysis frame. Returns a dict with everything (used by training and by the tests)."""
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    X, T, Y = split_xty(frame)
    log(f"[1/6] Frame: n={len(Y):,}  completed={T.sum():,} ({T.mean():.1%})  features={X.shape[1]}")

    spec, nuis_tbl = select_nuisance(X, T, Y, seed=seed)
    log(f"[2/6] Nuisance learners by CV: outcome={spec.outcome_name}, propensity={spec.propensity_name}")

    log("[3/6] Cross-validated CATE learner comparison (out-of-fold R-loss)")
    comp, oof, glob = cross_validated_cate(X, T, Y, spec, kind=kind, seed=seed, verbose=verbose)
    members = equivalence_set(comp)
    oof_raw = np.mean([oof[m] for m in members], axis=0)
    cal = calibrate_cate(dr_scores(T, Y, glob), oof_raw)
    oof_sel = cal["intercept"] + cal["slope"] * oof_raw

    e = glob["e"]
    bal, ovl, plc = balance_table(X, T, e), overlap_summary(T, e), placebo_test(frame, spec)
    ols_row, t_cls, dof = ols_adjusted(X, T, Y)
    aipw_row, psi = aipw_ate(T, Y, glob)
    att_row = aipw_att(T, Y, glob)
    ate_tbl = pd.DataFrame([naive_ate(T, Y), ols_row, ipw_ate(T, Y, e), aipw_row, att_row])

    terc = pd.qcut(frame["baseline_score"], 3, labels=["low", "medium", "high"]).astype(str).to_numpy()
    groups = pd.concat([
        group_effects(psi, terc, "baseline_tercile"),
        group_effects(psi, frame["education_level"].to_numpy(), "education_level"),
        group_effects(psi, np.where(frame["prior_attempts"] >= 1, "1+ prior attempts", "0 prior attempts"), "prior_attempts"),
    ], ignore_index=True)

    log(f"[6/6] Refit {len(members)} tied learner(s) on all data: {members}")
    facs = candidate_estimators("all")
    fitted = [facs[m]().fit(X, T, Y, spec, glob) for m in members]
    tau_full = cal["intercept"] + cal["slope"] * np.mean([f.predict(X) for f in fitted], axis=0)
    return {"calibration": cal, "oof_raw": oof_raw, "frame": frame, "X": X, "T": T, "Y": Y, "spec": spec, "nuisance_table": nuis_tbl, "comparison": comp,
            "oof": oof, "oof_selected": oof_sel, "members": members, "fitted": fitted, "nuisances": glob,
            "balance": bal, "overlap": ovl, "placebo": plc, "ate_table": ate_tbl, "aipw": aipw_row, "att": att_row,
            "psi": psi, "groups": groups, "robustness": robustness_value(t_cls, dof), "tau_full": tau_full}


def package_model(res, seed=SEED):
    """Everything the API needs, as plain numpy / scikit-learn / python objects."""
    X, T, Y, frame = res["X"], res["T"], res["Y"], res["frame"]
    aipw, att = res["aipw"], res["att"]
    prop = res["spec"].make_propensity().fit(X, T)              # for the overlap flag at serving time
    tau = res["tau_full"]
    gain = float((frame.loc[T == 0, OUTCOME_COL] - frame.loc[T == 0, "baseline_score"]).mean())
    summary = {
        "asset": "focal learning asset (completion within 14 days of assignment)",
        "n_students": int(len(Y)), "n_completed": int(T.sum()), "selected_members": res["members"],
        "nuisance_learners": {"outcome": res["spec"].outcome_name, "propensity": res["spec"].propensity_name},
        "ate_points": aipw["estimate"], "ate_ci95": [aipw["ci_low"], aipw["ci_high"]],
        "att_points": att["estimate"], "att_ci95": [att["ci_low"], att["ci_high"]],
        "naive_difference_points": float(naive_ate(T, Y)["estimate"]),
        "selection_bias_removed_points": float(naive_ate(T, Y)["estimate"] - aipw["estimate"]),
        "natural_gain_of_non_completers_points": gain,
        "verdict": verdict(aipw["estimate"], aipw["ci_low"], aipw["ci_high"]),
        "robustness_value": res["robustness"], "placebo": res["placebo"], "overlap": res["overlap"],
        "cate_distribution_in_sample": {"mean": float(tau.mean()), "sd": float(tau.std()),
                                        "p05": float(np.quantile(tau, .05)), "p95": float(np.quantile(tau, .95))},
        "data_source": "SYNTHETIC (see data/ generator) - not validated on real student data",
    }
    return {
        "version": MODEL_VERSION, "features": FEATURES, "raw_input_columns": RAW_INPUT_COLUMNS,
        "members": [f.export() for f in res["fitted"]], "member_names": res["members"],
        "calibration": res["calibration"],
        "tau_terciles": [float(q) for q in np.quantile(tau, [1 / 3, 2 / 3])],
        "propensity_model": prop, "propensity_clip": PROPENSITY_CLIP,
        "feature_bounds": {f: (float(np.quantile(X[:, j], .005)), float(np.quantile(X[:, j], .995)))
                           for j, f in enumerate(FEATURES)},
        "summary": summary,
        "library_versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                             "scikit-learn": sklearn.__version__, "scipy": scipy.__version__},
        "seed": seed,
    }


def predict_effect(pkg, raw: pd.DataFrame) -> pd.DataFrame:
    """Expected gain (post-assessment points) if each student completes the asset, plus serving-time safety flags."""
    F = engineer_features(raw)
    X = F[pkg["features"]].to_numpy(float)
    lo_b = np.array([pkg["feature_bounds"][f][0] for f in pkg["features"]])
    hi_b = np.array([pkg["feature_bounds"][f][1] for f in pkg["features"]])
    Xc = np.clip(X, lo_b, hi_b)          # polynomial / linear learners explode outside the training range
    cal = pkg["calibration"]
    tau = cal["intercept"] + cal["slope"] * np.mean([predict_exported(m, Xc) for m in pkg["members"]], axis=0)
    lo, hi = pkg["tau_terciles"]
    seg = np.where(tau >= hi, "High benefit", np.where(tau <= lo, "Low benefit", "Medium benefit"))
    p = np.clip(pkg["propensity_model"].predict_proba(Xc)[:, 1], 1e-6, 1 - 1e-6)
    ovl = np.where((p < 0.05) | (p > 0.95), "low_overlap", "adequate")
    out_rng = [[f for f, v in zip(pkg["features"], row)
                if not (pkg["feature_bounds"][f][0] <= v <= pkg["feature_bounds"][f][1])] for row in X]
    return pd.DataFrame({"predicted_effect_points": tau, "benefit_segment": seg,
                         "estimated_completion_probability": p, "overlap_status": ovl,
                         "out_of_range_features": out_rng}, index=raw.index)


def load_model(path=MODEL_PATH):
    return joblib.load(path)


# ------------------------------------------------------------------ report (terminal only)
def print_report(res, pkg, runtime):
    pd.set_option("display.width", 200, "display.max_columns", 30)
    s = pkg["summary"]
    print("\n" + "=" * 78 + "\nMODEL COMPARISON (out-of-fold; lower R-loss = better)\n" + "=" * 78)
    print(res["comparison"][["model", "r_loss", "gain_vs_const_%", "blp_slope", "top_minus_bottom_tercile", "r_loss_diff", "diff_se"]]
          .round(4).to_string(index=False))
    cal = res["calibration"]
    print(f"\nSelected (statistically tied with best): {res['members']}")
    print(f"Calibration: raw ensemble slope {cal['raw_slope']:.2f} (se {cal['raw_slope_se']:.2f}; 1.0 = perfectly calibrated) "
          f"-> predictions shrunk by {cal['slope']:.2f} and re-centred on the AIPW mean (intercept {cal['intercept']:.2f})")
    print("\n" + "=" * 78 + "\nAVERAGE EFFECT ESTIMATES (points on the 0-100 scale)\n" + "=" * 78)
    print(res["ate_table"].round(3).to_string(index=False))
    print(f"\nSelection bias removed: {s['selection_bias_removed_points']:.2f} points "
          f"(naive {s['naive_difference_points']:.2f} -> adjusted {s['ate_points']:.2f})")
    print("\nSUBGROUP EFFECTS (model-free AIPW)\n" + res["groups"].round(2).to_string(index=False))
    print("\n" + "=" * 78 + "\nIDENTIFICATION DIAGNOSTICS\n" + "=" * 78)
    b = res["balance"]
    print(f"Covariate balance: max |SMD| raw {b.smd_raw.abs().max():.2f} -> weighted {b.smd_weighted.abs().max():.2f} (target < 0.10)")
    o = res["overlap"]
    print(f"Overlap: propensity p01={o['propensity_p01']:.3f} median={o['propensity_median']:.3f} p99={o['propensity_p99']:.3f}; "
          f"outside [0.05, 0.95]: {o['share_outside_0.05_0.95']:.1%}")
    p = res["placebo"]
    print(f"Placebo (effect on prior score, must be ~0): {p['estimate']:.3f} (se {p['se']:.3f}, p={p['p_value']:.3f}) "
          f"-> {'PASS' if p['passes_at_0.01'] else 'FAIL'}")
    r = res["robustness"]
    print(f"Robustness value: a hidden confounder must explain {r['rv_estimate_to_zero']:.1%} of residual variance of BOTH "
          f"completion and score to null the effect ({r['rv_ci_includes_zero']:.1%} to make the CI include 0)")
    print("\n" + "=" * 78 + f"\nVERDICT: {s['verdict']}\n" + "=" * 78)
    print(f"ATE {s['ate_points']:.2f} pts (95% CI {s['ate_ci95'][0]:.2f} to {s['ate_ci95'][1]:.2f}) | "
          f"ATT {s['att_points']:.2f} pts (95% CI {s['att_ci95'][0]:.2f} to {s['att_ci95'][1]:.2f})")
    print(f"Runtime {runtime:.0f}s | caveat: {s['data_source']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--model-path", type=Path, default=MODEL_PATH)
    ap.add_argument("--fast", action="store_true", help="5 candidate learners instead of 9")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    t0 = time.time()
    res = run_analysis(load_frame(a.data), kind="fast" if a.fast else "all", seed=a.seed)
    pkg = package_model(res, a.seed)
    a.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pkg, a.model_path)
    print_report(res, pkg, time.time() - t0)
    print(f"\nModel saved: {a.model_path}")


if __name__ == "__main__":
    main()
