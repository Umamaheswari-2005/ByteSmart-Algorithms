#!/usr/bin/env python3
"""
Curriculum Effectiveness - synthetic dataset generator (v3, measurement-model based).

    python data/curriculum-effectiveness-synthetic-dataset-generator.py            # 6,000 students, seed 42
    python data/curriculum-effectiveness-synthetic-dataset-generator.py --seed 7 --n 3000
    python data/curriculum-effectiveness-synthetic-dataset-generator.py --effect-scale 0   # placebo world

Writes ONE file: data/curriculum-effectiveness-dataset.csv  (one row per student, all tables combined).
Simulation ground truth (true individual effects, latent traits) is NEVER written to disk; the test script
re-creates a cohort in memory through `generate_cohort()` when it needs the truth.

WHAT IS SIMULATED  (every CSV column is something an LMS / student-information system can record)
------------------------------------------------------------------------------------------------
Hidden traits (never saved):  ability theta ~ N(0,1) (logit scale), topic-specific deviation xi, motivation m
(corr(theta, m) = 0.3).  Motivation drives engagement, completion AND learning -> real residual confounding.

Assessments use an item-response model (3PL), not "baseline + noise":
    P_j(phi) = c_j + (1 - c_j) / (1 + exp(-a_j (phi - b_j)))            item j, ability phi
    score    = 100 * (#correct) / 40                                    -> discrete, bounded, naturally noisy
    expected = 100 * mean_j P_j(phi)                                    -> used for the TRUE effect
Because scores come from correct/incorrect answers, there is no artificial clipping at 0/100, the ceiling effect
(students near the top gain fewer points) emerges from the formula, and reliability is realistic.

LMS engagement in the 9-day window before assignment is a COUNT PROCESS, so the columns are mutually consistent:
    active_days  ~ Binomial(9, p_day)            p_day = sigmoid(-0.45 + .60 m + .25 theta + .15 uni - .25 late + u)
    logins       = active_days + Poisson(active_days * lambda_s)           (>= active_days, 0 if no active day)
    clicks       = logins + NegBin(mean = logins * mu_c)                   (>= 1 click per session)
    avg_session  = (sum of lognormal session minutes) / logins              (0 when there was no session)
    prior assets = only the 2 assets released BEFORE the focal asset (so counts are 0..2, completions <= accesses)

Treatment = completed the focal video within 14 days of assignment.  Selection (all constants fixed, no
sample-dependent z-scores):
    P(access)            = sigmoid(0.40 + .30 ad_c + .18 clk_c + .10 b_c + .08 dur_c + .25 m)
    P(complete | access) = sigmoid(-.25 + .32 b_c + .12 ps_c + .20 clk_c + .15 ad_c + .25 (hab-.5)
                                   - .14 attempts + .18 uni - .10 yr3 - .07 age_c - .20 late + .26 m)
Potential outcomes (same item-response randomness U for both arms, i.e. common random numbers):
    phi_post0 = phi + natural_growth          natural_growth = .42 + .16 m + .05 uni - .06 attempts + .10 (hab-.5) + e
    phi_post1 = phi_post0 + tau               tau = scale * (.34 + .08 K12 - .05 attempts - .06 (phi-.1)^2 + e)
    Y(t)      = 100 * mean_j 1[U_j < P_j(phi_post_t)]
    TRUE effect (points) = 100 * mean_j [P_j(phi_post1) - P_j(phi_post0)]   (expectation over item noise)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "curriculum-effectiveness-dataset.csv"

SEED = 42
N_STUDENTS = 6000
OBS_DAYS = 9                  # LMS observation window: Jan 1 - Jan 9
N_PRIOR_ASSETS = 2            # assets released before the focal asset (sequence 1-2; focal is #3)
COMPLETION_WINDOW_DAYS = 14   # treatment window after the assignment date
N_ITEMS = 40
LATE_ENROLLEE_DAYS = 21       # enrolled < 21 days before assignment => "late"

# Fixed (cohort-independent) assessment forms, as in a real course: same test every term.
def make_form(seed: int, mean_b: float, n_items: int = N_ITEMS, sd_b: float = 0.9, guess: float = 0.10):
    r = np.random.default_rng(seed)
    b = mean_b + sd_b * norm.ppf((np.arange(n_items) + 0.5) / n_items)
    a = 1.1 * np.exp(r.normal(0.0, 0.25, n_items))
    c = np.full(n_items, guess)
    return a, b, c


PRE_FORM = make_form(seed=101, mean_b=-0.15)
POST_FORM = make_form(seed=202, mean_b=-0.05)


def item_prob(phi, form):
    a, b, c = form
    return c[None, :] + (1 - c[None, :]) * expit(a[None, :] * (np.asarray(phi)[:, None] - b[None, :]))


@dataclass
class GenConfig:
    n_students: int = N_STUDENTS
    seed: int = SEED
    effect_scale: float = 1.0    # 0 => placebo world (the asset does nothing)
    confounding: float = 1.0     # strength of the hidden motivation confounder (0 => none)
    k12_share: float = 0.35
    ability_shift: float = 0.0   # mean of theta; != 0 simulates a cohort with covariate shift


@dataclass
class Cohort:
    data: pd.DataFrame          # what gets written to the CSV
    true_effect: pd.Series      # TRUE expected effect in score points (index = student_id); evaluation only
    true_propensity: np.ndarray # TRUE P(complete) (evaluation only)


def _cent(x, mu, sd):
    return (np.asarray(x, float) - mu) / sd


def generate_cohort(cfg: GenConfig = GenConfig()) -> Cohort:
    rng = np.random.default_rng(cfg.seed)            # local RNG -> fully reproducible
    n = cfg.n_students
    conf = cfg.confounding

    # ---- 1. demographics (student-information system) ---------------------------------
    k12 = rng.random(n) < cfg.k12_share
    uni = (~k12).astype(float)
    year = rng.choice([1, 2, 3], n, p=[0.45, 0.35, 0.20])
    extra = np.where(k12, rng.binomial(1, 0.18, n), np.minimum(rng.poisson(0.55, n), 4))
    age = np.where(k12, 15, 17) + year + extra                          # age follows study year
    days_since_enrol = 2 + rng.integers(10, 46, n)                       # assignment date - enrolment date
    late = (days_since_enrol < LATE_ENROLLEE_DAYS).astype(float)

    # ---- 2. hidden traits --------------------------------------------------------------
    z_theta = rng.normal(0, 1, n)
    theta = z_theta + cfg.ability_shift
    m = 0.3 * z_theta + np.sqrt(1 - 0.3 ** 2) * rng.normal(0, 1, n)       # motivation (hidden)
    xi = rng.normal(0, 1, n)
    phi = 0.9 * theta + 0.45 * xi + 0.15 * uni                            # ability on THIS topic

    # ---- 3. prior records (bounded 0-100 through a logistic link) ----------------------
    prev_acad = 100 * expit(0.45 + 0.60 * theta + 0.12 * uni + rng.normal(0, 0.25, n))
    prev_subj = 100 * expit(0.15 + 0.80 * phi + 0.10 * uni + rng.normal(0, 0.35, n))
    cuts = np.array([0.405, 1.66, 2.94])                                   # ordinal-logit thresholds
    att_latent = -0.55 * phi + rng.logistic(0, 1, n)
    prior_attempts = np.searchsorted(cuts, att_latent)                     # 0..3, weaker -> more retries

    # ---- 4. baseline (pre-)assessment: 40-item 3PL test --------------------------------
    u_pre = rng.random((n, N_ITEMS))
    baseline = 100 * (u_pre < item_prob(phi, PRE_FORM)).mean(1)

    # ---- 5. LMS engagement, Jan 1-9 (count process) ------------------------------------
    p_day = expit(-0.45 + 0.60 * m + 0.25 * theta + 0.15 * uni - 0.25 * late + rng.normal(0, 0.45, n))
    active_days = rng.binomial(OBS_DAYS, p_day)
    lam_s = np.exp(-1.1 + 0.20 * m)
    logins = active_days + rng.poisson(active_days * lam_s)
    mu_c = np.exp(np.log(7.0) + 0.12 * m + 0.06 * theta)
    r_nb = 4.0
    has = logins > 0
    extra_clicks = np.zeros(n, int)
    extra_clicks[has] = rng.negative_binomial(r_nb * logins[has], r_nb / (r_nb + mu_c[has]))
    clicks = logins + extra_clicks
    sess_sigma = 0.55
    sess_mu = np.log(11.0) + 0.07 * m + 0.05 * theta - 0.5 * sess_sigma ** 2
    owner = np.repeat(np.arange(n), logins)
    minutes = np.clip(rng.lognormal(sess_mu[owner], sess_sigma), 1.0, 120.0)
    avg_session = np.divide(np.bincount(owner, weights=minutes, minlength=n), logins,
                            out=np.zeros(n), where=has)
    p_acc_prior = expit(-0.6 + 0.45 * m + 0.20 * theta + 0.30 * _cent(active_days, 3.5, 2.0))
    p_cmp_prior = expit(0.35 + 0.50 * m + 0.30 * theta + 0.10 * uni)
    acc_k = (rng.random((n, N_PRIOR_ASSETS)) < p_acc_prior[:, None]) & has[:, None]
    cmp_k = acc_k & (rng.random((n, N_PRIOR_ASSETS)) < p_cmp_prior[:, None])
    prior_access = acc_k.sum(1)
    prior_complete = cmp_k.sum(1)
    habit = np.divide(prior_complete, prior_access, out=np.zeros(n), where=prior_access > 0)

    # ---- 6. selection into completing the focal asset ----------------------------------
    ad_c, clk_c = _cent(active_days, 3.5, 2.2), _cent(np.log1p(clicks), 3.4, 0.8)
    dur_c = np.where(has, _cent(avg_session, 11.0, 4.5), -1.0)
    b_c, ps_c = _cent(baseline, 58, 17), _cent(prev_subj, 62, 15)
    p_access = expit(0.40 + 0.30 * ad_c + 0.18 * clk_c + 0.10 * b_c + 0.08 * dur_c + 0.25 * conf * m)
    p_cond = expit(-0.25 + 0.32 * b_c + 0.12 * ps_c + 0.20 * clk_c + 0.15 * ad_c + 0.25 * (habit - 0.5)
                   - 0.14 * prior_attempts + 0.18 * uni - 0.10 * (year == 3) - 0.07 * _cent(age, 20, 2.0)
                   - 0.20 * late + 0.26 * conf * m)
    accessed = rng.random(n) < p_access
    completed = accessed & (rng.random(n) < p_cond)
    completion_day = np.where(completed, np.minimum(rng.geometric(0.20, n), COMPLETION_WINDOW_DAYS), 0)
    progress = np.zeros(n)
    part = accessed & ~completed
    progress[part] = np.clip(np.round(rng.beta(1.2, 1.6, part.sum()) * 94, 1), 1.0, 94.0)
    progress[completed] = rng.integers(95, 101, completed.sum())

    # ---- 7. potential outcomes on the 40-item post-assessment --------------------------
    growth = (0.42 + 0.16 * conf * m + 0.05 * uni - 0.06 * prior_attempts + 0.10 * (habit - 0.5)
              + rng.normal(0, 0.12, n))
    tau = cfg.effect_scale * (0.34 + 0.08 * k12 - 0.05 * prior_attempts - 0.06 * (phi - 0.1) ** 2
                              + rng.normal(0, 0.06, n))
    phi0, phi1 = phi + growth, phi + growth + tau
    p0, p1 = item_prob(phi0, POST_FORM), item_prob(phi1, POST_FORM)
    u_post = rng.random((n, N_ITEMS))                              # common random numbers
    y0 = 100 * (u_post < p0).mean(1)
    y1 = 100 * (u_post < p1).mean(1)
    post = np.where(completed, y1, y0)
    true_effect = 100 * (p1.mean(1) - p0.mean(1))

    ids = [f"STU_{i:06d}" for i in range(1, n + 1)]
    data = pd.DataFrame({
        "student_id": ids,
        "age": age.astype(int),
        "education_level": np.where(k12, "K12", "University"),
        "academic_year": [f"Year_{y}" for y in year],
        "days_since_enrollment": days_since_enrol.astype(int),
        "previous_academic_score": np.round(prev_acad, 1),
        "previous_subject_score": np.round(prev_subj, 1),
        "prior_attempts": prior_attempts.astype(int),
        "baseline_score": np.round(baseline, 2),
        "previous_login_count": logins.astype(int),
        "previous_active_days": active_days.astype(int),
        "previous_total_clicks": clicks.astype(int),
        "previous_asset_access_count": prior_access.astype(int),
        "previous_asset_completion_count": prior_complete.astype(int),
        "average_session_duration": np.round(avg_session, 2),
        # ---- post-assignment columns: NOT features (the model refuses them) ----
        "focal_asset_accessed": accessed.astype(int),
        "focal_asset_progress_pct": progress,
        "focal_asset_completion_day": completion_day.astype(int),
        "completed_focal_asset": completed.astype(int),     # TREATMENT
        "post_assessment_score": np.round(post, 2),         # OUTCOME
    })
    return Cohort(data, pd.Series(true_effect, index=ids, name="true_effect_points"), p_access * p_cond)


# ------------------------------------------------------------------------------------------
def validate_cohort(c: Cohort, cfg: GenConfig) -> pd.DataFrame:
    d, rows = c.data, []

    def add(name, ok, detail=""):
        rows.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})

    t = d.completed_focal_asset
    add("Unique student ids, no missing values", d.student_id.is_unique and not d.isna().any().any(), len(d))
    add("active_days <= 9 (window length)", (d.previous_active_days <= OBS_DAYS).all(), d.previous_active_days.max())
    add("active_days <= logins", (d.previous_active_days <= d.previous_login_count).all())
    add("clicks >= logins (>=1 click per session)", (d.previous_total_clicks >= d.previous_login_count).all())
    add("no session => no clicks/duration/asset access",
        ((d.previous_login_count > 0) | ((d.previous_total_clicks == 0) & (d.average_session_duration == 0)
                                          & (d.previous_asset_access_count == 0))).all())
    add("completions <= accesses <= 2 prior assets",
        ((d.previous_asset_completion_count <= d.previous_asset_access_count)
         & (d.previous_asset_access_count <= N_PRIOR_ASSETS)).all())
    add("Scores are multiples of 2.5 (40 items)",
        np.allclose((d.baseline_score / 2.5).round(), d.baseline_score / 2.5, atol=0.01)
        and np.allclose((d.post_assessment_score / 2.5).round(), d.post_assessment_score / 2.5, atol=0.01))
    add("Age consistent with study year (K12 16-19, Univ 18-24)",
        d[d.education_level == "K12"].age.between(16, 19).all()
        and d[d.education_level == "University"].age.between(18, 24).all())
    add("Completion requires access", not ((t == 1) & (d.focal_asset_accessed == 0)).any())
    add("Completed <=> progress >= 95 and day in 1..14",
        (((t == 1) == (d.focal_asset_progress_pct >= 95)) & ((t == 1) == d.focal_asset_completion_day.between(1, 14))).all())
    q = np.quantile(c.true_propensity, [0.01, 0.99])
    add("Positivity: true propensity p01 >= 0.01 and p99 <= 0.99", q[0] >= 0.01 and q[1] <= 0.99, np.round(q, 3))
    add("Treatment prevalence 15%-50%", 0.15 <= t.mean() <= 0.50, round(t.mean(), 3))
    gap = d.loc[t == 1, "baseline_score"].mean() - d.loc[t == 0, "baseline_score"].mean()
    add("Selection bias present (completers' baseline higher by > 3 pts)", gap > 3, round(gap, 2))
    ate = c.true_effect.mean()
    add("True ATE consistent with effect_scale",
        abs(ate) < 0.05 if cfg.effect_scale == 0 else 0.5 * cfg.effect_scale < ate < 12 * cfg.effect_scale, round(ate, 2))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Generate the synthetic curriculum-effectiveness dataset (single CSV).")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n", type=int, default=N_STUDENTS)
    ap.add_argument("--effect-scale", type=float, default=1.0)
    ap.add_argument("--confounding", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    cfg = GenConfig(a.n, a.seed, a.effect_scale, a.confounding)

    c = generate_cohort(cfg)
    checks = validate_cohort(c, cfg)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    c.data.to_csv(a.out, index=False)

    d, t = c.data, c.data.completed_focal_asset
    naive = d.loc[t == 1, "post_assessment_score"].mean() - d.loc[t == 0, "post_assessment_score"].mean()
    print("=" * 66 + "\nSYNTHETIC DATASET SUMMARY\n" + "=" * 66)
    print(f"Rows x columns       : {d.shape[0]:,} x {d.shape[1]}   -> {a.out}")
    print(f"Accessed / completed : {d.focal_asset_accessed.mean():.1%} / {t.mean():.1%}")
    print(f"Baseline mean (sd)   : {d.baseline_score.mean():.1f} ({d.baseline_score.std():.1f})")
    print(f"Post mean (sd)       : {d.post_assessment_score.mean():.1f} ({d.post_assessment_score.std():.1f})")
    print(f"Baseline-post corr   : {d.baseline_score.corr(d.post_assessment_score):.3f}")
    print(f"Naive completer gap  : {naive:.2f} pts   (biased by selection)")
    print(f"[simulation truth, not saved] ATE {c.true_effect.mean():.2f} | ATT {c.true_effect[t.values == 1].mean():.2f}")
    print(checks.to_string(index=False))
    print(f"Validation: {(checks.status == 'PASS').sum()}/{len(checks)} passed")
    raise SystemExit(0 if (checks.status == "PASS").all() else 1)


if __name__ == "__main__":
    main()
