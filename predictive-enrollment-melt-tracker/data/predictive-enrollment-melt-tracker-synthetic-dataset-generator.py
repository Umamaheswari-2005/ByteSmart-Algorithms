"""
Synthetic dataset generator for the Enrollment Melt Tracker.

Problem
-------
A student has paid the admission deposit (so is "committed" on paper). Summer melt
is when that student then does NOT enroll by the term census date.  We score every
deposited student at a *snapshot date* using only information that already exists
in the institution's systems on that date, and predict the outcome (melted = 1).
The scored population is "deposited students who have not formally withdrawn at
the snapshot date" (students who already withdrew are known, not predicted).

Why the data is generated this way (changes versus the first version)
---------------------------------------------------------------------
1. The label is NOT a formula of the visible features (the old version used a
   hand-written logistic formula, so any model just "re-discovered" that formula).
   Here, hidden causes (intent to enroll, a competing offer, ability to pay, life
   shocks) drive BOTH the observable behaviour and the final decision.  The hidden
   variables are never written to the CSV, so the model only sees noisy proxies,
   exactly like in a real admissions office.
2. Every feature is MEASURABLE from a system of record (portal logs, CRM/email
   platform, SIS, financial-aid system, payment system).  Nothing like "student
   attention", "motivation", "satisfaction" or "intent" is a column.
3. Features are logically consistent (fee paid => registered; verified => no pending
   documents; logins in last 30 d > 0 => last login inside the window; ...).  The old
   data violated such rules in 25-47 % of rows.
4. Time is modelled.  Each student has a snapshot date; tasks that open at a fixed
   date (orientation, final transcript) cannot be complete before they open; all
   features are computed as of the snapshot only (no information from the future).
5. Real-world gaps: net price and distance can be missing (no award letter yet /
   address could not be geocoded).  Three cohorts (2023-2025) with mild drift allow
   an honest out-of-time evaluation.
6. The intercept is solved numerically so overall prevalence equals TARGET_MELT_RATE.

Run:  python enrollment-melt-tracker-synthetic-dataset-generator.py
Only the dataset CSV is written; every report is printed to the terminal.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUT = Path(__file__).resolve().parent / "enrollment-melt-tracker-dataset.csv"
COHORTS = (2023, 2024, 2025)
TARGET_MELT_RATE = 0.17                   # published summer-melt estimates are roughly 10-20 %
COHORT_LOGIT_DRIFT = (-0.10, 0.0, 0.15)   # market conditions change year to year
OPEN_ORIENTATION = 85                     # days before term start when orientation signup opens (~1 Jun)
OPEN_TRANSCRIPT = 70                      # days before term start when final HS transcripts are accepted (~15 Jun)

FEATURES = [
    "days_since_deposit", "days_to_term_start", "admitted_early_round",
    "distance_from_campus_km", "net_price_usd", "fafsa_filed",
    "financial_aid_docs_pending", "financial_aid_verified",
    "orientation_registered", "orientation_fee_paid", "housing_submitted",
    "final_transcript_received", "portal_logins_last_30d", "days_since_last_login",
    "email_click_rate_30d", "email_reply_count", "advisor_meetings_attended",
]

# Feature -> (source system, exact real-time calculation).  Printed by the generator
# and reproduced in README.md so data engineers can implement identical definitions.
FEATURE_SPEC = {
    "days_since_deposit": ("SIS / payments", "snapshot_date - deposit_paid_date (days)"),
    "days_to_term_start": ("Academic calendar", "term_start_date - snapshot_date (days)"),
    "admitted_early_round": ("Admissions CRM", "1 if admit plan in {Early Decision, Early Action} else 0"),
    "distance_from_campus_km": ("Application address + geocoder", "haversine(home lat/lon, campus lat/lon); NULL if geocoding fails"),
    "net_price_usd": ("Financial-aid award letter", "cost_of_attendance - (grants + scholarships); NULL if no award yet"),
    "fafsa_filed": ("Financial-aid system (ISIR feed)", "1 if a FAFSA/ISIR record is on file at snapshot"),
    "financial_aid_docs_pending": ("Financial-aid system", "COUNT(requirements WHERE status != 'satisfied'); 0 if no FAFSA"),
    "financial_aid_verified": ("Financial-aid system", "1 if aid file status = 'verified/complete'"),
    "orientation_registered": ("Orientation registration system", "1 if registration record created at or before snapshot"),
    "orientation_fee_paid": ("Payments / bursar", "1 if orientation-fee payment posted at or before snapshot"),
    "housing_submitted": ("Housing portal", "1 if housing application status = 'submitted' at snapshot"),
    "final_transcript_received": ("SIS document tracking", "1 if final high-school transcript marked received"),
    "portal_logins_last_30d": ("Portal authentication log", "COUNT(distinct sessions in [snapshot-30d, snapshot])"),
    "days_since_last_login": ("Portal authentication log", "snapshot - MAX(login_ts); = days_since_deposit if never logged in"),
    "email_click_rate_30d": ("Email platform / CRM", "unique clicks / emails delivered in last 30 d (clicks not opens: Apple Mail Privacy inflates opens)"),
    "email_reply_count": ("CRM inbound mail", "COUNT(student replies to admissions mail since deposit)"),
    "advisor_meetings_attended": ("Advising/CRM appointments", "COUNT(appointments/calls with status 'completed' since deposit); outbound attempts excluded"),
}


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def _simulate_cohort(rng, n, year_idx):
    """Simulate one cohort. Returns (feature frame, label linear predictor without intercept)."""
    # ---- hidden variables (never exported) --------------------------------------
    early = rng.random(n) < 0.22
    intent_snap = rng.normal(0, 1, n) + 0.6 * early       # commitment at the snapshot date
    habit = rng.normal(0, 1, n)                           # personal digital habit, unrelated to melt
    eng = 0.75 * intent_snap + 0.65 * habit               # behavioural propensity (noisy proxy of intent)
    click_drift = -0.10 * year_idx                        # email fatigue grows over the years

    # ---- timing -----------------------------------------------------------------
    deposit_lead = np.where(                              # days between deposit and term start
        early,
        115 + np.clip(rng.normal(75, 20, n), 30, 150),    # early admits deposit months before 1 May
        115 + np.minimum(rng.exponential(14, n), 90),     # regular admits cluster near the 1 May deadline
    )
    s = rng.integers(14, 101, n)                          # snapshot: 14-100 days before term start
    dsd = np.maximum(np.round(deposit_lead - s).astype(int), 15)   # days since deposit (>= 15)
    w = np.minimum(30, dsd)                               # usable look-back window for 30-day features

    # ---- static facts -----------------------------------------------------------
    dist = np.clip(rng.lognormal(np.log(110), 1.0, n), 2, 4000)
    price_shock = rng.normal(0, 1, n)                     # hidden ability-to-pay shock
    net_price = np.clip(rng.lognormal(np.log(17000 * 1.035 ** year_idx), 0.45, n), 1500, 55000)
    affordability_stress = 0.7 * (np.log(net_price) - np.log(17000)) / 0.45 + 0.7 * price_shock

    # ---- financial aid ----------------------------------------------------------
    filed = rng.random(n) < expit(0.5 + 0.7 * eng + 0.008 * dsd)
    selected = rng.random(n) < 0.35                       # federal verification selection
    docs_total = np.minimum(filed * (1 + selected * (1 + rng.poisson(1.5, n))), 6)
    q_doc = 1 - np.exp(-np.exp(-3.9 + 0.6 * eng) * dsd)   # P(one document submitted by snapshot)
    pending = docs_total - rng.binomial(docs_total, q_doc)
    verified = filed & (pending == 0) & (rng.random(n) < 0.90)     # 10 % processing lag

    # ---- orientation (opens ~1 Jun; fee payment can only follow registration) ----
    elapsed_o = np.maximum(0, OPEN_ORIENTATION - s)
    t_reg = rng.exponential(1 / np.exp(-3.1 + 0.7 * eng))
    t_fee = t_reg + rng.exponential(1 / np.exp(-2.8 + 0.4 * eng))
    registered = t_reg <= elapsed_o
    fee_paid = t_fee <= elapsed_o                         # implies registered because t_fee >= t_reg

    # ---- housing: only students who need campus housing apply --------------------
    needs_housing = rng.random(n) < expit(0.3 + 1.4 * (np.log(dist) - np.log(60)))
    housing = needs_housing & (rng.exponential(1 / np.exp(-4.1 + 0.6 * eng)) <= dsd)

    # ---- final transcript (accepted only after high-school graduation) -----------
    elapsed_t = np.maximum(0, OPEN_TRANSCRIPT - s)
    transcript = (rng.exponential(1 / np.exp(-3.4 + 0.5 * eng)) <= elapsed_t) | (rng.random(n) < 0.03)

    # ---- portal log: count and recency are derived from the SAME simulated sessions
    lam = np.exp(1.0 + 0.5 * eng) * (1 + 0.9 * (1 - s / 100)) * (w / 30)
    logins = np.minimum(rng.poisson(lam * rng.gamma(2.0, 0.5, n)), 60)   # negative-binomial counts
    last_if_active = np.floor(w * rng.beta(1, np.maximum(logins, 1)))    # min of N uniform days
    last_if_idle = np.minimum(w + np.floor(rng.exponential(12 * np.exp(-0.35 * eng))), dsd)
    last_login = np.where(logins > 0, last_if_active, last_if_idle).astype(int)

    # ---- email / advising -------------------------------------------------------
    delivered = 3 + rng.poisson(5, n)                     # institution cadence, not student driven
    clicks = rng.binomial(delivered, expit(-2.7 + 0.55 * eng + click_drift))
    replies = np.minimum(rng.poisson(np.exp(-1.5 + 0.7 * eng) * dsd / 30), 8)
    advisor = np.minimum(
        rng.poisson(np.exp(-1.4 + 0.45 * eng + 0.25 * (filed & (pending > 0))) * dsd / 45), 6)

    # ---- outcome: summer melt ---------------------------------------------------
    intent_end = intent_snap + 0.9 * np.sqrt(s / 100) * rng.normal(0, 1, n)  # more time left -> more drift
    competing_offer = rng.random(n) < expit(-1.5 - 0.5 * intent_snap)        # hidden
    life_shock = rng.random(n) < 0.04                                        # hidden, unpredictable
    # The outcome depends on the EVENTUAL state of each task (what the student has done by
    # term start), not on the snapshot view.  The snapshot only shows part of it, so
    # scoring early is harder and the base melt rate does not depend on the snapshot date.
    filed_final = filed | (rng.random(n) < 0.5)
    fee_final = t_fee <= OPEN_ORIENTATION
    housing_final = needs_housing & (rng.exponential(1 / np.exp(-4.1 + 0.6 * eng)) <= deposit_lead)
    transcript_final = (rng.exponential(1 / np.exp(-3.4 + 0.5 * eng)) <= OPEN_TRANSCRIPT) | (rng.random(n) < 0.03)
    eta = (-1.15 * intent_end + 0.90 * competing_offer + 0.45 * affordability_stress
           + 0.15 * np.log(dist / 100) + 0.45 * (~filed_final)
           - 0.40 * early - 0.30 * housing_final - 0.40 * fee_final - 0.30 * transcript_final
           + 2.2 * life_shock + COHORT_LOGIT_DRIFT[year_idx])

    # ---- measurement gaps -------------------------------------------------------
    net_price_obs = np.round(net_price, -1)
    net_price_obs[(~filed) & (rng.random(n) < 0.35)] = np.nan   # award not computed without FAFSA
    dist_obs = np.round(dist, 1)
    dist_obs[rng.random(n) < 0.02] = np.nan                     # geocoding failures

    df = pd.DataFrame({
        "cohort_year": COHORTS[year_idx],
        "days_since_deposit": dsd, "days_to_term_start": s,
        "admitted_early_round": early.astype(int),
        "distance_from_campus_km": dist_obs, "net_price_usd": net_price_obs,
        "fafsa_filed": filed.astype(int), "financial_aid_docs_pending": pending.astype(int),
        "financial_aid_verified": verified.astype(int),
        "orientation_registered": registered.astype(int), "orientation_fee_paid": fee_paid.astype(int),
        "housing_submitted": housing.astype(int), "final_transcript_received": transcript.astype(int),
        "portal_logins_last_30d": logins.astype(int), "days_since_last_login": last_login,
        "email_click_rate_30d": np.round(clicks / delivered, 4),
        "email_reply_count": replies.astype(int),
        "advisor_meetings_attended": advisor.astype(int),
    })
    return df, eta


def _solve_intercept(eta, target):
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expit(eta + mid).mean() < target else (lo, mid)
    return (lo + hi) / 2


def generate_dataset(n_per_cohort=2500, seed=20260101):
    """Return (dataframe, true_probability).  true_probability is for diagnostics only."""
    rng = np.random.default_rng(seed)
    frames, etas = [], []
    for idx in range(len(COHORTS)):
        f, e = _simulate_cohort(rng, n_per_cohort, idx)
        frames.append(f)
        etas.append(e)
    df = pd.concat(frames, ignore_index=True)
    eta = np.concatenate(etas)
    p_true = expit(eta + _solve_intercept(eta, TARGET_MELT_RATE))
    df["melted"] = (rng.random(len(df)) < p_true).astype(int)
    df.insert(0, "student_id", [f"S{y}-{i:05d}" for y, i in zip(
        df["cohort_year"], rng.permutation(len(df)))])
    order = rng.permutation(len(df))                      # remove any row-order information
    return df.iloc[order].reset_index(drop=True), p_true[order]


def validate_dataset(df):
    """Logical-consistency rules every real row must also satisfy -> {rule: n_violations}."""
    win = np.minimum(30, df.days_since_deposit)
    binary_cols = ["admitted_early_round", "fafsa_filed", "financial_aid_verified", "orientation_registered",
                   "orientation_fee_paid", "housing_submitted", "final_transcript_received", "melted"]
    count_cols = ["portal_logins_last_30d", "email_reply_count", "advisor_meetings_attended",
                  "financial_aid_docs_pending"]
    checks = {
        "fee paid but not registered": (df.orientation_fee_paid == 1) & (df.orientation_registered == 0),
        "verified but docs pending": (df.financial_aid_verified == 1) & (df.financial_aid_docs_pending > 0),
        "docs pending / verified without FAFSA": (df.fafsa_filed == 0) & (
            (df.financial_aid_docs_pending > 0) | (df.financial_aid_verified == 1)),
        "logins>0 but last login outside window": (df.portal_logins_last_30d > 0) & (df.days_since_last_login >= win),
        "no logins but last login inside window": (df.portal_logins_last_30d == 0) & (df.days_since_last_login < win),
        "last login older than deposit": df.days_since_last_login > df.days_since_deposit,
        "orientation registered before it opens": (df.orientation_registered == 1) & (df.days_to_term_start > OPEN_ORIENTATION),
        "non-positive days_since_deposit": df.days_since_deposit <= 0,
        "click rate outside [0,1]": ~df.email_click_rate_30d.between(0, 1),
        "negative counts": (df[count_cols] < 0).any(axis=1),
        "binary column not in {0,1}": ~df[binary_cols].isin([0, 1]).all(axis=1),
        "duplicate student_id": df.student_id.duplicated(keep=False),
    }
    return {k: int(v.sum()) for k, v in checks.items()}


def _report(df, p_true):
    from sklearn.metrics import roc_auc_score
    line = "=" * 78
    print(line, "\nFEATURE DEFINITIONS (source system -> real-time calculation)\n" + line)
    for f in FEATURES:
        print(f"- {f:28s} [{FEATURE_SPEC[f][0]}] {FEATURE_SPEC[f][1]}")
    print("\n" + line, f"\nDATASET SUMMARY  rows={len(df)}  columns={df.shape[1]}\n" + line)
    print(df.groupby("cohort_year").melted.agg(rows="size", melt_rate="mean").round(4))
    print("\nMissing values (real-world gaps kept on purpose):")
    print(df[FEATURES].isna().mean().loc[lambda s: s > 0].round(4).to_string())
    print("\nFeature distribution:")
    print(df[FEATURES].describe().T[["mean", "std", "min", "50%", "max"]].round(3).to_string())
    print("\nLogical-consistency checks (0 violations expected):")
    result = validate_dataset(df)
    for k, v in result.items():
        print(f"  {'OK  ' if v == 0 else 'FAIL'} {k}: {v}")
    print("\nSingle-feature ROC-AUC vs melted (~0.5 = no signal, >0.85 would signal leakage):")
    aucs = pd.Series({f: roc_auc_score(df.melted, df[f].fillna(df[f].median())) for f in FEATURES})
    aucs = aucs.map(lambda a: max(a, 1 - a)).sort_values(ascending=False)
    print(aucs.round(3).to_string())
    print(f"\nHighest single-feature AUC: {aucs.max():.3f}")
    print("\nMelt rate by snapshot stage:")
    bins = pd.cut(df.days_to_term_start, [0, 30, 60, 101], labels=["14-30 d", "31-60 d", "61-100 d"])
    print(df.groupby(bins, observed=True).melted.mean().round(4).to_string())
    print(f"\nCeiling: AUC of the TRUE hidden-variable probability = {roc_auc_score(df.melted, p_true):.3f} "
          "(no model that sees only the visible features can reach it).")
    if any(result.values()):
        sys.exit("Dataset failed consistency checks.")


def main():
    ap = argparse.ArgumentParser(description="Generate the synthetic enrollment-melt dataset")
    ap.add_argument("--n-per-cohort", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    df, p_true = generate_dataset(args.n_per_cohort, args.seed)
    _report(df, p_true)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nDataset saved: {args.out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
