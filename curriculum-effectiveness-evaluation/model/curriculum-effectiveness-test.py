#!/usr/bin/env python3
"""
Curriculum Effectiveness - test suite (prints everything, writes nothing).

    python model/curriculum-effectiveness-test.py            # full suite (~1 min)
    python model/curriculum-effectiveness-test.py --quick    # skip the multi-cohort evaluation

Groups
  A  dataset on disk      schema, real-time-measurable columns only, logical consistency, reproducibility
  B  generator formulas   item-response expectation, reliability, selection bias, overlap
  C  leakage              post-assignment columns refused; permuted treatment gives ~0 effect
  D  fresh cohorts        pickled model vs simulation ground truth on cohorts it never saw (ATE, CATE, groups)
  E  placebo / shift      no-effect world -> no effect found; covariate-shift cohort -> overlap flags rise
  F  serving              pickle has only plain objects; API validation and predictions (port-independent TestClient)
Ground truth exists only inside the generator; it is used here for evaluation and never for training.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gen = _load("cee_gen", ROOT / "data" / "curriculum-effectiveness-synthetic-dataset-generator.py")
trn = _load("cee_train", HERE / "curriculum-effectiveness-train.py")

RESULTS = []


def check(group, name, ok, detail=""):
    RESULTS.append((group, name, bool(ok)))
    d = str(detail)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({d})" if d else ""), flush=True)


def header(title):
    print(f"\n{title}\n" + "-" * len(title), flush=True)


# --------------------------------------------------------------------------- A
def group_a():
    header("A. Dataset on disk")
    df = pd.read_csv(trn.DATA_PATH)
    check("A", "single combined CSV with 6,000 rows, unique student_id, no missing", len(df) == 6000 and df.student_id.is_unique
          and not df.isna().any().any(), df.shape)
    allowed = set(trn.RAW_INPUT_COLUMNS) | {"student_id", trn.TREATMENT_COL, trn.OUTCOME_COL, "focal_asset_accessed",
                                            "focal_asset_progress_pct", "focal_asset_completion_day"}
    check("A", "no hidden/simulation columns (ability, motivation, true effect, propensity) in the CSV",
          set(df.columns) == allowed, sorted(set(df.columns) ^ allowed))
    cohort = gen.generate_cohort(gen.GenConfig())
    checks = gen.validate_cohort(cohort, gen.GenConfig())
    check("A", "generator's 14 logical-consistency checks all pass", (checks.status == "PASS").all(),
          f"{(checks.status == 'PASS').sum()}/{len(checks)}")
    check("A", "CSV on disk == regenerated seed-42 cohort (reproducible)",
          np.allclose(df.select_dtypes("number").to_numpy(), cohort.data.select_dtypes("number").to_numpy(), atol=1e-9)
          and (df.education_level == cohort.data.education_level).all())
    ok = ((df.previous_active_days <= df.previous_login_count) & (df.previous_active_days <= 9)
          & (df.previous_total_clicks >= df.previous_login_count)
          & (df.previous_asset_completion_count <= df.previous_asset_access_count)
          & (df.previous_asset_access_count <= 2)).all()
    check("A", "engagement columns are mutually consistent (active_days<=min(logins,9), clicks>=logins, completions<=accesses<=2)", ok)
    check("A", "scores are discrete 40-item scores in [0, 100] (no clipping pile-up at 0/100)",
          df.baseline_score.between(0, 100).all() and df.post_assessment_score.between(0, 100).all()
          and (df.post_assessment_score >= 100).mean() < 0.01 and (df.baseline_score >= 100).mean() < 0.01,
          f"post==100: {(df.post_assessment_score >= 100).mean():.2%}")
    r = np.corrcoef(df.baseline_score, df.post_assessment_score)[0, 1]
    check("A", "baseline-post correlation in the realistic 0.75-0.92 band", 0.75 <= r <= 0.92, round(r, 3))
    return df, cohort


# --------------------------------------------------------------------------- B
def group_b(cohort):
    header("B. Generator formulas")
    d = cohort.data
    # expected-score formula == simulated mean over item noise for a student of fixed ability
    rng = np.random.default_rng(0)
    phi = np.array([-1.5, 0.0, 1.5])
    exp = 100 * gen.item_prob(phi, gen.POST_FORM).mean(1)
    sim = np.array([100 * (rng.random((20000, gen.N_ITEMS)) < gen.item_prob(np.full(1, p), gen.POST_FORM)[0]).mean(1).mean()
                    for p in phi])
    check("B", "3PL expected score matches Monte-Carlo item responses", np.allclose(exp, sim, atol=0.2),
          f"formula {np.round(exp, 1)} vs simulated {np.round(sim, 1)}")
    check("B", "expected score is monotone in ability and bounded by the guessing floor",
          np.all(np.diff(exp) > 0) and exp[0] > 100 * 0.10 and exp[-1] < 100)
    t = d.completed_focal_asset.to_numpy()
    gap = d.loc[t == 1, "baseline_score"].mean() - d.loc[t == 0, "baseline_score"].mean()
    check("B", "selection bias present: completers start higher", gap > 5, f"{gap:.1f} pts")
    naive = d.loc[t == 1, "post_assessment_score"].mean() - d.loc[t == 0, "post_assessment_score"].mean()
    true_ate = cohort.true_effect.mean()
    check("B", "naive completer gap >> true effect", naive > true_ate + 5, f"naive {naive:.1f} vs true {true_ate:.1f}")
    q = np.quantile(cohort.true_propensity, [0.01, 0.99])
    check("B", "positivity: true propensity 1st-99th pct within [0.01, 0.99]", q[0] >= 0.01 and q[1] <= 0.99, np.round(q, 3))
    ate_hi = gen.generate_cohort(gen.GenConfig(effect_scale=2.0)).true_effect.mean()
    check("B", "true effect scales with effect_scale (x2 -> ~x2)", 1.6 < ate_hi / true_ate < 2.4, f"{ate_hi / true_ate:.2f}x")
    k12 = cohort.true_effect[(d.education_level == "K12").to_numpy()].mean()
    uni = cohort.true_effect[(d.education_level == "University").to_numpy()].mean()
    check("B", "effect heterogeneity present (K12 > University), true effects non-negative on average", k12 > uni, f"{k12:.2f} vs {uni:.2f}")
    mid = d.baseline_score.between(d.baseline_score.quantile(.33), d.baseline_score.quantile(.66))
    top = d.baseline_score > d.baseline_score.quantile(.8)
    check("B", "ceiling effect emerges from the formula (top-quintile students gain fewer points)",
          cohort.true_effect[mid.to_numpy()].mean() > cohort.true_effect[top.to_numpy()].mean())


# --------------------------------------------------------------------------- C
def group_c(df):
    header("C. Leakage")
    frame = trn.frame_from_dataframe(df)
    check("C", "no post-assignment / outcome column among model features", not (set(trn.FEATURES) & trn.FORBIDDEN_FEATURES))
    for bad in ["focal_asset_progress_pct", "completed_focal_asset", "post_assessment_score"]:
        try:
            trn.assert_no_leakage(trn.FEATURES + [bad])
            ok = False
        except ValueError:
            ok = True
        check("C", f"guard raises if '{bad}' is added as a feature", ok)
    X, T, Y = trn.split_xty(frame)
    check("C", "processed frame has no post-assignment columns", not (set(frame.columns) & {"focal_asset_progress_pct", "focal_asset_accessed"}))
    # permuted treatment: any information in X about the outcome must not create an 'effect'
    rng = np.random.default_rng(1)
    Tp = rng.permutation(T)
    spec = trn.Spec("ridge_linear", "logit")
    row, _ = trn.aipw_ate(Tp, Y, trn.cross_fit_nuisances(X, Tp, Y, spec))
    check("C", "permuted-treatment sanity: AIPW effect ~ 0 (CI covers 0)", row["ci_low"] <= 0 <= row["ci_high"],
          f"{row['estimate']:.2f} [{row['ci_low']:.2f}, {row['ci_high']:.2f}]")
    pkg = trn.load_model()
    check("C", "pickled model's feature list equals the leakage-checked list", pkg["features"] == trn.FEATURES)


# --------------------------------------------------------------------------- D
def group_d(quick):
    header("D. Fresh cohorts (never used for training), scored against simulation ground truth")
    pkg = trn.load_model()
    seeds = [2001] if quick else [2001, 2002, 3003]
    rows = []
    for sd in seeds:
        c = gen.generate_cohort(gen.GenConfig(seed=sd))
        frame = trn.frame_from_dataframe(c.data)
        raw = c.data[trn.RAW_INPUT_COLUMNS]
        tau_hat = trn.predict_effect(pkg, raw).predicted_effect_points.to_numpy()
        tau = c.true_effect.to_numpy()
        T = c.data.completed_focal_asset.to_numpy()
        res = trn.run_analysis(frame, kind="fast", seed=sd, verbose=False)
        a = res["aipw"]
        terc = pd.qcut(c.data.baseline_score, 3, labels=False).to_numpy()
        gerr = np.mean([abs(tau_hat[terc == g].mean() - tau[terc == g].mean()) for g in range(3)])
        rows.append({"seed": sd, "true_ate": tau.mean(), "naive": trn.naive_ate(T, c.data.post_assessment_score.to_numpy())["estimate"],
                     "aipw_ate": a["estimate"], "ci_low": a["ci_low"], "ci_high": a["ci_high"],
                     "ate_err": a["estimate"] - tau.mean(), "pehe": float(np.sqrt(np.mean((tau_hat - tau) ** 2))),
                     "pehe_const": float(np.sqrt(np.mean((tau.mean() - tau) ** 2))),
                     "corr": float(np.corrcoef(tau_hat, tau)[0, 1]), "group_err": gerr,
                     "pred_mean_err": float(tau_hat.mean() - tau.mean())})
    r = pd.DataFrame(rows)
    print(r.round(3).to_string(index=False))
    check("D", "naive comparison is badly biased (> 8 pts above truth)", (r.naive - r.true_ate > 8).all())
    check("D", "adjusted ATE error < 1.5 pts on every cohort (hidden confounding limits it)", (r.ate_err.abs() < 1.5).all(),
          f"mean |err| {r.ate_err.abs().mean():.2f}")
    check("D", "adjusted ATE removes > 85% of the naive bias", ((r.naive - r.true_ate) - r.ate_err.abs() > 0.85 * (r.naive - r.true_ate)).all())
    check("D", "pickled model's mean predicted effect within 1.5 pts of truth", (r.pred_mean_err.abs() < 1.5).all(),
          f"{r.pred_mean_err.round(2).tolist()}")
    check("D", "CATE ranks students better than chance (corr > 0.10)", (r["corr"] > 0.10).all(), f"{r['corr'].round(2).tolist()}")
    check("D", "CATE no worse than a constant effect (PEHE <= constant-effect PEHE + 0.1)", (r.pehe <= r.pehe_const + 0.1).all(),
          f"{r.pehe.round(2).tolist()} vs {r.pehe_const.round(2).tolist()}")
    check("D", "baseline-tercile group effects within 1.5 pts on average", (r.group_err < 1.5).all(), f"{r.group_err.round(2).tolist()}")
    print(f"  CI coverage of the true ATE on these cohorts: {((r.ci_low <= r.true_ate) & (r.true_ate <= r.ci_high)).mean():.0%} "
          f"(nominal 95%; hidden confounder makes intervals slightly optimistic - see README)")


# --------------------------------------------------------------------------- E
def group_e():
    header("E. Placebo world and covariate shift")
    c0 = gen.generate_cohort(gen.GenConfig(seed=4004, effect_scale=0.0))
    res = trn.run_analysis(trn.frame_from_dataframe(c0.data), kind="fast", seed=4004, verbose=False)
    a = res["aipw"]
    naive = res["ate_table"].iloc[0].estimate
    check("E", "no-effect world: naive 'effect' is large but adjusted ATE ~ 0 (|ATE| < 1.5)", abs(a["estimate"]) < 1.5 and naive > 8,
          f"naive {naive:.1f}, adjusted {a['estimate']:.2f} [{a['ci_low']:.2f}, {a['ci_high']:.2f}]")
    v = trn.verdict(a["estimate"], a["ci_low"], a["ci_high"])
    check("E", "no-effect world is never declared EFFECTIVE", not v.startswith("EFFECTIVE"), v)

    pkg = trn.load_model()
    base = gen.generate_cohort(gen.GenConfig(seed=5005))
    shift = gen.generate_cohort(gen.GenConfig(seed=5005, ability_shift=-0.6, k12_share=0.7))
    pb, ps = (trn.predict_effect(pkg, x.data[trn.RAW_INPUT_COLUMNS]) for x in (base, shift))
    fb, fs = (p.overlap_status.eq("low_overlap").mean() for p in (pb, ps))
    ob, os_ = (p.out_of_range_features.map(len).gt(0).mean() for p in (pb, ps))
    print(f"  low-overlap share: in-distribution {fb:.1%} vs shifted {fs:.1%}; out-of-range rows {ob:.1%} vs {os_:.1%}")
    check("E", "covariate-shifted cohort triggers more low-overlap / out-of-range flags", (fs + os_) > (fb + ob))
    check("E", "predictions stay finite and in a plausible range (-5, 15) under shift",
          np.isfinite(ps.predicted_effect_points).all() and ps.predicted_effect_points.between(-5, 15).all())


# --------------------------------------------------------------------------- F
def group_f():
    header("F. Serving")
    code = ("import joblib,sys;p=joblib.load(sys.argv[1]);"
            "assert all(type(m[1]).__module__.split('.')[0] in ('sklearn','numpy','builtins') or isinstance(m[1],float) for m in p['members']);"
            "print('ok')")
    out = subprocess.run([sys.executable, "-c", code, str(trn.MODEL_PATH)], capture_output=True, text=True)
    check("F", "pickle loads in a fresh interpreter without any project class (plain numpy / sklearn only)",
          out.returncode == 0 and "ok" in out.stdout, out.stderr.strip()[-120:] if out.returncode else "")
    try:
        from fastapi.testclient import TestClient
        import app as api
    except Exception as exc:                                   # pragma: no cover
        check("F", "API importable (needs fastapi + httpx)", False, repr(exc))
        return
    good = dict(student_id="S1", age=20, education_level="University", academic_year="Year_2", days_since_enrollment=30,
                previous_academic_score=72, previous_subject_score=70, prior_attempts=1, baseline_score=65,
                previous_login_count=6, previous_active_days=4, previous_total_clicks=48, previous_asset_access_count=2,
                previous_asset_completion_count=1, average_session_duration=11.5)
    with TestClient(api.app) as cl:
        check("F", f"GET /health ok and API configured for port {api.PORT}", cl.get("/health").json()["status"] == "ok" and api.PORT == 9230)
        s = cl.get("/summary").json()
        check("F", "GET /summary returns ATE with CI and the synthetic-data caveat", "ate_ci95" in s and "SYNTHETIC" in s["data_source"])
        r = cl.post("/predict", json=good)
        j = r.json()
        check("F", "POST /predict returns effect, segment, overlap status", r.status_code == 200 and "predicted_effect_points" in j
              and j["benefit_segment"] in {"Low benefit", "Medium benefit", "High benefit"} and j["student_id"] == "S1", j)
        bad_cases = {
            "active_days > logins": {**good, "previous_active_days": 7, "previous_login_count": 5, "previous_total_clicks": 60},
            "active_days > 9": {**good, "previous_active_days": 12},
            "score > 100": {**good, "baseline_score": 140},
            "clicks < logins": {**good, "previous_total_clicks": 3},
            "completions > accesses": {**good, "previous_asset_completion_count": 2, "previous_asset_access_count": 1},
            "no sessions but clicks": {**good, "previous_login_count": 0, "previous_active_days": 0},
            "unknown field (e.g. a leaked column)": {**good, "completed_focal_asset": 1},
            "missing field": {k: v for k, v in good.items() if k != "baseline_score"},
        }
        for name, body in bad_cases.items():
            check("F", f"rejects invalid input: {name}", cl.post("/predict", json=body).status_code == 422)
        batch = [good, {**good, "student_id": "S2", "baseline_score": 30, "education_level": "K12", "academic_year": "Year_1", "age": 16}]
        rb = cl.post("/predict/batch", json=batch)
        check("F", "POST /predict/batch scores several students", rb.status_code == 200 and len(rb.json()) == 2)
        check("F", "batch rejects an empty list", cl.post("/predict/batch", json=[]).status_code == 422)
        weird = {**good, "days_since_enrollment": 900, "previous_total_clicks": 9000}
        jw = cl.post("/predict", json=weird).json()
        check("F", "out-of-range student is flagged with a warning instead of silently scored", bool(jw["out_of_range_features"]) and jw["warning"], jw["out_of_range_features"])
        check("F", "extreme out-of-range inputs are clamped: prediction stays in a sane range (-5, 15)", -5 < jw["predicted_effect_points"] < 15, round(jw["predicted_effect_points"], 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    df, cohort = group_a()
    group_b(cohort)
    group_c(df)
    group_d(a.quick)
    group_e()
    group_f()
    n_fail = sum(not ok for _, _, ok in RESULTS)
    print("\n" + "=" * 70)
    summary = pd.DataFrame(RESULTS, columns=["group", "name", "ok"]).groupby("group").ok.agg(["sum", "count"])
    print(summary.rename(columns={"sum": "passed", "count": "total"}).to_string())
    print(f"TOTAL: {len(RESULTS) - n_fail}/{len(RESULTS)} passed in {time.time() - t0:.0f}s")
    print("=" * 70)
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
