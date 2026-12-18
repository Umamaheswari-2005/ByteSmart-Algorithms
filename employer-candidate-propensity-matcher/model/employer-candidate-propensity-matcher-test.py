#!/usr/bin/env python3
"""
Employer-candidate propensity matcher - validation suite
========================================================

    python model/employer-candidate-propensity-matcher-test.py

Everything is printed to the terminal (nothing is written to disk). Exit code 1 if any
hard check fails.  Sections:

  1  artefact & dataset integrity
  2  leakage audit (columns, split, label-shuffle, single-feature power, time order)
  3  parser audit against the generator's hidden ground truth
  4  scoring/training parity
  5  reproducibility and performance gates on the untouched test period
  6  behavioural tests (monotonicity, invariance, garbage input)
  7  robustness (typos, keyword-stuffing attack)  - weaknesses are reported, not hidden
"""
from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


core = _load("ecpm_core_test", HERE / "employer-candidate-propensity-matcher-train.py")
gen = _load("ecpm_generator_test", ROOT / "data" / "employer-candidate-propensity-matcher-synthetic-dataset-generator.py")

RESULTS: list[tuple[bool, str]] = []


def check(ok: bool, label: str, detail: str = "") -> bool:
    RESULTS.append((bool(ok), label))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  -> {detail}" if detail else ""))
    return bool(ok)


def info(label: str, detail: str = "") -> None:
    print(f"  [INFO] {label}" + (f"  -> {detail}" if detail else ""))


def section(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ---------------------------------------------------------------- fixtures
JD = """Job Title: Python Backend Developer
Experience Required: 2-4 years

Required Skills:
- Python
- Django
- REST APIs
- PostgreSQL
- Docker

Preferred Skills:
- AWS

Education: Bachelor's degree in Computer Science"""
STRONG = ("Backend Developer\n3 years of experience.\nSkills: Python, Django, REST APIs, PostgreSQL, Docker, AWS, Git\n"
          "Work Experience:\nBackend Developer at Acme Labs (2022-2025)\n  - Built APIs with Django and PostgreSQL\nEducation: B.Tech in Computer Science")
WEAK = "Accountant\n3 years of experience.\nSkills: Tally, GST, Excel, Auditing\nWork Experience:\nAccountant at Acme Labs (2022-2025)\n  - Prepared GST returns\nEducation: B.Com"


def main() -> int:
    t0 = time.time()
    section("1. ARTEFACT & DATASET INTEGRITY")
    check(core.MODEL_PKL.exists(), "model pkl exists", core.MODEL_PKL.name)
    bundle = core.load_bundle()
    check(bundle["features"] == core.FEATURES, "bundle feature list == code feature list (no schema drift)")
    check(set(bundle) >= {"model", "calibrator", "tfidf", "base_rate", "bands", "versions", "test_metrics"}, "bundle has every required component")
    df = core.load_dataset()
    check(df["application_id"].is_unique, "application_id unique")
    check(df["hired"].isin([0, 1]).all(), "target is binary")
    check(0.01 < df["hired"].mean() < 0.12, "hire rate is in a realistic range (1-12 %)", f"{df['hired'].mean():.2%}")
    check((df.groupby(core.job_group_keys(df))["hired"].sum() <= 3).all(), "no job-description group has more hires than the maximum number of openings (3)")
    check(df["experience_years"].between(0, 60).all(), "experience_years within 0-60")
    check((df["expected_salary"].dropna() > 0).all() and (df["salary_budget_max"].dropna() > 0).all(), "salary values positive")
    check(df["resume_text"].str.len().between(50, 20000).all() and df["job_description"].str.len().between(50, 20000).all(), "text lengths sane")
    info("missing share", ", ".join(f"{c}={df[c].isna().mean():.0%}" for c in ("expected_salary", "salary_budget_max", "notice_period_days")))
    hired_by_stage = df.groupby("final_stage")["hired"].sum().to_dict()
    check(set(k for k, v in hired_by_stage.items() if v > 0) == {"hired"}, "hired == final_stage 'hired' only")

    section("2. LEAKAGE AUDIT")
    check(not set(core.FEATURES) & set(core.LEAKAGE_COLUMNS), "no outcome / identifier column is a feature", f"leakage columns: {core.LEAKAGE_COLUMNS}")
    check(set(core.RAW_COLUMNS).isdisjoint({"final_stage", "hired"}), "raw model inputs exclude final_stage and hired")
    tr_m, va_m, te_m = core.split_by_job_time(df)
    tr, va, te = df[tr_m].reset_index(drop=True), df[va_m].reset_index(drop=True), df[te_m].reset_index(drop=True)
    tr_groups, va_groups, te_groups = core.job_group_keys(tr), core.job_group_keys(va), core.job_group_keys(te)
    check(not (set(tr_groups) & set(te_groups)) and not (set(tr_groups) & set(va_groups)) and not (set(va_groups) & set(te_groups)),
          "no job-description group appears in more than one split (group split)")
    first = pd.Series(df["applied_date"].to_numpy(), index=core.job_group_keys(df)).groupby(level=0).min()
    check(first.loc[tr_groups.unique()].max() <= first.loc[va_groups.unique()].min() <= first.loc[te_groups.unique()].min(),
          "splits are chronological (train < validation < test by job-description group posting date)")
    tf = bundle["tfidf"]
    # fitted vocabulary must be derivable from the training period only
    refit = core.fit_tfidf(tr["resume_text"], tr["job_description"])
    check(set(refit.vocabulary_) == set(tf.vocabulary_), "TF-IDF vocabulary equals one fitted on the training period only")
    Xtr, _ = core.build_feature_frame(tr, tf)
    Xte, _ = core.build_feature_frame(te, tf)
    ytr, yte = tr["hired"].to_numpy(), te["hired"].to_numpy()
    singles = {f: roc_auc_score(ytr, Xtr[f].fillna(Xtr[f].median())) for f in core.FEATURES}
    worst = max(((max(a, 1 - a), f) for f, a in singles.items()))
    check(worst[0] < 0.90, "no single feature predicts the outcome on its own (AUC < 0.90)", f"max {worst[1]}={worst[0]:.3f}")
    corr = Xtr.fillna(Xtr.median()).corrwith(pd.Series(ytr)).abs().max()
    check(corr < 0.6, "max |corr(feature, hired)| < 0.6", f"{corr:.3f}")
    auc_shuf = float(np.mean([roc_auc_score(yte, core.make_xgb(dict(max_depth=3), False, n_estimators=150).fit(
        Xtr, np.random.default_rng(seed).permutation(ytr)).predict_proba(Xte)[:, 1]) for seed in (1, 2, 3)]))
    check(abs(auc_shuf - 0.5) < 0.06, "label-shuffle control gives AUC ~0.5 (mean of 3 shuffles; pipeline cannot see the answer)", f"AUC={auc_shuf:.3f}")
    # features must not depend on the outcome: recompute with outcome columns removed
    X_noout, _ = core.build_feature_frame(te.drop(columns=["final_stage", "hired"]), tf)
    check(np.allclose(Xte.to_numpy(), X_noout.to_numpy(), equal_nan=True), "features are identical when final_stage / hired are removed from the input")
    banned = [c for c in core.FEATURES if {"name", "gender", "age", "photo", "address", "college", "length", "city"} & set(c.split("_"))]
    check(not banned, "no demographic or text-length proxy features", str(banned))

    section("3. PARSER AUDIT vs GENERATOR GROUND TRUTH (150 fresh jobs, unseen seed)")
    g = gen.generate(n_jobs=150, median_pool=12, seed=123)

    def canon(names) -> set[str]:
        out = set()
        for n in names:
            out |= core.find_skills(n)
        return out

    tp = fp = fn = oov = tot = 0
    jd_rec = jd_tot = pref_rec = pref_tot = jd_fp = 0
    for listed, resume_text in zip(g["_listed"], g["resume_text"]):
        truth = canon(listed)
        tot += len(listed)
        oov += sum(1 for s in listed if not core.find_skills(s))
        found = core.find_skills(core.skill_text(resume_text))
        tp += len(found & truth)
        fp += len(found - truth)
        fn += len(truth - found)
    for jd_text, req, pref in g[["job_description", "_required", "_preferred"]].drop_duplicates(subset=["job_description"]).itertuples(index=False):
        pj = core.parse_job(jd_text)
        tr_req, tr_pref = canon(req), canon(pref)
        jd_fp += len(pj["required"] - tr_req - canon(pref))
        jd_rec += len(tr_req & pj["required"])
        jd_tot += len(tr_req)
        pref_rec += len(tr_pref & pj["preferred"])
        pref_tot += len(tr_pref)
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    check(prec >= 0.97, "resume skill extraction precision >= 0.97", f"{prec:.3f}")
    check(rec >= 0.90, "resume skill extraction recall >= 0.90 (typos & long-tail lower it)", f"{rec:.3f}")
    info("skills the lexicon does not know (ignored by design)", f"{oov / tot:.1%} of listed skills")
    check(jd_rec / jd_tot >= 0.97, "JD required-skill recall >= 0.97", f"{jd_rec / jd_tot:.3f}")
    check(jd_fp / max(1, jd_rec + jd_fp) <= 0.03, "JD required-skill false-positive share <= 3 %", f"{jd_fp / max(1, jd_rec + jd_fp):.3f}")
    check(pref_rec / pref_tot >= 0.85, "JD preferred-skill recall (correct required/preferred split) >= 0.85", f"{pref_rec / pref_tot:.3f}")
    jd_u = g.drop_duplicates(subset=["job_description"])
    parsed = [core.parse_job(t) for t in jd_u["job_description"]]
    mins = np.array([p["req_min"] for p in parsed])
    found_exp = ~np.isnan(mins)
    acc_exp = np.mean(mins[found_exp] == jd_u["_req_min"].to_numpy()[found_exp])
    check(acc_exp >= 0.98, "JD minimum-experience parse accuracy >= 0.98", f"{acc_exp:.3f} (stated in {found_exp.mean():.0%} of JDs; rest are NaN by design)")
    edu_truth = jd_u["_req_edu"].to_numpy(dtype=float)
    edu_pred = np.array([p["req_edu"] for p in parsed])
    edu_truth = np.where(edu_truth < 0, np.nan, edu_truth)
    both = ~np.isnan(edu_truth) & ~np.isnan(edu_pred)
    check(np.mean(edu_truth[both] == edu_pred[both]) >= 0.95 and (np.isnan(edu_truth) == np.isnan(edu_pred)).mean() >= 0.95,
          "JD education requirement parse accuracy >= 0.95", f"{np.mean(edu_truth[both] == edu_pred[both]):.3f}")
    res_edu = g["resume_text"].map(core.parse_resume_education)
    check((res_edu == g["_edu_level"]).mean() >= 0.95, "resume education level parse accuracy >= 0.95", f"{(res_edu == g['_edu_level']).mean():.3f}")
    ry = g["resume_text"].map(core.parse_resume_experience)
    ok_y = ~ry.isna()
    check(np.isclose(ry[ok_y], g["experience_years"][ok_y]).mean() >= 0.99, "resume years-of-experience parse accuracy >= 0.99", f"stated in {ok_y.mean():.0%} of resumes")
    title_ok = np.mean([core.derive_job_title(j).lower() == t.lower() for j, t in zip(jd_u["job_description"], jd_u["job_title"])])
    check(title_ok >= 0.90, "job title derived from JD text matches the real title >= 0.90", f"{title_ok:.3f}")

    section("4. TRAIN / SERVE PARITY")
    sample = te.sample(200, random_state=3)
    X_batch, _ = core.build_feature_frame(sample, tf)
    p_batch = core.predict_proba_bundle(bundle, X_batch)
    singles_out = core.score_records(bundle, sample[core.RAW_COLUMNS].to_dict("records"))
    p_single = np.array([r["probability"] for r in singles_out])
    check(np.allclose(p_batch, p_single, atol=1e-12), "serving path (score_records) == training path, 200 rows", f"max diff {np.abs(p_batch - p_single).max():.2e}")
    one = core.score_records(bundle, [sample[core.RAW_COLUMNS].iloc[0].to_dict()])[0]["probability"]
    check(math.isclose(one, p_batch[0], abs_tol=1e-12), "scoring one row alone gives the same value as scoring it inside a batch")
    check(np.all((p_batch > 0) & (p_batch < 1)), "probabilities strictly inside (0, 1)")

    section("5. REPRODUCIBILITY & PERFORMANCE GATES (test period)")
    p_te = core.predict_proba_bundle(bundle, Xte)
    m = core.metrics(yte, p_te)
    stored = bundle["test_metrics"]
    check(all(math.isclose(m[k], stored[k], rel_tol=1e-6, abs_tol=1e-9) for k in m), "metrics recomputed from the CSV equal the ones stored at training time", core.fmt(m))
    base = yte.mean()
    check(m["pr_auc"] > 3 * base, "PR-AUC at least 3x the random baseline", f"{m['pr_auc']:.3f} vs {base:.3f}")
    rk = core.ranking_metrics(te, p_te)
    check(rk["hit_at_k"] > rk["random_hit_at_k"] + 0.30, "per-job hit@3 beats random by >= 30 points", f"{rk['hit_at_k']:.3f} vs {rk['random_hit_at_k']:.3f}")
    tab, ece = core.calibration_table(yte, p_te)
    check(ece < 0.02, "expected calibration error < 0.02", f"ECE={ece:.4f}")
    check(abs(p_te.mean() - yte.mean()) < 0.01, "mean predicted probability matches observed hire rate", f"{p_te.mean():.4f} vs {yte.mean():.4f}")
    info("ROC-AUC is inflated by clearly irrelevant applicants; PR-AUC and hit@3 are the honest figures", f"ROC-AUC={m['roc_auc']:.3f}")

    section("6. BEHAVIOURAL TESTS")

    def prob(resume: str, jd: str = JD, **kw) -> float:
        rec = dict(resume_text=resume, job_description=jd, job_title="Python Backend Developer", **kw)
        return core.score_records(bundle, [rec])[0]["probability"]

    p_strong, p_weak = prob(STRONG, experience_years=3), prob(WEAK, experience_years=3)
    check(p_strong > 5 * p_weak and p_strong > bundle["base_rate"], "relevant strong resume scores far above an off-role resume", f"{p_strong:.3f} vs {p_weak:.4f}")
    req = ["Python", "Django", "REST APIs", "PostgreSQL", "Docker"]
    seq = []
    for k in range(len(req), -1, -1):
        resume = f"Backend Developer\n3 years of experience.\nSkills: {', '.join(req[:k] + ['Git'])}\nEducation: B.Tech in Computer Science"
        seq.append(prob(resume, experience_years=3))
    check(all(a >= b - 0.01 for a, b in zip(seq, seq[1:])), "removing required skills one by one never raises the score", " > ".join(f"{x:.3f}" for x in seq))
    check(prob(STRONG, experience_years=3) > prob(STRONG, experience_years=0), "below-minimum experience scores lower than in-range experience")
    check(prob(STRONG, experience_years=3, expected_salary=80000, salary_budget_max=100000) > prob(STRONG, experience_years=3, expected_salary=160000, salary_budget_max=100000),
          "expected salary far above budget lowers the score")
    check(prob(STRONG, experience_years=3, notice_period_days=0) >= prob(STRONG, experience_years=3, notice_period_days=90), "90-day notice does not score above immediate joining")
    check(prob(STRONG, experience_years=3, application_source="referral") > prob(STRONG, experience_years=3, application_source="job_board"), "referral scores above job board (known real-world effect)")
    check(abs(prob(STRONG.upper(), experience_years=3) - p_strong) < 1e-6, "upper-casing the resume does not change the score")
    lines = STRONG.split("\n")
    male, female = "\n".join(lines[:1] + ["Name: Rahul Sharma"] + lines[1:]), "\n".join(lines[:1] + ["Name: Priya Nair"] + lines[1:])
    check(abs(prob(male, experience_years=3) - prob(female, experience_years=3)) < 0.003, "swapping candidate name (gender/ethnicity proxy) does not change the score")
    bullets = STRONG.replace("Skills: Python, Django, REST APIs, PostgreSQL, Docker, AWS, Git", "Skills:\n* Python\n* Django\n* REST APIs\n* PostgreSQL\n* Docker\n* AWS\n* Git")
    check(abs(prob(bullets, experience_years=3) - p_strong) < 0.02, "bullet vs comma formatting of the skills section gives the same score", f"diff {abs(prob(bullets, experience_years=3) - p_strong):.4f}")
    check(abs(prob(STRONG, jd=JD.replace("\n", "\n\n  "), experience_years=3) - p_strong) < 0.02, "extra whitespace in the JD gives the same score")
    ex = core.score_records(bundle, [dict(resume_text=STRONG, job_description=JD)])[0]
    check(ex["features"]["experience_years"] == 3.0, "experience is parsed from the resume when the form field is missing")
    garbage = core.score_records(bundle, [dict(resume_text="lorem ipsum dolor sit amet consectetur", job_description="blah blah blah blah blah blah blah")])[0]
    check(0 < garbage["probability"] < bundle["base_rate"] and len(garbage["warnings"]) >= 2, "garbage input -> low score and explicit warnings", "; ".join(garbage["warnings"][:2]))
    t1 = time.time()
    big = core.score_records(bundle, [dict(resume_text=(STRONG + "\n") * 150, job_description=JD * 20)])[0]
    check(time.time() - t1 < 3 and math.isfinite(big["probability"]), "30k-character inputs are scored in < 3 s", f"{time.time() - t1:.2f}s")
    t1 = time.time()
    core.score_records(bundle, [dict(resume_text=STRONG, job_description=JD, experience_years=3)] * 100)
    info("latency", f"{(time.time() - t1) * 10:.1f} ms per scored application (batch of 100)")

    section("7. ROBUSTNESS (weaknesses are reported, not hidden)")
    rng = np.random.default_rng(5)

    def typo(text: str, rate: float) -> str:
        words = text.split(" ")
        return " ".join((w[:i] + w[i + 1:] if len(w) > 4 and rng.random() < rate and (i := int(rng.integers(1, len(w) - 1))) else w) for w in words)

    noisy = te.assign(resume_text=te["resume_text"].map(lambda t: typo(t, 0.10)))
    Xn, _ = core.build_feature_frame(noisy, tf)
    pn = core.predict_proba_bundle(bundle, Xn)
    drop = m["pr_auc"] - average_precision_score(yte, pn)
    check(drop < 0.10, "10 % random typos cost less than 0.10 PR-AUC", f"PR-AUC {m['pr_auc']:.3f} -> {average_precision_score(yte, pn):.3f}")
    hold_groups = core.job_group_keys(te)
    hold = te[hold_groups.isin(hold_groups.drop_duplicates().iloc[:40])] 
    p_all = pd.Series(core.predict_proba_bundle(bundle, core.build_feature_frame(hold, tf)[0]), index=hold.index)
    attacked, base_ranks, new_ranks = [], [], []
    for group_key, grp in hold.groupby(core.job_group_keys(hold)):
        if len(grp) < 8:
            continue
        worst_idx = p_all[grp.index].nsmallest(3).index
        kw = ", ".join(sorted(core.parse_job(grp["job_description"].iloc[0])["required"]))
        mod = grp.copy()
        mod.loc[worst_idx, "resume_text"] = mod.loc[worst_idx, "resume_text"] + f"\nSkills: {kw}"
        p_mod = core.predict_proba_bundle(bundle, core.build_feature_frame(mod, tf)[0])
        s_mod = pd.Series(p_mod, index=mod.index)
        base_ranks += list(p_all[grp.index].rank(ascending=False)[worst_idx])
        new_ranks += list(s_mod.rank(ascending=False)[worst_idx])
        attacked.append(len(grp))
    jump = np.mean(base_ranks) - np.mean(new_ranks)
    info("KEYWORD-STUFFING ATTACK on the 3 weakest applicants per job-description group",
         f"mean rank {np.mean(base_ranks):.1f} -> {np.mean(new_ranks):.1f} of ~{np.mean(attacked):.0f} (moves up {jump:.1f} places). "
         "Skill text alone can be gamed; mitigate with verified skills / assessments on real data.")
    check(np.mean(new_ranks) > 0.35 * np.mean(attacked), "stuffed resumes do not jump into the top third on average (title, experience and education still count)",
          f"stuffed mean rank {np.mean(new_ranks):.1f} of {np.mean(attacked):.0f}")

    section("SUMMARY")
    failed = [l for ok, l in RESULTS if not ok]
    print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed in {time.time() - t0:.0f}s")
    for l in failed:
        print(f"  FAILED: {l}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
