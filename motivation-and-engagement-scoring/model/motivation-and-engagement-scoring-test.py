"""
motivation-and-engagement-scoring-test.py
=========================================
Verifies the trained model bundle, scoring formulas, lifecycle, and FastAPI service.
Checks and a machine-readable result summary are written to model/test-results.json.

  1. Bundle / schema checks
  2. Reproducible hold-out metrics (2014J) vs metrics stored at training time
  3. Behavioural sanity tests (more inactivity / missed work must not lower risk)
  4. Engagement-score formula checks
  5. API contract tests (FastAPI TestClient, no server needed)
  6. Train/serve parity: /predict/from-events on REAL raw OULAD logs reproduces
     the dataset row exactly (runs if the raw OULAD cache is available)

Run: python model/motivation-and-engagement-scoring-test.py
"""

from __future__ import annotations

import importlib.util
import math
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


prep = _load(ROOT / "data" / "motivation-and-engagement-scoring-dataset-preprocessing.py", "mes_preprocessing")
trainer = _load(ROOT / "model" / "motivation-and-engagement-scoring-train.py", "mes_train")

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def section(title: str) -> None:
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)


def main() -> int:
    bundle = joblib.load(trainer.MODEL_PATH)
    df = pd.read_csv(prep.DATASET_PATH)
    F = bundle["features"]
    model = bundle["model"]
    partitions = trainer.student_level_partitions(df)

    section("1. BUNDLE & SCHEMA")
    check("feature list matches preprocessing", F == prep.FEATURE_COLUMNS)
    check("dataset contains all features + target", set(F + [prep.TARGET_COLUMN]) <= set(df.columns))
    check("no identifier / outcome columns used as features",
          not set(F) & {"enrollment_id", "id_student", "code_module", "code_presentation",
                        "final_result", "date_unregistration", prep.TARGET_COLUMN})
    check("model and evaluation manifest versions match",
          json.loads((ROOT / "data/evaluation-manifest.json").read_text()).get("model_version") ==
          bundle.get("model_version"))
    check("fairness is explicitly not evaluated without approved subgroup labels",
          trainer.evaluate_subgroups(np.array([0, 1]), np.array([0.1, 0.9]), None, 0.5)["status"] == "NOT EVALUATED")
    check("small subgroup samples are suppressed", trainer.evaluate_subgroups(
        np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]),
        ["small"] * 4, 0.5, minimum_n=10)["groups"]["small"]["status"] == "INSUFFICIENT EVIDENCE")
    ci = json.loads((ROOT / "data/evaluation-manifest.json").read_text())["test_evaluation"]["confidence_intervals"]
    check("student-cluster confidence intervals are finite and ordered",
          ci["method"].startswith("200 student-cluster") and
          all(0 <= lo <= hi <= 1 for lo, hi in ci["metrics"].values()))
    t = bundle["thresholds"]
    check("0 < moderate <= high < 1", 0 < t["moderate"] <= t["high"] < 1, f"{t}")

    section("2. REPRODUCIBLE HOLD-OUT EVALUATION")
    te = partitions["test"]
    check("partition assignments reproduce exactly", all(
        set(partitions[k].id_student.astype(int)) == set(bundle["splits"][k]["students"])
        for k in partitions))
    repeated_partitions = trainer.student_level_partitions(df)
    check("same seed and data reproduce the student assignment", all(
        set(partitions[k].id_student.astype(int)) == set(repeated_partitions[k].id_student.astype(int))
        for k in partitions))
    part_ids = {k: set(v.id_student.astype(int)) for k, v in partitions.items()}
    check("all partitions are student-disjoint", all(not (part_ids[a] & part_ids[b])
          for i, a in enumerate(part_ids) for b in list(part_ids)[i + 1:]))
    check("test presentation follows training presentations",
          max(partitions["train"].code_presentation.astype(str)) <
          min(partitions["test"].code_presentation.astype(str)))
    p = model.predict_proba(te[F])[:, 1]
    y = te[prep.TARGET_COLUMN].to_numpy()
    roc, pr = roc_auc_score(y, p), average_precision_score(y, p)
    print(f"  test rows={len(te):,}  ROC-AUC={roc:.4f}  PR-AUC={pr:.4f}  prevalence={y.mean():.4f}")
    check("ROC-AUC matches training report", abs(roc - bundle["test_metrics"]["roc_auc"]) < 1e-4)
    check("PR-AUC is finite and above prevalence", np.isfinite(pr) and pr >= y.mean(), f"lift x{pr / y.mean():.2f}")
    check("probabilities within [0, 1]", (p >= 0).all() and (p <= 1).all())
    check("mean predicted ~ observed rate (calibration)", abs(p.mean() - y.mean()) < 0.01,
          f"pred {p.mean():.4f} vs obs {y.mean():.4f}")

    section("3. BEHAVIOURAL SANITY TESTS")
    samp = te.sample(n=5000, random_state=0)[F].copy()
    base = model.predict_proba(samp)[:, 1].mean()

    inactive = samp.copy()
    inactive[["clicks_last_14d", "active_days_last_14d", "distinct_resources_last_14d", "weeks_active_last_4"]] = 0
    inactive["days_since_last_activity"] = np.maximum(inactive["days_since_last_activity"], 21)
    inactive["longest_inactive_streak"] = np.maximum(inactive["longest_inactive_streak"], 21)
    inactive["clicks_vs_cohort_log"] = -np.log1p(np.expm1(np.log1p(samp["clicks_last_14d"]) - samp["clicks_vs_cohort_log"]))
    inactive["clicks_trend_log"] = -np.log1p(inactive["clicks_prev_14d"])
    r_inactive = model.predict_proba(inactive)[:, 1].mean()
    check("3 weeks of inactivity raises mean risk", r_inactive > base, f"{base:.4f} -> {r_inactive:.4f}")

    missed = samp[samp["assessments_due"] > 0].copy()
    b2 = model.predict_proba(missed)[:, 1].mean()
    missed["assessments_submitted_due"] = 0
    missed["submission_rate"] = 0.0
    missed["missed_assessments"] = missed["assessments_due"]
    r_missed = model.predict_proba(missed)[:, 1].mean()
    check("missing all due assessments raises mean risk", r_missed > b2, f"{b2:.4f} -> {r_missed:.4f}")

    nan_row = samp.iloc[[0]].copy()
    for c in ["submission_rate", "avg_graded_score", "mean_submission_lead_days", "days_to_next_deadline",
              "next_deadline_weight", "forum_click_share_28d", "quiz_click_share_28d"]:
        nan_row[c] = np.nan
    check("model handles not-yet-applicable (NaN) inputs", np.isfinite(model.predict_proba(nan_row)[0, 1]))

    section("3A. POINT-IN-TIME BOUNDARIES")
    e = pd.DataFrame([{"eid": 1, "enrollment_id": "E", "id_student": 1,
                       "code_module": "AAA", "code_presentation": "2014J",
                       "date_registration": 0, "date_unregistration": 56,
                       "module_presentation_length": 100, "num_of_prev_attempts": 0,
                       "studied_credits": 60, "final_result": "Withdrawn"}])
    v = pd.DataFrame([{"eid": 1, "date": d, "id_site": i, "clicks": c,
                       "is_forum": False, "is_quiz": False}
                      for d, i, c in [(14, 1, 2), (15, 1, 3), (28, 2, 4), (29, 3, 100)]])
    a = pd.DataFrame([{"code_module": "AAA", "code_presentation": "2014J",
                       "id_assessment": i, "deadline": d, "weight": 10}
                      for i, d in [(1, 10), (2, 20), (3, 29)]])
    s = pd.DataFrame([{"eid": 1, "id_assessment": i, "date_submitted": d,
                       "is_banked": False, "score": score}
                      for i, d, score in [(1, 14, 70), (2, 15, 90), (3, 29, 80)]])
    f28 = prep.build_snapshot_features(e, v, a, s, [28], require_horizon=False).iloc[0]
    check("event exactly at cutoff is included; future event is excluded",
          f28.clicks_last_14d == 7 and f28.clicks_prev_14d == 2)
    check("duplicate timestamps count once as an active day", f28.active_days_last_14d == 2)
    check("mark exactly 14 days old is known; newer mark is withheld",
          f28.graded_assessments == 1 and f28.avg_graded_score == 70)
    check("future submission and assessment do not enter point-in-time counts",
          f28.assessments_due == 2 and f28.assessments_submitted_due == 2)
    check("withdrawal on T+28 is positive", int(f28[prep.TARGET_COLUMN]) == 1)
    e["date_unregistration"] = 57
    e["final_result"] = "Withdrawn"
    f29 = prep.build_snapshot_features(e, v, a, s, [28], require_horizon=False).iloc[0]
    check("withdrawal after T+28 is negative", int(f29[prep.TARGET_COLUMN]) == 0)
    e["date_unregistration"] = 28
    check("withdrawal at T is not an eligible future outcome",
          prep.build_snapshot_features(e, v, a, s, [28], require_horizon=False).empty)
    check("target horizon is 28 days and marking lag is 14 days",
          prep.HORIZON_DAYS == 28 and prep.MARKING_LAG_DAYS == 14)
    check("dataset rows have unique student/enrolment snapshots",
          not df.duplicated(["enrollment_id", "snapshot_day"]).any())
    check("student IDs are not model features", "id_student" not in F)
    invalid_data = df.drop(columns=[prep.TARGET_COLUMN])
    try:
        prep.validate_dataset(invalid_data)
        schema_rejected = False
    except ValueError:
        schema_rejected = True
    check("dataset schema validation rejects missing target", schema_rejected)

    section("4. ENGAGEMENT-SCORE FORMULAS")
    ref = bundle["engagement_reference"]
    row = te.iloc[0][F].to_dict()
    row.update(days_since_last_activity=7, active_days_last_14d=7, weeks_active_last_4=4, submission_rate=0.5)
    prof = trainer.engagement_profile(row, ref)
    s = prof["sub_scores"]
    check("recency = 100 * 0.5^(7/7) = 50", abs(s["recency"] - 50.0) < 0.05, f"{s['recency']}")
    check("consistency = 100 * (0.5*1 + 0.5*1) = 100", abs(s["consistency"] - 100.0) < 0.05)
    check("persistence = 100 * submission_rate = 50", abs(s["persistence"] - 50.0) < 0.05)
    scores = [trainer.engagement_profile(r, ref)["overall_engagement_score"]
              for r in te.sample(2000, random_state=1)[F].to_dict("records")]
    check("overall engagement always in [0, 100]", min(scores) >= 0 and max(scores) <= 100,
          f"min {min(scores)} max {max(scores)}")
    row["submission_rate"] = float("nan")
    check("persistence omitted when nothing is due",
          trainer.engagement_profile(row, ref)["sub_scores"]["persistence"] is None)
    identical_ref = {"clicks_vs_cohort_log": [2.0] * 101,
                     "distinct_resources_last_14d": [3.0] * 101}
    identical_row = dict(row, clicks_vs_cohort_log=2.0, distinct_resources_last_14d=3)
    check("identical cohort references yield finite midpoint scores",
          trainer.engagement_profile(identical_row, identical_ref)["sub_scores"]["activity"] == 50.5)

    section("5. API CONTRACT TESTS (port 9201 app, in-process)")
    from fastapi.testclient import TestClient
    app_mod = _load(ROOT / "app.py", "mes_app")
    check("app configured for port 9201", app_mod.PORT == 9201)
    with TestClient(app_mod.app) as client:
        r = client.get("/")
        check("GET / reports ready only with model loaded", r.status_code == 200 and
              r.json()["model_loaded"] and r.json()["readiness"] == "ready")
        check("GET /livez", client.get("/livez").status_code == 200)
        check("GET /readyz verifies model and manifest", client.get("/readyz").status_code == 200)
        check("GET /model/info", client.get("/model/info").status_code == 200)
        check("model info marks decision support and fairness limitation",
              client.get("/model/info").json().get("decision_support_only") is True and
              "not established" in client.get("/model/info").json().get("fairness_status", ""))
        check("GET /features documents every feature", set(client.get("/features").json()) == set(F))

        eid = te.iloc[0]["enrollment_id"]
        r = client.get(f"/students/{eid}")
        check("GET /students/{id} returns profile", r.status_code == 200, eid)
        check("GET /students/unknown -> 404", client.get("/students/XXX_0000X_1").status_code == 404)

        agg = {
            "snapshot_day": 70, "module_presentation_length": 262, "date_registration": -40,
            "history_complete": True, "history_coverage_days": 14,
            "num_of_prev_attempts": 0, "studied_credits": 60, "cohort_median_clicks_14d": 60,
            "clicks_before_start": 25,
            "clicks_last_14d": 18, "clicks_prev_14d": 30, "active_days_last_14d": 2, "active_days_prev_14d": 4,
            "distinct_resources_last_14d": 3, "active_days_since_start": 2 + 4 + 2,
            "weeks_active_last_4": 3, "days_since_last_activity": 4, "longest_inactive_streak": 28,
            "forum_clicks_28d": 0, "quiz_clicks_28d": 18,
            "assessments_due": 2, "assessments_submitted_due": 1, "late_submissions": 1,
            "mean_submission_lead_days": -1.0, "days_to_next_deadline": 5, "next_deadline_weight": 20,
            "graded_assessments": 1, "avg_graded_score": 48,
        }
        r1 = client.post("/predict", json=agg)
        check("POST /predict", r1.status_code == 200, r1.text[:120] if r1.status_code != 200 else
              f"risk={r1.json()['withdrawal_risk_28d']} tier={r1.json()['risk_tier']}")
        check("explicit cohort reference is identified in response",
              r1.status_code == 200 and r1.json().get("cohort_reference_source") == "current_cohort_supplied" and
              r1.json().get("cohort_reference_version") == bundle["cohort_reference_version"])
        check("response identifies model version, horizon, and low-precision caution",
              r1.status_code == 200 and r1.json()["model_version"] == bundle["model_version"] and
              r1.json()["prediction_horizon_days"] == 28 and r1.json()["high_risk_precision_in_test"] < 0.2)

        cold = dict(agg, history_complete=False)
        cold_response = client.post("/predict", json=cold).json()
        check("incomplete history abstains with no risk probability",
              cold_response["prediction_status"] == "abstained" and cold_response["withdrawal_risk_28d"] is None and
              cold_response["retryable"] is True)
        sparse = dict(agg, history_coverage_days=7)
        check("history shorter than 14 days abstains", client.post("/predict", json=sparse).json()["prediction_status"] == "abstained")

        fallback = dict(agg)
        fallback.pop("cohort_median_clicks_14d")
        fallback_response = client.post("/predict", json=fallback).json()
        check("historical cohort fallback is explicitly identified",
              fallback_response["prediction_status"] == "scored" and
              fallback_response["cohort_reference_source"] == "historical_training_fallback")

        bad = dict(agg, assessments_submitted_due=5)
        check("POST /predict rejects inconsistent counts (422)", client.post("/predict", json=bad).status_code == 422)
        bad = dict(agg, active_days_last_14d=0)
        check("POST /predict rejects clicks>0 with 0 active days (422)",
              client.post("/predict", json=bad).status_code == 422)
        bad = dict(agg, date_registration=100)
        check("POST /predict rejects registration after prediction cutoff (422)",
              client.post("/predict", json=bad).status_code == 422)
        bad = dict(agg, surprise_private_value="must not echo")
        invalid_response = client.post("/predict", json=bad)
        check("unexpected fields return sanitized structured 422",
              invalid_response.status_code == 422 and invalid_response.json()["detail"]["code"] == "invalid_request" and
              "must not echo" not in invalid_response.text)
        too_large = client.post("/predict", content=b" " * (app_mod.MAX_REQUEST_BYTES + 1),
                                headers={"content-type": "application/json"})
        check("oversized request is rejected with 413", too_large.status_code == 413)

        # Same student expressed as raw logs -> must give identical features and risk
        events = (
            [{"date": -5, "id_site": 1, "clicks": 25, "activity_type": "resource"}]
            + [{"date": d, "id_site": 2, "clicks": 1, "activity_type": "resource"} for d in (20, 30)]
            + [{"date": 43, "id_site": 3, "clicks": 10, "activity_type": "resource"},
               {"date": 45, "id_site": 4, "clicks": 10, "activity_type": "resource"},
               {"date": 50, "id_site": 3, "clicks": 5, "activity_type": "resource"},
               {"date": 55, "id_site": 5, "clicks": 5, "activity_type": "oucontent"}]
            + [{"date": 60, "id_site": 6, "clicks": 9, "activity_type": "quiz"},
               {"date": 66, "id_site": 6, "clicks": 9, "activity_type": "quiz"},
               {"date": 66, "id_site": 7, "clicks": 1, "activity_type": "resource"}]
            + [{"date": 90, "id_site": 8, "clicks": 99, "activity_type": "resource"}]  # future: must be ignored
        )
        ev_payload = {
            k: agg[k] for k in ("snapshot_day", "module_presentation_length", "date_registration",
                                "num_of_prev_attempts", "studied_credits", "cohort_median_clicks_14d")
        }
        ev_payload["history_complete"] = True
        ev_payload["history_coverage_days"] = 14
        ev_payload["events"] = events
        ev_payload["assessments"] = [{"id_assessment": 1, "deadline": 19, "weight": 10},
                                     {"id_assessment": 2, "deadline": 54, "weight": 20},
                                     {"id_assessment": 3, "deadline": 75, "weight": 20}]
        ev_payload["submissions"] = [{"id_assessment": 1, "date_submitted": 20, "score": 48},
                                     {"id_assessment": 3, "date_submitted": 80, "score": 90}]  # future
        r2 = client.post("/predict/from-events", json=ev_payload)
        ok = r2.status_code == 200
        check("POST /predict/from-events", ok, r2.text[:200] if not ok else "")
        if ok:
            f2 = r2.json()["features"]
            print(f"    derived from raw logs: clicks_last_14d={f2['clicks_last_14d']} "
                  f"clicks_prev_14d={f2['clicks_prev_14d']} active_days_last_14d={f2['active_days_last_14d']} "
                  f"days_since_last_activity={f2['days_since_last_activity']} "
                  f"longest_inactive_streak={f2['longest_inactive_streak']}")
            agg2 = dict(agg)
            for k in ("clicks_last_14d", "clicks_prev_14d", "active_days_last_14d", "active_days_prev_14d",
                      "distinct_resources_last_14d", "weeks_active_last_4", "days_since_last_activity",
                      "longest_inactive_streak", "clicks_before_start", "assessments_due",
                      "assessments_submitted_due", "late_submissions", "graded_assessments"):
                agg2[k] = int(f2[k])
            agg2["active_days_since_start"] = int(round(f2["active_day_ratio_since_start"] * 71))
            agg2["quiz_clicks_28d"] = int(round((f2["quiz_click_share_28d"] or 0) * (f2["clicks_last_14d"] + f2["clicks_prev_14d"])))
            agg2["forum_clicks_28d"] = 0
            for k in ("mean_submission_lead_days", "days_to_next_deadline", "next_deadline_weight", "avg_graded_score"):
                agg2[k] = f2[k]
            r3 = client.post("/predict", json=agg2)
            same = r3.status_code == 200 and all(
                (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-3)
                for a, b in ((r3.json()["features"][k], f2[k]) for k in F))
            check("/predict and /predict/from-events agree on every feature", same)
            check("events after snapshot_day are ignored", f2["clicks_last_14d"] < 99 and f2["graded_assessments"] == 1)
            check("mark withheld until marking lag passes",
                  f2["avg_graded_score"] == 48.0, "submitted day 20, known by day 34")

    section("6. TRAIN/SERVE PARITY ON REAL OULAD LOGS")
    cache = prep.CACHE_DIR / "oulad-master" / "data" / "student_vle.rda"
    if not cache.exists():
        print("  [SKIP] raw OULAD cache not found; run the preprocessing script first to enable this test")
    else:
        raw = prep.load_raw_oulad(None)
        clean = prep.clean_tables(raw)
        del raw
        enr = clean["enrollments"]
        targets = te.sample(n=40, random_state=7)
        mism = 0
        with TestClient(app_mod.app) as client:
            for _, tr in targets.iterrows():
                e = enr[enr["enrollment_id"] == tr["enrollment_id"]].iloc[0]
                v = clean["vle"][clean["vle"]["eid"] == e["eid"]]
                s = clean["submissions"][clean["submissions"]["eid"] == e["eid"]]
                a = clean["assessments"][(clean["assessments"]["code_module"] == e["code_module"]) &
                                         (clean["assessments"]["code_presentation"] == e["code_presentation"])]
                cm = float(np.expm1(np.log1p(tr["clicks_last_14d"]) - tr["clicks_vs_cohort_log"]))
                atype = np.where(v["is_forum"], "forumng", np.where(v["is_quiz"], "quiz", "resource"))
                payload = {
                    "snapshot_day": int(tr["snapshot_day"]),
                    "module_presentation_length": int(e["module_presentation_length"]),
                    "date_registration": int(e["date_registration"]),
                    "num_of_prev_attempts": int(e["num_of_prev_attempts"]),
                    "studied_credits": int(e["studied_credits"]),
                    "cohort_median_clicks_14d": cm,
                    "events": [{"date": int(d), "id_site": int(i), "clicks": int(c), "activity_type": str(t)}
                               for d, i, c, t in zip(v["date"], v["id_site"], v["clicks"], atype) if c > 0],
                    "assessments": [{"id_assessment": int(r.id_assessment), "deadline": int(r.deadline),
                                     "weight": float(r.weight)} for r in a.itertuples()],
                    "submissions": [{"id_assessment": int(r.id_assessment), "date_submitted": int(r.date_submitted),
                                     "is_banked": bool(r.is_banked),
                                     "score": None if pd.isna(r.score) else float(r.score)} for r in s.itertuples()],
                }
                r = client.post("/predict/from-events", json=payload)
                if r.status_code != 200:
                    mism += 1
                    print("   ", tr["enrollment_id"], r.text[:200])
                    continue
                got = r.json()["features"]
                for k in F:
                    a_, b_ = got[k], tr[k]
                    if (a_ is None) != pd.isna(b_) or (a_ is not None and abs(a_ - b_) > 1e-3):
                        mism += 1
                        print(f"    mismatch {tr['enrollment_id']} {k}: api={a_} dataset={b_}")
                        break
        check("API rebuilds dataset features from real raw logs (40 students)", mism == 0, f"{mism} mismatches")

    section("SUMMARY")
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"  {len(RESULTS) - len(failed)} passed, {len(failed)} failed")
    for n in failed:
        print(f"   - FAILED: {n}")
    result_path = ROOT / "model" / "test-results.json"
    result_path.write_text(json.dumps({
        "suite": "motivation-and-engagement-scoring-test.py",
        "model_version": bundle.get("model_version", "unknown"),
        "passed": len(RESULTS) - len(failed),
        "failed": len(failed),
        "results": [{"name": n, "passed": ok, "detail": detail} for n, ok, detail in RESULTS],
    }, indent=2) + "\n")
    print(f"  Recorded machine-readable result: {result_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
