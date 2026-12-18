"""
Predictive Mentor Capacity Balancer - tests (results are printed, nothing is saved)

Run:  python model/predictive-mentor-capacity-balancer-test.py
Covers: leakage rules of the preprocessing, dataset sanity, saved model, allocation
invariants and the FastAPI contract (port 9221 app, exercised in-process).
"""
from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pre = load(ROOT / "data" / "predictive-mentor-capacity-balancer-dataset-preprocessing.py", "t_pre")
rec = load(ROOT / "model" / "predictive-mentor-capacity-balancer-recommender.py", "t_rec")
DATASET = ROOT / "data" / "predictive-mentor-capacity-balancer-dataset.csv"
ROSTER = ROOT / "data" / "predictive-mentor-capacity-balancer-mentor-dataset.csv"
MODEL = ROOT / "model" / "predictive-mentor-capacity-balancer-model.pkl"

RESULTS = []


def test(fn):
    try:
        fn()
        RESULTS.append((fn.__name__, True, ""))
        print(f"PASS  {fn.__name__}")
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((fn.__name__, False, repr(exc)))
        print(f"FAIL  {fn.__name__}: {exc!r}")
        traceback.print_exc()
    return fn


# ---------------------------------------------------------------- tiny OULAD fixture
def tiny_tables() -> dict:
    key = {"code_module": "AAA", "code_presentation": "2014J"}
    courses = pd.DataFrame([{**key, "module_presentation_length": 100}])
    info = pd.DataFrame([
        {**key, "id_student": 1, "highest_education": "A Level or Equivalent", "num_of_prev_attempts": 0,
         "studied_credits": 60, "final_result": "Pass"},
        {**key, "id_student": 2, "highest_education": "HE Qualification", "num_of_prev_attempts": 1,
         "studied_credits": 60, "final_result": "Withdrawn"},   # leaves on day 30, before the snapshot
        {**key, "id_student": 3, "highest_education": "HE Qualification", "num_of_prev_attempts": 0,
         "studied_credits": 120, "final_result": "Withdrawn"},  # leaves on day 80, after the snapshot
    ])
    reg = pd.DataFrame([
        {**key, "id_student": 1, "date_registration": -20, "date_unregistration": np.nan},
        {**key, "id_student": 2, "date_registration": -10, "date_unregistration": 30},
        {**key, "id_student": 3, "date_registration": -5, "date_unregistration": 80},
    ])
    assessments = pd.DataFrame([
        {**key, "id_assessment": 10, "assessment_type": "TMA", "date": 20, "weight": 10},
        {**key, "id_assessment": 11, "assessment_type": "TMA", "date": 45, "weight": 20},
        {**key, "id_assessment": 12, "assessment_type": "TMA", "date": 70, "weight": 30},
    ])
    sa = pd.DataFrame([
        {"id_assessment": 10, "id_student": 1, "date_submitted": 18, "is_banked": 0, "score": 80},
        {"id_assessment": 11, "id_student": 1, "date_submitted": 48, "is_banked": 0, "score": 20},  # inside grading lag
        {"id_assessment": 12, "id_student": 1, "date_submitted": 65, "is_banked": 0, "score": 99},  # after snapshot
    ])
    vle = pd.DataFrame([{"id_site": 1, **key, "activity_type": "forumng"},
                        {"id_site": 2, **key, "activity_type": "quiz"}])
    svle = pd.DataFrame([
        {"id_student": 1, **key, "id_site": 1, "date": 40, "sum_click": 5},
        {"id_student": 1, **key, "id_site": 2, "date": 50, "sum_click": 7},
        {"id_student": 1, **key, "id_site": 1, "date": 60, "sum_click": 1000},   # future click
        {"id_student": 2, **key, "id_site": 1, "date": 10, "sum_click": 3},
    ])
    return {"courses": courses, "student_info": info, "registration": reg, "assessments": assessments,
            "student_assessment": sa, "vle": vle, "student_vle": svle}


@test
def preprocessing_excludes_students_who_already_left():
    ds = pre.build_dataset(tiny_tables(), fractions=(0.5,), verbose=False)
    assert set(ds.id_student) == {1, 3}, set(ds.id_student)
    assert ds.set_index("id_student").loc[3, pre.TARGET] == 1   # leaves later -> still a valid positive


@test
def preprocessing_ignores_events_after_snapshot():
    r = pre.build_dataset(tiny_tables(), fractions=(0.5,), verbose=False).set_index("id_student").loc[1]
    assert r.total_clicks == 12, r.total_clicks                  # 5 + 7, not the 1000-click future event
    assert r.assessments_submitted == 2                          # day-65 submission is invisible
    assert r.assessments_due == 2 and r.missed_assessments == 0


@test
def preprocessing_applies_grading_lag():
    r = pre.build_dataset(tiny_tables(), fractions=(0.5,), verbose=False).set_index("id_student").loc[1]
    assert r.graded_assessments == 1 and r.avg_score == 80       # day-48 score (20) not yet released
    r2 = pre.build_dataset(tiny_tables(), fractions=(0.5,), grading_lag=0, verbose=False).set_index("id_student").loc[1]
    assert r2.graded_assessments == 2 and r2.avg_score == 50


@test
def preprocessing_formulas():
    r = pre.build_dataset(tiny_tables(), fractions=(0.5,), verbose=False).set_index("id_student").loc[1]
    assert abs(r.weighted_completion_rate - 1.0) < 1e-9          # (10+20)/(10+20)
    assert abs(r.mean_submission_delay_days - ((18 - 20) + (48 - 45)) / 2) < 1e-9
    assert abs(r.late_submission_rate - 0.5) < 1e-9
    assert r.days_since_last_activity == 0 and r.active_days == 2
    assert r.longest_inactive_gap_days == 40                     # days 0..39 inactive
    assert np.isnan(r.score_trend_per_30d)                       # one graded score: no slope
    assert r.registration_lead_days == 20


@test
def student_without_activity_is_not_zero_filled_for_scores():
    r = pre.build_dataset(tiny_tables(), fractions=(0.5,), verbose=False).set_index("id_student").loc[3]
    assert r.total_clicks == 0 and r.days_since_last_activity == 50
    assert np.isnan(r.avg_score) and r.assessment_completion_rate == 0
    assert r.missed_assessments == 2


# ---------------------------------------------------------------- dataset
@test
def dataset_has_no_forbidden_or_demographic_features():
    banned = {"gender", "disability", "region", "imd_band", "age_band", "final_result", "code_module",
              "historical_course_failure_rate", "enrollment_growth_rate", "course_enrollment_count"}
    assert not banned & set(pre.FEATURES)
    df = pd.read_csv(DATASET)
    assert set(pre.FEATURES) <= set(df.columns)
    assert not df.duplicated(["id_student", "code_module", "code_presentation", "snapshot_fraction"]).any()


@test
def dataset_every_feature_is_documented_with_source_and_formula():
    assert all(len(v) == 2 and v[0] and v[1] for v in pre.FEATURE_CATALOG.values())


@test
def dataset_no_single_feature_predicts_target_almost_perfectly():
    from sklearn.metrics import roc_auc_score
    df = pd.read_csv(DATASET).sample(20000, random_state=0)
    worst = max(max(a, 1 - a) for a in (roc_auc_score(df[pre.TARGET], df[f].fillna(df[f].median())) for f in pre.FEATURES))
    assert worst < 0.95, worst


# ---------------------------------------------------------------- model
@test
def model_bundle_is_complete_and_honest():
    b = joblib.load(MODEL)
    assert b["features"] == pre.FEATURES and 0.05 <= b["threshold"] <= 0.95
    assert 0.80 <= b["test_metrics"]["roc_auc"] <= 0.95, b["test_metrics"]   # > 0.95 would signal leakage


@test
def model_probabilities_are_valid_and_ordered_sensibly():
    b = joblib.load(MODEL)
    df = pd.read_csv(DATASET).sample(3000, random_state=1)
    p = rec.score_students(b, df)["risk_probability"]
    assert p.between(0, 1).all()
    inactive = df[(df.days_since_last_activity > 30) & (df.assessment_completion_rate < 0.4)]
    engaged = df[(df.days_since_last_activity < 3) & (df.assessment_completion_rate > 0.95)]
    assert len(inactive) > 20 and len(engaged) > 20
    assert p[inactive.index].mean() > p[engaged.index].mean() + 0.3


@test
def scoring_rejects_impossible_input():
    b = joblib.load(MODEL)
    row = pd.read_csv(DATASET).head(1).copy()
    bad = row.copy(); bad["avg_score"] = 140
    for broken in (bad, row.drop(columns=["total_clicks"]), row.assign(total_clicks=np.nan)):
        try:
            rec.score_students(b, broken)
        except ValueError:
            continue
        raise AssertionError("invalid row accepted")


# ---------------------------------------------------------------- allocation
def roster(n=6, cap=3):
    return pd.DataFrame({"mentor_id": [f"M{i}" for i in range(n)], "specialization": ["AAA", "BBB"] * (n // 2),
                         "secondary_specialization": "", "experience_years": [2, 20] * (n // 2),
                         "max_student_capacity": cap, "current_assigned_students": 0})


@test
def allocation_never_exceeds_capacity_and_assigns_each_student_once():
    s = pd.DataFrame({"student_id": range(40), "course_code": ["AAA", "BBB"] * 20,
                      "risk_probability": np.linspace(0.3, 0.99, 40)})
    out = rec.allocate_mentors(s, roster(), 0.3)
    a = out["assignments"]
    assert a.student_id.is_unique and (out["mentor_load"].total_assigned <= out["mentor_load"].max_student_capacity).all()
    assert out["summary"]["allocated"] == 18 and out["summary"]["unallocated"] == 22


@test
def highest_risk_students_are_served_first_when_capacity_is_short():
    s = pd.DataFrame({"student_id": range(30), "course_code": "AAA", "risk_probability": np.linspace(0.31, 0.99, 30)})
    a = rec.allocate_mentors(s, roster(), 0.3)["assignments"]
    served = a[a.status == "allocated"].risk_probability.min()
    dropped = a[a.status == "unallocated"].risk_probability.max()
    assert served > dropped


@test
def specialist_match_and_threshold_and_existing_caseload_are_respected():
    s = pd.DataFrame({"student_id": [1, 2, 3], "course_code": ["AAA", "BBB", "AAA"], "risk_probability": [0.9, 0.8, 0.1]})
    m = roster(); m.loc[0, "current_assigned_students"] = 3        # M0 (AAA) already full
    out = rec.allocate_mentors(s, m, 0.5)
    a = out["assignments"].set_index("student_id")
    a.index = a.index.astype(int)
    assert 3 not in a.index                                         # below threshold, not allocated
    assert a.loc[1, "mentor_id"] != "M0"                            # full mentor is skipped
    assert m.set_index("mentor_id").loc[a.loc[2, "mentor_id"], "specialization"] == "BBB"


@test
def high_risk_student_prefers_experienced_mentor_among_equal_specialists():
    m = pd.DataFrame({"mentor_id": ["junior", "senior"], "specialization": "AAA", "secondary_specialization": "",
                      "experience_years": [1, 25], "max_student_capacity": 5, "current_assigned_students": 0})
    s = pd.DataFrame({"student_id": [1], "course_code": "AAA", "risk_probability": [0.95]})
    assert rec.allocate_mentors(s, m, 0.5)["assignments"].mentor_id.iloc[0] == "senior"


@test
def allocation_validates_inputs():
    s = pd.DataFrame({"student_id": [1, 1], "course_code": "AAA", "risk_probability": [0.9, 0.9]})
    for args in ((s, roster()), (s.drop_duplicates("student_id").assign(risk_probability=1.4), roster()),
                 (s.drop_duplicates("student_id"), roster().assign(current_assigned_students=9))):
        try:
            rec.allocate_mentors(*args, 0.5)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")


@test
def demand_outlook_formulas():
    p = np.array([0.1, 0.5, 0.9, 0.9])
    o = rec.demand_outlook(p, 0.5, roster())
    assert o["flagged_now"] == 3 and abs(o["expected_at_risk_by_course_end"] - 2.4) < 1e-9
    lo, hi = o["expected_at_risk_90pct_interval"]
    assert lo < 2.4 < hi


# ---------------------------------------------------------------- API
@test
def api_contract():
    from fastapi.testclient import TestClient
    app_mod = load(ROOT / "app.py", "t_app")
    assert app_mod.PORT == 9221
    c = TestClient(app_mod.app)
    assert c.get("/health").json()["status"] == "ok"
    feats = c.get("/features").json()
    assert feats["count"] == len(pre.FEATURES) and all(f["calculation"] for f in feats["features"])

    df = pd.read_csv(DATASET)
    df = df[(df.code_presentation == "2014J") & (df.snapshot_fraction == 0.5)].sample(300, random_state=2)
    students = []
    for _, r in df.iterrows():
        d = {"student_id": int(r.id_student), "course_code": r.code_module}
        d.update({f: (None if pd.isna(r[f]) else float(r[f])) for f in pre.FEATURES})
        students.append(d)
    r = c.post("/predict-risk", json={"students": students[:5]})
    assert r.status_code == 200 and len(r.json()["students"]) == 5
    assert all(0 <= s["risk_probability"] <= 1 for s in r.json()["students"])

    r = c.post("/allocate-mentors", json={"students": students})
    body = r.json()
    assert r.status_code == 200 and body["summary"]["allocated"] + body["summary"]["unallocated"] == body["summary"]["students_flagged"]
    r = c.post("/forecast-demand", json={"students": students})
    assert r.status_code == 200 and r.json()["flagged_now"] >= 0

    bad = dict(students[0]); bad["avg_score"] = 500
    assert c.post("/predict-risk", json={"students": [bad]}).status_code == 422
    assert c.post("/predict-risk", json={"students": []}).status_code == 422


if __name__ == "__main__":
    passed = sum(ok for _, ok, _ in RESULTS)
    print(f"\n{passed}/{len(RESULTS)} tests passed")
    sys.exit(0 if passed == len(RESULTS) else 1)
