"""
Tests - Faculty Burnout Risk classifier. Everything is printed; nothing is saved.

Run (after generating data and training):
    python model/faculty-burnout-risk-test.py

Sections
  A. Artifact contract           (bundle fields, classes, versions)
  B. Formula unit tests          (hand-calculated expectations)
  C. Dataset business rules      (committed CSV + generator re-validation)
  D. Scenario & monotonicity     (best / normal / worst, dose-response)
  E. Fresh out-of-sample data    (new seed -> true generalisation check on synthetic data)
  F. API tests                   (validation, single, batch)  [needs httpx]
Exit code is non-zero if any check fails.
"""

import importlib.util
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, recall_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
warnings.filterwarnings("ignore")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


train = load_module(HERE / "faculty-burnout-risk-train.py", "fb_train")
gen = load_module(ROOT / "data" / "faculty-burnout-risk-synthetic-dataset-generator.py", "fb_gen")

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def record(**over) -> dict:
    base = dict(
        Appointment_Type="Tenure-Track", Years_of_Service=10, Sections_Taught=3,
        Credit_Hours_Taught=9, Course_Contact_Hours=10, Student_Headcount=100,
        Distinct_Course_Levels=2, Course_Preparations=3, New_Course_Preparations=1,
        LMS_Instructor_Actions_Per_Week=100, Assigned_Undergraduate_Advisees=12,
        Committee_Leadership_Roles=1, Overload_Semesters_Last_6=1,
        TA_Support_Hours_Per_Week=5, Active_Funded_Grants=1,
    )
    base.update(over)
    return base


def predict(bundle, rows):
    raw = pd.DataFrame(rows)
    proba = bundle["model"].predict_proba(train.engineer_features(raw))
    labels = train.decide_risk(proba, bundle["classes"], bundle["high_alert_threshold"])
    return proba, labels


def main() -> None:
    print("=" * 78 + "\nA. ARTIFACT CONTRACT\n" + "=" * 78)
    bundle = joblib.load(train.MODEL_PATH)
    classes = bundle["classes"]
    check("classes are High/Low/Medium", sorted(classes) == ["High", "Low", "Medium"], str(classes))
    check("raw feature contract matches training script", bundle["raw_features"] == train.RAW_FEATURES)
    check("alert threshold in (0, 1)", 0 < bundle["high_alert_threshold"] < 1,
          f"{bundle['high_alert_threshold']:.2f}")
    check("no forbidden column used as feature",
          not set(train.MODEL_FEATURES) & set(train.FORBIDDEN_FEATURES))
    print(f"      trained with: {bundle['versions']} | data: {bundle['data_source']}")

    print("\n" + "=" * 78 + "\nB. FORMULA UNIT TESTS (hand calculation)\n" + "=" * 78)
    r = pd.DataFrame([record(Appointment_Type="Teaching-Track", Course_Contact_Hours=12,
                             New_Course_Preparations=2, Course_Preparations=4, Student_Headcount=200,
                             TA_Support_Hours_Per_Week=10, LMS_Instructor_Actions_Per_Week=100,
                             Assigned_Undergraduate_Advisees=10, Committee_Leadership_Roles=1,
                             Active_Funded_Grants=0, Sections_Taught=4, Credit_Hours_Taught=12)])
    # contact 12 | prep = 12 + 6*2 + 1*(4-2) = 26 | grading = max(20-7, 6) = 13
    # lms 0.03*100 = 3 | advising 0.2*10 = 2 | committee 3*1+0.5 = 3.5 | research 1 | admin 4
    expected = 12 + 26 + 13 + 3 + 2 + 3.5 + 1 + 4
    got = float(train.engineer_features(r)["Estimated_Weekly_Hours"].iloc[0])
    check("Estimated_Weekly_Hours matches hand calculation", abs(got - expected) < 1e-9,
          f"expected {expected}, got {got}")
    f = train.engineer_features(pd.DataFrame([record(LMS_Instructor_Actions_Per_Week=np.nan,
                                                     Sections_Taught=3, Student_Headcount=100)]))
    check("missing LMS: hours estimate still computed (structural fallback) and flag set",
          not np.isnan(f["Estimated_Weekly_Hours"].iloc[0]) and f["LMS_Missing"].iloc[0] == 1.0)
    check("Students_Per_Credit_Hour = headcount / credits",
          abs(train.engineer_features(pd.DataFrame([record()]))["Students_Per_Credit_Hour"].iloc[0] - 100 / 9) < 1e-9)
    check("career stage rule", [gen.career_stage(y) for y in (0, 6, 7, 15, 16)] ==
          ["Early Career", "Early Career", "Mid Career", "Mid Career", "Senior Career"])

    print("\n" + "=" * 78 + "\nC. DATASET BUSINESS RULES\n" + "=" * 78)
    csv = pd.read_csv(train.DATA_CSV)
    problems = gen.validate_dataset(csv)
    check("committed CSV passes every business rule", not problems, str(problems))
    check("LMS missingness is realistic (1-8%)",
          0.01 <= csv["LMS_Instructor_Actions_Per_Week"].isna().mean() <= 0.08,
          f"{csv['LMS_Instructor_Actions_Per_Week'].isna().mean():.1%}")
    prev = csv["Burnout_Risk"].value_counts(normalize=True)
    check("class prevalence plausible (High 5-20%, Low 45-75%)",
          0.05 <= prev["High"] <= 0.20 and 0.45 <= prev["Low"] <= 0.75,
          ", ".join(f"{k}={v:.1%}" for k, v in prev.items()))
    ratio = csv["Student_Headcount"] / csv["Credit_Hours_Taught"]
    check("students per credit hour in plausible range (median 3-25)", 3 <= ratio.median() <= 25,
          f"median {ratio.median():.1f}")

    print("\n" + "=" * 78 + "\nD. SCENARIOS & MONOTONICITY\n" + "=" * 78)
    scen = {
        "best": record(Years_of_Service=12, Sections_Taught=2, Credit_Hours_Taught=6, Course_Contact_Hours=6,
                       Student_Headcount=40, Distinct_Course_Levels=1, Course_Preparations=1,
                       New_Course_Preparations=0, LMS_Instructor_Actions_Per_Week=50,
                       Assigned_Undergraduate_Advisees=5, Committee_Leadership_Roles=0,
                       Overload_Semesters_Last_6=0, TA_Support_Hours_Per_Week=10, Active_Funded_Grants=0),
        "normal": record(),
        "worst": record(Years_of_Service=3, Sections_Taught=5, Credit_Hours_Taught=16, Course_Contact_Hours=20,
                        Student_Headcount=300, Distinct_Course_Levels=3, Course_Preparations=4,
                        New_Course_Preparations=3, LMS_Instructor_Actions_Per_Week=250,
                        Assigned_Undergraduate_Advisees=25, Committee_Leadership_Roles=2,
                        Overload_Semesters_Last_6=4, TA_Support_Hours_Per_Week=0, Active_Funded_Grants=2),
    }
    proba, labels = predict(bundle, list(scen.values()))
    hi = classes.index("High")
    for (name, _), p, lab in zip(scen.items(), proba, labels):
        print(f"      {name:<7} -> {lab:<6} P(High)={p[hi]:.3f}  P(Low)={p[classes.index('Low')]:.3f}")
    check("P(High): best < normal < worst", proba[0, hi] < proba[1, hi] < proba[2, hi])
    check("best case is Low", labels[0] == "Low")
    check("worst case raises High alert", labels[2] == "High")

    sweep = [record(Student_Headcount=h) for h in (40, 80, 120, 180, 260, 340)]
    ph = predict(bundle, sweep)[0][:, hi]
    check("P(High) rises with student headcount (dose-response)", ph[-1] > ph[0] and
          np.all(np.diff(ph) > -0.02), " -> ".join(f"{v:.2f}" for v in ph))
    ph_ta = predict(bundle, [record(Student_Headcount=250, TA_Support_Hours_Per_Week=t) for t in (0, 20)])[0][:, hi]
    check("TA support lowers risk at high headcount", ph_ta[1] < ph_ta[0], f"{ph_ta[0]:.2f} -> {ph_ta[1]:.2f}")

    print("\n" + "=" * 78 + "\nE. FRESH OUT-OF-SAMPLE DATA (new seed, never seen in training)\n" + "=" * 78)
    fresh = gen.generate_dataset(n=1500, seed=999)
    check("fresh dataset passes business rules", not gen.validate_dataset(fresh))
    proba_f = bundle["model"].predict_proba(train.engineer_features(fresh[train.RAW_FEATURES]))
    pred_f = train.decide_risk(proba_f, classes, bundle["high_alert_threshold"])
    macro = f1_score(fresh["Burnout_Risk"], pred_f, average="macro")
    rec_high = recall_score(fresh["Burnout_Risk"], pred_f, labels=["High"], average=None)[0]
    ll = log_loss(fresh["Burnout_Risk"], proba_f, labels=classes)
    prior = fresh["Burnout_Risk"].value_counts(normalize=True)
    prior_ll = -float(sum(prior[c] * np.log(prior[c]) for c in prior.index))
    print(f"      macro-F1={macro:.3f}  High recall={rec_high:.3f}  log-loss={ll:.3f}  (prior log-loss={prior_ll:.3f})")
    check("macro-F1 well above chance (> 0.50)", macro > 0.50)
    check("High-risk recall >= 0.65", rec_high >= 0.65)
    check("log-loss better than predicting prevalence only", ll < prior_ll - 0.1)

    print("\n" + "=" * 78 + "\nF. API TESTS\n" + "=" * 78)
    try:
        from fastapi.testclient import TestClient
        sys.path.insert(0, str(ROOT))
        app_mod = load_module(ROOT / "app.py", "fb_app")
        client = TestClient(app_mod.app)
    except Exception as exc:
        print(f"[SKIP] API tests need httpx (uv sync --group dev): {exc}")
        client = None

    if client is not None:
        api = {k.lower(): v for k, v in record(Faculty_ID="T-1").items()}
        api["faculty_id"] = "T-1"
        check("GET /health reports model loaded", client.get("/health").json()["model_loaded"] is True)
        check("GET /model-info exposes metrics", "holdout_metrics" in client.get("/model-info").json())
        resp = client.post("/predict", json=api)
        body = resp.json()
        check("POST /predict valid -> 200 with probabilities summing to 1",
              resp.status_code == 200 and abs(sum(body["risk_probabilities"].values()) - 1) < 0.01, str(body["predicted_burnout_risk"]))
        bad = dict(api, credit_hours_taught=500)
        check("absurd credit hours rejected (422)", client.post("/predict", json=bad).status_code == 422)
        bad = dict(api, student_headcount=-40)
        check("negative headcount rejected (422)", client.post("/predict", json=bad).status_code == 422)
        bad = dict(api, course_contact_hours=3, credit_hours_taught=9)
        check("contact < credit hours rejected (422)", client.post("/predict", json=bad).status_code == 422)
        bad = dict(api, appointment_type="Adjunct")
        check("unknown appointment type rejected (422)", client.post("/predict", json=bad).status_code == 422)
        missing = {k: v for k, v in api.items() if k != "student_headcount"}
        check("missing field rejected (422)", client.post("/predict", json=missing).status_code == 422)
        ok_null = dict(api, lms_instructor_actions_per_week=None)
        check("missing LMS value accepted", client.post("/predict", json=ok_null).status_code == 200)
        batch = client.post("/predict/batch", json={"records": [api, dict(api, faculty_id="T-2")]})
        check("POST /predict/batch returns 2 results", batch.status_code == 200 and batch.json()["count"] == 2)

    print("\n" + "=" * 78)
    passed, total = sum(RESULTS), len(RESULTS)
    print(f"RESULT: {passed}/{total} checks passed")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
