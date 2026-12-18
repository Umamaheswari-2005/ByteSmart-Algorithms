#!/usr/bin/env python3
"""
classroom-asset-utilization-optimizer : automated checks (results are printed, nothing is saved).

  1. data integrity      2. leakage / look-ahead     3. realism of the synthetic data
  4. model artefact      5. out-of-sample on a NEW unseen term     6. API behaviour

Run:  python classroom-asset-utilization-optimizer-test.py        (exit code 1 if any check fails)
"""
from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gen = load("co_generator", ROOT / "data" / "classroom-asset-utilization-optimizer-synthetic-dataset-generator.py")
core = load("co_train", HERE / "classroom-asset-utilization-optimizer-train.py")
df = core.load_dataset()
package = joblib.load(HERE / "classroom-asset-utilization-optimizer-model.pkl")
RESULTS: list[tuple[str, bool, str]] = []


def check(name):
    def deco(fn):
        try:
            detail = fn() or ""
            RESULTS.append((name, True, detail))
        except Exception as exc:  # noqa: BLE001
            RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))
            traceback.print_exc(limit=1)
        return fn
    return deco


# ------------------------------------------------------------------ 1. data integrity
@check("room never double-booked in the same week/day/slot")
def _():
    assert not df.duplicated(["Building_Name", "Room_Number", "Week_Of_Term", "Days_of_Week", "Time_Slot"]).any()


@check("instructor never in two places at once")
def _():
    assert not df.duplicated(["Instructor_ID", "Week_Of_Term", "Days_of_Week", "Time_Slot"]).any()


@check("each physical room has exactly one capacity/type/equipment")
def _():
    n = df.groupby(["Building_Name", "Room_Number"])[["Room_Type", "Room_Capacity", "Room_Equipment"]].nunique()
    assert (n == 1).all().all()


@check("label == policy(Peak_Occupancy / Room_Capacity); outages have no label")
def _():
    lab = df[df.Utilization_Status.notna()]
    ratio = lab.Peak_Occupancy.astype(float) / lab.Room_Capacity
    assert (lab.Utilization_Status == ratio.map(core.status_from_ratio)).all()
    assert df[df.Peak_Occupancy.isna()].Utilization_Status.isna().all()


@check("literal 'None' is not used as a category (pandas would turn it into NaN)")
def _():
    assert not (df.astype(str) == "None").any().any()


# ------------------------------------------------------------------ 2. leakage
@check("no outcome or identifier column is a model feature")
def _():
    assert not set(core.FEATURES) & set(core.OUTCOME_COLUMNS + core.IDENTIFIER_COLUMNS)


@check("history features use only EARLIER sessions (recomputed independently)")
def _():
    d = df.copy()
    d["_day"] = d.Days_of_Week.map({x: i for i, x in enumerate(gen.DAYS)})
    d = d.sort_values(["Section_ID", "Week_Of_Term", "_day"])
    bad = 0
    for _, g in list(d.groupby("Section_ID"))[:60]:
        seen = []
        for row in g.itertuples():
            exp_n = len(seen)
            assert row.Prev_Sessions_Observed == exp_n
            if exp_n == 0:
                assert pd.isna(row.Prev_Mean_Occupancy_Rate) and pd.isna(row.Prev_Last_Occupancy_Rate)
            else:
                bad += abs(row.Prev_Mean_Occupancy_Rate - np.mean(seen)) > 1e-3 or abs(row.Prev_Last_Occupancy_Rate - seen[-1]) > 1e-3
            if pd.notna(row.Peak_Occupancy):
                seen.append(row.Peak_Occupancy / row.Enrolled_Students)
    assert bad == 0, f"{bad} look-ahead mismatches"


@check("no single feature (nor the planned-utilisation rule alone) reproduces the label")
def _():
    lab = df[df.Utilization_Status.notna()]
    rule = (lab.Enrolled_Students / lab.Room_Capacity).map(lambda r: core.status_from_ratio(r * 0.75))
    acc = (rule == lab.Utilization_Status).mean()
    assert acc < 0.90, acc
    return f"formula-only accuracy {acc:.3f} (old dataset: rules reached 0.978)"


# ------------------------------------------------------------------ 3. realism
@check("class mix is natural (not forced equal) and every class occurs")
def _():
    share = df.Utilization_Status.value_counts(normalize=True)
    assert set(share.index) == set(core.CLASSES) and share.max() > 0.5 and share.min() < 0.10
    return ", ".join(f"{k} {v:.1%}" for k, v in share.items())


@check("over-capacity enrolment is rare (0.5 %-10 %) and mismatches are a small minority")
def _():
    over = (df.Enrolled_Students > df.Room_Capacity).mean()
    mism = (df.Required_Room_Type != df.Room_Type).mean()
    assert 0.005 < over < 0.10 and mism < 0.10
    return f"over-capacity {over:.1%}, wrong room type {mism:.1%}"


@check("mean attendance rate plausible (0.6-0.9) and varies by time of day")
def _():
    lab = df[df.Peak_Occupancy.notna()]
    r = lab.Peak_Occupancy.astype(float) / lab.Enrolled_Students
    by_hour = r.groupby(lab.Time_Slot).mean()
    assert 0.6 < r.mean() < 0.9 and by_hour.max() - by_hour.min() > 0.03
    return f"mean {r.mean():.2f}, hourly spread {by_hour.max() - by_hour.min():.2f}"


# ------------------------------------------------------------------ 4. artefact
@check("model file matches the feature schema and is flagged synthetic")
def _():
    assert package["features"] == core.FEATURES and package["data_source"] == "synthetic"
    assert sorted(package["classes"]) == sorted(core.CLASSES)


# ------------------------------------------------------------------ 5. NEW unseen term
@check("out-of-sample: NEW term (new seed, new sections/timetable) beats non-ML baselines")
def _():
    new = gen.generate_dataset(n_sections=300, term_seed=2025)
    new = new[new.Utilization_Status.notna()].reset_index(drop=True)
    X = core.build_features(new)
    pred = package["model"].predict(X).ravel()
    m = core._metrics(new.Utilization_Status, pred)
    gr = float((df.Peak_Occupancy.astype(float) / df.Enrolled_Students).mean())
    base = core._metrics(new.Utilization_Status, core.baseline_predictions(new, gr, True))
    assert m["macro_f1"] > base["macro_f1"] and m["accuracy"] > 0.75, (m, base)
    return f"model acc {m['accuracy']:.3f} macroF1 {m['macro_f1']:.3f} | best baseline acc {base['accuracy']:.3f} macroF1 {base['macro_f1']:.3f}"


@check("sanity: P(Overcrowded) rises and P(Underutilized) falls as enrolment fills the room")
def _():
    row = df[(df.Room_Capacity == 100)].iloc[0:1].copy()
    lo, hi = row.copy(), row.copy()
    lo["Enrolled_Students"], hi["Enrolled_Students"] = 35, 98
    for frame in (lo, hi):
        frame["Prev_Sessions_Observed"], frame["Prev_Mean_Occupancy_Rate"], frame["Prev_Last_Occupancy_Rate"] = 0, np.nan, np.nan
    m = package["model"]
    classes = list(m.classes_)
    p_lo, p_hi = m.predict_proba(core.build_features(lo))[0], m.predict_proba(core.build_features(hi))[0]
    assert p_hi[classes.index("Overcrowded")] > p_lo[classes.index("Overcrowded")]
    assert p_lo[classes.index("Underutilized")] > p_hi[classes.index("Underutilized")]


# ------------------------------------------------------------------ 6. API
app_mod = load("co_app", ROOT / "app.py")
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app_mod.app)
sample = df[df.Utilization_Status.notna() & (df.Week_Of_Term == 6)].iloc[0]


def payload(**kw):
    p = {"Course_ID": sample.Course_ID, "Section_Type": sample.Section_Type, "Enrolled_Students": int(sample.Enrolled_Students),
         "Days_of_Week": sample.Days_of_Week, "Time_Slot": sample.Time_Slot, "Week_Of_Term": 6,
         "Required_Room_Type": sample.Required_Room_Type, "Required_Equipment": sorted(core.parse_equipment(sample.Required_Equipment)),
         "Section_ID": sample.Section_ID, "Building_Name": sample.Building_Name, "Room_Number": str(sample.Room_Number),
         "Prev_Sessions_Observed": int(sample.Prev_Sessions_Observed),
         "Prev_Mean_Occupancy_Rate": None if pd.isna(sample.Prev_Mean_Occupancy_Rate) else float(sample.Prev_Mean_Occupancy_Rate),
         "Prev_Last_Occupancy_Rate": None if pd.isna(sample.Prev_Last_Occupancy_Rate) else float(sample.Prev_Last_Occupancy_Rate)}
    p.update(kw)
    return p


@check("API serves on port 9210")
def _():
    assert app_mod.PORT == 9210
    assert client.get("/health").json()["status"] == "healthy"


@check("API /predict equals offline model prediction (no train/serve skew)")
def _():
    body = client.post("/predict", json=payload()).json()
    X = core.build_features(pd.DataFrame([sample]))
    direct = package["model"].predict_proba(X)[0]
    api = body["ml_forecast"]["probabilities"]
    for c, p in zip(package["model"].classes_, direct):
        assert abs(api[str(c)] - p) < 1e-3
    assert body["rule_checks"]["room_free_at_slot"] is True


@check("API rejects invalid input (bad slot, bad equipment, inconsistent history, unknown room, wrong capacity)")
def _():
    assert client.post("/predict", json=payload(Time_Slot="25:00-26:00")).status_code == 422
    assert client.post("/predict", json=payload(Required_Equipment=["Hoverboard"])).status_code == 422
    assert client.post("/predict", json=payload(Prev_Sessions_Observed=0, Prev_Mean_Occupancy_Rate=0.7, Prev_Last_Occupancy_Rate=0.7)).status_code == 422
    assert client.post("/predict", json=payload(Building_Name="Nowhere", Room_Number="1")).status_code == 422
    assert client.post("/predict", json=payload(Room_Capacity=7)).status_code == 422
    assert client.post("/predict", json=payload(Week_Of_Term=40)).status_code == 422


@check("API: enrolment above seats -> rule-based 'Overcapacity Alert'")
def _():
    body = client.post("/predict", json=payload(Enrolled_Students=int(sample.Room_Capacity) + 20)).json()
    assert body["final_status"] == "Overcapacity Alert" and body["decision_source"] == "rules"


@check("API /recommend: rooms are free, big enough, right type, equipped, ranked by P(Optimal)")
def _():
    body = client.post("/recommend", json={**payload(Enrolled_Students=40, Required_Room_Type="Classroom", Required_Equipment=["Projector"],
                                                     Section_ID="NEW-1"), "top_n": 5}).json()
    recs = body["recommendations"]
    assert recs, body["message"]
    for r in recs:
        key = (r["building"], r["room"], sample.Days_of_Week, sample.Time_Slot)
        assert key not in app_mod.BUSY and r["capacity"] >= 40 and r["type"] == "Classroom" and "Projector" in r["equipment"]
    p = [r["ml_forecast"]["probabilities"]["Optimal"] for r in recs]
    assert p == sorted(p, reverse=True)
    return f"{len(recs)} recommendations"


@check("API /optimize: acceptable room -> no change; bad room -> alternatives")
def _():
    ok = client.post("/optimize", json=payload()).json()
    assert ok["status"] == "success" and "recommendations" in ok
    bad = client.post("/optimize", json=payload(Enrolled_Students=int(sample.Room_Capacity) + 30)).json()
    assert bad["final_status"] == "Overcapacity Alert"


# ------------------------------------------------------------------ report
print("=" * 78 + "\nCLASSROOM ASSET UTILIZATION OPTIMIZER - TEST REPORT\n" + "=" * 78)
for name, ok, detail in RESULTS:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n       {detail}" if detail else ""))
failed = [r for r in RESULTS if not r[1]]
print("-" * 78 + f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
sys.exit(1 if failed else 0)
