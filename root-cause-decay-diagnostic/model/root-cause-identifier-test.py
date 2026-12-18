"""
Root Cause Identifier - automated checks (prints PASS/FAIL, exit code 1 on failure)
Run:  python model/root-cause-identifier-test.py

  A. dataset sanity, measurability and "label is not a simple rule" checks
  B. leakage tests (independent re-computation + future/outcome perturbation)
  C. train/serve parity (app.py feature code == generator feature code)
  D. model quality on a FRESH, never-seen cohort
  E. API contract and validation errors
"""
from __future__ import annotations

import copy
import importlib.util
import math
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gen = load("rci_generator", ROOT / "data" / "root-cause-identifier-synthetic-dataset-generator.py")
app_mod = load("rci_app", ROOT / "app.py")
bundle = joblib.load(ROOT / "model" / "root-cause-identifier-model.pkl")
df = pd.read_csv(ROOT / "data" / "root-cause-identifier-dataset.csv")

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def same(a, b, tol=1e-6):
    if a is None or (isinstance(a, float) and math.isnan(a)):
        return b is None or (isinstance(b, float) and math.isnan(b))
    if b is None or (isinstance(b, float) and math.isnan(b)):
        return False
    return abs(float(a) - float(b)) <= tol


def frame(d: pd.DataFrame) -> pd.DataFrame:
    X = d[gen.NUMERIC_FEATURES].astype(float).copy()
    for s in gen.SKILLS:
        X[f"skill_{s}"] = (d["skill_id"] == s).astype(float)
    return X[bundle["model_columns"]]


def proba(d: pd.DataFrame) -> np.ndarray:
    return softmax(bundle["model"].predict(frame(d), output_margin=True) / bundle["temperature"], axis=1)


# ------------------------------------------------------------------ A. dataset
print("\n--- A. dataset ---")
check("A1 schema complete", set(gen.NUMERIC_FEATURES + [gen.TARGET, "student_id", "skill_id", "timestamp"]) <= set(df.columns))
check("A2 labels valid, no duplicates", df[gen.TARGET].isin(gen.CLASS_NAMES).all() and not df.duplicated().any())
check("A3 every model feature has a documented real-world formula",
      set(gen.NUMERIC_FEATURES) <= set(gen.FEATURE_DOC) and "skill_id" in gen.FEATURE_DOC)
forbidden = {"attention", "motivation", "engagement_level", "mastery", "true_mastery", "ability", "fatigue_level", "stress", "root_cause"}
check("A4 no latent / unmeasurable column is used as a feature",
      not any(any(f in c.lower() for f in forbidden) for c in bundle["model_columns"]))
check("A5 no outcome column (`correct`) in the model", "correct" not in bundle["model_columns"])
check("A6 class mix plausible (each class 10-45 %)", df[gen.TARGET].value_counts(normalize=True).between(.10, .45).all())
miss = df[gen.NUMERIC_FEATURES].isna().mean()
check("A7 missing values only where logically unavoidable (cold start / telemetry drop)",
      miss[["item_error_rate", "response_time_ms", "interaction_hour", "session_item_index"]].sum() == 0 and miss.max() < 0.75)
tr = df.sample(30000, random_state=1)
tree = DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=0).fit(frame(tr).fillna(-1), tr[gen.TARGET])
te = df.drop(tr.index).sample(20000, random_state=2)
acc_tree = accuracy_score(te[gen.TARGET], tree.predict(frame(te).fillna(-1)))
check("A8 label is NOT a simple readable rule (depth-8 tree < 0.70 accuracy)", acc_tree < 0.70, f"tree acc={acc_tree:.3f}")

# ------------------------------------------------------------------ B. leakage
print("\n--- B. leakage ---")
cfg = {**gen.DEFAULT_CFG, "n_students": 40, "seed": 5}
events = gen.simulate_cohort(cfg)
rows = gen.events_to_rows(events)
by_student = {}
for e in events:
    by_student.setdefault(e["student_id"], []).append(e)

# B1: independent pandas re-computation with explicit "t < now" masks
ev = pd.DataFrame(events)
rows_k = rows.copy()
rows_k["t"] = pd.to_datetime(rows_k["timestamp"])
sample = rows_k.sample(300, random_state=3)
bad = 0
for _, r in sample.iterrows():
    h = ev[(ev.student_id == r.student_id) & (ev.t < r.t)].sort_values("t")
    err = (~h.correct).astype(int)
    exp_hist = err.mean() if len(h) else np.nan
    h_same = h[h.skill_id == r.skill_id].tail(5)
    exp_same = (~h_same.correct).astype(int).mean() if len(h_same) else np.nan
    anc = gen.ANCESTORS[r.skill_id]
    h_pre = h[h.skill_id.isin(anc)].tail(10)
    exp_pre = (~h_pre.correct).astype(int).mean() if len(h_pre) else np.nan
    ok = (same(r.historical_error_rate, exp_hist) and same(r.same_skill_error_rate, exp_same)
          and same(r.prereq_error_rate, exp_pre) and r.total_prior_attempts == len(h))
    bad += not ok
check("B1 history features == independent pandas computation using only t < now", bad == 0, f"mismatches={bad}/300")

# B2: flip the outcome of the diagnosed response and scramble EVERYTHING after it -> its features must not move
sid = max(by_student, key=lambda s: len(by_student[s]))
evs = by_student[sid]
base = rows[rows.student_id == sid].reset_index(drop=True)
k_ev = next(i for i, e in enumerate(evs) if not e["correct"] and i > 40)
target_ts = evs[k_ev]["t"].strftime("%Y-%m-%d %H:%M:%S")
alt = copy.deepcopy(evs)
rng = np.random.default_rng(0)
for e in alt[k_ev + 1:]:
    e["correct"] = bool(rng.random() < .5)
    e["response_time_ms"] = int(rng.integers(1000, 60000))
    e["is_word_problem"] = not e["is_word_problem"]
alt_rows = gen.events_to_rows(alt)
a = base[base.timestamp == target_ts].iloc[0]
b = alt_rows[(alt_rows.student_id == sid) & (alt_rows.timestamp == target_ts)].iloc[0]
diff = [c for c in gen.NUMERIC_FEATURES if not same(a[c], b[c])]
check("B2 features of a response are unchanged when its future is rewritten", not diff, f"changed={diff}")

# B3: item error rate only uses strictly earlier responses of all learners
ev_sorted = ev.sort_values(["t", "student_id"]).reset_index(drop=True)
chk = ev_sorted.sample(200, random_state=4)
bad = 0
for idx, r in chk.iterrows():
    prev = ev_sorted.iloc[:idx]
    prev = prev[prev.item_id == r.item_id]
    exp = ((~prev.correct).sum() + 1) / (len(prev) + 2)
    bad += not same(r.item_error_rate, exp)
check("B3 item_error_rate uses only earlier responses (Laplace smoothed)", bad == 0, f"mismatches={bad}/200")

# B4: student-grouped hold-out (no learner leakage between train and test in the training script)
src = (ROOT / "model" / "root-cause-identifier-train.py").read_text()
check("B4 training script splits by student", "isin(v)" in src and "not (grp[\"train\"] & grp[\"test\"])" in src)

# ------------------------------------------------------------------ C. parity
print("\n--- C. train / serve parity ---")
mism = 0
checked = 0
for sid_, evs_ in by_student.items():
    for i, e in enumerate(evs_):
        if e["correct"] or i % 7:
            continue
        h = evs_[:i]
        f_gen = gen.build_features(h, e)
        f_app = app_mod.build_features(h, e)
        checked += 1
        if any(not same(f_gen[k], f_app[k]) for k in f_gen) or set(f_gen) != set(f_app):
            mism += 1
check("C1 app.py build_features == generator build_features", mism == 0 and checked > 200, f"checked={checked}, mismatches={mism}")
check("C2 app constants match generator", app_mod.ANCESTORS == gen.ANCESTORS and app_mod.SESSION_GAP_S == gen.SESSION_GAP_S)

# ------------------------------------------------------------------ D. quality on a fresh cohort
print("\n--- D. model quality on a fresh cohort (seed 123, never seen in training) ---")
fresh, _ = gen.generate_dataset(n_students=200, seed=123)
y = fresh[gen.TARGET].map({c: i for i, c in enumerate(gen.CLASS_NAMES)}).values
p = proba(fresh)
pred = p.argmax(1)
mf1 = f1_score(y, pred, average="macro")
rec = recall_score(y, pred, average=None)
conf = p.max(1)
edges = np.linspace(0, 1, 11)
ece = sum(((conf > lo) & (conf <= hi)).mean() * abs((pred[(conf > lo) & (conf <= hi)] == y[(conf > lo) & (conf <= hi)]).mean() - conf[(conf > lo) & (conf <= hi)].mean())
          for lo, hi in zip(edges[:-1], edges[1:]) if ((conf > lo) & (conf <= hi)).any())
print(f"      accuracy={accuracy_score(y, pred):.3f} macro-F1={mf1:.3f} ECE={ece:.3f} recalls={np.round(rec, 2).tolist()}")
check("D1 macro-F1 on fresh cohort >= 0.48 (majority baseline ~0.14)", mf1 >= 0.48)
check("D2 every class recall >= 0.20", (rec >= 0.20).all())
check("D3 calibration ECE <= 0.06", ece <= 0.06)
check("D4 probabilities sum to 1", np.allclose(p.sum(1), 1))
check("D5 model trained with synthetic-only disclosure", bundle["trained_on"]["data"] == "synthetic")

# ------------------------------------------------------------------ E. API
print("\n--- E. API ---")
from fastapi.testclient import TestClient

row = fresh.iloc[10]


def clean(d):
    out = {}
    for k, v in d.items():
        v = v.item() if hasattr(v, "item") else v
        out[k] = None if isinstance(v, float) and math.isnan(v) else v
    return out


def to_payload(r: pd.Series) -> dict:
    d = {c: r[c] for c in gen.NUMERIC_FEATURES}
    d = clean(d)
    for c in ["is_word_problem", "question_word_count", "hints_used", "glossary_lookups", "answer_changes", "question_attempt_number",
              "total_prior_attempts", "same_skill_window_n", "prereq_window_n", "session_item_index", "interaction_hour"]:
        if d[c] is not None:
            d[c] = int(d[c])
    d["skill_id"] = str(r["skill_id"])
    return d


with TestClient(app_mod.app) as client:
    check("E1 GET /health", client.get("/health").json()["status"] == "ok")
    info = client.get("/model-info").json()
    check("E2 GET /model-info carries the synthetic-data warning", "SIMULATED" in info["warning"])
    r = client.post("/predict", json=to_payload(row))
    j = r.json()
    direct = proba(fresh.iloc[[10]])[0]
    check("E3 POST /predict == direct model output", r.status_code == 200 and
          np.allclose([j["probabilities"][c] for c in gen.CLASS_NAMES], direct, atol=1e-6))
    check("E4 response contract", {"root_cause", "confidence", "confident", "probabilities", "recommended_action"} <= set(j))

    # from-history == predict(features)
    sid_ = max(by_student, key=lambda s: len(by_student[s]))
    evs_ = by_student[sid_]
    i = next(i for i, e in enumerate(evs_) if not e["correct"] and i > 60)
    e = evs_[i]
    body = dict(timestamp=e["t"].isoformat(), item_id=e["item_id"], skill_id=e["skill_id"], correct=False,
                is_word_problem=e["is_word_problem"], question_word_count=e["question_word_count"],
                item_error_rate=e["item_error_rate"], response_time_ms=e["response_time_ms"],
                time_to_first_action_ms=e["time_to_first_action_ms"], hints_used=e["hints_used"],
                glossary_lookups=e["glossary_lookups"], answer_changes=e["answer_changes"],
                history=[dict(timestamp=h["t"].isoformat(), item_id=h["item_id"], skill_id=h["skill_id"], correct=h["correct"],
                              response_time_ms=h["response_time_ms"], is_word_problem=h["is_word_problem"]) for h in evs_[:i][::-1]])  # reversed on purpose
    rh = client.post("/predict-from-history", json=body)
    jh = rh.json()
    feats = gen.build_features(evs_[:i], e)
    fp = client.post("/predict", json=to_payload(pd.Series({**feats, "skill_id": e["skill_id"]}))).json()
    check("E5 /predict-from-history (unsorted history) == /predict on generator features",
          rh.status_code == 200 and np.allclose([jh["probabilities"][c] for c in gen.CLASS_NAMES],
                                                [fp["probabilities"][c] for c in gen.CLASS_NAMES], atol=1e-6))
    check("E6 computed_features equal generator features",
          all(same(jh["computed_features"][k], feats[k]) for k in feats))

    bad = dict(body, correct=True)
    check("E7 correct=true rejected (422)", client.post("/predict-from-history", json=bad).status_code == 422)
    fut = dict(body, history=body["history"] + [dict(timestamp=(e["t"].replace(year=e["t"].year + 1)).isoformat(), item_id="x", skill_id="S01",
                                                      correct=True, response_time_ms=1000, is_word_problem=False)])
    check("E8 future event in history rejected (leakage guard)", client.post("/predict-from-history", json=fut).status_code == 422)
    check("E9 ttfa > response time rejected", client.post("/predict-from-history", json=dict(body, time_to_first_action_ms=body["response_time_ms"] + 1)).status_code == 422)
    check("E10 unknown skill rejected", client.post("/predict", json={**to_payload(row), "skill_id": "S99"}).status_code == 422)
    check("E11 extra field rejected", client.post("/predict", json={**to_payload(row), "student_attention": 0.9}).status_code == 422)
    check("E12 out-of-range value rejected", client.post("/predict", json={**to_payload(row), "interaction_hour": 25}).status_code == 422)
    cold = dict(body, history=[])
    jc = client.post("/predict-from-history", json=cold).json()
    check("E13 cold start (no history) works and warns", "root_cause" in jc and any("Fewer than 10" in n for n in jc["notes"]))
check("E14 service port is 9201", app_mod.PORT == 9201)

failed = [n for n, ok, _ in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
if failed:
    print("FAILED:", failed)
    sys.exit(1)
