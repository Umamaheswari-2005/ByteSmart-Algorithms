"""
Root Cause Identifier - causal synthetic dataset generator
===========================================================

WHAT THE MODEL DIAGNOSES
    The classifier is called when a learner answers an item INCORRECTLY and
    estimates WHY: cognitive_fatigue, structural_prerequisite_failure,
    linguistic_misunderstanding or normal_performance_variation.
    Therefore every dataset row is one incorrect response.

HOW THE DATA IS MADE (causal simulation, NOT "label = f(features)")
    Hidden state (never exported, never measurable): skill masteries,
    language proficiency, fatigue, learning rate, reading speed ...
    Each hidden state drives a failure mechanism with a hazard h_k in [0, 1]:

        h_fat  = 0.85 * sigmoid(9 * (fatigue - 0.45))
        h_pre  = sigmoid(12 * (0.40 - m_pre)) * (0.30 + 0.70 * difficulty01)
                 m_pre = 0.6 * min(ancestor mastery) + 0.4 * mean(ancestor mastery)
        h_ling = 0.85 * sigmoid(3.0 * (demand - (L + 1.6) - 0.4))     (word problems only)
                 demand = (word_count - 8) / 25
        h_norm = 0.02 + 0.45 * (1 - sigmoid(1.7 * (logit(m_skill) - b_item)))
                 (slips + "the item is simply hard for the current mastery")

    Every mechanism fires independently, Bernoulli(h_k).  If none fires the
    answer is correct (or a lucky guess rescues a failure with p = 0.08).
    If several fire, the cause label is sampled proportionally to the hazards
    (competing risks => genuinely overlapping classes).  Finally 4 % of the
    labels are re-drawn to mimic annotator disagreement.

    The label is therefore NOT a deterministic function of the exported
    features; the features are noisy, indirect consequences of the hidden state.

WHAT IS EXPORTED (everything is measurable in a real LMS)
    Only values an e-learning platform can log or compute from its event
    stream.  History features use strictly earlier events (no leakage).
    See FEATURE_DOC below for the exact formula of every column.
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

NAN = float("nan")
SESSION_GAP_S = 30 * 60          # a new session starts after >30 min of inactivity

# --------------------------------------------------------------------------
# Curriculum (skill DAG)
# --------------------------------------------------------------------------
SKILLS = ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08"]
SKILL_NAMES = {
    "S01": "Basic Arithmetic", "S02": "Fractions", "S03": "Algebra",
    "S04": "Linear Equations", "S05": "Quadratic Equations",
    "S06": "Geometry", "S07": "Probability", "S08": "Statistics",
}
DIRECT_PREREQ = {
    "S01": [], "S02": ["S01"], "S03": ["S01", "S02"], "S04": ["S03"],
    "S05": ["S03", "S04"], "S06": ["S01"], "S07": ["S02", "S03"], "S08": ["S02"],
}


def _ancestors(skill: str) -> set[str]:
    out: set[str] = set()
    for p in DIRECT_PREREQ[skill]:
        out.add(p)
        out |= _ancestors(p)
    return out


ANCESTORS = {s: sorted(_ancestors(s)) for s in SKILLS}          # transitive closure
DEPTH = {"S01": 0, "S02": 1, "S03": 2, "S04": 3, "S05": 4, "S06": 1, "S07": 3, "S08": 2}

SKILL_BASE_B = {"S01": -1.0, "S02": -0.5, "S03": 0.0, "S04": 0.3,
                "S05": 0.8, "S06": 0.1, "S07": 0.4, "S08": 0.3}
SKILL_WORD_PROB = {"S01": .25, "S02": .35, "S03": .45, "S04": .45,
                   "S05": .40, "S06": .60, "S07": .80, "S08": .75}

CLASS_NAMES = ["cognitive_fatigue", "linguistic_misunderstanding",
               "normal_performance_variation", "structural_prerequisite_failure"]

# --------------------------------------------------------------------------
# Feature catalogue (column -> how it is measured / calculated)
# --------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "item_error_rate", "is_word_problem", "question_word_count",
    "response_time_ms", "time_to_first_action_ms", "reading_ms_per_word",
    "hints_used", "glossary_lookups", "answer_changes",
    "question_attempt_number", "total_prior_attempts",
    "historical_error_rate", "recent_error_rate_10", "error_rate_change",
    "same_skill_error_rate", "same_skill_window_n",
    "prereq_error_rate", "prereq_window_n", "prereq_worst_skill_error_rate", "word_vs_symbolic_gap",
    "days_since_skill_last_practiced", "rt_ratio_to_own_median",
    "minutes_since_previous_item", "session_item_index", "session_minutes_elapsed",
    "session_error_rate", "rt_drift_in_session", "session_error_drift",
    "interaction_hour",
]
SKILL_COLUMNS = [f"skill_{s}" for s in SKILLS]
MODEL_COLUMNS = NUMERIC_FEATURES + SKILL_COLUMNS
ID_COLUMNS = ["student_id", "item_id", "timestamp"]
TARGET = "root_cause"

FEATURE_DOC = {
    "skill_id": "Skill of the item (item metadata). One-hot encoded for the model.",
    "item_error_rate": "(errors+1)/(attempts+2) over ALL earlier responses of ALL students to this item (Laplace smoothed difficulty).",
    "is_word_problem": "Item metadata tag: 1 = text word problem, 0 = symbolic.",
    "question_word_count": "Item metadata: number of words in the stem.",
    "response_time_ms": "submit_time - item_render_time, logged by the client.",
    "time_to_first_action_ms": "first_click_or_keystroke_time - item_render_time (reading/orientation time).",
    "reading_ms_per_word": "time_to_first_action_ms / question_word_count.",
    "hints_used": "Count of hint-button clicks on this item (NaN if telemetry dropped).",
    "glossary_lookups": "Count of glossary/dictionary look-ups on this item (needs a glossary widget; NaN if dropped).",
    "answer_changes": "Number of times the selected/typed answer was edited before submit.",
    "question_attempt_number": "1 + number of earlier attempts of the same item by this student.",
    "total_prior_attempts": "Number of earlier responses by this student.",
    "historical_error_rate": "errors / attempts over all earlier responses (NaN on first response).",
    "recent_error_rate_10": "error rate over the last 10 earlier responses (all skills).",
    "error_rate_change": "recent_error_rate_10 - historical_error_rate (performance decay; positive = getting worse).",
    "same_skill_error_rate": "error rate over the last 5 earlier responses on the same skill (NaN if none).",
    "same_skill_window_n": "how many responses that rate is based on (0-5).",
    "prereq_error_rate": "error rate over the last 10 earlier responses on any (transitive) prerequisite skill (NaN if none).",
    "prereq_window_n": "how many responses that rate is based on (0-10).",
    "prereq_worst_skill_error_rate": "highest per-skill error rate (last 5 responses each, >=2 responses) among the prerequisite skills (NaN if none).",
    "word_vs_symbolic_gap": "error rate on earlier word problems - error rate on earlier symbolic items (needs >=3 of each; else NaN).",
    "days_since_skill_last_practiced": "(now - last response on this skill) in days (NaN if never).",
    "rt_ratio_to_own_median": "response_time_ms / median response time of the learner's last 20 responses (needs >=3).",
    "minutes_since_previous_item": "(now - previous response) in minutes (NaN on first response).",
    "session_item_index": "Position of the item inside the current session (session = gaps <= 30 min).",
    "session_minutes_elapsed": "Minutes since the first response of the current session (0 for the first).",
    "session_error_rate": "Error rate over earlier responses of the current session (NaN if none).",
    "rt_drift_in_session": "median RT of last 4 / median RT of first 4 earlier session responses (needs >=8).",
    "session_error_drift": "error rate of last 4 - error rate of first 4 earlier session responses (needs >=8).",
    "interaction_hour": "Hour of day (0-23, learner local time) of the response.",
}


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


# --------------------------------------------------------------------------
# Feature builder.  Used by the generator, replicated verbatim in app.py,
# and cross-checked in model/root-cause-identifier-test.py.
# history: earlier responses of ONE student (ascending time, strictly < cur["t"])
# cur: the response being diagnosed
# --------------------------------------------------------------------------
def build_features(history: list[dict], cur: dict) -> dict:
    f: dict = {}
    n = len(history)
    err = [0 if h["correct"] else 1 for h in history]
    t = cur["t"]
    skill = cur["skill_id"]

    f["total_prior_attempts"] = n
    hist_err = sum(err) / n if n else NAN
    rec = err[-10:]
    recent = sum(rec) / len(rec) if rec else NAN
    f["historical_error_rate"] = hist_err
    f["recent_error_rate_10"] = recent
    f["error_rate_change"] = recent - hist_err if n else NAN

    same = [0 if h["correct"] else 1 for h in history if h["skill_id"] == skill][-5:]
    f["same_skill_error_rate"] = sum(same) / len(same) if same else NAN
    f["same_skill_window_n"] = len(same)

    anc = set(ANCESTORS[skill])
    pre = [0 if h["correct"] else 1 for h in history if h["skill_id"] in anc][-10:]
    f["prereq_error_rate"] = sum(pre) / len(pre) if pre else NAN
    f["prereq_window_n"] = len(pre)

    worst = NAN
    for a in sorted(anc):
        ea = [0 if h["correct"] else 1 for h in history if h["skill_id"] == a][-5:]
        if len(ea) >= 2:
            r = sum(ea) / len(ea)
            worst = r if math.isnan(worst) else max(worst, r)
    f["prereq_worst_skill_error_rate"] = worst

    w = [e for h, e in zip(history, err) if h["is_word_problem"]]
    s = [e for h, e in zip(history, err) if not h["is_word_problem"]]
    f["word_vs_symbolic_gap"] = (sum(w) / len(w) - sum(s) / len(s)) if len(w) >= 3 and len(s) >= 3 else NAN

    last_same = None
    for h in reversed(history):
        if h["skill_id"] == skill:
            last_same = h["t"]
            break
    f["days_since_skill_last_practiced"] = (t - last_same).total_seconds() / 86400 if last_same else NAN
    f["question_attempt_number"] = 1 + sum(1 for h in history if h["item_id"] == cur["item_id"])

    last20 = [h["response_time_ms"] for h in history[-20:]]
    f["rt_ratio_to_own_median"] = cur["response_time_ms"] / statistics.median(last20) if len(last20) >= 3 else NAN
    f["minutes_since_previous_item"] = (t - history[-1]["t"]).total_seconds() / 60 if n else NAN

    # current session = contiguous suffix of history with gaps <= 30 min (incl. gap to now)
    sess: list[dict] = []
    prev_t = t
    for h in reversed(history):
        if (prev_t - h["t"]).total_seconds() > SESSION_GAP_S:
            break
        sess.append(h)
        prev_t = h["t"]
    sess.reverse()
    f["session_item_index"] = len(sess) + 1
    f["session_minutes_elapsed"] = (t - sess[0]["t"]).total_seconds() / 60 if sess else 0.0
    s_err = [0 if h["correct"] else 1 for h in sess]
    f["session_error_rate"] = sum(s_err) / len(s_err) if s_err else NAN
    if len(sess) >= 8:
        first_rt = statistics.median(h["response_time_ms"] for h in sess[:4])
        last_rt = statistics.median(h["response_time_ms"] for h in sess[-4:])
        f["rt_drift_in_session"] = last_rt / first_rt
        f["session_error_drift"] = sum(s_err[-4:]) / 4 - sum(s_err[:4]) / 4
    else:
        f["rt_drift_in_session"] = NAN
        f["session_error_drift"] = NAN

    f["interaction_hour"] = t.hour
    # ---- current-response telemetry / item metadata (known when the answer is submitted)
    f["item_error_rate"] = cur["item_error_rate"]
    f["is_word_problem"] = int(cur["is_word_problem"])
    f["question_word_count"] = cur["question_word_count"]
    f["response_time_ms"] = cur["response_time_ms"]
    f["time_to_first_action_ms"] = cur["time_to_first_action_ms"]
    f["reading_ms_per_word"] = cur["time_to_first_action_ms"] / max(cur["question_word_count"], 1)
    f["hints_used"] = cur["hints_used"] if cur["hints_used"] is not None else NAN
    f["glossary_lookups"] = cur["glossary_lookups"] if cur["glossary_lookups"] is not None else NAN
    f["answer_changes"] = cur["answer_changes"] if cur["answer_changes"] is not None else NAN
    return {k: (round(v, 6) if isinstance(v, float) and not math.isnan(v) else v) for k, v in f.items()}


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
DEFAULT_CFG = dict(
    n_students=1000, seed=7, ell_fraction=0.20, binge_fraction=0.15,
    pref_hour_mean=19.0, label_noise=0.04, guess_rescue=0.08,
    start_date="2026-01-05", horizon_days=100,
)


def build_item_bank(seed: int = 2026) -> list[dict]:
    rng = np.random.default_rng(seed)
    items = []
    for s in SKILLS:
        for k in range(30):
            word = bool(rng.random() < SKILL_WORD_PROB[s])
            wc = int(np.clip(round(rng.normal(34, 10)), 12, 70)) if word else int(np.clip(round(rng.normal(9, 3)), 3, 18))
            items.append(dict(item_id=f"{s}-Q{k + 1:02d}", skill_id=s,
                              b=float(SKILL_BASE_B[s] + rng.normal(0, 0.5)),
                              is_word_problem=word, question_word_count=wc))
    return items


def _circ_dev(hour: float, chrono: float) -> float:
    d = abs(hour - chrono) % 24
    return min(d, 24 - d) / 12.0


def simulate_student(rng, sid: str, bank_by_skill: dict, cfg: dict) -> list[dict]:
    theta = rng.normal(0, 0.9)
    m = {s: float(np.clip(sigmoid(0.9 * theta + 1.8 - 0.35 * DEPTH[s] + rng.normal(0, 0.6)), 0.05, 0.95)) for s in SKILLS}
    # ~35 % of learners carry a genuine hole in 1-2 foundational skills (S01-S03)
    if rng.random() < 0.35:
        for s_gap in rng.choice(["S01", "S02", "S03"], size=int(rng.integers(1, 3)), replace=False):
            m[str(s_gap)] = float(rng.uniform(0.10, 0.35))
    last_prac: dict[str, datetime | None] = {s: None for s in SKILLS}
    ell = rng.random() < cfg["ell_fraction"]
    L = rng.normal(0, 1) - (1.2 if ell else 0.0)          # hidden language proficiency
    phi = rng.lognormal(0, 0.3)                           # fatigue susceptibility
    speed = rng.lognormal(0, 0.25)
    read_f = rng.lognormal(0, 0.2)
    chrono = rng.normal(16, 2.5)
    alpha = float(np.clip(rng.normal(0.07, 0.025), 0.02, 0.14))
    uses_gloss = rng.random() < 0.5
    uses_hints = rng.random() < 0.85
    binge = rng.random() < cfg["binge_fraction"]
    jumper = rng.random() < 0.25
    pref_hour = rng.normal(cfg["pref_hour_mean"], 3)
    start0 = datetime.fromisoformat(cfg["start_date"])

    n_sessions = int(rng.poisson(15)) + 6
    days = np.sort(rng.integers(0, cfg["horizon_days"], n_sessions))
    seen: dict[str, dict[str, int]] = {s: {} for s in SKILLS}
    failed_items: dict[str, list[str]] = {s: [] for s in SKILLS}
    events: list[dict] = []
    last_end = start0 - timedelta(hours=2)
    last_skill = None

    def mastery(skill, now):
        lp = last_prac[skill]
        if lp is None:
            return m[skill]
        d = max((now - lp).total_seconds() / 86400, 0.0)
        return 0.15 + (m[skill] - 0.15) * math.exp(-d / 45.0)

    for d in days:
        hour = (rng.normal(pref_hour, 2.0)) % 24
        start = start0 + timedelta(days=int(d), hours=float(hour))
        if start < last_end + timedelta(minutes=40):
            start = last_end + timedelta(minutes=40)
        cur_t = start.replace(microsecond=0)
        circ0 = _circ_dev(cur_t.hour + cur_t.minute / 60, chrono)
        f = 0.12 * rng.random() * circ0
        n_items = int(np.clip(round(rng.lognormal(math.log(16 if binge else 7), 0.5)), 2, 40))
        for k in range(n_items):
            now = cur_t
            circ = _circ_dev(now.hour + now.minute / 60, chrono)
            # ---- choose skill / item
            if last_skill is not None and k > 0 and rng.random() < 0.55:
                skill = last_skill
            else:
                if jumper:
                    w = np.ones(len(SKILLS))
                else:
                    w = np.array([1.0 if (not DIRECT_PREREQ[s] or np.mean([mastery(a, now) for a in DIRECT_PREREQ[s]]) > 0.5) else 0.15 for s in SKILLS])
                skill = SKILLS[int(rng.choice(len(SKILLS), p=w / w.sum()))]
            last_skill = skill
            pool = bank_by_skill[skill]
            if failed_items[skill] and rng.random() < 0.12:
                iid = failed_items[skill][int(rng.integers(len(failed_items[skill])))]
                item = next(it for it in pool if it["item_id"] == iid)
            else:
                unseen = [it for it in pool if it["item_id"] not in seen[skill]]
                item = (unseen or pool)[int(rng.integers(len(unseen or pool)))]
            seen[skill][item["item_id"]] = seen[skill].get(item["item_id"], 0) + 1

            # ---- hidden-state hazards
            m_cur = mastery(skill, now)
            b = item["b"]
            b01 = sigmoid(b)
            anc = ANCESTORS[skill]
            if anc:
                ms = [mastery(a, now) for a in anc]
                m_pre = 0.6 * min(ms) + 0.4 * (sum(ms) / len(ms))
                h_pre = sigmoid(12 * (0.40 - m_pre)) * (0.30 + 0.70 * b01)
            else:
                h_pre = 0.0
            word = item["is_word_problem"]
            wc = item["question_word_count"]
            demand = (wc - 8) / 25 if word else 0.0
            h_ling = 0.85 * sigmoid(3.0 * (demand - (L + 1.6) - 0.4)) if word else 0.0
            h_fat = 0.85 * sigmoid(9 * (f - 0.45))
            h_norm = 0.02 + 0.45 * (1 - sigmoid(1.7 * (logit(m_cur) - b)))
            hz = {"cognitive_fatigue": h_fat, "structural_prerequisite_failure": h_pre,
                  "linguistic_misunderstanding": h_ling, "normal_performance_variation": h_norm}

            # ---- observable telemetry (depends on hidden state, not on the outcome)
            read_ms_word = 190 * math.exp(-0.18 * L) * read_f * (1 + 0.3 * f)
            ttfa = (wc * read_ms_word + (600 if word else 1200)) * rng.lognormal(0, 0.25)
            work = 4500 * speed * (1 + 1.1 * b01) * (1 + 0.6 * f) * (1 + 0.5 * (1 - m_cur)) * rng.lognormal(0, 0.30)
            rt = ttfa + work
            if rng.random() < 0.007:                      # tab left open / idle outlier
                rt *= rng.uniform(4, 30)
            hints = int(min(rng.poisson(0.08 + 1.0 * (1 - m_cur) * b01 + 0.8 * h_pre), 5)) if uses_hints else 0
            gloss = int(min(rng.poisson(0.05 + 0.9 * h_ling), 4)) if (word and uses_gloss) else 0
            changes = int(min(rng.poisson(0.12 + 0.45 * (1 - m_cur) + 0.5 * f), 4))
            if rng.random() < 0.04:                       # telemetry drop-out
                hints = gloss = changes = None

            # ---- outcome (competing risks)
            fired = [k_ for k_, h in hz.items() if rng.random() < h]
            cause = None
            if fired and rng.random() >= cfg["guess_rescue"]:
                ws = np.array([hz[k_] for k_ in fired])
                cause = fired[int(rng.choice(len(fired), p=ws / ws.sum()))]
                if rng.random() < cfg["label_noise"]:
                    cause = str(rng.choice([c for c in CLASS_NAMES if c != cause]))
            correct = cause is None

            browse = max(2.0, rng.lognormal(math.log(8), 0.6))
            event_t = (now + timedelta(seconds=browse + rt / 1000)).replace(microsecond=0)
            events.append(dict(
                student_id=sid, item_id=item["item_id"], skill_id=skill, t=event_t, correct=correct,
                response_time_ms=int(round(rt)), time_to_first_action_ms=int(round(ttfa)),
                hints_used=hints, glossary_lookups=gloss, answer_changes=changes,
                is_word_problem=word, question_word_count=wc, cause=cause))

            # ---- learning / forgetting / fatigue dynamics
            m[skill] = float(np.clip(m_cur + alpha * (1 - m_cur) * (1.0 if correct else 0.25), 0.02, 0.98))
            last_prac[skill] = event_t
            if not correct:
                failed_items[skill].append(item["item_id"])
            f = f + phi * (0.032 + 0.02 * circ) * (1 - f)
            cur_t = event_t
            if rng.random() < 0.06:                       # short break inside a session
                pause = rng.uniform(4, 22)
                cur_t = cur_t + timedelta(minutes=float(pause))
                f *= math.exp(-pause / 25)
        last_end = cur_t
    return events


def attach_item_priors(all_events: list[dict]) -> None:
    """Sweep ALL students' events in time order: item error rate uses only earlier responses."""
    att: dict[str, int] = {}
    errs: dict[str, int] = {}
    for e in sorted(all_events, key=lambda e: (e["t"], e["student_id"])):
        a, r = att.get(e["item_id"], 0), errs.get(e["item_id"], 0)
        e["item_error_rate"] = round((r + 1) / (a + 2), 6)
        att[e["item_id"]] = a + 1
        errs[e["item_id"]] = r + (0 if e["correct"] else 1)


def simulate_cohort(cfg: dict) -> list[dict]:
    bank = build_item_bank()
    by_skill = {s: [it for it in bank if it["skill_id"] == s] for s in SKILLS}
    events: list[dict] = []
    for i in range(cfg["n_students"]):
        rng = np.random.default_rng([cfg["seed"], i])
        events.extend(simulate_student(rng, f"STU{i + 1:05d}", by_skill, cfg))
    attach_item_priors(events)
    return events


def events_to_rows(events: list[dict]) -> pd.DataFrame:
    """One dataset row per INCORRECT response, features from strictly earlier history."""
    by_student: dict[str, list[dict]] = {}
    for e in events:
        by_student.setdefault(e["student_id"], []).append(e)
    rows = []
    for sid, evs in by_student.items():
        evs.sort(key=lambda e: e["t"])
        for i, e in enumerate(evs):
            if e["correct"]:
                continue
            feats = build_features(evs[:i], e)
            row = dict(student_id=sid, item_id=e["item_id"], skill_id=e["skill_id"],
                       timestamp=e["t"].strftime("%Y-%m-%d %H:%M:%S"))
            row.update({c: feats[c] for c in NUMERIC_FEATURES})
            row[TARGET] = e["cause"]
            rows.append(row)
    df = pd.DataFrame(rows)
    cols = ID_COLUMNS[:2] + ["skill_id", "timestamp"] + NUMERIC_FEATURES + [TARGET]
    return df[cols].sort_values(["timestamp", "student_id"]).reset_index(drop=True)


def generate_dataset(**overrides) -> tuple[pd.DataFrame, list[dict]]:
    cfg = {**DEFAULT_CFG, **overrides}
    events = simulate_cohort(cfg)
    return events_to_rows(events), events


# --------------------------------------------------------------------------
# Validation report (printed only)
# --------------------------------------------------------------------------
def validate(df: pd.DataFrame, events: list[dict]) -> None:
    print("\n=== DATASET VALIDATION ===")
    print(f"responses simulated : {len(events):,}   incorrect (rows kept): {len(df):,}   "
          f"overall error rate: {len(df) / len(events):.3f}")
    print(f"students            : {df.student_id.nunique():,}   items: {df.item_id.nunique()}")
    print("class distribution  :", (df[TARGET].value_counts(normalize=True).round(3)).to_dict())
    assert df[TARGET].isin(CLASS_NAMES).all(), "unknown label"
    assert not df.duplicated().any(), "duplicate rows"
    print("missing values (%)  :", (df[NUMERIC_FEATURES].isna().mean() * 100).round(1)[lambda s: s > 0].to_dict())
    rng_checks = {
        "item_error_rate in (0,1)": df.item_error_rate.between(0, 1).all(),
        "rates in [0,1]": all(df[c].dropna().between(0, 1).all() for c in
                              ["historical_error_rate", "recent_error_rate_10", "same_skill_error_rate",
                               "prereq_error_rate", "session_error_rate"]),
        "response_time > ttfa": (df.response_time_ms >= df.time_to_first_action_ms).all(),
        "hour in 0..23": df.interaction_hour.between(0, 23).all(),
        "session index >= 1": (df.session_item_index >= 1).all(),
        "S01 has no prereq history": df.loc[df.skill_id == "S01", "prereq_error_rate"].isna().all(),
        "counts consistent": ((df.same_skill_window_n <= 5) & (df.prereq_window_n <= 10)).all(),
    }
    for k, v in rng_checks.items():
        print(f"  [{'OK' if v else 'FAIL'}] {k}")
        assert v, k
    cols = ["session_item_index", "same_skill_error_rate", "prereq_error_rate", "word_vs_symbolic_gap",
            "reading_ms_per_word", "glossary_lookups", "rt_drift_in_session", "interaction_hour", "hints_used"]
    print("\nclass-conditional means (overlap expected):")
    print(df.groupby(TARGET)[cols].mean().round(2).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", type=int, default=DEFAULT_CFG["n_students"])
    ap.add_argument("--seed", type=int, default=DEFAULT_CFG["seed"])
    args = ap.parse_args()
    df, events = generate_dataset(n_students=args.students, seed=args.seed)
    validate(df, events)
    out = Path(__file__).resolve().parent / "root-cause-identifier-dataset.csv"
    df.to_csv(out, index=False)
    print(f"\nDataset written: {out}  ({len(df):,} rows x {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
