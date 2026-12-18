"""
EXPLAINABLE LEARNING PATH - FastAPI service

Pipeline for every request
  1. Bayesian Knowledge Tracing (BKT)   -> mastery probability for every skill in the history
  2. Next-topic model (ensemble)        -> neural sequence network (reads the multi-dimensional
                                           sequence of learning steps) + LightGBM/CatBoost trees
  3. Prerequisite-aware layer           -> removes topics whose prerequisites are not mastered
  4. Explainability layer               -> measures how much each learner factor (curriculum position,
                                           performance, support needed, mastery, history) drove the
                                           model's decision, then translates those numbers into
                                           natural-language justifications for students and educators

This file also holds the shared "core" (BKT maths, learner-state features, sequence encoding,
attribution and explanation helpers). model/explainable-learning-path-train.py imports the same
core, so training and serving compute features identically (no train/serve skew).

Run:  uvicorn app:app --host 0.0.0.0 --port 9115
Docs: http://localhost:9115/docs
"""
from __future__ import annotations

import math
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

import sequencer

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "explainable-learning-path-model.pkl"

# ----------------------------------------------------------------------------
# Constants shared by training and serving
# ----------------------------------------------------------------------------
MASTERY_THRESHOLD = 0.95      # conventional BKT "mastered" cut-off
PREREQ_READY = 0.60           # prerequisite counts as satisfied at/above this mastery
STRUGGLING_BELOW = 0.60       # current skill considered "not yet learned" below this
DEFAULT_BKT = {"p_init": 0.30, "p_learn": 0.15, "p_slip": 0.10, "p_guess": 0.20}

NUMERIC_FEATURES = [
    "cur_n_responses", "cur_accuracy", "cur_streak", "cur_completed",
    "cur_avg_attempts", "cur_avg_hints", "cur_log_median_time",
    "cur_mastery", "cur_log_total_opportunities", "recent_accuracy",
    "n_assignments_so_far", "n_skills_so_far", "overall_accuracy",
    "mean_mastery", "n_mastered_skills",
]
CATEGORICAL_FEATURES = ["cur_skill", "prev_skill", "prev2_skill"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# --- neural sequence input layout -------------------------------------------
SEQ_LEN = sequencer.SEQ_LEN
STEP_FEATURES = ["cur_n_responses", "cur_accuracy", "cur_streak", "cur_completed",
                 "cur_avg_attempts", "cur_avg_hints", "cur_log_median_time",
                 "cur_mastery", "cur_log_total_opportunities"]          # + 1 "step exists" flag
CONTEXT_FEATURES = ["recent_accuracy", "n_assignments_so_far", "n_skills_so_far",
                    "overall_accuracy", "mean_mastery", "n_mastered_skills"]
FEATURE_SCALE = {"cur_n_responses": 100.0, "cur_streak": 10.0, "cur_avg_attempts": 10.0,
                 "cur_avg_hints": 10.0, "cur_log_median_time": 6.5,
                 "cur_log_total_opportunities": 6.3, "n_assignments_so_far": 100.0,
                 "n_skills_so_far": 50.0, "n_mastered_skills": 50.0}
assert len(STEP_FEATURES) + 1 == sequencer.STEP_CHANNELS and len(CONTEXT_FEATURES) == sequencer.CTX_DIM

# --- explainability: learner factors the model decision is attributed to -------
# "tab" lists the tabular features that belong to the factor; the same values are neutralised in
# the neural network input (last step / context vector) so both ensemble members are probed.
FACTOR_GROUPS = {
    "topic": {"tab": ["cur_skill", "prev_skill", "prev2_skill"], "skills": True},
    "performance": {"tab": ["cur_accuracy", "cur_streak", "cur_completed", "cur_n_responses",
                            "recent_accuracy"]},
    "effort": {"tab": ["cur_avg_attempts", "cur_avg_hints", "cur_log_median_time"]},
    "mastery": {"tab": ["cur_mastery", "cur_log_total_opportunities", "mean_mastery",
                        "n_mastered_skills"]},
    "history": {"tab": ["n_assignments_so_far", "n_skills_so_far", "overall_accuracy"],
                "earlier_steps": True},
}
FACTOR_LABELS = {"topic": "Position in the curriculum", "performance": "Recent performance",
                 "effort": "Support needed (hints, attempts, time)", "mastery": "Estimated mastery",
                 "history": "Practice history"}
MIN_NOTABLE_EFFECT = 0.02     # factors that move the probability by < 2 percentage points are not narrated


# ----------------------------------------------------------------------------
# 1. Bayesian Knowledge Tracing
# ----------------------------------------------------------------------------
def bkt_step(p_known: float, correct: int, params: dict) -> float:
    """Update P(known) after one response, then apply the learning transition."""
    s, g, l = params["p_slip"], params["p_guess"], params["p_learn"]
    if correct:
        num = p_known * (1.0 - s)
        den = num + (1.0 - p_known) * g
    else:
        num = p_known * s
        den = num + (1.0 - p_known) * (1.0 - g)
    posterior = num / den if den > 0 else p_known
    return posterior + (1.0 - posterior) * l


def bkt_p_correct(p_known: float, params: dict) -> float:
    return p_known * (1.0 - params["p_slip"]) + (1.0 - p_known) * params["p_guess"]


# ----------------------------------------------------------------------------
# 2. Learner state -> model features (used by training AND serving)
# ----------------------------------------------------------------------------
def step_vector(feats: dict) -> List[float]:
    """Scaled per-step feature vector fed to the neural network (+1 'step exists' flag)."""
    return [feats[k] / FEATURE_SCALE.get(k, 1.0) for k in STEP_FEATURES] + [1.0]


def context_vector(feats: dict) -> np.ndarray:
    return np.array([feats[k] / FEATURE_SCALE.get(k, 1.0) for k in CONTEXT_FEATURES], dtype=np.float32)


class LearnerState:
    """Incrementally tracks one student's history and emits model features."""

    def __init__(self, bkt: Dict[int, dict], skill_index: Dict[int, int]):
        self.bkt = bkt
        self.skill_index = skill_index
        self.none_code = len(skill_index)           # code used for "no previous skill" / unknown skill
        self.mastery: Dict[int, float] = {}
        self.opportunities: Dict[int, int] = {}
        self.trail: List[int] = []                  # consecutive-distinct skills studied
        self.steps: List[tuple] = []                # (skill code, scaled step vector) per learning entry
        self.n_assignments = 0
        self.total_correct = 0
        self.total_responses = 0
        self.entry_accuracy: List[float] = []

    def params(self, skill_id: int) -> dict:
        return self.bkt.get(skill_id, DEFAULT_BKT)

    def mastery_of(self, skill_id: int) -> float:
        """Current P(known); never-practised skills fall back to the skill prior."""
        return self.mastery.get(skill_id, self.params(skill_id)["p_init"])

    def update(self, skill_id, responses, attempts, hints, times) -> dict:
        params = self.params(skill_id)
        m = self.mastery.get(skill_id, params["p_init"])
        for r in responses:
            m = bkt_step(m, int(r), params)
        self.mastery[skill_id] = m
        n = len(responses)
        self.opportunities[skill_id] = self.opportunities.get(skill_id, 0) + n
        correct_n = int(sum(responses))
        self.total_correct += correct_n
        self.total_responses += n
        self.n_assignments += 1
        acc = correct_n / n
        self.entry_accuracy.append(acc)
        if not self.trail or self.trail[-1] != skill_id:
            self.trail.append(skill_id)

        streak = 0
        for r in reversed(responses):
            if int(r) == 1:
                streak += 1
            else:
                break
        none = self.none_code
        prev = self.skill_index.get(self.trail[-2], none) if len(self.trail) >= 2 else none
        prev2 = self.skill_index.get(self.trail[-3], none) if len(self.trail) >= 3 else none
        times_c = np.clip(np.asarray(times, dtype=float), 0.5, 600.0)
        mastery_values = list(self.mastery.values())
        feats = {
            "cur_skill": self.skill_index.get(skill_id, none),
            "prev_skill": prev,
            "prev2_skill": prev2,
            "cur_n_responses": float(min(n, 100)),
            "cur_accuracy": acc,
            "cur_streak": float(min(streak, 10)),
            "cur_completed": float(streak >= 3),
            "cur_avg_attempts": float(np.clip(attempts, 1, 10).mean()),
            "cur_avg_hints": float(np.clip(hints, 0, 10).mean()),
            "cur_log_median_time": float(np.log1p(np.median(times_c))),
            "cur_mastery": m,
            "cur_log_total_opportunities": math.log1p(min(self.opportunities[skill_id], 500)),
            "recent_accuracy": float(np.mean(self.entry_accuracy[-3:])),
            "n_assignments_so_far": float(min(self.n_assignments, 100)),
            "n_skills_so_far": float(len(self.mastery)),
            "overall_accuracy": self.total_correct / self.total_responses,
            "mean_mastery": float(np.mean(mastery_values)),
            "n_mastered_skills": float(sum(v >= MASTERY_THRESHOLD for v in mastery_values)),
        }
        self.steps.append((feats["cur_skill"], step_vector(feats)))
        return feats

    def sequence(self):
        """Left-padded window of the last SEQ_LEN learning steps for the neural network.

        Returns (num: (SEQ_LEN, STEP_CHANNELS) float32, skl: (SEQ_LEN,) int64 skill codes).
        """
        num = np.zeros((SEQ_LEN, sequencer.STEP_CHANNELS), dtype=np.float32)
        skl = np.full(SEQ_LEN, self.none_code, dtype=np.int64)
        window = self.steps[-SEQ_LEN:]
        offset = SEQ_LEN - len(window)
        for i, (code, vec) in enumerate(window):
            num[offset + i] = vec
            skl[offset + i] = code
        return num, skl

    def snapshot(self, feats: dict):
        """(tabular feats, sequence window, skills, context) = everything the ensemble consumes."""
        num, skl = self.sequence()
        return feats, num, skl, context_vector(feats)


# ----------------------------------------------------------------------------
# 3. Model access (neural sequence network + trees), prerequisite layer
# ----------------------------------------------------------------------------
def tabular_proba(bundle: dict, feature_rows: List[dict]) -> np.ndarray:
    frame = pd.DataFrame(feature_rows)[FEATURE_COLUMNS]
    for col in CATEGORICAL_FEATURES:
        frame[col] = frame[col].astype(int)
    return np.asarray(bundle["model"].predict_proba(frame))


predict_proba = tabular_proba      # backwards-compatible name


def sequence_proba(bundle: dict, nums, skls, ctxs) -> np.ndarray:
    n_codes = len(bundle["skill_index"]) + 1
    return sequencer.predict_proba(bundle["sequence_net"], n_codes, np.asarray(nums),
                                   np.asarray(skls), np.asarray(ctxs))


def ensemble_proba(bundle: dict, feature_rows: List[dict], nums, skls, ctxs) -> np.ndarray:
    """Next-topic probabilities = w * neural sequence network + (1 - w) * gradient-boosted trees."""
    tab = tabular_proba(bundle, feature_rows)
    w = float(bundle.get("ensemble_weight", 0.0))
    if w <= 0.0 or bundle.get("sequence_net") is None:
        return tab
    return w * sequence_proba(bundle, nums, skls, ctxs) + (1.0 - w) * tab


def mastery_label(m: float) -> str:
    if m >= MASTERY_THRESHOLD:
        return "mastered"
    if m >= STRUGGLING_BELOW:
        return "progressing"
    return "not yet learned"


def unmet_prerequisites(bundle: dict, state: LearnerState, skill_id: int) -> List[dict]:
    """Prerequisites with RECORDED practice and mastery below the threshold.

    A prerequisite the learner has never practised in the supplied history is not evidence of
    non-mastery, so it cannot block a topic; it is reported as 'unverified' instead.
    """
    unmet = []
    for edge in bundle["prerequisites"].get(skill_id, []):
        pre = edge["skill_id"]
        if pre in state.mastery and state.mastery[pre] < PREREQ_READY:
            unmet.append({"skill_id": pre, "mastery": state.mastery[pre], "edge": edge, "observed": True})
    return unmet


# ----------------------------------------------------------------------------
# 4. Explainability: how much did each learner factor drive the model's decision?
# ----------------------------------------------------------------------------
def _neutralise(bundle: dict, feats: dict, num, skl, ctx, group: str):
    """Copy of the model input with one factor replaced by the 'typical learner' value.

    The same replacement is applied to BOTH ensemble members: the tabular features and the neural
    network window (last step, context vector, and - for topic/history - the skill identities and
    earlier steps).
    """
    spec = FACTOR_GROUPS[group]
    base = bundle["baseline"]
    f, n, s, c = dict(feats), num.copy(), skl.copy(), ctx.copy()
    none = len(bundle["skill_index"])
    for name in spec["tab"]:
        if name in CATEGORICAL_FEATURES:
            f[name] = none
            continue
        f[name] = base[name]
        scaled = base[name] / FEATURE_SCALE.get(name, 1.0)
        if name in STEP_FEATURES:
            n[-1, STEP_FEATURES.index(name)] = scaled
        if name in CONTEXT_FEATURES:
            c[CONTEXT_FEATURES.index(name)] = scaled
    if spec.get("skills"):
        s[:] = none
    if spec.get("earlier_steps"):
        n[:-1] = 0.0
        s[:-1] = none
    return f, n, s, c


def driver_effects(bundle: dict, feats: dict, num, skl, ctx, target_pos: int, mask: np.ndarray) -> List[dict]:
    """Counterfactual attribution (factor occlusion) on the real ensemble.

    For each learner factor: probability of the explained topic with the real input, minus the
    probability when that factor is replaced by the typical value.  Probabilities are renormalised
    over `mask` (the topics that are actually selectable), so they match the reported confidence.
    effect > 0 : the factor pushed the model TOWARDS the topic;  effect < 0 : it pushed away.
    Effects of different factors overlap somewhat and are not meant to be summed.
    """
    groups = list(FACTOR_GROUPS)
    variants = [(feats, num, skl, ctx)] + [_neutralise(bundle, feats, num, skl, ctx, g) for g in groups]
    probs = ensemble_proba(bundle, [v[0] for v in variants], np.stack([v[1] for v in variants]),
                           np.stack([v[2] for v in variants]), np.stack([v[3] for v in variants]))
    probs = probs * mask[None, :]
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    full = float(probs[0, target_pos])
    out = [{"factor": g, "effect": full - float(row[target_pos]),
            "p_with": full, "p_without": float(row[target_pos])}
           for g, row in zip(groups, probs[1:])]
    return sorted(out, key=lambda d: -abs(d["effect"]))


# ----------------------------------------------------------------------------
# 5. Template-based natural-language explanation engine
# ----------------------------------------------------------------------------
def _pct(x: float) -> str:
    return f"{100.0 * x:.0f}%"


def _pct_floor(x: float) -> str:
    """Rounds DOWN so a value below a threshold never displays as equal to it."""
    return f"{math.floor(100.0 * x)}%"


def _num_floor(x: float) -> str:
    return f"{math.floor(1000.0 * x) / 1000.0:.3f}"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _strength(effect: float) -> str:
    a = abs(effect)
    return "strongly" if a >= 0.15 else "clearly" if a >= 0.05 else "slightly"


def describe_factor(group: str, v: dict) -> dict:
    """Evidence phrase (what the learner did) + pedagogical meaning, chosen by the learner's values."""
    if group == "topic":
        prev = f" (you came to it after '{v['prev_name']}')" if v.get("prev_name") else ""
        return {"evidence": f"where '{v['cur_name']}' sits in the usual learning order{prev}",
                "meaning": "many learners continue along this route", "readiness": "neutral", "caution": ""}
    if group == "performance":
        acc = v["correct"] / v["n"]
        if acc >= 0.8 and v["streak"] >= 3:
            meaning, ready = "a strong sign that the skill is secure", "ready"
        elif acc < 0.5 or (v["streak"] == 0 and acc < 0.7):
            meaning, ready = "a sign that more practice is needed", "not_ready"
        else:
            meaning, ready = "a mixed picture: mostly on track but not fully steady yet", "mixed"
        return {"evidence": f"your recent answers ({v['correct']} of {v['n']} right on the first try, "
                            f"{v['streak']} in a row at the end)", "meaning": meaning, "readiness": ready,
                "caution": "your accuracy suggests more practice would still help"}
    if group == "effort":
        h, a = v["avg_hints"], v["avg_attempts"]
        if h < 0.3 and a < 1.3:
            meaning, ready = "you are working independently and fluently", "ready"
        elif h >= 1.0 or a >= 2.0:
            meaning, ready = "heavy reliance on hints suggests the topic is still hard", "not_ready"
        else:
            meaning, ready = "some support is still needed", "mixed"
        return {"evidence": f"how much help you needed ({h:.1f} hints and {a:.1f} attempts per question "
                            f"on average, about {v['median_time']:.0f} seconds to answer)",
                "meaning": meaning, "readiness": ready,
                "caution": "the amount of help you needed suggests the topic is still hard for you"}
    if group == "mastery":
        status = mastery_label(v["mastery"])
        meaning = {"mastered": "enough to move on", "progressing": "partly secure",
                   "not yet learned": "not secure yet"}[status]
        ready = {"mastered": "ready", "progressing": "mixed", "not yet learned": "not_ready"}[status]
        return {"evidence": f"our estimate that you know '{v['cur_name']}' ({_pct_floor(v['mastery'])}, {status})",
                "meaning": meaning, "readiness": ready,
                "caution": f"your mastery of '{v['cur_name']}' is not yet secure"}
    # history
    meaning = ("a short record, so the model has little history to go on" if v["n_assignments"] <= 1
               else "a broader record to judge readiness from")
    return {"evidence": f"your practice so far ({_plural(v['n_assignments'], 'assignment')} covering "
                        f"{_plural(v['n_skills'], 'skill')}, {_pct(v['overall_accuracy'])} correct overall)",
            "meaning": meaning, "readiness": "neutral", "caution": ""}


def _driver_sentences(drivers: List[dict], topic: str) -> List[str]:
    """Student-facing sentences for the strongest positive driver(s) and the strongest opposing one."""
    pos = [d for d in drivers if d["effect"] >= MIN_NOTABLE_EFFECT][:2]
    neg = [d for d in drivers if d["effect"] <= -MIN_NOTABLE_EFFECT]
    out = []
    for i, d in enumerate(pos):
        lead = "Main reason: " if i == 0 else "Also: "
        if d["readiness"] == "not_ready":
            # the model follows what comparable learners did next; do not present that as readiness
            out.append(f"{lead}{d['evidence']} {_strength(d['effect'])} pointed towards '{topic}', because "
                       f"learners in this position usually moved on next - even though {d['caution']}.")
        else:
            out.append(f"{lead}{d['evidence']} {_strength(d['effect'])} pointed towards '{topic}' - {d['meaning']}.")
    if neg:
        d = neg[0]
        out.append(f"On the other hand, {d['evidence']} weighed {_strength(d['effect'])} against '{topic}'.")
    if not pos and not neg:
        out.append("No single factor stood out; the suggestion reflects the overall pattern of your practice.")
    return out


def build_explanations(ctx: dict) -> dict:
    cur, rec = ctx["current_name"], ctx["recommended_name"]
    m, conf, kind = ctx["current_mastery"], ctx["confidence"], ctx["recommendation_type"]
    n, correct, streak = ctx["cur_n"], ctx["cur_correct"], ctx["cur_streak"]
    status = mastery_label(m)
    explained = ctx["explained_name"]

    # attach evidence + meaning to every driver
    for d in ctx["drivers"]:
        d.update(describe_factor(d["factor"], ctx["values"]))

    perf = (f"You answered {correct} of {n} '{cur}' questions correctly on the first try"
            f" and finished with {streak} correct in a row.")
    mastery_txt = f"Your estimated mastery of '{cur}' is {_pct_floor(m)} ({status})."
    if status == "mastered":
        advice = "You have shown enough consistent success to move on."
    elif status == "progressing":
        advice = "You are making progress; a little extra practice on this topic would still help."
    else:
        advice = ("This topic is not yet secure, so consider a short review of it "
                  "before or alongside the next topic.")
    reasons = " ".join(_driver_sentences(ctx["drivers"], explained))

    if kind == "advance":
        prereq = ""
        seen = [p for p in ctx["satisfied_prereqs"] if p["observed"]]
        unseen = [p for p in ctx["satisfied_prereqs"] if not p["observed"]]
        if seen:
            prereq += " Its prerequisite topics are in place: " + ", ".join(
                f"'{p['name']}' ({_pct_floor(p['mastery'])})" for p in seen) + "."
        if unseen:
            prereq += (" No practice is recorded for " + ", ".join(f"'{p['name']}'" for p in unseen)
                       + ", so that prerequisite could not be checked.")
        readiness = (f" We estimate a {_pct(ctx['predicted_correct'])} chance that you answer "
                     f"the first '{rec}' question correctly.")
        student = (f"{perf} {mastery_txt} Suggested next topic: '{rec}' "
                   f"(the model's confidence is {_pct(conf)}). {reasons}{prereq}{readiness} {advice}")
    else:
        blocked = ctx["blocked"][0] if ctx["blocked"] else None
        need = (f"The topic learners with a pattern like yours most often take next is '{blocked['name']}'. "
                f"{reasons} However, it builds on '{rec}', where your mastery is "
                f"{_pct_floor(ctx['recommended_mastery'])} (it needs {_pct(PREREQ_READY)}). " if blocked else "")
        if kind == "review_prerequisite":
            student = (f"{perf} {mastery_txt} {need}Strengthening '{rec}' first will make the next "
                       f"topics easier. {advice}")
        else:  # continue_current
            student = (f"{perf} {mastery_txt} {need}Keep practising '{rec}' until your mastery "
                       f"reaches {_pct(PREREQ_READY)} or more, then move on.")

    if ctx["blocked"] and kind == "advance":
        b = ctx["blocked"][0]
        need_pre = b["unmet"][0]
        student += (f" '{b['name']}' was also a likely option, but it first needs "
                    f"'{need_pre['name']}' (mastery {_pct_floor(need_pre['mastery'])}, "
                    f"required {_pct(PREREQ_READY)}).")

    # --- educator version (adds the numbers behind the decision) -------------
    w = ctx["ensemble_weight"]
    comp = (f"{_pct(w)} neural sequence network + {_pct(1 - w)} gradient-boosted trees ({ctx['tree_name']})"
            if w > 0 else f"gradient-boosted trees only ({ctx['tree_name']}; neural component not available)")
    edu = [
        f"Recommended: '{rec}' [{kind}], model confidence {_pct(conf)} "
        f"(renormalised over prerequisite-eligible topics). Next-topic model: {comp}.",
        f"BKT mastery of '{cur}': {m:.3f} ({status}); first-attempt accuracy {correct}/{n}; "
        f"final streak {streak}; avg hints {ctx['avg_hints']:.2f}; avg attempts {ctx['avg_attempts']:.2f}.",
        f"Learning history: {_plural(ctx['n_assignments'], 'assignment')}, {_plural(ctx['n_skills'], 'skill')} tracked, "
        f"{ctx['n_mastered']} at mastery >= {_pct(MASTERY_THRESHOLD)}; overall accuracy "
        f"{_pct(ctx['overall_accuracy'])}.",
        f"Learning path (most recent last): {ctx['trail_text']}.",
        f"Decision drivers for '{explained}' (each factor replaced by the typical-learner value; "
        f"effect = change in the model's probability, percentage points):",
    ]
    for d in ctx["drivers"]:
        sign = "+" if d["effect"] >= 0 else "-"
        edu.append(f"  * {FACTOR_LABELS[d['factor']]}: {sign}{abs(100 * d['effect']):.1f} pp "
                   f"({_pct(d['p_with'])} with, {_pct(d['p_without'])} without) - {d['evidence']}; "
                   f"{d['meaning']}.")
    if ctx["satisfied_prereqs"]:
        edu.append("Prerequisites: " + "; ".join(
            (f"'{p['name']}' mastery {p['mastery']:.2f} (>= {PREREQ_READY:.2f})" if p["observed"]
             else f"'{p['name']}' no recorded practice")
            for p in ctx["satisfied_prereqs"]) + " (unverified prerequisites do not block a topic).")
    for b in ctx["blocked"]:
        edu.append(f"Filtered out: '{b['name']}' (model probability {b['probability']:.3f}) - "
                   + "; ".join(f"needs '{u['name']}' (mastery {_num_floor(u['mastery'])} < {PREREQ_READY:.2f})"
                               for u in b["unmet"]) + ".")
    edu.append("Driver effects overlap and are not additive. Prerequisite links are data-inferred from "
               "observed learning orders, not curriculum-validated.")
    metrics = ctx.get("metrics") or {}
    if "unseen_class_top1" in metrics:
        edu.append(f"Reliability: top-1 next-topic accuracy {metrics['top1']:.2f} on unseen students of known "
                   f"classes, but only {metrics['unseen_class_top1']:.2f} on entirely unseen classes - "
                   f"read this as 'what comparable learners did next', not as a proven optimum.")
    return {"student": student, "educator": edu}


# ----------------------------------------------------------------------------
# 6. Recommendation routine (the function the API and test.py both call)
# ----------------------------------------------------------------------------
def recommend(bundle: dict, history: List[dict], top_k: int = 3) -> dict:
    if not history:
        raise ValueError("history must contain at least one learning entry")
    names = bundle["skill_names"]
    state = LearnerState(bundle["bkt"], bundle["skill_index"])
    feats = None
    for ep in history:
        if ep["skill_id"] not in bundle["skill_index"]:
            raise ValueError(f"Unknown skill_id {ep['skill_id']}")
        feats = state.update(ep["skill_id"], ep["responses"], ep["attempts"],
                             ep["hints"], ep["response_times_sec"])
    last = history[-1]
    cur_id = last["skill_id"]

    feats, seq_num, seq_skl, seq_ctx = state.snapshot(feats)
    probs = ensemble_proba(bundle, [feats], seq_num[None], seq_skl[None], seq_ctx[None])[0]
    classes = bundle["classes"]
    class_pos = {int(c): i for i, c in enumerate(classes)}
    candidates = [(int(c), float(p)) for c, p in zip(classes, probs) if int(c) != cur_id]
    candidates.sort(key=lambda t: -t[1])

    eligible, blocked = [], []
    for cid, p in candidates:
        unmet = unmet_prerequisites(bundle, state, cid)
        (blocked if unmet else eligible).append((cid, p, unmet))

    total_mass = sum(p for _, p, _ in eligible) + sum(p for _, p, _ in blocked)
    mass = sum(p for _, p, _ in eligible)
    remediate = bool(blocked) and (not eligible or blocked[0][1] > eligible[0][1])
    if not remediate:
        kind = "advance"
        rec_id = eligible[0][0]
        confidence = eligible[0][1] / mass
        ranked = [(cid, p / mass) for cid, p, _ in eligible[:top_k]]
        explained_id = rec_id
        elig_ids = {e[0] for e in eligible}
        sel_mask = np.array([1.0 if int(c) in elig_ids else 0.0 for c in classes])
    else:
        # the topic learners most often take next is locked: work on its weakest missing prerequisite
        rec_id = min(blocked[0][2], key=lambda u: u["mastery"])["skill_id"]
        need_mass = sum(p for _, p, unmet in blocked if any(u["skill_id"] == rec_id for u in unmet))
        confidence = need_mass / total_mass if total_mass > 0 else 0.0
        kind = "continue_current" if rec_id == cur_id else "review_prerequisite"
        ranked = ([(rec_id, confidence)] + [(cid, p / mass) for cid, p, _ in eligible[:top_k - 1]]
                  if mass > 0 else [(rec_id, confidence)])
        explained_id = blocked[0][0]          # explain what the model itself wanted
        sel_mask = np.array([0.0 if int(c) == cur_id else 1.0 for c in classes])

    # --- which learner factors drove the model's choice? ---------------------
    drivers = driver_effects(bundle, feats, seq_num, seq_skl, seq_ctx, class_pos[explained_id], sel_mask)

    blocked_view = []
    for cid, p, unmet in blocked[:5]:
        if p < 0.01 and len(blocked_view) >= 1:
            break
        blocked_view.append({
            "skill_id": cid, "name": names[cid], "probability": p,
            "unmet": [{"skill_id": u["skill_id"], "name": names.get(u["skill_id"], str(u["skill_id"])),
                       "mastery": u["mastery"], "observed": True} for u in unmet]})
    blocked_view = blocked_view[:2]

    rec_params = state.params(rec_id)
    rec_mastery = state.mastery_of(rec_id)
    satisfied = []
    for edge in bundle["prerequisites"].get(rec_id, []):
        pm = state.mastery_of(edge["skill_id"])
        if pm >= PREREQ_READY:
            satisfied.append({"skill_id": edge["skill_id"],
                              "name": names.get(edge["skill_id"], str(edge["skill_id"])),
                              "mastery": pm, "observed": edge["skill_id"] in state.mastery})
    cur_mastery = state.mastery_of(cur_id)
    pred_correct = bkt_p_correct(rec_mastery, rec_params)

    n = len(last["responses"])
    inv_index = {v: k for k, v in bundle["skill_index"].items()}
    prev_code = feats["prev_skill"]
    values = {
        "cur_name": names[cur_id],
        "prev_name": names.get(inv_index[prev_code]) if prev_code in inv_index else None,
        "correct": int(sum(last["responses"])), "n": n, "streak": int(feats["cur_streak"]),
        "avg_hints": feats["cur_avg_hints"], "avg_attempts": feats["cur_avg_attempts"],
        "median_time": float(np.expm1(feats["cur_log_median_time"])),
        "mastery": cur_mastery, "n_assignments": state.n_assignments, "n_skills": len(state.mastery),
        "overall_accuracy": feats["overall_accuracy"],
    }
    ctx = {
        "current_name": names[cur_id], "recommended_name": names[rec_id],
        "explained_name": names[explained_id],
        "current_mastery": cur_mastery, "confidence": confidence, "recommendation_type": kind,
        "cur_n": n, "cur_correct": int(sum(last["responses"])), "cur_streak": int(feats["cur_streak"]),
        "avg_hints": feats["cur_avg_hints"], "avg_attempts": feats["cur_avg_attempts"],
        "n_assignments": state.n_assignments, "n_skills": len(state.mastery),
        "n_mastered": int(feats["n_mastered_skills"]), "overall_accuracy": feats["overall_accuracy"],
        "satisfied_prereqs": satisfied, "blocked": blocked_view,
        "predicted_correct": pred_correct, "recommended_mastery": rec_mastery,
        "drivers": drivers, "values": values,
        "ensemble_weight": float(bundle.get("ensemble_weight", 0.0)) if bundle.get("sequence_net") is not None else 0.0,
        "tree_name": bundle.get("model_name", "trees"),
        "trail_text": " -> ".join(names[s] for s in state.trail[-6:]) or names[cur_id],
        "metrics": bundle.get("metrics"),
    }
    explanation = build_explanations(ctx)

    return {
        "recommended_skill_id": rec_id,
        "recommended_topic": names[rec_id],
        "recommendation_type": kind,
        "current_skill_id": cur_id,
        "current_topic": names[cur_id],
        "mastery_probability": round(cur_mastery, 4),
        "mastery_level": mastery_label(cur_mastery),
        "confidence": round(confidence, 4),
        "predicted_first_answer_correct_probability": round(pred_correct, 4),
        "alternatives": [{"skill_id": cid, "topic": names[cid], "confidence": round(p, 4)}
                         for cid, p in ranked[1:]],
        "filtered_by_prerequisites": [
            {"skill_id": b["skill_id"], "topic": b["name"], "model_probability": round(b["probability"], 4),
             "missing_prerequisites": [{"skill_id": u["skill_id"], "topic": u["name"],
                                        "mastery": round(u["mastery"], 4),
                                        "practice_recorded": True} for u in b["unmet"]]}
            for b in blocked_view],
        "model_components": {"neural_sequence_weight": round(ctx["ensemble_weight"], 4),
                             "tree_model_weight": round(1.0 - ctx["ensemble_weight"], 4),
                             "tree_model": ctx["tree_name"]},
        "explanation": {
            "student": explanation["student"],
            "educator": explanation["educator"],
            "explained_topic": names[explained_id],
            "drivers": [{"factor": d["factor"], "label": FACTOR_LABELS[d["factor"]],
                         "evidence": d["evidence"], "interpretation": d["meaning"],
                         "effect_percentage_points": round(100.0 * d["effect"], 2),
                         "direction": ("towards" if d["effect"] >= MIN_NOTABLE_EFFECT else
                                       "against" if d["effect"] <= -MIN_NOTABLE_EFFECT else "negligible"),
                         "probability_with": round(d["p_with"], 4),
                         "probability_without": round(d["p_without"], 4)} for d in drivers],
        },
    }


# ----------------------------------------------------------------------------
# 7. FastAPI
# ----------------------------------------------------------------------------
class LearningEntry(BaseModel):
    skill_id: int = Field(..., description="ASSISTments skill id")
    responses: List[int] = Field(..., min_length=1, max_length=500,
                                 description="First-attempt correctness (1/0), oldest first")
    attempts: Optional[List[int]] = Field(None, description="Attempts per problem (default 1 if correct else 2)")
    hints: Optional[List[int]] = Field(None, description="Hints used per problem (default 0)")
    response_times_sec: Optional[List[float]] = Field(None, description="Seconds to first response (default 20)")

    @field_validator("responses")
    @classmethod
    def _binary(cls, v):
        if any(r not in (0, 1) for r in v):
            raise ValueError("responses must contain only 0 or 1")
        return v

    @model_validator(mode="after")
    def _lengths(self):
        n = len(self.responses)
        for name in ("attempts", "hints", "response_times_sec"):
            seq = getattr(self, name)
            if seq is not None and len(seq) != n:
                raise ValueError(f"{name} must have the same length as responses ({n})")
        if self.attempts is not None and any(a < 1 for a in self.attempts):
            raise ValueError("attempts must be >= 1")
        if self.hints is not None and any(h < 0 for h in self.hints):
            raise ValueError("hints must be >= 0")
        if self.response_times_sec is not None and any(t < 0 for t in self.response_times_sec):
            raise ValueError("response_times_sec must be >= 0")
        return self

    def to_dict(self) -> dict:
        n = len(self.responses)
        return {
            "skill_id": self.skill_id,
            "responses": self.responses,
            "attempts": self.attempts or [1 if r else 2 for r in self.responses],
            "hints": self.hints or [0] * n,
            "response_times_sec": self.response_times_sec or [20.0] * n,
        }


class RecommendRequest(BaseModel):
    student_id: Optional[str] = None
    history: List[LearningEntry] = Field(..., min_length=1, max_length=300,
                                         description="Chronological learning entries; the LAST one is the current skill")
    top_k: int = Field(3, ge=1, le=10)


_bundle: Optional[dict] = None


def load_bundle(path: Path = MODEL_PATH) -> dict:
    global _bundle
    if _bundle is None:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Trained model not found: {path}. Run model/explainable-learning-path-train.py first.")
        with open(path, "rb") as fh:
            _bundle = pickle.load(fh)
        missing = [k for k in ("sequence_net", "baseline", "ensemble_weight") if k not in _bundle]
        if missing:
            raise RuntimeError(f"Model file was built by an older version (missing {missing}). "
                               "Re-run model/explainable-learning-path-train.py.")
    return _bundle


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_bundle()
    yield


app = FastAPI(
    title="Explainable Learning Path API",
    description="BKT mastery tracing + neural sequence network / LightGBM next-topic ensemble + "
                "prerequisite-aware ranking + factor-attributed natural-language explanations.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    b = load_bundle()
    return {"service": "Explainable Learning Path", "status": "ok",
            "model": f"neural sequence network ({b['ensemble_weight']:.0%}) + {b['model_name']}",
            "skills_known": len(b["skill_index"]),
            "recommendable_topics": len(b["classes"]), "endpoints": ["/recommend", "/skills", "/health", "/docs"]}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _bundle is not None}


@app.get("/skills")
def skills():
    b = load_bundle()
    return [{"skill_id": sid, "name": b["skill_names"][sid],
             "recommendable": sid in set(b["classes"])} for sid in sorted(b["skill_index"])]


@app.post("/recommend")
def recommend_endpoint(req: RecommendRequest):
    bundle = load_bundle()
    try:
        result = recommend(bundle, [e.to_dict() for e in req.history], top_k=req.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    result["student_id"] = req.student_id
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=9115, reload=False)
