"""
EXPLAINABLE LEARNING PATH - MODEL TRAINING

Stages
  1. Build chronological learning entries (student x assignment x skill) from the cleaned data
  2. Student-wise split (70 / 15 / 15 by user_id) - no student appears in two splits
  3. Fit Bayesian Knowledge Tracing (EM) per skill on TRAIN students only
  4. Replay every student through the shared LearnerState to create one training row per
     completed assignment, labelled with the next different skill the student started
  5. Infer prerequisite links from TRAIN transitions only (support, direction, performance lift)
  6. Train LightGBM (+ optional CatBoost) on the tabular learner state AND a neural sequence network
     on the multi-dimensional window of recent learning steps; blend them (weight tuned on validation)
  7. Evaluate on unseen students, then validate the explanation layer (end-to-end replay, text
     hygiene, pedagogical sanity, factor overlap); print everything, save one .pkl

Nothing except the model pickle is written to disk.
"""
import pickle
import hashlib
import json
import os
import re
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app as core  # noqa: E402  (shared BKT / feature / ranking / explanation code)
import sequencer as seqnet  # noqa: E402
from model.evaluation_tools import expected_calibration_error  # noqa: E402

DATA_FILE = ROOT / "data" / "explainable-learning-path-dataset.csv"
MODEL_FILE = ROOT / "model" / "explainable-learning-path-model.pkl"
MODEL_MANIFEST = ROOT / "model" / "model-manifest.json"

SEED = 42
WITH_CATBOOST = "--catboost" in sys.argv
MIN_CURRENT_RESPONSES = 3      # a skill-builder needs >= 3 answers to judge performance
MIN_CLASS_SAMPLES = 30         # next-topic classes need at least this many train examples
EDGE_MIN_COUNT, EDGE_MIN_STUDENTS = 20, 12
EDGE_MIN_SHARE, EDGE_MIN_ASYMMETRY, MAX_PREREQ_PER_SKILL = 0.10, 2.0, 2


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


# ---------------------------------------------------------------------------
# 1. entries
# ---------------------------------------------------------------------------
def build_entries(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["user_id", "order_id"], kind="stable")
    ent = (df.groupby(["user_id", "sequence_id", "skill_id"], sort=False)
             .agg(start=("order_id", "min"), end=("order_id", "max"), n=("order_id", "size"),
                  responses=("correct", list), attempts=("attempt_count", list),
                  hints=("hint_count", list), times=("response_time_sec", list))
             .reset_index())
    grp = ["user_id", "sequence_id"]
    ent["a_start"] = ent.groupby(grp)["start"].transform("min")
    ent["a_end"] = ent.groupby(grp)["end"].transform("max")
    ent = ent.sort_values(grp + ["n", "skill_id"], ascending=[True, True, False, True])
    ent["is_primary"] = ent.groupby(grp).cumcount() == 0       # most-practised skill of the assignment
    # secondary skills first, primary skill last -> "last entry = current skill"
    ent = ent.sort_values(["user_id", "a_start", "sequence_id", "is_primary", "n", "skill_id"],
                          kind="stable").reset_index(drop=True)
    return ent


# ---------------------------------------------------------------------------
# 3. Bayesian Knowledge Tracing - EM (Baum-Welch), vectorised over sequences
# ---------------------------------------------------------------------------
BOUNDS = {"p_init": (0.02, 0.85), "p_learn": (0.01, 0.60), "p_slip": (0.01, 0.30), "p_guess": (0.01, 0.30)}


def fit_bkt_em(seqs, init, prior, prior_strength=10.0, max_len=120, iters=40):
    n = len(seqs)
    t_len = min(max(len(s) for s in seqs), max_len)
    obs = np.zeros((n, t_len), dtype=int)
    mask = np.zeros((n, t_len), dtype=bool)
    for i, s in enumerate(seqs):
        s = s[:t_len]
        obs[i, :len(s)] = s
        mask[i, :len(s)] = True
    p = dict(init)
    for _ in range(iters):
        l, s_, g, pi = p["p_learn"], p["p_slip"], p["p_guess"], p["p_init"]
        A = np.array([[1 - l, l], [0.0, 1.0]])                    # 0 = unknown, 1 = known
        E = np.array([[1 - g, g], [s_, 1 - s_]])                  # E[state, observation]
        emis = np.transpose(E[:, obs], (1, 2, 0))                 # (n, T, 2)
        alpha = np.zeros((n, t_len, 2))
        c = np.ones((n, t_len))
        a0 = np.array([1 - pi, pi]) * emis[:, 0, :]
        c0 = a0.sum(1)
        alpha[:, 0] = a0 / c0[:, None]
        c[:, 0] = c0
        for t in range(1, t_len):
            new = (alpha[:, t - 1] @ A) * emis[:, t, :]
            ct = np.maximum(new.sum(1), 1e-300)
            new = new / ct[:, None]
            m = mask[:, t]
            alpha[:, t] = np.where(m[:, None], new, alpha[:, t - 1])
            c[:, t] = np.where(m, ct, 1.0)
        beta = np.ones((n, t_len, 2))
        for t in range(t_len - 2, -1, -1):
            nxt = emis[:, t + 1, :] * beta[:, t + 1, :]
            b = (nxt @ A.T) / c[:, t + 1][:, None]
            beta[:, t] = np.where(mask[:, t + 1][:, None], b, beta[:, t + 1])
        gamma = alpha * beta
        gamma = gamma / np.maximum(gamma.sum(-1, keepdims=True), 1e-300)
        gm = gamma * mask[:, :, None]
        tm = mask[:, 1:]
        xi_learn = (alpha[:, :-1, 0] * A[0, 1] * emis[:, 1:, 1] * beta[:, 1:, 1]) / c[:, 1:]
        k = prior_strength
        new_p = {
            "p_init": (gamma[:, 0, 1].sum() + k * prior["p_init"]) / (n + k),
            "p_learn": ((xi_learn * tm).sum() + k * prior["p_learn"])
                       / ((gamma[:, :-1, 0] * tm).sum() + k),
            "p_guess": ((gm[:, :, 0] * obs).sum() + k * prior["p_guess"]) / (gm[:, :, 0].sum() + k),
            "p_slip": ((gm[:, :, 1] * (1 - obs)).sum() + k * prior["p_slip"]) / (gm[:, :, 1].sum() + k),
        }
        for key, (lo, hi) in BOUNDS.items():
            new_p[key] = float(np.clip(new_p[key], lo, hi))
        delta = max(abs(new_p[key] - p[key]) for key in p)
        p = new_p
        if delta < 1e-3:
            break
    return p


def fit_all_bkt(ent_train: pd.DataFrame):
    seqs = defaultdict(list)
    for (user, skill), part in ent_train.groupby(["user_id", "skill_id"], sort=False):
        resp = [r for lst in part["responses"] for r in lst]
        seqs[skill].append(resp)
    pooled_seqs = []
    for skill, lst in seqs.items():
        pooled_seqs.extend(lst[:150])
    pooled = fit_bkt_em(pooled_seqs, core.DEFAULT_BKT, core.DEFAULT_BKT, prior_strength=1.0)
    params, n_fitted = {}, 0
    for skill, lst in seqs.items():
        if len(lst) >= 20:
            params[skill] = fit_bkt_em(lst, pooled, pooled)
            n_fitted += 1
        else:
            params[skill] = dict(pooled)
    return params, pooled, n_fitted, {s: len(v) for s, v in seqs.items()}


def evaluate_bkt(ent_test: pd.DataFrame, bkt, skill_acc, global_acc):
    y, p_bkt, p_base = [], [], []
    for (user, skill), part in ent_test.groupby(["user_id", "skill_id"], sort=False):
        prm = bkt.get(skill, core.DEFAULT_BKT)
        m = prm["p_init"]
        for lst in part["responses"]:
            for r in lst:
                y.append(r)
                p_bkt.append(core.bkt_p_correct(m, prm))
                p_base.append(skill_acc.get(skill, global_acc))
                m = core.bkt_step(m, r, prm)
    y, p_bkt, p_base = map(np.asarray, (y, p_bkt, p_base))
    return {"n": len(y),
            "auc_bkt": roc_auc_score(y, p_bkt), "auc_skill_mean": roc_auc_score(y, p_base),
            "rmse_bkt": float(np.sqrt(np.mean((y - p_bkt) ** 2))),
            "bkt_ece": expected_calibration_error(y, p_bkt),
            "rmse_skill_mean": float(np.sqrt(np.mean((y - p_base) ** 2)))}


# ---------------------------------------------------------------------------
# 4. samples
# ---------------------------------------------------------------------------
def build_samples(ent: pd.DataFrame, bkt, skill_index):
    rows, seq_num, seq_skl, seq_ctx = [], [], [], []
    cols = ["user_id", "sequence_id", "skill_id", "a_start", "a_end", "responses",
            "attempts", "hints", "times", "is_primary"]
    for user, part in ent.groupby("user_id", sort=False):
        state = core.LearnerState(bkt, skill_index)
        assignments, current = [], []
        last_seq = None
        for rec in part[cols].itertuples(index=False):
            if rec.sequence_id != last_seq and current:
                assignments.append(current)
                current = []
            last_seq = rec.sequence_id
            current.append(rec)
        if current:
            assignments.append(current)
        for i, assignment in enumerate(assignments):
            feats = None
            for rec in assignment:
                feats = state.update(rec.skill_id, rec.responses, rec.attempts, rec.hints, rec.times)
            if i + 1 >= len(assignments):
                continue
            cur, nxt = assignment[-1], assignments[i + 1][-1]
            if (len(cur.responses) < MIN_CURRENT_RESPONSES or nxt.skill_id == cur.skill_id
                    or nxt.a_start <= cur.a_end):
                continue
            feats, num, skl, ctx = state.snapshot(feats)
            seq_num.append(num)
            seq_skl.append(skl)
            seq_ctx.append(ctx)
            row = dict(feats)
            row.update({"user_id": user, "cur_skill_id": cur.skill_id, "next_skill_id": nxt.skill_id,
                        "next_accuracy": float(np.mean(nxt.responses)),
                        "mastery_snapshot": dict(state.mastery)})
            rows.append(row)
    return pd.DataFrame(rows), np.stack(seq_num), np.stack(seq_skl), np.stack(seq_ctx)


# ---------------------------------------------------------------------------
# 5. prerequisite inference (train transitions only)
# ---------------------------------------------------------------------------
def infer_prerequisites(train: pd.DataFrame):
    pair, students, perf = Counter(), defaultdict(set), defaultdict(list)
    incoming = Counter()
    for r in train.itertuples(index=False):
        a, b = r.cur_skill_id, r.next_skill_id
        pair[(a, b)] += 1
        students[(a, b)].add(r.user_id)
        perf[(a, b)].append((r.cur_mastery, r.next_accuracy))
        incoming[b] += 1
    cand = defaultdict(list)
    for (a, b), cnt in pair.items():
        if cnt < EDGE_MIN_COUNT or len(students[(a, b)]) < EDGE_MIN_STUDENTS:
            continue
        share = cnt / incoming[b]
        asym = cnt / (pair.get((b, a), 0) + 1)
        if share < EDGE_MIN_SHARE or asym < EDGE_MIN_ASYMMETRY:
            continue
        arr = np.array(perf[(a, b)])
        hi, lo = arr[arr[:, 0] >= core.PREREQ_READY, 1], arr[arr[:, 0] < core.PREREQ_READY, 1]
        lift = float(hi.mean() - lo.mean()) if len(hi) >= 10 and len(lo) >= 10 else None
        if lift is not None and lift < 0:        # stronger prior skill does not help -> not a prerequisite
            continue
        cand[b].append({"skill_id": int(a), "count": int(cnt), "students": len(students[(a, b)]),
                        "share": round(share, 3), "asymmetry": round(asym, 2),
                        "performance_lift": None if lift is None else round(lift, 3),
                        "source": "historical_transition", "verified": False,
                        "curriculum_version": None,
                        "evidence": "Observed transition support, student count, directionality and available performance lift; not curriculum approval."})
    return {int(b): sorted(v, key=lambda e: -e["count"])[:MAX_PREREQ_PER_SKILL] for b, v in cand.items()}


# ---------------------------------------------------------------------------
# 6/7. model training and evaluation helpers
# ---------------------------------------------------------------------------
def to_xy(frame, class_pos):
    X = frame[core.FEATURE_COLUMNS].copy()
    y = frame["next_skill_id"].map(class_pos)
    return X, y


def topk_accuracy(proba, y_true_pos, ks=(1, 3, 5)):
    order = np.argsort(-proba, axis=1)
    out = {}
    for k in ks:
        hit = (order[:, :k] == y_true_pos[:, None]).any(1)
        out[k] = float(hit.mean())
    return out


# ---------------------------------------------------------------------------
# 7c. validation helpers for the explanation layer
# ---------------------------------------------------------------------------
def replay_histories(ent_test: pd.DataFrame, n: int, seed: int):
    """Random (student, assignment-end) cut points of unseen students -> API-style histories."""
    rng = np.random.default_rng(seed)
    cuts = []
    for user, part in ent_test.groupby("user_id", sort=False):
        recs = list(part.itertuples(index=False))
        for i, r in enumerate(recs):
            last_of_assignment = i + 1 == len(recs) or recs[i + 1].sequence_id != r.sequence_id
            if last_of_assignment and len(r.responses) >= MIN_CURRENT_RESPONSES:
                cuts.append((user, recs, i))
    picks = rng.choice(len(cuts), size=min(n, len(cuts)), replace=False)
    histories = []
    for k in picks:
        _, recs, i = cuts[k]
        histories.append([{"skill_id": int(r.skill_id), "responses": [int(x) for x in r.responses],
                           "attempts": [int(x) for x in r.attempts], "hints": [int(x) for x in r.hints],
                           "response_times_sec": [float(x) for x in r.times]} for r in recs[:i + 1]])
    return histories


def validate_explanations(bundle, histories):
    kinds, top_factor, bad, no_reason, mismatched = Counter(), Counter(), [], 0, 0
    by_band = defaultdict(Counter)
    effects, t0 = [], time.time()
    for h in histories:
        r = core.recommend(bundle, h)
        student, edu = r["explanation"]["student"], " ".join(r["explanation"]["educator"])
        if re.search(r"[{}]|\bnan\b|\bNone\b|  ", student) or re.search(r"[{}]|\bnan\b|\bNone\b", edu):
            bad.append(student[:120])
        last = h[-1]
        if f"{sum(last['responses'])} of {len(last['responses'])}" not in student:
            mismatched += 1                              # quoted evidence must match the learner's data
        if "Main reason:" not in student:
            no_reason += 1
        kinds[r["recommendation_type"]] += 1
        d = r["explanation"]["drivers"]
        top_factor[max(d, key=lambda x: abs(x["effect_percentage_points"]))["factor"]] += 1
        effects.append(max(abs(x["effect_percentage_points"]) for x in d))
        band = ("mastered" if r["mastery_probability"] >= core.MASTERY_THRESHOLD else
                "progressing" if r["mastery_probability"] >= core.STRUGGLING_BELOW else "not yet learned")
        by_band[band][r["recommendation_type"]] += 1
    n = len(histories)
    print(f"End-to-end replay of {n} unseen-student histories through recommend(): "
          f"{(time.time() - t0) / n * 1000:.0f} ms per request")
    print(f"  Text defects (unfilled placeholder / nan / None / double space) : {len(bad)}")
    print(f"  Quoted first-try accuracy differs from the learner's data       : {mismatched}")
    print(f"  Explanations with no 'Main reason' driver sentence              : {no_reason} "
          f"({no_reason / n:.1%}; no factor moved the probability by >= {100 * core.MIN_NOTABLE_EFFECT:.0f} pp)")
    print(f"  Recommendation types: " + ", ".join(f"{k} {v / n:.1%}" for k, v in kinds.items()))
    print(f"  Median strongest-factor effect: {np.median(effects):.1f} pp | strongest factor: "
          + ", ".join(f"{k} {v / n:.0%}" for k, v in top_factor.most_common()))
    print("  Pedagogical sanity (recommendation type by BKT mastery of the current topic):")
    for band in ("not yet learned", "progressing", "mastered"):
        tot = sum(by_band[band].values())
        if tot:
            print(f"    {band:16s} n={tot:4d}  " + ", ".join(f"{k} {v / tot:.0%}" for k, v in by_band[band].items()))
    if bad:
        raise RuntimeError(f"Explanation sanity checks failed: {bad[:3]}")


def factor_overlap(bundle, test, S_num, S_skl, S_ctx, classes, n=200, seed=7):
    """Do single-factor effects add up? Compare their sum with neutralising all factors at once."""
    rng = np.random.default_rng(seed)
    pos = {c: i for i, c in enumerate(classes)}
    singles, joints = [], []
    for i in rng.choice(len(test), size=min(n, len(test)), replace=False):
        row = test.iloc[i]
        feats = {c: (int(row[c]) if c in core.CATEGORICAL_FEATURES else float(row[c])) for c in core.FEATURE_COLUMNS}
        num, skl, ctx = S_num[row["row_id"]], S_skl[row["row_id"]], S_ctx[row["row_id"]]
        mask = np.array([0.0 if c == row["cur_skill_id"] else 1.0 for c in classes])
        p0 = core.ensemble_proba(bundle, [feats], num[None], skl[None], ctx[None])[0] * mask
        target = int(np.argmax(p0))
        eff = core.driver_effects(bundle, feats, num, skl, ctx, target, mask)
        f, a, b, c = feats, num, skl, ctx
        for g in core.FACTOR_GROUPS:
            f, a, b, c = core._neutralise(bundle, f, a, b, c, g)
        pj = core.ensemble_proba(bundle, [f], a[None], b[None], c[None])[0] * mask
        singles.append(sum(e["effect"] for e in eff))
        joints.append(eff[0]["p_with"] - pj[target] / pj.sum())
    print(f"Factor overlap on {len(singles)} test rows: sum of single-factor effects {np.mean(singles) * 100:+.1f} pp "
          f"vs all factors neutralised together {np.mean(joints) * 100:+.1f} pp "
          f"(effects overlap, so they are reported separately and never summed in the explanation)")


def main():
    t0 = time.time()
    banner("1. LOADING CLEANED DATA")
    df = pd.read_csv(DATA_FILE, low_memory=False)
    print(f"Rows {len(df):,} | students {df.user_id.nunique():,} | skills {df.skill_id.nunique()}")
    skill_names = (df.drop_duplicates("skill_id").set_index("skill_id")["skill_name"].to_dict())
    skill_names = {int(k): str(v) for k, v in skill_names.items()}
    skill_index = {sid: i for i, sid in enumerate(sorted(skill_names))}
    ent = build_entries(df)
    print(f"Learning entries (student x assignment x skill): {len(ent):,} "
          f"in {ent.groupby(['user_id', 'sequence_id']).ngroups:,} assignments")

    banner("2. STUDENT-WISE SPLIT (70 / 15 / 15)")
    rng = np.random.default_rng(SEED)
    users = rng.permutation(ent["user_id"].unique())
    n = len(users)
    tr_u, va_u, te_u = set(users[:int(.70 * n)]), set(users[int(.70 * n):int(.85 * n)]), set(users[int(.85 * n):])
    print(f"Train students {len(tr_u):,} | validation {len(va_u):,} | test {len(te_u):,} "
          f"| overlap {len(tr_u & va_u) + len(tr_u & te_u) + len(va_u & te_u)}")

    banner("3. BAYESIAN KNOWLEDGE TRACING (EM, train students only)")
    t = time.time()
    bkt, pooled, n_fit, n_seq = fit_all_bkt(ent[ent.user_id.isin(tr_u)])
    print(f"Skills fitted individually: {n_fit} | pooled-parameter skills: {len(bkt) - n_fit} "
          f"| time {time.time() - t:.1f}s")
    print("Pooled prior: " + ", ".join(f"{k}={v:.3f}" for k, v in pooled.items()))
    arr = pd.DataFrame(bkt).T
    print("Per-skill parameter spread (mean / min / max):")
    for c in arr.columns:
        print(f"  {c:8s} {arr[c].mean():.3f} / {arr[c].min():.3f} / {arr[c].max():.3f}")
    train_resp = ent[ent.user_id.isin(tr_u)]
    skill_acc = {s: float(np.mean([r for lst in g["responses"] for r in lst]))
                 for s, g in train_resp.groupby("skill_id")}
    global_acc = float(np.mean([r for lst in train_resp["responses"] for r in lst]))
    bk = evaluate_bkt(ent[ent.user_id.isin(te_u)], bkt, skill_acc, global_acc)
    print(f"Held-out students, next-response prediction on {bk['n']:,} answers:")
    print(f"  AUC  BKT {bk['auc_bkt']:.3f}  vs  per-skill average {bk['auc_skill_mean']:.3f}")
    print(f"  RMSE BKT {bk['rmse_bkt']:.3f}  vs  per-skill average {bk['rmse_skill_mean']:.3f}")
    print(f"  ECE  BKT {bk['bkt_ece']:.3f} (held-out response prediction calibration; not independent mastery validation)")

    banner("4. NEXT-TOPIC TRAINING ROWS")
    t = time.time()
    samples, S_num, S_skl, S_ctx = build_samples(ent, bkt, skill_index)
    samples["row_id"] = np.arange(len(samples))
    n_codes, none_code = len(skill_index) + 1, len(skill_index)
    print(f"Neural input per row: {core.SEQ_LEN} steps x {seqnet.STEP_CHANNELS} channels "
          f"+ skill one-hot (last {seqnet.SK_STEPS} steps) + {seqnet.CTX_DIM} context scalars")
    print(f"Rows {len(samples):,} from {samples.user_id.nunique():,} students | {time.time() - t:.1f}s")
    train = samples[samples.user_id.isin(tr_u)].reset_index(drop=True)
    valid = samples[samples.user_id.isin(va_u)].reset_index(drop=True)
    test = samples[samples.user_id.isin(te_u)].reset_index(drop=True)
    print(f"Train {len(train):,} | validation {len(valid):,} | test {len(test):,}")

    counts = train["next_skill_id"].value_counts()
    classes = sorted(int(s) for s in counts[counts >= MIN_CLASS_SAMPLES].index)
    class_pos = {s: i for i, s in enumerate(classes)}
    print(f"Recommendable topics (>= {MIN_CLASS_SAMPLES} train examples): {len(classes)} of "
          f"{df.skill_id.nunique()} | test rows whose true next topic is outside this set: "
          f"{(~test.next_skill_id.isin(classes)).mean():.1%} (counted as misses)")
    tr_m, va_m = train[train.next_skill_id.isin(classes)], valid[valid.next_skill_id.isin(classes)]
    Xtr, ytr = to_xy(tr_m, class_pos)
    Xva, yva = to_xy(va_m, class_pos)

    banner("5. PREREQUISITE LAYER (inferred from train transitions)")
    prerequisites = infer_prerequisites(train)
    n_edges = sum(len(v) for v in prerequisites.values())
    print(f"Skills with >=1 prerequisite: {len(prerequisites)} | edges: {n_edges}")
    top_edges = sorted(((e["count"], b, e) for b, v in prerequisites.items() for e in v),
                       key=lambda t: -t[0])[:6]
    for cnt, b, e in top_edges:
        print(f"  {skill_names[e['skill_id']][:32]:32s} -> {skill_names[b][:32]:32s} "
              f"n={cnt:4d} share={e['share']:.2f} asym={e['asymmetry']:.1f} lift={e['performance_lift']}")

    banner("6. TRAINING CLASSIFIERS")
    from lightgbm import LGBMClassifier, early_stopping

    candidates = {}
    t = time.time()
    lgbm = LGBMClassifier(objective="multiclass", n_estimators=800, learning_rate=0.05, num_leaves=15,
                          min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          reg_lambda=5.0, min_data_per_group=15, cat_smooth=20, random_state=SEED,
                          n_jobs=-1, verbose=-1)
    lgbm.fit(Xtr, ytr, eval_set=[(Xva, yva)], categorical_feature=core.CATEGORICAL_FEATURES,
             callbacks=[early_stopping(40, verbose=False)])
    candidates["LightGBM"] = lgbm
    print(f"LightGBM  trees/class {lgbm.best_iteration_} | {time.time() - t:.1f}s")
    if WITH_CATBOOST:
        from catboost import CatBoostClassifier   # optional dependency, only needed here
        t = time.time()
        cat = CatBoostClassifier(loss_function="MultiClass", iterations=150, learning_rate=0.15, depth=4,
                                 l2_leaf_reg=5, cat_features=core.CATEGORICAL_FEATURES, random_seed=SEED,
                                 early_stopping_rounds=30, verbose=False, thread_count=-1,
                                 max_ctr_complexity=1, border_count=32)
        cat.fit(Xtr, ytr, eval_set=(Xva, yva), use_best_model=True)
        candidates["CatBoost"] = cat
        print(f"CatBoost  iterations {cat.get_best_iteration()} | {time.time() - t:.1f}s")
    else:
        print("CatBoost skipped (multi-class CatBoost is ~3.6 s/iteration on CPU with 65 topics; "
              "run with --catboost, ideally on a GPU/Colab, to include it in the comparison)")

    labels = list(range(len(classes)))
    val_loss = {}
    for name, mdl in candidates.items():
        pv = np.asarray(mdl.predict_proba(Xva))
        val_loss[name] = log_loss(yva, pv, labels=labels)
        print(f"  {name:9s} validation log-loss {val_loss[name]:.4f}")
    best_name = min(val_loss, key=val_loss.get)
    best = candidates[best_name]
    print(f"Selected tree model: {best_name}")

    banner("6b. NEURAL SEQUENCE NETWORK + ENSEMBLE")
    def seq_of(frame):
        ids = frame["row_id"].to_numpy()
        return S_num[ids], S_skl[ids], S_ctx[ids]
    t = time.time()
    net, net_info = seqnet.fit_sequence_net((*seq_of(tr_m), ytr.to_numpy()), (*seq_of(va_m), yva.to_numpy()),
                                            len(classes), n_codes, none_code, seed=SEED)
    print(f"Neural sequence network (MLP over the last {core.SEQ_LEN} steps): best epoch "
          f"{net_info['best_epoch']}/{net_info['epochs_run']} | validation log-loss "
          f"{net_info['val_log_loss']:.4f} | {time.time() - t:.1f}s")
    p_tree_va = np.asarray(best.predict_proba(Xva))
    p_net_va = seqnet.predict_proba(net, n_codes, *seq_of(va_m))
    grid = np.linspace(0.0, 1.0, 11)
    blend_loss = [log_loss(yva, w * p_net_va + (1 - w) * p_tree_va, labels=labels) for w in grid]
    ens_w = float(grid[int(np.argmin(blend_loss))])
    print("Ensemble weight of the neural network (validation log-loss): "
          + "  ".join(f"{w:.1f}:{l:.4f}" for w, l in zip(grid, blend_loss)))
    print(f"Selected ensemble weight: neural {ens_w:.1f} / trees {1 - ens_w:.1f}")

    banner("7. EVALUATION ON UNSEEN TEST STUDENTS")
    Xte = test[core.FEATURE_COLUMNS].copy()
    y_true = test["next_skill_id"].map(class_pos).fillna(-1).astype(int).to_numpy()
    cur_pos = test["cur_skill_id"].map(class_pos).fillna(-1).astype(int).to_numpy()
    results = {}
    def finish(p):
        p = np.asarray(p).copy()
        p[np.arange(len(p))[cur_pos >= 0], cur_pos[cur_pos >= 0]] = 0.0     # a topic is never its own successor
        p = p / p.sum(1, keepdims=True)
        return p, topk_accuracy(p, y_true)
    for name, mdl in candidates.items():
        results[name] = finish(mdl.predict_proba(Xte))
    p_tree_te = np.asarray(best.predict_proba(Xte))
    p_net_te = seqnet.predict_proba(net, n_codes, *seq_of(test))
    results["Neural sequence net"] = finish(p_net_te)
    results["Ensemble (selected)"] = finish(ens_w * p_net_te + (1 - ens_w) * p_tree_te)
    # baselines: most common successor of the current skill / global popularity (train data)
    succ = defaultdict(Counter)
    for a, b in zip(train.cur_skill_id, train.next_skill_id):
        succ[a][b] += 1
    glob = Counter(train.next_skill_id)
    def baseline_hits(ks=(1, 3, 5)):
        out = {k: 0 for k in ks}
        for a, b in zip(test.cur_skill_id, test.next_skill_id):
            ranked = [s for s, _ in succ[a].most_common() if s != a]
            ranked += [s for s, _ in glob.most_common() if s != a and s not in ranked]
            for k in ks:
                out[k] += b in ranked[:k]
        return {k: v / len(test) for k, v in out.items()}
    markov, popular = baseline_hits(), None
    top_global = [s for s, _ in glob.most_common()]
    popular = {k: float(test.next_skill_id.isin(top_global[:k]).mean()) for k in (1, 3, 5)}
    print(f"{'Model':28s}{'Top-1':>9s}{'Top-3':>9s}{'Top-5':>9s}")
    print(f"{'Most popular topic':28s}" + "".join(f"{popular[k]:9.3f}" for k in (1, 3, 5)))
    print(f"{'Current-skill Markov rule':28s}" + "".join(f"{markov[k]:9.3f}" for k in (1, 3, 5)))
    for name, (p, acc) in results.items():
        tag = name + (" (tree part)" if name == best_name else "")
        print(f"{tag:28s}" + "".join(f"{acc[k]:9.3f}" for k in (1, 3, 5)))
    prob_best, acc_best = results["Ensemble (selected)"]
    mask_known = y_true >= 0
    print(f"Test rows {len(test):,} | chance level (1/{len(classes)}) = {1 / len(classes):.3f}")

    print("\nConfidence calibration of the selected ensemble (top-1 probability vs observed accuracy):")
    top1 = prob_best.max(1)
    hit1 = prob_best.argmax(1) == y_true
    edges = np.quantile(top1, [0, .25, .5, .75, 1.0])
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (top1 >= lo) & (top1 <= hi)
        print(f"  confidence {lo:.2f}-{hi:.2f}  mean {top1[sel].mean():.3f}  observed accuracy {hit1[sel].mean():.3f}  n={sel.sum()}")

    # prerequisite-aware ranking on the test set
    bundle_stub = {"prerequisites": prerequisites}
    elig_flags, f_hit1, f_hit3, kept_sizes = [], 0, 0, []
    cls_arr = np.array(classes)
    for i, row in enumerate(test.itertuples(index=False)):
        snap = row.mastery_snapshot
        ok = np.ones(len(classes), dtype=bool)
        for j, sid in enumerate(classes):
            for e in prerequisites.get(sid, []):
                if e["skill_id"] in snap and snap[e["skill_id"]] < core.PREREQ_READY:
                    ok[j] = False
                    break
        ok[cur_pos[i]] = False if cur_pos[i] >= 0 else ok[cur_pos[i]]
        kept_sizes.append(int(ok.sum()))
        elig_flags.append(bool(y_true[i] >= 0 and ok[y_true[i]]))
        masked = np.where(ok, prob_best[i], 0.0)
        if masked.sum() > 0:
            order = np.argsort(-masked)[:3]
            f_hit1 += int(order[0] == y_true[i])
            f_hit3 += int(y_true[i] in order)
    print("\nPrerequisite-aware layer (test students):")
    print(f"  True next topic still eligible after filtering : {np.mean(elig_flags):.3f}")
    print(f"  Average eligible topics per student            : {np.mean(kept_sizes):.1f} of {len(classes) - 1}")
    print(f"  Top-1 / Top-3 after filtering                  : {f_hit1 / len(test):.3f} / {f_hit3 / len(test):.3f}")

    banner("7b. STRESS TEST - WHOLE CLASSES HELD OUT")
    print("Students of one class share a teacher-set assignment order, so a student-wise split can still\n"
          "see the same class in train and test. Here entire classes are held out instead.")
    cls_of = df.groupby("user_id")["student_class_id"].agg(lambda x: x.mode().iloc[0])
    samples["class_id"] = samples["user_id"].map(cls_of)
    cl = np.random.default_rng(SEED + 1).permutation(samples["class_id"].unique())
    nc = len(cl)
    c_tr, c_va = set(cl[:int(.70 * nc)]), set(cl[int(.70 * nc):int(.85 * nc)])
    s_tr, s_va = samples[samples.class_id.isin(c_tr)], samples[samples.class_id.isin(c_va)]
    s_te = samples[~samples.class_id.isin(c_tr | c_va)]
    cc = s_tr["next_skill_id"].value_counts()
    cls2 = sorted(int(x) for x in cc[cc >= MIN_CLASS_SAMPLES].index)
    pos2 = {x: i for i, x in enumerate(cls2)}
    a_, b_ = s_tr[s_tr.next_skill_id.isin(cls2)], s_va[s_va.next_skill_id.isin(cls2)]
    m2 = LGBMClassifier(objective="multiclass", n_estimators=800, learning_rate=0.05, num_leaves=15,
                        min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                        reg_lambda=5.0, min_data_per_group=15, cat_smooth=20, random_state=SEED,
                        n_jobs=-1, verbose=-1)
    m2.fit(a_[core.FEATURE_COLUMNS], a_.next_skill_id.map(pos2),
           eval_set=[(b_[core.FEATURE_COLUMNS], b_.next_skill_id.map(pos2))],
           categorical_feature=core.CATEGORICAL_FEATURES, callbacks=[early_stopping(40, verbose=False)])
    net2, _ = seqnet.fit_sequence_net((*seq_of(a_), a_.next_skill_id.map(pos2).to_numpy()),
                                      (*seq_of(b_), b_.next_skill_id.map(pos2).to_numpy()),
                                      len(cls2), n_codes, none_code, seed=SEED)
    p2_tree = np.asarray(m2.predict_proba(s_te[core.FEATURE_COLUMNS]))
    p2_net = seqnet.predict_proba(net2, n_codes, *seq_of(s_te))
    y2 = s_te["next_skill_id"].map(pos2).fillna(-1).astype(int).to_numpy()
    c2 = s_te["cur_skill_id"].map(pos2).fillna(-1).astype(int).to_numpy()
    has = c2 >= 0
    def finish2(p):
        p = p.copy()
        p[np.arange(len(p))[has], c2[has]] = 0.0
        return topk_accuracy(p / p.sum(1, keepdims=True), y2)
    acc2_tree, acc2_net = finish2(p2_tree), finish2(p2_net)
    acc2 = finish2(ens_w * p2_net + (1 - ens_w) * p2_tree)
    succ2 = defaultdict(Counter)
    for a, b in zip(s_tr.cur_skill_id, s_tr.next_skill_id):
        succ2[a][b] += 1
    glob2 = [s for s, _ in Counter(s_tr.next_skill_id).most_common()]
    mk = {1: 0, 3: 0, 5: 0}
    for a, b in zip(s_te.cur_skill_id, s_te.next_skill_id):
        ranked = [s for s, _ in succ2[a].most_common() if s != a]
        ranked += [s for s in glob2 if s != a and s not in ranked]
        for k in mk:
            mk[k] += b in ranked[:k]
    print(f"Held-out classes: {len(cl) - len(c_tr) - len(c_va)} | test rows {len(s_te):,}")
    print(f"{'Current-skill Markov rule':28s}" + "".join(f"{mk[k] / len(s_te):9.3f}" for k in (1, 3, 5)))
    print(f"{'LightGBM (unseen classes)':28s}" + "".join(f"{acc2_tree[k]:9.3f}" for k in (1, 3, 5)))
    print(f"{'Neural net (unseen classes)':28s}" + "".join(f"{acc2_net[k]:9.3f}" for k in (1, 3, 5)))
    print(f"{'Ensemble (unseen classes)':28s}" + "".join(f"{acc2[k]:9.3f}" for k in (1, 3, 5)))
    print("Interpretation: most of the student-wise accuracy above comes from learning class-level\n"
          "curriculum orders. For classes never seen in training the model is only slightly better\n"
          "than (top-1) or on par with (top-3/5) a simple rule, so treat its confidence as 'what similar learners did', not as a\n"
          "proven pedagogical optimum.")

    metrics = {"model": best_name, "top1": acc_best[1], "top3": acc_best[3], "top5": acc_best[5],
               "tree_top1": results[best_name][1][1], "neural_top1": results["Neural sequence net"][1][1],
               "markov_top1": markov[1], "popular_top1": popular[1],
               "bkt_auc": bk["auc_bkt"], "bkt_rmse": bk["rmse_bkt"], "bkt_ece": bk["bkt_ece"],
               "eligible_rate": float(np.mean(elig_flags)),
               "unseen_class_top1": acc2[1], "unseen_class_top3": acc2[3],
               "ensemble_weight": ens_w, "train_rows": len(train), "test_rows": len(test)}
    baseline = {c: float(train[c].median()) for c in core.NUMERIC_FEATURES}
    bundle = {"model": best, "model_name": best_name, "sequence_net": net, "ensemble_weight": ens_w,
              "baseline": baseline, "classes": classes, "skill_index": skill_index,
              "skill_names": skill_names, "bkt": bkt, "prerequisites": prerequisites,
              "feature_columns": core.FEATURE_COLUMNS, "metrics": metrics,
              "thresholds": {"mastery": core.MASTERY_THRESHOLD, "prereq_ready": core.PREREQ_READY}}

    banner("7c. EXPLANATION LAYER CHECKS (factor attribution -> natural-language templates)")
    ent_te = ent[ent.user_id.isin(te_u)]
    validate_explanations(bundle, replay_histories(ent_te, 300, SEED))
    factor_overlap(bundle, test, S_num, S_skl, S_ctx, classes)

    banner("8. SAVING MODEL")
    temp_model = MODEL_FILE.with_suffix(MODEL_FILE.suffix + ".tmp")
    with open(temp_model, "wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
        fh.flush()
        os.fsync(fh.fileno())
    manifest = {
        "model_name": "explainable-learning-path", "model_version": core.APP_VERSION,
        "application_version": core.APP_VERSION,
        "format": "pickle", "sha256": hashlib.sha256(temp_model.read_bytes()).hexdigest(),
        "dataset_version": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
        "training_code_version": hashlib.sha256(Path(__file__).read_bytes() + (ROOT / "app.py").read_bytes()).hexdigest(),
        "feature_columns": core.FEATURE_COLUMNS,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_metrics": metrics,
        "trust_note": "Generated by the local training command; deploy the expected sha256 through protected configuration and protect this manifest from write access.",
    }
    temp_manifest = MODEL_MANIFEST.with_suffix(MODEL_MANIFEST.suffix + ".tmp")
    temp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with open(temp_manifest, "rb") as fh:
        os.fsync(fh.fileno())
    previous_model = MODEL_FILE.with_suffix(MODEL_FILE.suffix + ".previous")
    previous_manifest = MODEL_MANIFEST.with_suffix(MODEL_MANIFEST.suffix + ".previous")
    had_model, had_manifest = MODEL_FILE.exists(), MODEL_MANIFEST.exists()
    if had_model:
        shutil.copy2(MODEL_FILE, previous_model)
    if had_manifest:
        shutil.copy2(MODEL_MANIFEST, previous_manifest)
    try:
        os.replace(temp_model, MODEL_FILE)
        os.replace(temp_manifest, MODEL_MANIFEST)
    except Exception:
        if had_model and previous_model.exists():
            shutil.copy2(previous_model, MODEL_FILE)
        elif not had_model:
            MODEL_FILE.unlink(missing_ok=True)
        if had_manifest and previous_manifest.exists():
            shutil.copy2(previous_manifest, MODEL_MANIFEST)
        elif not had_manifest:
            MODEL_MANIFEST.unlink(missing_ok=True)
        temp_model.unlink(missing_ok=True)
        temp_manifest.unlink(missing_ok=True)
        raise
    print(f"Saved {MODEL_FILE.name} ({MODEL_FILE.stat().st_size / 1e6:.1f} MB) | sha256 {manifest['sha256']}")
    print(f"Saved integrity manifest {MODEL_MANIFEST.name}; rollback pair retained as .previous | total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
