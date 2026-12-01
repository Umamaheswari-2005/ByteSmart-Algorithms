"""*** SYNTHETIC DATA - no real student records. ***
Synthetic generator that mimics the ASSISTments Skill Builder process and emits the SAME event schema as
prepare_assistments_real_data.py, so one model / streaming pipeline can be developed on synthetic data (with known
truth) and then run unchanged on the real data.

Run (from project root or from inside data/):
    python3 Psychometric-Item-Response-Assessment-Evaluator-synthetic-dataset-generator.py
    python3 ...generator.py --students 4000 --no-growth --seed 7

Output  data/synthetic/ :
  synthetic_student_item_responses.csv  event log, sorted by order_id (chronological) -> can be replayed as a stream
  item_skill_map.csv                    item_id, skill_id  (the Q-matrix, same format as the real file)
  truth_items.csv / truth_students.csv  ground truth, VALIDATION ONLY - never feed to training

Event schema (identical to the real-data script; synthetic adds first_action [0 = answered first, 1 = asked for a hint
  first: tells hint-BEFORE-answer apart from hint-after-wrong] and high_frl_school):
  student_id, item_id, correct, correct_excl_help, help_used, hint_count, attempt_count, response_time_ms, rt_flag,
  order_id, answer_type, school_id, has_skill, split
  correct           = first attempt right AND no help (ASSISTments semantics: using a hint counts as incorrect)
  correct_excl_help = correct, but NaN where correct==0 AND help was used (ambiguous: wrong answer vs help-induced
                      incorrect). Rows with correct==0 and no help stay 0 (clean wrong answers).
  split             = student-level train/valid/test (80/10/10), deterministic

Generating model: P(correct) = c + (1-c) * sigmoid(a . theta + d - dif_shift * focal) ; Skill Builder rule: a student
works one skill at a time, items drawn from that skill's pool, until 3 correct in a row (max 30 items).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT if ROOT.name == "data" else ROOT / "data"
OUT = DATA_DIR / "synthetic"

COMMON_COLS = ["student_id", "item_id", "correct", "correct_excl_help", "help_used", "hint_count", "attempt_count",
               "response_time_ms", "rt_flag", "order_id", "answer_type", "school_id", "has_skill", "split"]
SKILL_IDS = {0: 135, 1: 210, 2: 193}   # dimension -> skill id (Dividing Fractions / Unit Rate / Integer Word Problems)
D, STREAK, MAX_ITEMS_PER_SET, MAX_RT_MS = 3, 3, 30, 10 * 60 * 1000


def assign_split(student_ids, seed=42, fracs=(0.8, 0.1, 0.1)):
    """Deterministic student-level split (same function as in the real-data script)."""
    uniq = np.array(sorted(pd.unique(student_ids.astype(str))))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    n_tr, n_va = int(fracs[0] * len(uniq)), int(fracs[1] * len(uniq))
    label = np.empty(len(uniq), dtype=object)
    label[perm[:n_tr]], label[perm[n_tr:n_tr + n_va]], label[perm[n_tr + n_va:]] = "train", "valid", "test"
    return student_ids.astype(str).map(dict(zip(uniq, label)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--students", type=int, default=3000)
    ap.add_argument("--items", type=int, default=300)
    ap.add_argument("--schools", type=int, default=40)
    ap.add_argument("--no-growth", action="store_true", help="static ability (no learning while practising)")
    args = ap.parse_args()
    N_S, N_I, N_SCH, GROWTH = args.students, args.items, args.schools, 0 if args.no_growth else 1
    rng = np.random.default_rng(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------- schools (free-lunch share drives the DIF experiment) ----------------
    school_ids = np.arange(7000, 7000 + N_SCH)
    title1 = rng.random(N_SCH) < .55
    frl = pd.Series(np.where(title1, rng.beta(6, 4, N_SCH), rng.beta(2, 6, N_SCH)).round(3), index=school_ids)
    frl_blank = rng.random(N_SCH) < .15                      # demographics blank for ~15% of schools (as in real data)

    # ---------------- students ----------------
    sid = rng.choice(np.arange(100000, 999999), N_S, replace=False)
    st_school = rng.choice(school_ids, N_S)
    grade = rng.choice([5, 6, 7, 8], N_S, p=[.15, .4, .3, .15])
    corr = np.array([[1, .6, .5], [.6, 1, .6], [.5, .6, 1]])
    theta = rng.multivariate_normal(np.zeros(D), corr, N_S)
    fl = frl.reindex(st_school).values
    theta -= 0.35 * (fl[:, None] - fl.mean())                # small SES gap in ability (impact, not DIF)
    theta += (grade[:, None] - 6.5) * 0.15
    growth = rng.gamma(2, 0.03, N_S)                         # learning per practised skill-opportunity
    speed = rng.normal(0, .35, N_S)
    focal = (fl >= .5).astype(float)                         # DIF focal group = high free-lunch schools

    # ---------------- items ----------------
    item_ids = np.arange(800000, 800000 + N_I)
    prim = rng.choice(D, N_I, p=[.4, .3, .3])
    Q = np.zeros((N_I, D)); Q[np.arange(N_I), prim] = 1
    cross = rng.random(N_I) < .25                            # 25% of items load on two skills
    for i in np.where(cross)[0]:
        Q[i, rng.choice([k for k in range(D) if k != prim[i]])] = 1
    a = Q * rng.lognormal(0.1, 0.35, (N_I, D)) * np.where(cross[:, None], .7, 1)
    b = rng.normal(0, 1.0, N_I)
    ptype = rng.choice(["choose_1", "fill_in_1", "algebra"], N_I, p=[.45, .40, .15])
    n_opt = np.where(ptype == "choose_1", rng.choice([3, 4, 5], N_I), 0)
    c = np.where(ptype == "choose_1", 1 / np.maximum(n_opt, 1) * rng.uniform(.6, 1.0, N_I), rng.uniform(0, .03, N_I))
    a_norm = np.linalg.norm(a, axis=1)
    d = -a_norm * b                                          # intercept: z = a.theta + d
    flawed = rng.random(N_I) < .06                           # near-zero / negative discrimination
    a[flawed] = a[flawed] * rng.uniform(-.2, .15, (flawed.sum(), 1))
    dif = rng.random(N_I) < .08
    dif_shift = np.where(dif, rng.uniform(.5, 1.0, N_I), 0)  # harder for focal group by this many logits
    text_len = rng.integers(60, 700, N_I)
    untagged = rng.random(N_I) < .10                         # items without a skill tag (removed, as the real script does)

    # ---------------- Skill Builder simulation: one skill at a time, stop at 3 correct in a row ----------------
    pools = [np.where(prim == k)[0] for k in range(D)]
    t0 = pd.Timestamp("2023-09-05 08:00")
    rows, sets_total, sets_done = [], 0, 0
    for s in range(N_S):
        focus = rng.choice(D, rng.choice([1, 2, 3], p=[.5, .35, .15]), replace=False)
        t = t0 + pd.Timedelta(days=int(rng.integers(0, 150)), hours=int(rng.integers(0, 8)))
        practice = np.zeros(D)
        for sk in focus:
            streak, sets_total = 0, sets_total + 1
            for j in rng.permutation(pools[sk])[:MAX_ITEMS_PER_SET]:
                th = theta[s] + GROWTH * growth[s] * practice
                z = a[j] @ th + d[j] - dif_shift[j] * focal[s]
                p = c[j] + (1 - c[j]) / (1 + np.exp(-z))
                first_ok = rng.random() < p
                hint_first = rng.random() < .06 + .30 * (1 - p)       # help-seeking before answering, likelier when hard
                correct = int(first_ok and not hint_first)             # ASSISTments: hint use => incorrect
                if hint_first:
                    hints = int(rng.integers(1, 5))
                elif not first_ok:
                    hints = 0 if rng.random() < .6 else int(rng.integers(1, 4))
                else:
                    hints = 0
                attempts = 1
                if not first_ok:
                    while attempts < 5:
                        attempts += 1
                        if rng.random() < (.35 + .1 * hints):
                            break
                rt = np.exp(2.3 + .002 * text_len[j] + .25 * b[j] + speed[s] + (0 if first_ok else .3)
                            + rng.normal(0, .45)) * 1000
                rows.append((s, j, correct, hints, attempts, rt, t, int(hint_first)))
                practice += Q[j]
                t += pd.Timedelta(milliseconds=rt * (1 + attempts * .4) + int(rng.integers(2000, 20000)))
                streak = streak + 1 if correct else 0
                if streak >= STREAK:
                    sets_done += 1
                    break
            t += pd.Timedelta(hours=int(rng.integers(1, 72)))          # gap between assignments
    r = pd.DataFrame(rows, columns=["si", "ji", "correct", "hint_count", "attempt_count", "rt", "start", "first_action"])

    # ---------------- realistic timing defects (flagged, as the real script flags them) ----------------
    n = len(r)
    placeholder = rng.random(n) < .02
    r.loc[placeholder, "rt"] = 604800000                                # 7-day placeholder
    rapid = (rng.random(n) < .015) & ~placeholder
    r.loc[rapid, "rt"] = rng.integers(200, 900, rapid.sum())            # rapid guessing

    r = r.sort_values("start", kind="mergesort").reset_index(drop=True)
    r["order_id"] = np.arange(1, len(r) + 1)
    help_used = r["hint_count"] > 0
    resp = pd.DataFrame({
        "student_id": sid[r.si].astype(str), "item_id": item_ids[r.ji].astype(str),
        "correct": r["correct"].astype(int),
        "correct_excl_help": r["correct"].where(~((r["correct"] == 0) & help_used)),
        "help_used": help_used.astype(int), "hint_count": r["hint_count"], "attempt_count": r["attempt_count"],
        "response_time_ms": r["rt"].round(0),
        "rt_flag": np.select([r["rt"] <= 0, r["rt"] > MAX_RT_MS, r["rt"] < 1000], ["nonpositive", "too_long", "too_fast"], "ok"),
        "order_id": r["order_id"], "answer_type": ptype[r.ji], "school_id": st_school[r.si],
        "has_skill": ~untagged[r.ji], "first_action": r["first_action"],
    })
    obs = frl.where(~pd.Series(frl_blank, index=school_ids))
    resp["high_frl_school"] = np.where(obs.reindex(resp.school_id).isna().values, np.nan,
                                       (obs.reindex(resp.school_id).values >= .5).astype(float))
    n_untagged = int((~resp["has_skill"]).sum())
    resp = resp[resp["has_skill"]].reset_index(drop=True)
    resp["split"] = assign_split(resp["student_id"], args.seed)
    resp = resp[COMMON_COLS + ["first_action", "high_frl_school"]]

    skill_map = pd.DataFrame([(str(item_ids[j]), str(SKILL_IDS[k])) for j in np.where(~untagged)[0]
                              for k in range(D) if Q[j, k]], columns=["item_id", "skill_id"])
    resp.to_csv(OUT / "synthetic_student_item_responses.csv", index=False)
    skill_map.to_csv(OUT / "item_skill_map.csv", index=False)
    pd.DataFrame({"item_id": item_ids, "a1": a[:, 0], "a2": a[:, 1], "a3": a[:, 2], "a_orig_norm": a_norm, "a_final_norm": np.linalg.norm(a, axis=1),
                  "b_design": b, "d_intercept": d, "c": c, "dif_item": dif, "dif_shift": dif_shift,
                  "flawed_item": flawed, "untagged_item": untagged, "answer_type": ptype}
                 ).to_csv(OUT / "truth_items.csv", index=False)
    pd.DataFrame({"student_id": sid, **{f"theta{k+1}": theta[:, k] for k in range(D)}, "growth": growth,
                  "speed": speed, "grade": grade, "focal_true": focal.astype(bool)}).to_csv(OUT / "truth_students.csv", index=False)

    per_item = resp.groupby("item_id").size()
    print("*** SYNTHETIC *** saved to", OUT)
    print(f"{len(resp):,} events | {resp.student_id.nunique():,} students | {resp.item_id.nunique()} items | "
          f"{n_untagged:,} rows on untagged items removed")
    print(f"skill sets completed with 3-in-a-row: {sets_done / sets_total:.1%} (rest hit the {MAX_ITEMS_PER_SET}-item cap)")
    print(f"responses/item: median {per_item.median():.0f}, min {per_item.min()} | items with >=100: {(per_item >= 100).mean():.0%}")
    print(f"correct rate {resp.correct.mean():.3f} | help used {resp.help_used.mean():.1%} | split {resp.split.value_counts().to_dict()}")
    print("truth_*.csv are for validation only - never use them as model inputs.")


if __name__ == "__main__":
    main()
