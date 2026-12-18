#!/usr/bin/env python3
"""
Federated Learning for Personalization - training.

Task : early-warning prediction at the end of week 6 of a 16-week term.
Target: at_risk = 1 - passed_course   (fail / detained / withdrawn / absent)

Federated protocol (simulated; each institution is one client)
  1. Federated feature statistics: clients send only per-feature sum, sum of
     squares and count -> server builds global imputation means and scaler.
  2. FedProx training of a small MLP (numpy): clients run local epochs from the
     current global weights with a proximal term mu/2*||w - w_global||^2,
     clip their update norm, optionally add Gaussian noise (DP-style), and the
     server averages updates weighted by sample count (FedAvg).
  3. Early stopping on the sample-weighted validation log-loss reported by
     clients (a scalar per client).
  4. Decision threshold chosen from aggregated confusion counts only.
  5. Personalization: every client fine-tunes the global model locally
     (proximal anchor to global) and keeps it only if its local validation
     loss improves; a per-client threshold is selected locally.

Temporal split (no look-ahead):
  train = all exported academic years except the last two, validation =
  second-last academic year (Odd + Even), test = last academic year. Prediction always concerns a later term than any
  training label, as in deployment.

Outputs: only model/federated-learning-for-personalization-model.pkl.
All metrics are printed to the terminal.
"""
from __future__ import annotations

import argparse
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "federated-learning-for-personalization-dataset.csv"
MODEL_PATH = ROOT / "model" / "federated-learning-for-personalization-model.pkl"
CUTOFF_WEEK = 6

# Columns observed AFTER the week-6 snapshot. They define/describe the label and
# must never be used as inputs.
LEAKAGE_COLUMNS = [
    "final_attendance_pct", "midterm_pct", "internal_marks_40", "end_sem_exam_pct", "grace_marks",
    "final_percentage", "grade", "grade_point", "outcome_status", "passed_course",
]
ID_COLUMNS = ["record_id", "institution_id", "institution_name", "student_id", "program", "term", "term_index",
              "term_start_date", "snapshot_date", "course_code", "course_name", "weakest_unit"]

# Raw, directly recorded inputs required to compute the model features.
RAW_INPUTS = [
    "semester_number", "entry_qualification_pct", "is_first_semester", "prior_cgpa", "prev_term_sgpa",
    "prior_failed_courses", "backlogs_pending", "is_repeat_attempt", "credits_registered_term",
    "fee_overdue_flag", "course_credits", "course_prior_pass_rate",
    "classes_held_to_date", "classes_attended_to_date", "classes_held_last_2_weeks", "classes_attended_last_2_weeks",
    "quiz1_pct", "quiz2_pct", "quizzes_missed_to_date",
    "assignment1_submitted", "assignment1_late", "assignment1_pct",
    "lms_logins_to_date", "lms_active_days_to_date", "lms_active_minutes_to_date", "days_since_last_lms_login",
    "practice_attempts_to_date", "practice_correct_to_date", "weakest_unit_accuracy_pct",
]

FEATURES = [
    "semester_number", "entry_qualification_pct", "is_first_semester", "prior_cgpa", "prev_term_sgpa",
    "log_prior_failed_courses", "log_backlogs_pending", "is_repeat_attempt", "credits_registered_term",
    "fee_overdue_flag", "course_credits", "course_prior_pass_rate",
    "attendance_pct_to_date", "attendance_trend_pts",
    "quiz_avg_pct", "quizzes_missed_to_date",
    "assignment1_submitted", "assignment1_late", "assignment1_pct",
    "log_lms_logins_per_week", "lms_active_day_ratio", "log_lms_minutes_per_week", "days_since_last_lms_login",
    "log_practice_attempts", "practice_accuracy_smoothed_pct", "weakest_unit_accuracy_pct",
]
assert not set(FEATURES) & set(LEAKAGE_COLUMNS), "Leakage column found in FEATURES"


# --------------------------------------------------------------------------
# Feature engineering (shared by training, test and API)
# --------------------------------------------------------------------------
def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn recorded counts into model features. NaN is kept for prior_cgpa,
    prev_term_sgpa and weakest_unit_accuracy_pct (imputed with federated means)."""
    r = raw.copy()
    f = pd.DataFrame(index=r.index)
    for c in ["semester_number", "entry_qualification_pct", "is_first_semester", "prior_cgpa", "prev_term_sgpa",
              "is_repeat_attempt", "credits_registered_term", "fee_overdue_flag", "course_credits",
              "course_prior_pass_rate", "quizzes_missed_to_date", "assignment1_submitted", "assignment1_late",
              "assignment1_pct", "days_since_last_lms_login", "weakest_unit_accuracy_pct"]:
        f[c] = pd.to_numeric(r[c], errors="coerce")
    f["log_prior_failed_courses"] = np.log1p(r["prior_failed_courses"].astype(float))
    f["log_backlogs_pending"] = np.log1p(r["backlogs_pending"].astype(float))

    held, att = r["classes_held_to_date"].astype(float), r["classes_attended_to_date"].astype(float)
    held2, att2 = r["classes_held_last_2_weeks"].astype(float), r["classes_attended_last_2_weeks"].astype(float)
    # attendance % = attended / held * 100
    f["attendance_pct_to_date"] = 100 * att / held.clip(lower=1)
    # trend = attendance % in last 2 weeks - attendance % in weeks 1-4 (negative = slipping)
    early = 100 * (att - att2) / (held - held2).clip(lower=1)
    f["attendance_trend_pts"] = 100 * att2 / held2.clip(lower=1) - early
    # quiz average over quizzes held to date (missed quiz counted as 0 marks, as in a gradebook)
    f["quiz_avg_pct"] = (r["quiz1_pct"].astype(float) + r["quiz2_pct"].astype(float)) / 2
    weeks = float(CUTOFF_WEEK)
    f["log_lms_logins_per_week"] = np.log1p(r["lms_logins_to_date"].astype(float) / weeks)
    f["lms_active_day_ratio"] = r["lms_active_days_to_date"].astype(float) / (7 * weeks)
    f["log_lms_minutes_per_week"] = np.log1p(r["lms_active_minutes_to_date"].astype(float) / weeks)
    att_p = r["practice_attempts_to_date"].astype(float)
    f["log_practice_attempts"] = np.log1p(att_p)
    # Laplace-smoothed accuracy: (correct + 1) / (attempts + 2) -> 50 % with no evidence
    f["practice_accuracy_smoothed_pct"] = 100 * (r["practice_correct_to_date"].astype(float) + 1) / (att_p + 2)
    return f[FEATURES]


def to_matrix(feat: pd.DataFrame, prep: dict) -> np.ndarray:
    X = feat[FEATURES].astype(float).to_numpy()
    nan = np.isnan(X)
    X[nan] = np.take(prep["impute_means"], np.nonzero(nan)[1])
    return ((X - prep["scaler_mean"]) / prep["scaler_std"]).astype(np.float64)


# --------------------------------------------------------------------------
# Numpy MLP: d -> hidden (ReLU) -> 1 (logit)
# --------------------------------------------------------------------------
def init_params(d: int, hidden: int, rng: np.random.Generator) -> dict:
    return {"W1": rng.normal(0, np.sqrt(2 / d), (d, hidden)), "b1": np.zeros(hidden),
            "W2": rng.normal(0, np.sqrt(1 / hidden), (hidden, 1)), "b2": np.zeros(1)}


def forward(params: dict, X: np.ndarray, return_cache: bool = False):
    z1 = X @ params["W1"] + params["b1"]
    h = np.maximum(z1, 0)
    logit = (h @ params["W2"] + params["b2"]).ravel()
    p = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
    return (p, (X, z1, h)) if return_cache else p


def log_loss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def local_train(params, anchor, X, y, epochs, lr, batch, l2, mu, rng):
    """Adam on BCE + L2 + FedProx proximal term mu/2 * ||w - anchor||^2."""
    p_ = {k: v.copy() for k, v in params.items()}
    m = {k: np.zeros_like(v) for k, v in p_.items()}
    v = {k: np.zeros_like(v) for k, v in p_.items()}
    step, b1, b2 = 0, 0.9, 0.999
    n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            prob, (_, z1, h) = forward(p_, xb, return_cache=True)
            dlogit = ((prob - yb) / len(yb))[:, None]
            g = {"W2": h.T @ dlogit, "b2": dlogit.sum(0)}
            dh = (dlogit @ p_["W2"].T) * (z1 > 0)
            g["W1"], g["b1"] = xb.T @ dh, dh.sum(0)
            step += 1
            for k in p_:
                gk = g[k] + (l2 * p_[k] if k.startswith("W") else 0) + mu * (p_[k] - anchor[k])
                m[k] = b1 * m[k] + (1 - b1) * gk
                v[k] = b2 * v[k] + (1 - b2) * gk ** 2
                p_[k] -= lr * (m[k] / (1 - b1 ** step)) / (np.sqrt(v[k] / (1 - b2 ** step)) + 1e-8)
    return p_


def flat(params):
    return np.concatenate([params[k].ravel() for k in ("W1", "b1", "W2", "b2")])


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def expected_calibration_error(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def evaluate(y, p, thr):
    pred = (p >= thr).astype(int)
    tp, fp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": int(len(y)), "at_risk_rate": float(y.mean()),
            "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
            "pr_auc": float(average_precision_score(y, p)) if y.sum() else float("nan"),
            "brier": float(brier_score_loss(y, p)), "ece": expected_calibration_error(y, p),
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "flagged_rate": float(pred.mean()), "threshold": float(thr)}


def best_threshold(counts_by_thr: dict) -> float:
    """counts_by_thr: thr -> (tp, fp, fn) summed over clients. Maximise F1 of the at-risk class."""
    best, best_f1 = 0.5, -1
    for thr, (tp, fp, fn) in counts_by_thr.items():
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1:
            best, best_f1 = thr, f1
    return float(best)


def confusion_counts(y, p, grid):
    out = {}
    for t in grid:
        pred = p >= t
        out[float(t)] = (int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum()))
    return out


def print_metrics(title, rows: dict):
    print(f"\n{title}")
    print(f"  {'client':<10}{'n':>6}{'risk%':>7}{'AUC':>7}{'PR-AUC':>8}{'Brier':>7}{'ECE':>7}{'Prec':>7}{'Rec':>7}{'F1':>7}{'thr':>6}")
    for name, m in rows.items():
        print(f"  {name:<10}{m['n']:>6}{100 * m['at_risk_rate']:>7.1f}{m['roc_auc']:>7.3f}{m['pr_auc']:>8.3f}"
              f"{m['brier']:>7.3f}{m['ece']:>7.3f}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['f1']:>7.3f}{m['threshold']:>6.2f}")


# --------------------------------------------------------------------------
# Data loading / client split
# --------------------------------------------------------------------------
def load_clients(path: Path):
    df = pd.read_csv(path)
    missing = [c for c in RAW_INPUTS + ["passed_course", "institution_id", "term_index"] if c not in df]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    df["at_risk"] = 1 - df["passed_course"].astype(int)
    terms = sorted(df["term_index"].unique())
    if len(terms) < 6:
        raise ValueError("Need at least 6 terms (3 academic years) for a temporal split.")
    # whole academic years (Odd + Even) so first-semester intakes appear in val and test
    split = {"train": terms[:-4], "val": terms[-4:-2], "test": terms[-2:]}
    clients = {}
    for inst, g in df.groupby("institution_id"):
        clients[inst] = {}
        for part, tlist in split.items():
            sub = g[g["term_index"].isin(tlist)]
            clients[inst][part] = {"frame": sub, "feat": engineer_features(sub), "y": sub["at_risk"].to_numpy(float)}
    term_names = df.drop_duplicates("term_index").set_index("term_index")["term"].to_dict()
    return df, clients, split, term_names


def federated_preprocessing(clients) -> dict:
    """Clients share only sum, sum of squares and count per feature (train split)."""
    d = len(FEATURES)
    s, ss, n = np.zeros(d), np.zeros(d), np.zeros(d)
    for c in clients.values():
        X = c["train"]["feat"].to_numpy(float)
        ok = ~np.isnan(X)
        s += np.where(ok, X, 0).sum(0)
        ss += np.where(ok, X ** 2, 0).sum(0)
        n += ok.sum(0)
    mean = s / np.maximum(n, 1)
    # after mean-imputation the variance contribution of imputed rows is 0
    total = sum(len(c["train"]["y"]) for c in clients.values())
    var = (ss - n * mean ** 2) / max(total - 1, 1)
    std = np.sqrt(np.maximum(var, 1e-8))
    return {"impute_means": mean, "scaler_mean": mean, "scaler_std": std}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATASET))
    ap.add_argument("--output", default=str(MODEL_PATH))
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--mu", type=float, default=0.01, help="FedProx proximal strength")
    ap.add_argument("--clip", type=float, default=5.0, help="max L2 norm of a client update")
    ap.add_argument("--dp-noise", type=float, default=0.0, help="Gaussian noise multiplier on clipped updates")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df, clients, split, term_names = load_clients(Path(args.data))
    print("=" * 78)
    print("FEDERATED LEARNING FOR PERSONALIZATION - early-warning (week 6) at-risk model")
    print("=" * 78)
    print(f"Train terms : {[term_names[t] for t in split['train']]}")
    print(f"Valid terms : {[term_names[t] for t in split['val']]}")
    print(f"Test terms  : {[term_names[t] for t in split['test']]}")
    for inst, c in clients.items():
        print(f"  {inst}: train={len(c['train']['y']):>6} val={len(c['val']['y']):>5} test={len(c['test']['y']):>5}"
              f" | train at-risk rate={c['train']['y'].mean():.3f}")

    prep = federated_preprocessing(clients)
    for c in clients.values():
        for part in ("train", "val", "test"):
            c[part]["X"] = to_matrix(c[part]["feat"], prep)

    # ---------------- FedProx / FedAvg rounds ----------------
    global_params = init_params(len(FEATURES), args.hidden, rng)
    best_params, best_loss, wait, best_round = None, np.inf, 0, 0
    n_train = {k: len(c["train"]["y"]) for k, c in clients.items()}
    total = sum(n_train.values())
    print(f"\nTraining: hidden={args.hidden}, local_epochs={args.local_epochs}, mu={args.mu}, "
          f"clip={args.clip}, dp_noise={args.dp_noise}")
    for rnd in range(1, args.rounds + 1):
        g_flat = flat(global_params)
        agg = {k: np.zeros_like(v) for k, v in global_params.items()}
        for inst, c in clients.items():
            local = local_train(global_params, global_params, c["train"]["X"], c["train"]["y"], args.local_epochs,
                                args.lr, args.batch, args.l2, args.mu, rng)
            delta = {k: local[k] - global_params[k] for k in local}
            norm = np.linalg.norm(flat(local) - g_flat)
            scale = min(1.0, args.clip / (norm + 1e-12))
            for k in delta:
                noise = rng.normal(0, args.dp_noise * args.clip, delta[k].shape) if args.dp_noise > 0 else 0
                agg[k] += (n_train[inst] / total) * (delta[k] * scale + noise)
        global_params = {k: global_params[k] + agg[k] for k in global_params}
        # validation: each client reports its local log-loss and size
        vl = sum(log_loss(c["val"]["y"], forward(global_params, c["val"]["X"])) * len(c["val"]["y"])
                 for c in clients.values()) / sum(len(c["val"]["y"]) for c in clients.values())
        if rnd == 1 or rnd % 5 == 0:
            print(f"  round {rnd:03d} | federated val log-loss = {vl:.4f}")
        if vl < best_loss - 1e-4:
            best_loss, best_params, best_round, wait = vl, {k: v.copy() for k, v in global_params.items()}, rnd, 0
        else:
            wait += 1
            if wait >= args.patience:
                print(f"  early stop at round {rnd}; best round = {best_round} (val log-loss {best_loss:.4f})")
                break
    global_params = best_params

    # ---------------- global threshold from aggregated confusion counts ----------------
    grid = np.round(np.arange(0.10, 0.71, 0.01), 2)
    agg_counts = {float(t): [0, 0, 0] for t in grid}
    for c in clients.values():
        for t, (tp, fp, fn) in confusion_counts(c["val"]["y"], forward(global_params, c["val"]["X"]), grid).items():
            agg_counts[t][0] += tp; agg_counts[t][1] += fp; agg_counts[t][2] += fn
    global_thr = best_threshold(agg_counts)
    print(f"\nGlobal decision threshold (max at-risk F1 on validation) = {global_thr:.2f}")

    # ---------------- personalization: local fine-tuning ----------------
    personalized, thresholds, use_personal = {}, {"global": global_thr}, {}
    print("\nPersonalization (local fine-tuning anchored to the global model):")
    for inst, c in clients.items():
        base_loss = log_loss(c["val"]["y"], forward(global_params, c["val"]["X"]))
        cand, best_local, best_l = global_params, None, base_loss
        for ep in range(1, 16):
            cand = local_train(cand, global_params, c["train"]["X"], c["train"]["y"], 1, args.lr / 2, args.batch,
                               args.l2, 0.05, rng)
            l = log_loss(c["val"]["y"], forward(cand, c["val"]["X"]))
            if l < best_l - 1e-4:
                best_l, best_local = l, {k: v.copy() for k, v in cand.items()}
        use_personal[inst] = best_local is not None
        personalized[inst] = best_local if best_local is not None else global_params
        thresholds[inst] = best_threshold(confusion_counts(c["val"]["y"], forward(personalized[inst], c["val"]["X"]), grid))
        print(f"  {inst}: val log-loss global={base_loss:.4f} -> personalized={best_l:.4f} "
              f"({'kept' if use_personal[inst] else 'not better, using global'}), threshold={thresholds[inst]:.2f}")

    # ---------------- test evaluation (last term, never seen) ----------------
    res_g, res_p = {}, {}
    yg, pg, pp = [], [], []
    for inst, c in clients.items():
        y = c["test"]["y"]
        p_glob = forward(global_params, c["test"]["X"])
        p_pers = forward(personalized[inst], c["test"]["X"])
        res_g[inst] = evaluate(y, p_glob, global_thr)
        res_p[inst] = evaluate(y, p_pers, thresholds[inst])
        yg.append(y); pg.append(p_glob); pp.append(p_pers)
    y_all = np.concatenate(yg)
    res_g["ALL"] = evaluate(y_all, np.concatenate(pg), global_thr)
    pers_pred = np.concatenate([(p >= thresholds[i]).astype(float) for p, i in zip(pp, clients)])
    res_p["ALL"] = evaluate(y_all, np.concatenate(pp), 0.5)
    tp = ((pers_pred == 1) & (y_all == 1)).sum(); fp = ((pers_pred == 1) & (y_all == 0)).sum(); fn = ((pers_pred == 0) & (y_all == 1)).sum()
    res_p["ALL"].update(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                        f1=2 * tp / max(2 * tp + fp + fn, 1), threshold=float("nan"))
    test_label = " + ".join(term_names[t] for t in split["test"])
    print_metrics(f"TEST ({test_label}) - GLOBAL federated model", res_g)
    print_metrics(f"TEST ({test_label}) - PERSONALIZED models (per-client threshold)", res_p)

    # ---------------- permutation importance (validation, global model) ----------------
    print("\nPermutation importance on validation (drop in ROC-AUC, global model, top 12):")
    Xv = np.vstack([c["val"]["X"] for c in clients.values()])
    yv = np.concatenate([c["val"]["y"] for c in clients.values()])
    base_auc = roc_auc_score(yv, forward(global_params, Xv))
    imp = []
    for j, name in enumerate(FEATURES):
        Xp = Xv.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        imp.append((name, base_auc - roc_auc_score(yv, forward(global_params, Xp))))
    for name, d in sorted(imp, key=lambda t: -t[1])[:12]:
        print(f"  {name:<34}{d:+.4f}")

    artifact = {
        "model_type": "FedProx MLP (numpy) with local personalization",
        "target": "at_risk (1 = will not pass: failed / detained / withdrawn / absent)",
        "prediction_point": f"end of week {CUTOFF_WEEK} of a 16-week term",
        "feature_names": FEATURES, "raw_inputs": RAW_INPUTS, "leakage_columns": LEAKAGE_COLUMNS,
        "preprocessing": prep, "architecture": {"input_dim": len(FEATURES), "hidden": args.hidden},
        "global_params": global_params, "personalized_params": personalized,
        "personalization_used": use_personal, "thresholds": thresholds,
        "train_terms": [term_names[t] for t in split["train"]], "val_terms": [term_names[t] for t in split["val"]],
        "test_terms": [term_names[t] for t in split["test"]], "best_round": best_round,
        "test_metrics_global": res_g, "test_metrics_personalized": res_p,
        "hyperparameters": vars(args), "created_at": datetime.now(timezone.utc).isoformat(),
        "note": "Trained on synthetic data. Re-train and validate on real institutional data before operational use.",
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as fh:
        pickle.dump(artifact, fh)
    print(f"\nSaved model -> {args.output}")


if __name__ == "__main__":
    main()
