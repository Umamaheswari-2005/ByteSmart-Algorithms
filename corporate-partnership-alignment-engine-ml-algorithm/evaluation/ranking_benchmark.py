"""Ranking metrics/baselines requiring independently reviewed judgments."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


BASE_REQUIRED = {"query_id", "company_id", "university_id", "relevance", "annotator_id", "text_similarity", "skill_coverage", "graph_score"}


def ndcg_at_k(relevances, k=5):
    values = np.asarray(list(relevances), dtype=float)[:k]
    ideal = np.sort(np.asarray(list(relevances), dtype=float))[::-1][:k]
    discounts = np.log2(np.arange(2, len(values) + 2))
    ideal_discounts = np.log2(np.arange(2, len(ideal) + 2))
    dcg = float(np.sum((2**values - 1) / discounts))
    idcg = float(np.sum((2**ideal - 1) / ideal_discounts))
    return dcg / idcg if idcg else 0.0


def ranking_metrics(frame: pd.DataFrame, score_column: str, k=5):
    rows = []
    for query_id, query in frame.groupby("query_id", sort=True):
        ranked = query.sort_values([score_column, "university_id"], ascending=[False, True], kind="stable")
        top = ranked.head(k)
        relevant = query["relevance"] >= 1
        hits = int((top["relevance"] >= 1).sum())
        rows.append({
            "query_id": str(query_id),
            "ndcg_at_5": ndcg_at_k(ranked["relevance"], k),
            "precision_at_5": hits / k,
            "recall_at_5": hits / int(relevant.sum()) if relevant.sum() else 0.0,
        })
    metric_frame = pd.DataFrame(rows)
    return {key: float(metric_frame[key].mean()) for key in ("ndcg_at_5", "precision_at_5", "recall_at_5")}


def evaluate_rankings(path: Path, weights=None, k=5, seed=42):
    data = pd.read_csv(path)
    missing = BASE_REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"Judgment file is missing columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("Judgment file is empty; no benchmark was produced")
    if data[["company_id", "university_id", "annotator_id"]].isna().any().any():
        raise ValueError("Judgments must identify both profiles and each independent rater")
    if "data_source" in data and data["data_source"].astype(str).str.contains("synthetic|fabricated", case=False).any():
        raise ValueError("Synthetic/fabricated labels cannot be used for ranking evaluation")
    data["relevance"] = pd.to_numeric(data["relevance"], errors="raise")
    if not data["relevance"].between(0, 3).all():
        raise ValueError("Relevance values must be integer grades from 0 to 3")
    # Aggregate blinded ratings by pair only for ranking metrics. Retain raw
    # ratings separately for agreement measurement.
    keys = ["query_id", "company_id", "university_id"]
    score_columns = [column for column in ["text_similarity", "skill_coverage", "graph_score", "existing_practice_score", "verified_popularity_score", "tfidf_score", "sentence_transformer_score"] if column in data]
    pair = data.groupby(keys, as_index=False).agg({"relevance": "mean", **{column: "mean" for column in score_columns}})
    w = weights or {"text_similarity": 0.5, "skill_coverage": 0.3, "graph_score": 0.2}
    pair["current_model"] = sum(float(weight) * pair[column] for column, weight in w.items())
    for omitted in ("text_similarity", "skill_coverage", "graph_score"):
        remaining = {column: weight for column, weight in w.items() if column != omitted and column in pair}
        weight_total = sum(remaining.values())
        if weight_total > 0:
            pair[f"ablation_without_{omitted}"] = sum((weight / weight_total) * pair[column] for column, weight in remaining.items())
    systems = {"current_model": "current_model", "random_seeded": None}
    systems.update({column: column for column in ["text_similarity", "skill_coverage", "graph_score", "existing_practice_score", "verified_popularity_score", "tfidf_score", "sentence_transformer_score"] if column in pair})
    systems.update({column: column for column in ["ablation_without_text_similarity", "ablation_without_skill_coverage", "ablation_without_graph_score"] if column in pair})
    result = {}
    for name, score_column in systems.items():
        if score_column:
            result[name] = ranking_metrics(pair, score_column, k)
        else:
            random_pair = pair.copy()
            rng = random.Random(seed)
            random_pair["random_score"] = 0.0
            for query_id, indices in random_pair.groupby("query_id", sort=True).groups.items():
                values = list(range(len(indices)))
                rng.shuffle(values)
                random_pair.loc[indices, "random_score"] = values
            result[name] = ranking_metrics(random_pair, "random_score", k)
    raters = sorted(data["annotator_id"].astype(str).unique())
    agreement = None
    if len(raters) >= 2:
        left = data[data.annotator_id.astype(str).eq(raters[0])].set_index(keys)["relevance"]
        right = data[data.annotator_id.astype(str).eq(raters[1])].set_index(keys)["relevance"]
        common = left.index.intersection(right.index)
        if len(common) >= 2:
            agreement = float(cohen_kappa_score(left.loc[common], right.loc[common]))
    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "judgments_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "judgment_rows": int(len(data)), "unique_pair_count": int(len(pair)), "query_count": int(pair.query_id.nunique()),
        "annotator_count": len(raters), "cohen_kappa_first_two_annotators": agreement,
        "seed": seed, "k": k, "weights": w, "metrics": result,
        "popularity_baseline_status": "measured" if "verified_popularity_score" in pair else "not_available_no_verified_outcome_counts",
        "existing_practice_baseline_status": "measured" if "existing_practice_score" in pair else "not_available_no_current_practice_rankings",
        "embedder_comparison_status": "measured" if {"tfidf_score", "sentence_transformer_score"}.issubset(pair) else "not_available_same_frozen_expert_judgments_and_both_score_sets_required",
        "ground_truth_policy": "Only independently obtained human relevance judgments are accepted; partnership outcomes are not inferred from labels.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("judgments", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights-json", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    weights = json.loads(args.weights_json.read_text()) if args.weights_json else None
    report = evaluate_rankings(args.judgments, weights=weights, seed=args.seed)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
