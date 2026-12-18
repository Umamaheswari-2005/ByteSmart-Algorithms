"""Exact O*NET-term skill mapping evaluation on externally annotated real JDs."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "job_description", "gold_skills_json", "annotator_1_skills_json",
    "annotator_2_skills_json", "adjudicator_id", "source_url", "source_license", "collection_date",
}


def exact_terms(text: str, vocabulary: set[str]) -> set[str]:
    normalized = str(text or "").casefold()
    matches = set()
    for term in vocabulary:
        escaped = re.escape(term)
        if re.search(rf"(?<!\w){escaped}(?!\w)", normalized, flags=re.IGNORECASE):
            matches.add(term)
    return matches


def _json_list(value, row_number, column):
    try:
        result = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON list in row {row_number}, column {column}") from exc
    if not isinstance(result, list) or any(not isinstance(item, str) for item in result):
        raise ValueError(f"Expected a string list in row {row_number}, column {column}")
    return {item.strip().casefold() for item in result if item.strip()}


def evaluate(annotations_path: Path, catalog_path: Path, threshold: float = 0.90) -> dict:
    data = pd.read_csv(annotations_path, dtype="string", keep_default_na=False)
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Annotation file is missing columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("Annotation set is empty; no evaluation was produced")
    for index, row in data.iterrows():
        if not row["source_url"].startswith(("http://", "https://")) or not row["source_license"].strip() or not row["collection_date"].strip():
            raise ValueError(f"Row {index + 2} lacks traceable source/license/collection-date metadata")
    catalog = pd.read_csv(catalog_path, dtype="string", keep_default_na=False)
    vocabulary = set(catalog.loc[
        catalog["matching_surface"].isin(["canonical_element_only", "exact_canonical_element_only"]),
        "skill_name_normalized",
    ].str.casefold())
    tp = fp = fn = gold_count = mapped_gold = 0
    annotation_pairs = 0
    annotator_jaccards = []
    for index, row in data.iterrows():
        gold = _json_list(row["gold_skills_json"], index + 2, "gold_skills_json")
        first = _json_list(row["annotator_1_skills_json"], index + 2, "annotator_1_skills_json")
        second = _json_list(row["annotator_2_skills_json"], index + 2, "annotator_2_skills_json")
        if not first or not second:
            raise ValueError(f"Row {index + 2} requires two independent non-empty annotations")
        annotator_jaccards.append(len(first & second) / max(1, len(first | second)))
        annotation_pairs += 1
        predicted = exact_terms(row["job_description"], vocabulary)
        tp += len(predicted & gold)
        fp += len(predicted - gold)
        fn += len(gold - predicted)
        gold_count += len(gold)
        mapped_gold += len(gold & vocabulary)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    coverage = mapped_gold / gold_count if gold_count else 0.0
    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "annotation_file_sha256": __import__("hashlib").sha256(annotations_path.read_bytes()).hexdigest(),
        "catalog_file_sha256": __import__("hashlib").sha256(catalog_path.read_bytes()).hexdigest(),
        "examples": int(len(data)), "annotation_pairs_with_two_annotators": annotation_pairs,
        "mean_annotator_jaccard_before_adjudication": sum(annotator_jaccards) / len(annotator_jaccards),
        "gold_skill_instances": gold_count, "true_positive": tp, "false_positive": fp, "false_negative": fn,
        "precision": precision, "recall": recall, "f1": f1, "mapping_coverage": coverage,
        "coverage_target": threshold, "coverage_target_met": coverage >= threshold,
        "mapping_policy": "exact phrase match against O*NET canonical element names; no aliases or fuzzy matching",
        "result_status": "measured_on_supplied_annotation_data",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--catalog", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "onet-matching-catalog.csv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.annotations, args.catalog)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
