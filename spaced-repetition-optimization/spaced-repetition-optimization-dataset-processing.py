"""Prepare the requested Spaced Repetition Optimization training dataset.

Reads the five synthetic source CSVs from ./data and writes data/training.csv.
The output contains exactly the approved Dataset 6 columns; no extra engineered
features are added. All records remain synthetic.
"""
import argparse
from pathlib import Path
import pandas as pd

RETENTION_COLUMNS = [
    "student_id", "institution_id", "course_id", "topic_id", "term_id",
    "learning_date", "review_timestamp", "previous_review_timestamp",
    "days_since_last_review", "activity_type", "previous_assessment_score_pct",
    "items_attempted", "items_correct", "response_time_seconds", "recall_success",
]
TOPIC_COLUMNS = ["topic_id", "course_id", "empirical_difficulty"]
TRAINING_COLUMNS = [
    "student_id", "institution_id", "course_id", "topic_id", "term_id",
    "days_since_last_review", "previous_assessment_score_pct", "items_attempted",
    "items_correct", "empirical_difficulty", "recall_success",
]


def load_csv(path, required_columns, name):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    df = pd.read_csv(path)
    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    return df


def prepare(data_dir):
    retention = load_csv(data_dir / "student_retention.csv", RETENTION_COLUMNS, "student_retention.csv")
    topics = load_csv(data_dir / "topic.csv", TOPIC_COLUMNS, "topic.csv")

    # Keep source columns as specified; do not create additional features.
    retention = retention[RETENTION_COLUMNS].copy()
    topics = topics[TOPIC_COLUMNS].copy()

    retention["review_timestamp"] = pd.to_datetime(retention["review_timestamp"], errors="coerce")
    retention["previous_review_timestamp"] = pd.to_datetime(
        retention["previous_review_timestamp"], errors="coerce"
    )
    retention["learning_date"] = pd.to_datetime(retention["learning_date"], errors="coerce")
    for col in ["days_since_last_review", "items_attempted", "items_correct", "recall_success"]:
        retention[col] = pd.to_numeric(retention[col], errors="coerce")
    retention["previous_assessment_score_pct"] = pd.to_numeric(
        retention["previous_assessment_score_pct"], errors="coerce"
    )
    retention["response_time_seconds"] = pd.to_numeric(retention["response_time_seconds"], errors="coerce")
    topics["empirical_difficulty"] = pd.to_numeric(topics["empirical_difficulty"], errors="coerce")

    # Recalculate spacing from timestamps when a previous review exists; first reviews stay missing.
    has_previous = retention["previous_review_timestamp"].notna() & retention["review_timestamp"].notna()
    calculated_days = (
        retention.loc[has_previous, "review_timestamp"] -
        retention.loc[has_previous, "previous_review_timestamp"]
    ).dt.total_seconds() / 86400
    retention.loc[has_previous, "days_since_last_review"] = calculated_days.round().astype("Int64")
    retention.loc[~has_previous, "days_since_last_review"] = pd.NA

    # Remove impossible/invalid event rows, but preserve valid first reviews with a missing gap.
    valid = (
        retention["review_timestamp"].notna()
        & retention["learning_date"].notna()
        & retention["items_attempted"].gt(0)
        & retention["items_correct"].ge(0)
        & retention["items_correct"].le(retention["items_attempted"])
        & retention["recall_success"].isin([0, 1])
    )
    retention = retention.loc[valid].copy()
    retention = retention.drop_duplicates(
        subset=["student_id", "topic_id", "review_timestamp"], keep="first"
    )

    # recall_success also depends on the generator's hint rule. Since hints_used is intentionally
    # not exported, do not attempt to recompute the label from items_correct alone.
    merged = retention.merge(topics, on=["topic_id", "course_id"], how="left", validate="many_to_one")
    if merged["empirical_difficulty"].isna().any():
        count = int(merged["empirical_difficulty"].isna().sum())
        raise ValueError(f"{count} retention rows did not match a topic difficulty record.")

    result = merged[TRAINING_COLUMNS].copy()
    result = result.sort_values(["student_id", "topic_id"], kind="mergesort").reset_index(drop=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Prepare the approved spaced-repetition training columns.")
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parent / "data"))
    parser.add_argument("--output", default=None, help="Defaults to <data-dir>/training.csv")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    output = Path(args.output) if args.output else data_dir / "training.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    training = prepare(data_dir)
    training.to_csv(output, index=False, encoding="utf-8")
    print(f"Saved: {output}")
    print(f"Rows: {len(training):,}")
    print(f"Columns ({len(training.columns)}): {', '.join(training.columns)}")
    print(f"Missing target labels: {int(training['recall_success'].isna().sum())}")
    print("Note: records are synthetic, not observed real US student records.")


if __name__ == "__main__":
    main()
