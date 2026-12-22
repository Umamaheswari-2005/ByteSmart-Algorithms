"""Prepare event-level training data with audited unassisted labels."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from shared import gap_days, review_label

RETENTION_COLUMNS = ["student_id", "institution_id", "course_id", "topic_id", "term_id", "learning_date", "review_timestamp", "previous_review_timestamp", "previous_assessment_score_pct", "previous_assessment_timestamp", "days_since_last_review", "items_attempted", "items_correct", "hints_used", "recall_success"]
TOPIC_COLUMNS = ["topic_id", "course_id", "empirical_difficulty", "difficulty_response_count"]
TRAINING_COLUMNS = ["student_id", "institution_id", "course_id", "topic_id", "term_id", "learning_date", "review_timestamp", "previous_review_timestamp", "previous_assessment_score_pct", "previous_assessment_timestamp", "days_since_last_review", "items_attempted", "items_correct", "hints_used", "empirical_difficulty", "topic_response_count", "course_difficulty_prior", "recall_success"]

def load_csv(path, required, name):
    if not path.exists(): raise FileNotFoundError(f"Required file not found: {path}")
    frame = pd.read_csv(path)
    missing = sorted(set(required) - set(frame.columns))
    if missing: raise ValueError(f"{name} is missing required columns: {missing}")
    return frame

def prepare(data_dir: Path) -> pd.DataFrame:
    events = load_csv(data_dir / "student_retention.csv", RETENTION_COLUMNS, "student_retention.csv")[RETENTION_COLUMNS].copy()
    topics = load_csv(data_dir / "topic.csv", TOPIC_COLUMNS, "topic.csv")[TOPIC_COLUMNS].copy()
    for col in ("learning_date", "review_timestamp", "previous_review_timestamp", "previous_assessment_timestamp"):
        events[col] = pd.to_datetime(events[col], errors="coerce")
    for col in ("items_attempted", "items_correct", "hints_used"):
        events[col] = pd.to_numeric(events[col], errors="coerce")
    topics["empirical_difficulty"] = pd.to_numeric(topics["empirical_difficulty"], errors="coerce")
    topics["difficulty_response_count"] = pd.to_numeric(topics["difficulty_response_count"], errors="coerce")
    events = events.dropna(subset=["review_timestamp", "learning_date", "items_attempted", "items_correct", "hints_used"]).copy()
    events["previous_assessment_score_pct"] = pd.to_numeric(events["previous_assessment_score_pct"], errors="coerce")
    valid_assessment = events["previous_assessment_score_pct"].notna() & events["previous_assessment_timestamp"].notna() & (events["previous_assessment_timestamp"] < events["review_timestamp"]) & events["previous_assessment_score_pct"].between(0,100)
    events.loc[~valid_assessment,"previous_assessment_score_pct"] = pd.NA
    events = events[(events.items_attempted > 0) & (events.items_correct >= 0) & (events.items_correct <= events.items_attempted) & (events.hints_used >= 0) & (events.hints_used <= events.items_attempted)]
    events = events.drop_duplicates(["student_id", "topic_id", "review_timestamp"], keep="first")
    events = events.sort_values(["student_id", "topic_id", "review_timestamp"], kind="mergesort")
    # Rebuild prior timestamps from completed (non-abandoned) reviews only.
    events["previous_review_timestamp"] = events.groupby(["student_id", "topic_id"], sort=False)["review_timestamp"].shift(1)
    # Recalculate every gap with the shared chronology rule; first reviews use learning_date.
    gaps = []
    for row in events.itertuples():
        review = row.review_timestamp.to_pydatetime().replace(tzinfo=timezone.utc)
        previous = row.previous_review_timestamp.to_pydatetime().replace(tzinfo=timezone.utc) if pd.notna(row.previous_review_timestamp) else None
        gaps.append(gap_days(review, previous, row.learning_date.date()))
    events["days_since_last_review"] = gaps
    events["recall_success"] = [review_label(int(c), int(a), int(h)) for c, a, h in zip(events.items_correct, events.items_attempted, events.hints_used)]
    events = events.dropna(subset=["recall_success"]).copy()
    events["recall_success"] = events["recall_success"].astype(int)
    course_priors = topics.groupby("course_id", as_index=False).empirical_difficulty.mean().rename(columns={"empirical_difficulty":"course_difficulty_prior"})
    topics = topics.rename(columns={"difficulty_response_count":"topic_response_count"})
    merged = events.merge(topics, on=["topic_id", "course_id"], validate="many_to_one").merge(course_priors, on="course_id", validate="many_to_one")
    if merged[["empirical_difficulty", "course_difficulty_prior"]].isna().any().any(): raise ValueError("difficulty/prior missing after topic join")
    return merged[TRAINING_COLUMNS].sort_values(["student_id", "topic_id", "review_timestamp"], kind="mergesort").reset_index(drop=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--data-dir",default=str(Path(__file__).resolve().parent/"data")); parser.add_argument("--output",default=None); args=parser.parse_args()
    directory=Path(args.data_dir); output=Path(args.output) if args.output else directory/"training.csv"; output.parent.mkdir(parents=True,exist_ok=True)
    frame=prepare(directory); frame.to_csv(output,index=False,encoding="utf-8")
    print(f"Saved: {output}\nRows: {len(frame):,}\nColumns: {', '.join(frame.columns)}\nSynthetic data only.")
if __name__=="__main__": main()
