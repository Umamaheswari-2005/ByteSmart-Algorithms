"""
EXPLAINABLE LEARNING PATH - DATA PREPROCESSING
Source : ASSISTments 2009-2010 Skill Builder dataset (data/skill_builder_data.csv)
Output : data/explainable-learning-path-dataset.csv
         (one cleaned, chronologically ordered row per student x problem x skill)

Why this differs from a naive clean-up (all verified on the real file):
  * order_id (a monotonic log id) is the only true chronological field.
    `position` is the teacher's assignment slot inside a class, so sorting
    by sequence_id/position scrambles each student's real learning order.
  * 47,037 problems carry several skill tags and appear as several rows
    with the same order_id. They are exploded to one row per (problem, skill),
    de-duplicated, and flagged so BKT never counts one answer twice for a skill.
  * Rows without skill_id (12.6 %) cannot be used for skill tracing and are
    dropped (counted below), never given an invented skill id.
  * skill_name is missing for 12 real skill ids and one name ("Absolute Value")
    is shared by two ids; names are repaired so explanations stay unambiguous.
  * student_class_id is kept ONLY so training can run a "unseen classes" stress test;
    it is never a model feature.
  * Heavy outliers (attempt_count up to 3824, response time up to 23 hours,
    negative times) are clipped to realistic bounds.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "skill_builder_data.csv"
OUTPUT_FILE = BASE_DIR / "explainable-learning-path-dataset.csv"

KEEP = ["order_id", "user_id", "sequence_id", "student_class_id", "problem_id", "skill_id",
        "skill_name", "correct", "attempt_count", "hint_count",
        "ms_first_response", "opportunity"]

MAX_ATTEMPTS = 10          # 99th percentile is 7; 3,824 is a logging artefact
MAX_RESPONSE_SEC = 600     # 10 minutes; 99.9th percentile is ~1,600 s (idle tabs)


def main() -> None:
    print("\nLoading ASSISTments Skill Builder data ...")
    try:
        df = pd.read_csv(INPUT_FILE, encoding="cp1252", low_memory=False, usecols=KEEP)
    except UnicodeDecodeError:
        df = pd.read_csv(INPUT_FILE, encoding="latin1", low_memory=False, usecols=KEEP)
    raw_rows = len(df)
    print(f"Raw rows            : {raw_rows:,}")

    # ---- types and validity ------------------------------------------------
    for col in KEEP:
        if col != "skill_name":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["correct"].isin([0, 1])]
    df = df.dropna(subset=["order_id", "user_id", "sequence_id"])

    # ---- skill information -------------------------------------------------
    no_skill = int(df["skill_id"].isna().sum())
    df = df.dropna(subset=["skill_id"]).copy()
    df["skill_id"] = df["skill_id"].astype(int)
    print(f"Rows without skill  : {no_skill:,} (dropped, not imputed)")

    # one row per (problem attempt, skill)
    before = len(df)
    df = df.drop_duplicates(["order_id", "skill_id"])
    print(f"Duplicate skill rows: {before - len(df):,} removed")
    df["n_skill_tags"] = df.groupby("order_id")["skill_id"].transform("size")

    # ---- skill names -------------------------------------------------------
    names = (df.dropna(subset=["skill_name"])
               .groupby("skill_id")["skill_name"]
               .agg(lambda s: s.mode().iloc[0]))
    df["skill_name"] = df["skill_id"].map(names)
    df["skill_name"] = df["skill_name"].fillna(df["skill_id"].map(lambda i: f"Skill {i}"))
    id_to_name = df.drop_duplicates("skill_id").set_index("skill_id")["skill_name"]
    shared = id_to_name[id_to_name.duplicated(keep=False)]
    for sid, nm in shared.items():
        df.loc[df["skill_id"] == sid, "skill_name"] = f"{nm} (skill {sid})"
    print(f"Skills              : {df['skill_id'].nunique()} "
          f"({len(shared)} ids renamed to remove ambiguity)")

    # ---- outliers ----------------------------------------------------------
    df["attempt_count"] = df["attempt_count"].clip(lower=1, upper=MAX_ATTEMPTS)
    df["hint_count"] = df["hint_count"].clip(lower=0, upper=10)
    sec = df["ms_first_response"] / 1000.0
    df["response_time_sec"] = sec.clip(lower=0.5, upper=MAX_RESPONSE_SEC).round(2)
    df = df.drop(columns=["ms_first_response"])

    # ---- chronological order ----------------------------------------------
    df = df.sort_values(["user_id", "order_id", "skill_id"], kind="stable").reset_index(drop=True)
    for col in ["order_id", "user_id", "sequence_id", "student_class_id", "problem_id", "correct",
                "attempt_count", "hint_count", "opportunity"]:
        df[col] = df[col].astype(int)

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED")
    print("=" * 60)
    print(f"Clean rows          : {len(df):,}")
    print(f"Students            : {df['user_id'].nunique():,}")
    print(f"Skills              : {df['skill_id'].nunique():,}")
    print(f"Assignments         : {df.groupby(['user_id', 'sequence_id']).ngroups:,}")
    print(f"Overall accuracy    : {df['correct'].mean():.3f}")
    print(f"Saved               : {OUTPUT_FILE.name}")


if __name__ == "__main__":
    main()
