r"""
Contextual Medium Fatigue Compensator — Synthetic Dataset Generator

Purpose
-------
Generate reproducible synthetic student, course, session, and training tables for
prototype development. These records are simulated, not real student records.

Implementation commands (Windows PowerShell) — with explanations
-------------------------------------------------------------------
These commands are documentation for PowerShell. Run them in the terminal;
they are not Python statements and should not be pasted into the executable
part of this .py file.

1. Move to the project root (replace the example path with your real path):
       cd "D:\YourProjectFolder"
   What it does: `cd` means Change Directory and moves PowerShell into the
   project folder, so the following relative paths resolve correctly.

2. Create a virtual environment:
       py -m venv .venv
   What it does: `py` invokes the Windows Python Launcher; `-m venv` runs
   Python's virtual-environment module; `.venv` is the environment folder.
   Why: keeps this project's installed packages separate from other projects.

3. Activate the virtual environment:
       .\.venv\Scripts\Activate.ps1
   What it does: runs the PowerShell activation script from `.venv\Scripts`.
   Why: subsequent Python and pip commands use this project environment.

4. Upgrade pip:
       python -m pip install --upgrade pip
   What it does: runs pip through the active Python interpreter and upgrades
   the package installer. `install` installs packages; `--upgrade` requests a
   newer version of the named package, here `pip`.
   Why: helps keep package installation compatible and reliable.

5. Install the required libraries:
       python -m pip install numpy pandas
   What it does: installs `numpy` for numeric/array and random-number operations,
   and `pandas` for tabular data processing and CSV input/output.
   Why: both libraries are imported by this generator.

6. Run the generator with its default settings (from the project root):
       python data/Contextual-Medium-Fatigue-Compensator-synthetic-dataset-generator.py
   What it does: `python` runs the script located under `data\`; because no
   optional arguments are supplied, the script uses its built-in defaults.
   Why: useful for an initial run and to check that the generator starts.

7. Generate a larger reproducible dataset:
       python data/Contextual-Medium-Fatigue-Compensator-synthetic-dataset-generator.py --students 3000 --courses 80 --days 180 --seed 42
   What the options mean:
   - `--students 3000`: request 3,000 synthetic student records.
   - `--courses 80`: request 80 synthetic courses.
   - `--days 180`: simulate sessions across a 180-day period.
   - `--seed 42`: fix the random seed so the same settings and compatible
     software environment can reproduce the generated data.
   Why: creates a larger dataset for prototype training and experiments.

8. The generator always saves all four CSV outputs:
       python data/Contextual-Medium-Fatigue-Compensator-synthetic-dataset-generator.py --students 3000 --courses 80 --days 180 --seed 42
   What it does: writes the main training dataset and separate student, course,
   and session tables. The older `--save-component-tables` flag is still accepted
   for backwards compatibility, but is no longer required.
   Why: keeps source tables available for inspection and validation.

9. List matching generated CSV files:
       Get-ChildItem data\*synthetic*.csv
   What it does: `Get-ChildItem` lists items in the specified folder;
   `*synthetic*.csv` matches CSV filenames containing `synthetic`.
   Why: checks which generated CSV files are present. It only lists files; it
   does not validate their contents.

10. Preview the main CSV and check the fatigue-label distribution:
       python -c "import pandas as pd; d=pd.read_csv('data/Contextual-Medium-Fatigue-Compensator-synthetic-dataset.csv'); print(d.shape); print(d.head()); print(d['medium_fatigue_label'].value_counts(normalize=True))"
   What each Python statement does:
   - `import pandas as pd`: imports pandas using the short name `pd`.
   - `pd.read_csv(...)`: loads the main CSV into the DataFrame named `d`.
   - `print(d.shape)`: prints the number of rows and columns.
   - `print(d.head())`: prints the first five rows as a quick preview.
   - `value_counts(normalize=True)`: prints proportions for each value in
     `medium_fatigue_label`, helping inspect whether labels are imbalanced.
   Why: provides a quick structural and target-distribution check. It does not
   by itself prove that the synthetic data reflects real student behaviour.

Path note: this example assumes the script is at `data\` under the project
root and that the commands are run from that root. This script writes its CSV
outputs beside the .py file, so if the script is stored directly inside `data`,
the output files will also be written inside `data`.


Dependencies:
    numpy
    pandas

Important:
- medium_fatigue_label is a simulated label generated from an explicit latent-state
  model. It is not a clinically or empirically validated measurement of fatigue.
- previous_fatigue_rate is based only on past observable behavioural proxies,
  never on past target labels.
- recommended_medium is a separate simulated recommendation target. It encodes
  assumptions about comfort, context, and medium suitability; it is not evidence
  that the recommended medium would causally improve a real learner's outcomes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = DATA_DIR / "contextual-medium-fatigue-compensator-synthetic-dataset.csv"
STUDENT_OUTPUT_FILE = DATA_DIR / "students-synthetic.csv"
COURSE_OUTPUT_FILE = DATA_DIR / "courses-synthetic.csv"
SESSION_OUTPUT_FILE = DATA_DIR / "sessions-synthetic.csv"

MEDIA = ["video", "text", "audio", "interactive"]
MEDIA_BASE_PROB = [0.38, 0.22, 0.12, 0.28]
SUBJECTS = ["mathematics", "science", "english", "computer_science"]
DIFFICULTY_LEVELS = ["easy", "medium", "hard"]
DIFFICULTY_IDX = {"easy": 0.0, "medium": 0.5, "hard": 1.0}
COURSE_TYPES = ["theory", "practical", "mixed"]

MEDIA_BASE_MIN = {"video": 28, "text": 18, "audio": 24, "interactive": 20}
PAUSE_FACTOR = {"video": 1.0, "audio": 0.8, "text": 0.65, "interactive": 0.55}
SEEK_FACTOR = {"video": 1.0, "audio": 0.7, "text": 0.6, "interactive": 0.4}
INTERACTIONS_PER_MIN = {"video": 0.8, "text": 1.2, "audio": 0.5, "interactive": 4.0}

# These are transparent simulation assumptions, not empirical estimates.
MEDIUM_FATIGUE_SHIFT = {"video": 0.12, "text": 0.08, "audio": 0.05, "interactive": -0.15}
COURSE_TYPE_SHIFT = {"theory": 0.12, "practical": -0.12, "mixed": 0.0}
PRIOR_PROXY_BASELINE = 0.25

TIME_BANDS = [
    (5, 11, "morning"),
    (12, 16, "afternoon"),
    (17, 20, "evening"),
]
HOUR_WEIGHTS = np.array(
    [2, 1, 1, 1, 1, 2, 4, 6, 7, 6, 5, 5, 5, 5, 5, 5, 6, 8, 10, 11, 11, 10, 7, 4],
    dtype=float,
)
HOUR_WEIGHTS /= HOUR_WEIGHTS.sum()


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    x = np.clip(x, -20, 20)
    return 1.0 / (1.0 + np.exp(-x))


def time_of_day(hour: int) -> str:
    for lo, hi, label in TIME_BANDS:
        if lo <= hour <= hi:
            return label
    return "night"


def validate_args(args: argparse.Namespace) -> None:
    if args.students < 1:
        raise ValueError("--students must be at least 1.")
    if args.courses < 6:
        raise ValueError("--courses must be at least 6 so each student can enrol in 3–6 courses.")
    if args.days < 1:
        raise ValueError("--days must be at least 1.")
    try:
        pd.Timestamp(args.start_date)
    except Exception as exc:
        raise ValueError("--start-date must be a valid date, e.g. 2026-01-05.") from exc


def generate_students(rng: np.random.Generator, n: int) -> pd.DataFrame:
    # Heterogeneity: a student has a preferred medium, fatigue susceptibility,
    # ability, response speed, baseline session length, and medium-specific tastes.
    rows: list[dict[str, Any]] = []
    for i in range(1, n + 1):
        preference = str(rng.choice(MEDIA, p=MEDIA_BASE_PROB))
        row: dict[str, Any] = {
            "student_id": f"STU{i:05d}",
            "student_medium_preference": preference,
            "student_population": str(rng.choice(
                ["high_school", "undergraduate"], p=[0.45, 0.55]
            )),
            "_susceptibility": float(rng.normal(0.0, 0.55)),
            "_ability": float(rng.beta(7, 3)),
            "_speed": float(rng.lognormal(0.0, 0.20)),
            "_baseline_min": float(rng.lognormal(np.log(22), 0.25)),
        }
        # Each medium gets an individual suitability adjustment. This prevents
        # the same format from always being best for every student.
        for medium in MEDIA:
            row[f"_suitability_{medium}"] = float(rng.normal(0, 0.45))
        rows.append(row)
    return pd.DataFrame(rows)


def generate_courses(rng: np.random.Generator, n: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    diff_mult = {"easy": 1.0, "medium": 1.15, "hard": 1.35}
    base_minutes = {"theory": 60, "practical": 90, "mixed": 75}

    for i in range(1, n + 1):
        subject = str(rng.choice(SUBJECTS, p=[0.25, 0.25, 0.20, 0.30]))
        difficulty = str(rng.choice(DIFFICULTY_LEVELS, p=[0.30, 0.45, 0.25]))
        if subject == "computer_science":
            course_type = str(rng.choice(COURSE_TYPES, p=[0.20, 0.40, 0.40]))
        elif subject == "english":
            course_type = str(rng.choice(COURSE_TYPES, p=[0.60, 0.10, 0.30]))
        else:
            course_type = str(rng.choice(COURSE_TYPES, p=[0.45, 0.20, 0.35]))

        estimated_minutes = int(np.clip(
            round(base_minutes[course_type] * diff_mult[difficulty] * rng.lognormal(0, 0.25)),
            15, 300,
        ))
        units = int(np.clip(round(estimated_minutes / rng.uniform(6, 12)), 3, 40))
        rows.append({
            "course_id": f"CRS{i:04d}",
            "subject_area": subject,
            "content_difficulty": difficulty,
            "course_type": course_type,
            "estimated_learning_minutes": estimated_minutes,
            "content_unit_count": units,
        })
    return pd.DataFrame(rows)


def make_student_timestamps(
    rng: np.random.Generator, start: pd.Timestamp, n_days: int, n_sessions: int
) -> list[pd.Timestamp]:
    """Sample chronologically ordered session starts with >= 2 hours between starts."""
    # Candidate timestamps are sampled from the requested period, then accepted
    # only if they are at least two hours apart. The attempt cap prevents an
    # infinite loop for very short periods.
    end = start.normalize() + pd.Timedelta(days=n_days)
    total_minutes = max(1, int((end - start).total_seconds() // 60))
    chosen: list[pd.Timestamp] = []
    attempts = 0
    max_attempts = max(500, n_sessions * 100)

    while len(chosen) < n_sessions and attempts < max_attempts:
        attempts += 1
        offset = int(rng.integers(0, total_minutes))
        candidate = start + pd.Timedelta(minutes=offset)
        if all(abs((candidate - old).total_seconds()) >= 2 * 3600 for old in chosen):
            chosen.append(candidate)

    # For extremely short periods, relax the two-hour spacing rather than fail.
    if len(chosen) < n_sessions:
        remaining = n_sessions - len(chosen)
        for _ in range(remaining):
            offset = int(rng.integers(0, total_minutes))
            chosen.append(start + pd.Timedelta(minutes=offset))
    return sorted(chosen)


def behaviour_fatigue_proxy(
    active_ratio: float,
    completion_rate: float,
    pause_count: int,
    seek_count: int,
    response_time_seconds: float | None,
    duration_minutes: float,
) -> float:
    """
    Observable behaviour-based proxy in [0, 1]. It is not the ground-truth label.
    Higher inactivity, lower completion, frequent pauses/seeks, and unusually
    long responses increase the proxy. The proxy is intentionally noisy.
    """
    inactivity = np.clip((0.90 - active_ratio) / 0.55, 0, 1)
    low_completion = np.clip((85.0 - completion_rate) / 85.0, 0, 1)
    pause_rate = np.clip(pause_count / max(duration_minutes * 0.7, 1), 0, 1)
    seek_rate = np.clip(seek_count / max(duration_minutes * 0.5, 1), 0, 1)
    slow_response = 0.0 if response_time_seconds is None else np.clip(
        (response_time_seconds - 10.0) / 50.0, 0, 1
    )
    proxy = (
        0.28 * inactivity
        + 0.24 * low_completion
        + 0.18 * pause_rate
        + 0.12 * seek_rate
        + 0.18 * slow_response
    )
    return float(np.clip(proxy, 0, 1))


def generate_sessions(
    rng: np.random.Generator,
    students: pd.DataFrame,
    courses: pd.DataFrame,
    n_days: int,
    start_date: str,
) -> pd.DataFrame:
    start = pd.Timestamp(start_date)
    course_records = courses.to_dict("records")
    rows: list[dict[str, Any]] = []
    session_counter = 0

    for stu in students.to_dict("records"):
        n_sess = int(np.clip(round(rng.normal(26, 9)), 8, 50))
        enrolled_n = int(rng.integers(3, min(6, len(course_records)) + 1))
        enrolled_indices = rng.choice(len(course_records), size=enrolled_n, replace=False)
        timestamps = make_student_timestamps(rng, start, n_days, n_sess)

        previous_medium: str | None = None
        previous_engagement: float | None = None
        previous_label = 0
        switch_count = 0
        same_medium_streak = 0
        prior_proxy_values: list[float] = []
        previous_medium_engagement_by_medium: dict[str, list[float]] = {m: [] for m in MEDIA}

        for timestamp in timestamps:
            session_counter += 1
            course = course_records[int(rng.choice(enrolled_indices))]
            difficulty = DIFFICULTY_IDX[course["content_difficulty"]]
            preference = stu["student_medium_preference"]

            # Medium choice depends on preference, context, and mild behavioural
            # adaptation. It is not assumed that every fatigued student switches.
            if previous_medium is None:
                medium = preference if rng.random() < 0.70 else str(rng.choice(MEDIA, p=MEDIA_BASE_PROB))
            else:
                stay_probability = float(np.clip(0.70 - 0.12 * previous_label, 0.45, 0.80))
                draw = rng.random()
                if draw < stay_probability:
                    medium = previous_medium
                elif draw < stay_probability + 0.18:
                    medium = preference
                else:
                    medium = str(rng.choice(MEDIA, p=MEDIA_BASE_PROB))

            if medium == previous_medium:
                same_medium_streak += 1
            else:
                same_medium_streak = 1

            # History features only use earlier sessions.
            prior_fatigue_rate = (
                float(np.mean(prior_proxy_values[-5:]))
                if prior_proxy_values else np.nan
            )
            prior_switch_count = switch_count
            previous_medium_engagement = (
                previous_engagement if previous_engagement is not None else np.nan
            )
            previous_medium_engagement_same_format = (
                float(np.mean(previous_medium_engagement_by_medium[medium]))
                if previous_medium_engagement_by_medium[medium] else np.nan
            )

            base_minutes = MEDIA_BASE_MIN[medium] * float(rng.lognormal(0, 0.30))
            base_minutes = min(base_minutes, course["estimated_learning_minutes"] * 1.2)
            relative_duration = base_minutes / max(float(stu["_baseline_min"]), 1.0)

            hour = timestamp.hour
            tod = time_of_day(hour)
            fatigue_history = PRIOR_PROXY_BASELINE if np.isnan(prior_fatigue_rate) else prior_fatigue_rate

            # Latent fatigue is used only to create a synthetic label and synthetic
            # behaviour. It is not exported as a model feature.
            z = -2.15
            z += 1.15 * float(stu["_susceptibility"])
            z += 0.60 * (difficulty - 0.5)
            z += {"night": 0.45, "evening": 0.12, "afternoon": 0.0, "morning": -0.22}[tod]
            z += 0.30 * (medium != preference)
            z += 0.10 * min(same_medium_streak, 6)
            z += 0.35 * np.clip(relative_duration - 1.0, -0.8, 1.5)
            z += 0.65 * (fatigue_history - PRIOR_PROXY_BASELINE)
            z += MEDIUM_FATIGUE_SHIFT[medium] + COURSE_TYPE_SHIFT[course["course_type"]]
            # Individual/context noise prevents deterministic, identical responses.
            z += float(rng.normal(0, 0.65))
            latent_fatigue_probability = float(sigmoid(z))
            fatigue_label = int(rng.random() < latent_fatigue_probability)

            duration_seconds = int(max(
                120,
                base_minutes * 60
                * (1 - 0.08 * latent_fatigue_probability)
                * rng.lognormal(0, 0.07),
            ))
            duration_minutes = duration_seconds / 60.0

            # Medium and student-specific behavioural variation.
            medium_active_base = {"video": 0.83, "text": 0.81, "audio": 0.82, "interactive": 0.86}[medium]
            active_ratio = float(np.clip(
                medium_active_base
                - 0.22 * latent_fatigue_probability
                + float(rng.normal(0, 0.10))
                + float(rng.normal(0, 0.035)),
                0.15, 1.0,
            ))
            active_seconds = float(duration_seconds * active_ratio)

            pause_count = int(rng.poisson(max(
                0.1, duration_minutes * (0.12 + 0.38 * latent_fatigue_probability)
                * PAUSE_FACTOR[medium]
            )))
            seek_count = int(rng.poisson(max(
                0.1, duration_minutes * (0.07 + 0.25 * latent_fatigue_probability)
                * SEEK_FACTOR[medium]
            )))
            speed_changes = (
                int(rng.poisson(0.25 + 0.9 * latent_fatigue_probability))
                if medium in ("video", "audio") else 0
            )

            total_units = int(course["content_unit_count"])
            completion_fraction = float(np.clip(
                0.88 - 0.34 * latent_fatigue_probability + rng.normal(0, 0.15),
                0.02, 1.0,
            ))
            completed_units = int(np.clip(round(completion_fraction * total_units), 0, total_units))
            completion_rate = completed_units / max(total_units, 1) * 100.0

            interaction_rate = INTERACTIONS_PER_MIN[medium]
            interaction_count = int(rng.poisson(max(
                0.5, duration_minutes * interaction_rate
                * (1 - 0.30 * latent_fatigue_probability)
                * float(rng.lognormal(0, 0.20))
            )))

            has_quiz = bool(rng.random() < (0.95 if medium == "interactive" else 0.82))
            if has_quiz:
                answered = int(rng.integers(6, 21) if medium == "interactive" else rng.integers(3, 16))
                probability_correct = float(np.clip(
                    float(stu["_ability"])
                    - 0.16 * latent_fatigue_probability
                    - 0.10 * difficulty
                    + rng.normal(0, 0.09),
                    0.05, 0.98,
                ))
                correct = int(rng.binomial(answered, probability_correct))
                quiz_accuracy = correct / answered * 100.0
                response_base = 7 + 10 * difficulty + (3 if course["subject_area"] == "mathematics" else 0)
                response_time = float(np.clip(
                    response_base * float(stu["_speed"])
                    * (1 + 0.45 * latent_fatigue_probability)
                    * rng.lognormal(0, 0.20),
                    1.0, 120.0,
                ))
            else:
                quiz_accuracy, response_time = np.nan, np.nan

            engagement = float(np.clip(
                0.40 * completion_rate / 100.0
                + 0.40 * active_ratio
                + 0.20 * min((interaction_count / max(duration_minutes, 0.1)) / interaction_rate, 1.0),
                0, 1,
            ))

            # Calculate an observable proxy from this session's behaviour. This
            # proxy, not the hidden label, is used for future history features.
            proxy = behaviour_fatigue_proxy(
                active_ratio=active_ratio,
                completion_rate=completion_rate,
                pause_count=pause_count,
                seek_count=seek_count,
                response_time_seconds=response_time if has_quiz else None,
                duration_minutes=duration_minutes,
            )

            # Synthetic recommendation: compare candidate formats using a simulated
            # utility function. The current format is penalized when its simulated
            # fatigue risk is high; personal suitability and task context vary.
            # This is a simulation target, not a real causal recommendation.
            candidate_scores: dict[str, float] = {}
            for candidate in MEDIA:
                score = float(stu[f"_suitability_{candidate}"])
                score += 0.35 if candidate == preference else 0.0
                score += {
                    "mathematics": {"video": 0.05, "text": 0.05, "audio": -0.05, "interactive": 0.20},
                    "science": {"video": 0.15, "text": 0.00, "audio": 0.00, "interactive": 0.15},
                    "english": {"video": 0.00, "text": 0.15, "audio": 0.15, "interactive": 0.05},
                    "computer_science": {"video": 0.00, "text": 0.05, "audio": -0.05, "interactive": 0.25},
                }[course["subject_area"]][candidate]
                score += {
                    "theory": {"video": 0.05, "text": 0.10, "audio": 0.00, "interactive": 0.00},
                    "practical": {"video": 0.05, "text": -0.05, "audio": -0.05, "interactive": 0.20},
                    "mixed": {"video": 0.05, "text": 0.05, "audio": 0.00, "interactive": 0.10},
                }[course["course_type"]][candidate]
                score += float(rng.normal(0, 0.12))
                candidate_scores[candidate] = score

            # When fatigued, avoid recommending the current medium if a plausible
            # alternative exists. Otherwise recommend the highest-scoring format.
            if fatigue_label == 1:
                candidate_scores[medium] -= 0.65
            recommended_medium = max(candidate_scores, key=candidate_scores.get)

            rows.append({
                "session_id": f"SES{session_counter:08d}",
                "student_id": stu["student_id"],
                "course_id": course["course_id"],
                "session_timestamp": timestamp,
                "current_medium": medium,
                "session_duration_seconds": duration_seconds,
                "active_time_seconds": active_seconds,
                "pause_count": pause_count,
                "seek_count": seek_count,
                "playback_speed_changes": speed_changes,
                "content_completion_rate": completion_rate,
                "interaction_count": interaction_count,
                "recent_quiz_accuracy": quiz_accuracy,
                "response_time_seconds": response_time,
                "previous_medium": previous_medium if previous_medium is not None else np.nan,
                "previous_session_engagement": previous_medium_engagement,
                "previous_same_medium_engagement": previous_medium_engagement_same_format,
                "local_time_of_day": tod,
                "previous_medium_switches": prior_switch_count,
                "previous_fatigue_rate": prior_fatigue_rate,
                "same_medium_streak": same_medium_streak,
                "behaviour_fatigue_proxy": proxy,
                "is_first_session": int(previous_medium is None),
                "quiz_available": int(has_quiz),
                "medium_fatigue_label": fatigue_label,
                "recommended_medium": recommended_medium,
            })

            # Update history after recording the current row.
            if previous_medium is not None and medium != previous_medium:
                switch_count += 1
            previous_medium = medium
            previous_label = fatigue_label
            previous_engagement = engagement
            previous_medium_engagement_by_medium[medium].append(engagement)
            prior_proxy_values.append(proxy)

    return pd.DataFrame(rows)


FINAL_COLUMNS = [
    "session_id", "student_id", "course_id",
    "student_medium_preference",
    "subject_area", "content_difficulty", "course_type",
    "estimated_learning_minutes", "content_unit_count",
    "session_timestamp", "current_medium", "previous_medium", "local_time_of_day",
    "session_duration_seconds", "active_time_seconds", "pause_count", "seek_count",
    "playback_speed_changes", "content_completion_rate", "interaction_count",
    "recent_quiz_accuracy", "response_time_seconds",
    "previous_session_engagement", "previous_same_medium_engagement",
    "previous_medium_switches", "previous_fatigue_rate", "same_medium_streak",
    "behaviour_fatigue_proxy", "is_first_session", "quiz_available",
    "medium_fatigue_label", "recommended_medium",
]


def build_training_table(
    students: pd.DataFrame, courses: pd.DataFrame, sessions: pd.DataFrame
) -> pd.DataFrame:
    student_columns = ["student_id", "student_medium_preference", "student_population"]
    df = sessions.merge(
        students[student_columns], on="student_id", how="left", validate="m:1"
    )
    df = df.merge(courses, on="course_id", how="left", validate="m:1")
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # Reject both exact duplicates and conflicting duplicates. Neither kind is
    # silently discarded; upstream data quality must be corrected explicitly.
    duplicate_rows = df[df.duplicated(subset="session_id", keep=False)]
    if not duplicate_rows.empty:
        conflicting_ids = []
        exact_ids = []
        for session_id, group in duplicate_rows.groupby("session_id", sort=False):
            if len(group.drop_duplicates()) > 1:
                conflicting_ids.append(session_id)
            else:
                exact_ids.append(session_id)
        if conflicting_ids:
            preview = conflicting_ids[:10]
            raise ValueError(f"Conflicting duplicate session_id records: {preview}")
        raise ValueError(f"Exact duplicate session_id records: {exact_ids[:10]}")
    df = df.copy()
    df = df.sort_values(["student_id", "session_timestamp"]).reset_index(drop=True)

    if df[["student_id", "course_id", "session_id", "session_timestamp"]].isna().any().any():
        raise ValueError("Learner, course, session IDs and timestamps are required.")
    numeric = df.select_dtypes(include=[np.number])
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError("Infinite numeric values found before preprocessing.")
    if (df["session_duration_seconds"] < 120).any() or (df["active_time_seconds"] < 0).any():
        raise ValueError("Session duration or active time is outside the supported range.")
    if (df["active_time_seconds"] > df["session_duration_seconds"]).any():
        raise ValueError("active_time_seconds exceeds session_duration_seconds.")
    if not df["content_completion_rate"].between(0, 100).all():
        raise ValueError("content_completion_rate must be between 0 and 100.")
    if not df["recent_quiz_accuracy"].dropna().between(0, 100).all():
        raise ValueError("recent_quiz_accuracy must be between 0 and 100.")
    if (df["response_time_seconds"].dropna() < 0).any():
        raise ValueError("response_time_seconds cannot be negative.")
    for column in ("previous_fatigue_rate", "behaviour_fatigue_proxy"):
        if not df[column].dropna().between(0, 1).all():
            raise ValueError(f"{column} must be between 0 and 1.")

    # Flags are made before imputation.
    df["is_first_session"] = df["previous_medium"].isna().astype(int)
    df["quiz_available"] = df["recent_quiz_accuracy"].notna().astype(int)

    df["previous_medium"] = df["previous_medium"].fillna("none")
    df["previous_fatigue_rate"] = df["previous_fatigue_rate"].fillna(PRIOR_PROXY_BASELINE)

    # First-session history is explicitly marked; neutral value is used for the
    # previous-session engagement fields when no previous session exists.
    for col in ["previous_session_engagement", "previous_same_medium_engagement"]:
        df[col] = df[col].fillna(0.5).clip(0, 1)

    # Fill quiz values only after preserving quiz_available.
    for col in ["recent_quiz_accuracy", "response_time_seconds"]:
        df[col] = df[col].fillna(df.groupby("current_medium")[col].transform("median"))
        df[col] = df[col].fillna(df[col].median())

    df["active_time_seconds"] = df["active_time_seconds"].round(1)
    for col in [
        "content_completion_rate", "recent_quiz_accuracy", "response_time_seconds",
        "previous_session_engagement", "previous_same_medium_engagement",
        "previous_fatigue_rate", "behaviour_fatigue_proxy",
    ]:
        df[col] = df[col].round(3)

    int_cols = [
        "session_duration_seconds", "pause_count", "seek_count",
        "playback_speed_changes", "interaction_count", "previous_medium_switches",
        "same_medium_streak", "estimated_learning_minutes", "content_unit_count",
        "is_first_session", "quiz_available", "medium_fatigue_label",
    ]
    df[int_cols] = df[int_cols].astype(int)
    return df[FINAL_COLUMNS + ["student_population"]]


def validate(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Generated dataset is empty.")
    if df.isna().any().any():
        missing = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Missing values remain after preprocessing: {missing}")
    if not df["session_id"].is_unique:
        raise ValueError("Duplicate session_id found.")
    if not set(df["medium_fatigue_label"].unique()).issubset({0, 1}):
        raise ValueError("medium_fatigue_label must be binary.")
    if not set(df["recommended_medium"].unique()).issubset(set(MEDIA)):
        raise ValueError("recommended_medium contains an unsupported medium.")
    if not (df["active_time_seconds"] <= df["session_duration_seconds"]).all():
        raise ValueError("active_time_seconds exceeds session_duration_seconds.")
    if not df["content_completion_rate"].between(0, 100).all():
        raise ValueError("content_completion_rate must be between 0 and 100.")
    if not df["recent_quiz_accuracy"].between(0, 100).all():
        raise ValueError("recent_quiz_accuracy must be between 0 and 100.")
    if not df["previous_fatigue_rate"].between(0, 1).all():
        raise ValueError("previous_fatigue_rate must be between 0 and 1.")
    if not df["behaviour_fatigue_proxy"].between(0, 1).all():
        raise ValueError("behaviour_fatigue_proxy must be between 0 and 1.")
    if (df["session_duration_seconds"] < 120).any():
        raise ValueError("Session duration must be at least 120 seconds.")
    if (df["pause_count"] < 0).any() or (df["seek_count"] < 0).any():
        raise ValueError("Pause and seek counts cannot be negative.")

    # Verify history order and that the history features are from earlier sessions.
    for _, group in df.groupby("student_id", sort=False):
        ordered = group["session_timestamp"]
        if not ordered.is_monotonic_increasing:
            raise ValueError("Sessions are not chronological within a student.")
        first_rows = group[group["is_first_session"] == 1]
        if len(first_rows) != 1:
            raise ValueError("Each student should have exactly one first session.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic dataset for the Contextual Medium Fatigue Compensator."
    )
    parser.add_argument("--students", type=int, default=1500, help="number of students")
    parser.add_argument("--courses", type=int, default=60, help="number of courses (minimum 6)")
    parser.add_argument("--days", type=int, default=180, help="length of simulated period")
    parser.add_argument("--start-date", type=str, default="2026-01-05", help="first possible date")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--save-component-tables", action="store_true",
        help="accepted for backwards compatibility; component tables are always saved",
    )
    args = parser.parse_args()
    validate_args(args)

    rng = np.random.default_rng(args.seed)

    print("[1/5] Generating student table ...")
    students = generate_students(rng, args.students)
    print("[2/5] Generating course table ...")
    courses = generate_courses(rng, args.courses)
    print("[3/5] Generating chronological session table ...")
    sessions = generate_sessions(rng, students, courses, args.days, args.start_date)
    print("[4/5] Joining, preprocessing, and validating ...")
    df = preprocess(build_training_table(students, courses, sessions))
    validate(df)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("[5/5] Saving dataset ...")
    df.to_csv(OUTPUT_FILE, index=False)

    # Always export the component tables as requested. Hidden simulation traits
    # are excluded from the public student CSV.
    public_students = students[[
        "student_id", "student_medium_preference", "student_population"
    ]]
    public_students.to_csv(STUDENT_OUTPUT_FILE, index=False)
    courses.to_csv(COURSE_OUTPUT_FILE, index=False)
    sessions.to_csv(SESSION_OUTPUT_FILE, index=False)

    positive_rate = float(df["medium_fatigue_label"].mean() * 100)
    print("\nDone.")
    print(f"  Main dataset : {OUTPUT_FILE}")
    print(f"  Rows x cols  : {df.shape[0]} x {df.shape[1]}")
    print(f"  Students     : {df['student_id'].nunique()}")
    print(f"  Courses      : {df['course_id'].nunique()}")
    print(f"  Fatigue label: {positive_rate:.1f}% positive / {100-positive_rate:.1f}% negative")
    print("\nFatigue-label rate by current medium:")
    print(df.groupby("current_medium")["medium_fatigue_label"].mean().round(3).to_string())
    print("\nRecommendation distribution:")
    print(df["recommended_medium"].value_counts(normalize=True).mul(100).round(1).astype(str).add("%").to_string())
    print("\nReminder: all labels and recommendations are synthetic simulation targets.")


if __name__ == "__main__":
    main()
