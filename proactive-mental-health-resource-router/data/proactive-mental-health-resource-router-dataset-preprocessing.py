"""Preprocessing for the Proactive Mental Health Resource Router.

What this script does (and does not do)
---------------------------------------
* Reads data/mental_health2425v8in.csv (the provisional PRIMARY dataset).
* Validates columns, checks the data against its own composite scores and against the codebook.
* Keeps ONLY the columns that map to the router's input questions (no race, sex, state, birth
  year, diagnosis history, suicide-related items, or composite severity scores).
* Saves the cleaned file plus a text report.
* Does NOT create resource-category labels. No column in any dataset is such a label.
* ALSO creates the two resource JSON files in data/ if they are missing (see write_resource_files).
* Does NOT merge datasets. With --profile-all it only PROFILES the two other datasets.

Run:  uv run python data/preprocess.py            (primary dataset only)
      uv run python data/preprocess.py --profile-all
      uv run python data/preprocess.py --resource-files-only      (only create the catalogue + rules JSON files)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent      # this script lives inside data/
ROOT = DATA.parent
PREFIX = "Proactive-Mental-Health-Resource-Router-"
DEFAULT_INPUT = DATA / "mental_health2425v8in.csv"
DEFAULT_OUTPUT = DATA / f"{PREFIX}cleaned-dataset.csv"
DEFAULT_REPORT = DATA / f"{PREFIX}preprocessing-report.txt"

EXPECTED_ROWS, EXPECTED_COLS = 579, 118
PHQ_TEXT_TO_NUM = {"Not at all": 0, "Several days": 1, "More than half of the days": 2, "Nearly every day": 3}
ACHA_TEXT_TO_ORDINAL = {"Never": 0, "1-2 times": 1, "3-4 times": 2, "5-6 times": 3,
                        "7-8 times": 4, "9-10 times": 5, "11 or more times": 6}

# (text column, numeric column or None, meaning from codebook.docx, router input it supports)
SELECTED = [
    ("phq9_3", "phq9_3NUM", "Trouble falling or staying asleep, or sleeping too much (last 2 weeks)", "sleep_difficulty"),
    ("gad7_2", "gad7_2NUM", "Not being able to stop or control worrying (last 2 weeks)", "worry_control"),
    ("gad7_4", "gad7_4NUM", "Trouble relaxing (last 2 weeks)", "difficulty_relaxing"),
    ("acha_12months_times_2", None, "Felt overwhelmed by all you had to do (times in last 12 months)", "academic_overwhelm (different scale)"),
]
# Columns deliberately NOT used, with the reason (printed in the report).
EXCLUDED_NOTES = {
    "year_1, state_1, sex, race_*, international, fulltime": "demographic or sensitive; not needed to route resources "
                                                              "(and codebook counts for 'fulltime' are swapped).",
    "phq9_9, phq9_9NUM, acha_12months_times_6/7": "self-harm / suicide items: need a separate, professionally reviewed "
                                                  "safeguarding workflow, not a resource router.",
    "phq9_COMP, phq9_severity, gad7_COMP, gad7_severity": "severity bands would invite clinical thresholds.",
    "acha_depression, acha_services_*, acha_12months_any_*": "diagnosis / treatment history; sensitive and "
                                                            "skip-logic is inconsistent.",
}
# Counts transcribed from codebook.docx, to detect documentation errors.
CODEBOOK_COUNTS = {
    "fulltime": {"No": 520, "Yes": 59},
    "acha_depression": {"No": 379, "Yes": 201},
    "acha_services_1": {"No": 62, "Yes": 336, "NA": 181},
    "acha_services_2": {"No": 83, "Yes": 311, "NA": 185},
    "acha_services_3": {"No": 273, "Yes": 123, "NA": 183},
}



# ---------------------------------------------------------------------------------------------
# Resource files (catalogue + rules). These are NOT survey data and are never built from survey rows.
# The text below is only a starting copy so the two JSON files can be created on a fresh machine.
# After they exist in data/, the JSON FILES are the source of truth: edit them there, not here.
# Existing files are never overwritten unless --overwrite-resource-files is given (a .bak copy is kept).
# ---------------------------------------------------------------------------------------------
RESOURCE_CATALOGUE_JSON = r'''{
  "schema_version": "1.0",
  "catalogue_note": "Every URL below appeared as a result source in a web search on 2026-10-28 with matching page content. None has been click-tested from a browser yet. A human reviewer must re-check every URL and its availability before real use. Add new resources only after verifying them.",
  "resources": [
    {
      "resource_id": "RES-001",
      "name": "How to fall asleep faster and sleep better (NHS Every Mind Matters)",
      "category": "sleep_support",
      "also_categories": [],
      "description": "Practical sleep-hygiene tips: keep a regular sleep routine, build a calm bedtime routine, limit screen light before bed, think about food, drink and nicotine, make the bedroom comfortable, avoid forcing sleep, and get active during the day.",
      "intended_use": "Self-help education about sleep habits for adults who have trouble falling or staying asleep.",
      "keywords": ["sleep", "insomnia", "bedtime", "routine", "tired", "night", "rest"],
      "url": "https://www.nhs.uk/every-mind-matters/mental-wellbeing-tips/how-to-fall-asleep-faster-and-sleep-better/",
      "source_organisation": "NHS (England), Every Mind Matters",
      "origin_region": "uk",
      "eligible_regions": ["any"],
      "availability_notes": "Free public web page. Written for a UK audience; any mention of NHS services applies to the UK only.",
      "verified_on": "2026-10-28",
      "verification_method": "web search result with page content"
    },
    {
      "resource_id": "RES-002",
      "name": "Every Mind Matters: mental wellbeing tips and Mind Plan (NHS)",
      "category": "general_wellbeing",
      "also_categories": ["stress_management", "sleep_support"],
      "description": "NHS hub with simple, practical ways to ease anxiety, manage stress, lift mood and sleep better, including a 5-question quiz that creates a personalised action plan.",
      "intended_use": "General self-help starting point when the specific need is unclear or broad.",
      "keywords": ["wellbeing", "mood", "anxiety", "stress", "sleep", "self-help", "action plan"],
      "url": "https://www.nhs.uk/every-mind-matters",
      "source_organisation": "NHS (England), Every Mind Matters",
      "origin_region": "uk",
      "eligible_regions": ["any"],
      "availability_notes": "Free public website. UK-oriented; the urgent-support section refers to UK services.",
      "verified_on": "2026-10-28",
      "verification_method": "web search result with page content"
    },
    {
      "resource_id": "RES-003",
      "name": "I'm So Stressed Out! Fact Sheet (NIMH)",
      "category": "stress_management",
      "also_categories": [],
      "description": "Fact sheet for teens and young adults explaining the difference between stress and anxiety, ways to cope when feeling overwhelmed, and how to recognise when more help may be needed.",
      "intended_use": "Short educational reading on coping with stress, including stress about school.",
      "keywords": ["stress", "anxiety", "overwhelmed", "cope", "coping", "worry", "relax"],
      "url": "https://www.nimh.nih.gov/health/publications/so-stressed-out-fact-sheet",
      "source_organisation": "National Institute of Mental Health (NIMH), US",
      "origin_region": "us",
      "eligible_regions": ["any"],
      "availability_notes": "Free public web page. US government source; general information only.",
      "verified_on": "2026-10-28",
      "verification_method": "web search result with page content"
    },
    {
      "resource_id": "RES-004",
      "name": "Doing What Matters in Times of Stress: An Illustrated Guide (WHO)",
      "category": "stress_management",
      "also_categories": ["general_wellbeing"],
      "description": "A WHO illustrated self-help guide of practical stress-management skills (for example grounding, unhooking, acting on your values, making room, engaging and being kind). A few minutes a day are enough, and audio exercises are available.",
      "intended_use": "Self-guided stress-management and relaxation practice for anyone experiencing stress.",
      "keywords": ["stress", "coping", "relaxation", "grounding", "audio exercises", "self-help", "worry"],
      "url": "https://www.who.int/publications/i/item/9789240003927",
      "source_organisation": "World Health Organization (WHO)",
      "origin_region": "global",
      "eligible_regions": ["any"],
      "availability_notes": "Free public publication. Not a substitute for professional care.",
      "verified_on": "2026-10-28",
      "verification_method": "web search result with page content"
    },
    {
      "resource_id": "RES-005",
      "name": "Help for Mental Illnesses: finding a provider or treatment (NIMH)",
      "category": "professional_support",
      "also_categories": [],
      "description": "Explains ways to find a health care provider or treatment: asking a primary care provider for a referral, checking an insurer's provider database, and searching your school's website for mental health resources.",
      "intended_use": "Information on how to reach a professional (counsellor, therapist, doctor) for a student who wants professional support.",
      "keywords": ["counselling", "therapy", "therapist", "professional", "provider", "referral", "doctor", "appointment"],
      "url": "https://www.nimh.nih.gov/health/find-help",
      "source_organisation": "National Institute of Mental Health (NIMH), US",
      "origin_region": "us",
      "eligible_regions": ["any"],
      "availability_notes": "US-oriented (health insurance, US federal resources). The general advice to ask a primary care provider or your school applies more widely.",
      "verified_on": "2026-10-28",
      "verification_method": "web search result with page content"
    },
    {
      "resource_id": "RES-006",
      "name": "Tele-MANAS: national tele mental health helpline (India)",
      "category": "professional_support",
      "also_categories": [],
      "description": "A free, 24x7 tele mental health counselling service of the Government of India's Ministry of Health and Family Welfare. Dial the toll-free number 14416 or 1800-89-14416.",
      "intended_use": "Counselling and emotional support by phone, with referral for further care, for people in India.",
      "keywords": ["counselling", "helpline", "telephone", "support", "professional", "India", "free"],
      "url": "https://dghs.mohfw.gov.in/national-mental-health-programme.php",
      "source_organisation": "Ministry of Health and Family Welfare, Government of India (DGHS)",
      "origin_region": "in",
      "eligible_regions": ["in"],
      "availability_notes": "For people in India only. The number was confirmed on the DGHS page; language options vary by state.",
      "verified_on": "2026-10-28",
      "verification_method": "web search result with page content"
    },
    {
      "resource_id": "RES-007",
      "name": "Time management (University of Sydney study skills)",
      "category": "academic_support",
      "also_categories": [],
      "description": "Study-skills guidance on building a flexible plan with daily, weekly and long-term planning, reminders, to-do lists, focusing on one task at a time, and what to do if the timetable is too full.",
      "intended_use": "Planning study time and managing a heavy academic workload.",
      "keywords": ["time management", "study", "planner", "deadlines", "workload", "organise", "schedule", "assignments"],
      "url": "https://www.sydney.edu.au/students/study-skills/time-management.html",
      "source_organisation": "The University of Sydney (Learning Hub)",
      "origin_region": "au",
      "eligible_regions": ["any"],
      "availability_notes": "Public web guidance. Any in-person support applies only to University of Sydney students.",
      "verified_on": "2026-10-28",
      "verification_method": "web search result with page content"
    },
    {
      "resource_id": "RES-008",
      "name": "Time management (Deakin University)",
      "category": "academic_support",
      "also_categories": [],
      "description": "Advice on planning a study routine with trimester and weekly planners, an assessment planner and a study workload planner, balancing study with work, social and family commitments and time to relax.",
      "intended_use": "Organising assessments and weekly study time to manage workload.",
      "keywords": ["time management", "planner", "assessment", "workload", "routine", "study", "balance"],
      "url": "https://www.deakin.edu.au/students/new-students/week-1/time-management",
      "source_organisation": "Deakin University",
      "origin_region": "au",
      "eligible_regions": ["any"],
      "availability_notes": "Public web guidance. Templates reference Deakin's own calendar and trimesters.",
      "verified_on": "2026-10-28",
      "verification_method": "web search result with page content"
    },
    {
      "resource_id": "RES-009",
      "name": "Study planning (James Cook University Learning Centre)",
      "category": "academic_support",
      "also_categories": [],
      "description": "Planning guidance with assessment planner templates, semester templates and weekly planners, and advice to block out time for study.",
      "intended_use": "Breaking a large study load into assessments, semester and weekly plans.",
      "keywords": ["study planning", "weekly planner", "assessment planner", "semester", "time management", "workload"],
      "url": "https://www.jcu.edu.au/students/learning-centre/resources/preparing-for-your-studies",
      "source_organisation": "James Cook University (Learning Centre)",
      "origin_region": "au",
      "eligible_regions": ["any"],
      "availability_notes": "Public web guidance. Templates are made for JCU students but can be used as examples.",
      "verified_on": "2026-10-28",
      "verification_method": "web search result with page content"
    },
    {
      "resource_id": "RES-010",
      "name": "Time Management (Jefferson Center for Academic Success)",
      "category": "academic_support",
      "also_categories": [],
      "description": "Explains that good time management supports study efficiency and can reduce stress; describes making your week visual with a weekly planner, finding blocks of study time, and planning what to do in each study session.",
      "intended_use": "Planning study sessions and using a weekly planner to stay on top of coursework.",
      "keywords": ["time management", "weekly planner", "study sessions", "reduce stress", "academic success", "coursework"],
      "url": "https://www.jefferson.edu/life-at-jefferson/student-resources-services/academics-career-success/academic-success-center/time-management.html",
      "source_organisation": "Thomas Jefferson University (Center for Academic Success), US",
      "origin_region": "us",
      "eligible_regions": ["any"],
      "availability_notes": "Public web guidance. Appointment booking is for Jefferson students only.",
      "verified_on": "2026-10-28",
      "verification_method": "web search result with page content"
    },
    {
      "resource_id": "RES-011",
      "name": "Find A Helpline: free helplines by country and topic",
      "category": "professional_support",
      "also_categories": [],
      "description": "A directory of free helplines (crisis lines and emotional-support services) in many countries. Choose your country and a topic such as stress; many helplines offer phone, text or web chat.",
      "intended_use": "Finding a trained person to talk to by phone, text or chat in your own country.",
      "keywords": ["helpline", "hotline", "talk to someone", "counsellor", "support", "directory", "stress", "chat"],
      "url": "https://findahelpline.com/",
      "source_organisation": "ThroughLine (Find A Helpline)",
      "origin_region": "global",
      "eligible_regions": ["any"],
      "availability_notes": "Free public directory run by ThroughLine; helpline hours and services are set by each helpline.",
      "verified_on": "2026-10-28",
      "verification_method": "web search result with page content"
    }
  ]
}
'''

MATCHING_RULES_JSON = r'''{
  "rules_version": "0.1.0-provisional",
  "status_note": "PROVISIONAL. These rules are NOT clinically validated, not learned from data, and not diagnostic. Qualified student-wellbeing or counselling staff must review them before real use.",
  "categories": {
    "academic_support":    {"label": "Academic support",    "query_text": "study planning time management workload deadlines assignments organise schedule"},
    "sleep_support":       {"label": "Sleep support",       "query_text": "sleep routine bedtime tired rest sleep hygiene"},
    "stress_management":   {"label": "Stress management",   "query_text": "stress relaxation coping worry anxiety calm self-help"},
    "professional_support":{"label": "Professional support","query_text": "counselling therapy professional helpline talk to someone appointment"},
    "general_wellbeing":   {"label": "General wellbeing",   "query_text": "wellbeing self-help mood healthy habits"}
  },
  "needs": {
    "academic_workload":    {"category": "academic_support",     "label": "academic workload"},
    "sleep_difficulties":   {"category": "sleep_support",        "label": "sleep difficulties"},
    "stress_management":    {"category": "stress_management",    "label": "stress management"},
    "professional_support": {"category": "professional_support", "label": "professional support"},
    "general_wellbeing":    {"category": "general_wellbeing",    "label": "general wellbeing"}
  },
  "rules": [
    {"id": "RULE-NEED-ACADEMIC", "type": "need", "need": "academic_workload", "category": "academic_support", "weight": 1.0,
     "reason": "You chose academic workload as a need."},
    {"id": "RULE-NEED-SLEEP", "type": "need", "need": "sleep_difficulties", "category": "sleep_support", "weight": 1.0,
     "reason": "You chose sleep difficulties as a need."},
    {"id": "RULE-NEED-STRESS", "type": "need", "need": "stress_management", "category": "stress_management", "weight": 1.0,
     "reason": "You chose stress management as a need."},
    {"id": "RULE-NEED-PROF", "type": "need", "need": "professional_support", "category": "professional_support", "weight": 1.0,
     "reason": "You chose professional support as a need."},
    {"id": "RULE-NEED-GENERAL", "type": "need", "need": "general_wellbeing", "category": "general_wellbeing", "weight": 1.0,
     "reason": "You chose general wellbeing as a need."},

    {"id": "RULE-FLAG-PROF", "type": "flag", "field": "wants_professional_support", "category": "professional_support", "weight": 1.0,
     "reason": "You said you would like information about professional support."},

    {"id": "RULE-FREQ-SLEEP", "type": "frequency", "field": "sleep_difficulty", "min_level": "more_than_half_the_days",
     "category": "sleep_support", "weight": 0.7, "source_item": "phq9_3 (trouble falling/staying asleep, or sleeping too much)",
     "reason": "You reported trouble with sleep on more than half of days."},
    {"id": "RULE-FREQ-ACADEMIC", "type": "frequency", "field": "academic_overwhelm", "min_level": "more_than_half_the_days",
     "category": "academic_support", "weight": 0.7, "source_item": "adapted from acha_12months_times_2 (felt overwhelmed by all you had to do)",
     "reason": "You reported feeling overwhelmed by academic work on more than half of days."},
    {"id": "RULE-FREQ-RELAX", "type": "frequency", "field": "difficulty_relaxing", "min_level": "more_than_half_the_days",
     "category": "stress_management", "weight": 0.7, "source_item": "gad7_4 (trouble relaxing)",
     "reason": "You reported difficulty relaxing on more than half of days."},
    {"id": "RULE-FREQ-WORRY", "type": "frequency", "field": "worry_control", "min_level": "more_than_half_the_days",
     "category": "stress_management", "weight": 0.7, "source_item": "gad7_2 (not being able to stop or control worrying)",
     "reason": "You reported difficulty controlling worry on more than half of days."}
  ],
  "combination": {
    "w_rule": 0.7,
    "w_text": 0.3,
    "region_match_bonus": 0.05,
    "text_only_min_similarity": 0.20,
    "max_resources": 5,
    "max_per_category": 2,
    "fallback_category": "general_wellbeing",
    "fallback_max_resources": 2,
    "weights_note": "Hand-set starting values. They have not been tuned or evaluated."
  },
  "safety_notice": {
    "text": "If you are in immediate danger, or thinking about harming yourself, contact your local emergency number or a crisis helpline right away. This tool is not a crisis service.",
    "directory_name": "Find A Helpline",
    "directory_url": "https://findahelpline.com/"
  }
}
'''

RESOURCE_FILES = {
    DATA / f"{PREFIX}resource-catalogue.json": RESOURCE_CATALOGUE_JSON,
    DATA / f"{PREFIX}matching-rules.json": MATCHING_RULES_JSON,
}


def write_resource_files(rep: "Report", overwrite: bool = False) -> None:
    """Create the catalogue and rules JSON files if they are missing."""
    rep.add("=== Resource files (catalogue + matching rules) ===")
    for path, text in RESOURCE_FILES.items():
        json.loads(text)  # make sure the embedded text is valid JSON before writing anything
        if path.exists() and not overwrite:
            rep.add(f"  kept existing (not overwritten): {path.name}")
            continue
        if path.exists():
            backup = path.with_name(path.name + ".bak")
            shutil.copy2(path, backup)
            rep.add(f"  backup saved: {backup.name}")
        path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
        rep.add(f"  written: {path.name}")
    rep.add("  Next step: python model/Proactive-Mental-Health-Resource-Router-recommender.py")


class Report:
    """Print to the screen and keep lines for the report file."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def save(self, path: Path) -> None:
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def fail(message: str) -> None:
    sys.exit(f"ERROR: {message}")


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        fail(f"Input file not found: {path}")
    try:
        return pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 - give a friendly message
        fail(f"Could not read {path.name}: {exc}")


def profile(df: pd.DataFrame, name: str, rep: Report) -> None:
    rep.add(f"--- Profile: {name} ---")
    rep.add(f"Rows x columns: {df.shape[0]} x {df.shape[1]}")
    rep.add(f"Duplicate rows: {int(df.duplicated().sum())}")
    miss = df.isna().sum()
    miss = miss[miss > 0]
    rep.add(f"Columns with missing values: {len(miss)} (total missing cells: {int(miss.sum())})")
    for col, n in miss.items():
        rep.add(f"    {col}: {int(n)}")
    kinds = df.dtypes.astype(str).value_counts().to_dict()
    rep.add(f"Column types: {kinds}")


def check_codebook(df: pd.DataFrame, rep: Report) -> None:
    rep.add("--- Codebook vs actual data (differences are documentation problems) ---")
    for col, expected in CODEBOOK_COUNTS.items():
        actual = df[col].value_counts(dropna=False).to_dict()
        actual = {("NA" if pd.isna(k) else k): int(v) for k, v in actual.items()}
        if actual != expected:
            rep.add(f"  MISMATCH {col}: codebook {expected} | data {actual}")
        else:
            rep.add(f"  ok       {col}")


def build_clean(df: pd.DataFrame, rep: Report) -> pd.DataFrame:
    required = {c for t, n, _, _ in SELECTED for c in (t, n) if c} | {"phq9_COMP"} | {f"phq9_{i}NUM" for i in (1, 2, 4, 5, 7, 8, 9)}
    required |= {"phq9_6 NUM"}
    missing = sorted(required - set(df.columns))
    if missing:
        fail(f"Expected columns are missing from the input: {missing}")

    # Evidence for the real numeric coding (guidebook says 1-4, but data are 0-3):
    phq_cols = [f"phq9_{i}NUM" if i != 6 else "phq9_6 NUM" for i in range(1, 10)]
    rep.add("--- Coding check ---")
    rep.add(f"PHQ-9 item values found: {sorted(int(v) for v in df[phq_cols].stack().unique())}  "
            f"(guidebook text says 1-4; codebook table says 0-3)")
    rep.add(f"Sum of the 9 PHQ-9 numeric items equals phq9_COMP in {(df[phq_cols].sum(axis=1) == df['phq9_COMP']).mean():.0%} "
            "of rows -> the data really use 0-3 coding.")

    out = pd.DataFrame({"respondent_row_id": range(1, len(df) + 1)})  # derived: row position in source file
    for text_col, num_col, meaning, _ in SELECTED:
        if num_col:
            expected_num = df[text_col].map(PHQ_TEXT_TO_NUM)
            unknown = df[text_col].dropna().loc[expected_num.isna() & df[text_col].notna()].unique()
            if len(unknown):
                fail(f"{text_col} has unexpected response labels: {list(unknown)}")
            if not (expected_num.astype("Int64") == df[num_col].astype("Int64")).all():
                fail(f"{text_col} text labels disagree with {num_col}.")
            out[text_col] = df[text_col]
            out[num_col] = df[num_col].astype("Int64")  # nullable: missing would stay <NA>, never 0
        else:
            ordinal = df[text_col].map(ACHA_TEXT_TO_ORDINAL)
            unknown = df[text_col].dropna().loc[ordinal.isna() & df[text_col].notna()].unique()
            if len(unknown):
                fail(f"{text_col} has unexpected response labels: {list(unknown)}")
            out[text_col] = df[text_col]
            out[f"{text_col}_ordinal"] = ordinal.astype("Int64")  # DERIVED 0-6 order
    return out


def coverage(out: pd.DataFrame, rep: Report) -> None:
    """How many respondents WOULD trigger each frequency rule. This is coverage, not accuracy."""
    rep.add("--- Rule coverage on the primary dataset (descriptive only; NOT validation, NOT labels) ---")
    n = len(out)
    for col, rule in (("phq9_3NUM", "RULE-FREQ-SLEEP"), ("gad7_4NUM", "RULE-FREQ-RELAX"), ("gad7_2NUM", "RULE-FREQ-WORRY")):
        hit = int((out[col] >= 2).sum())
        rep.add(f"  {rule}: response 'more than half the days' or higher in {hit}/{n} rows ({hit / n:.1%})")
    hit = int((out["acha_12months_times_2_ordinal"] == 6).sum())
    rep.add(f"  RULE-FREQ-ACADEMIC: the ACHA item uses a different scale; '11 or more times' in {hit}/{n} ({hit / n:.1%}). "
            "The router's 4-level question is only an adaptation of it.")
    rep.add("  Reading: these rules would fire for a large share of this sample, so they are broad, not selective.")


def profile_other(rep: Report) -> None:
    rep.add("=== Secondary datasets (profiled only, never merged) ===")
    path = DATA / "StressLevelDataset.csv"
    if path.is_file():
        df = read_csv(path)
        profile(df, path.name, rep)
        rep.add(f"stress_level classes: {df['stress_level'].value_counts().sort_index().to_dict()} (near-perfectly balanced; "
                "origin unverified, appears curated or synthetic)")
        rep.add("No codebook was provided, so scale meanings and directions (e.g. sleep_quality 0-5) are undocumented. "
                "Source: Kaggle 'Student Stress Factors'; population not confirmed by a primary source.")
    path = DATA / "Data_cleaned.csv"
    if path.is_file():
        df = read_csv(path)
        profile(df, path.name, rep)
        rep.add("'Q Number' is a row identifier and would be excluded. Matches the Mendeley Data survey 'Academic Stress, "
                "Sleep Quality, and Lifestyle Factors Among University Students' (DOI 10.17632/srd3wmjd4r), Bangladesh "
                "undergraduates (n=300), NOT US students. No codebook was provided.")
    names = [c.lower() for p in ("StressLevelDataset.csv", "Data_cleaned.csv", "mental_health2425v8in.csv")
             for c in read_csv(DATA / p).columns]
    hits = [c for c in names if any(k in c for k in ("resource", "referral", "category"))]
    rep.add(f"Columns whose NAME suggests a resource-category label: {hits if hits else 'NONE in any dataset'} "
            "(name-based scan; column meanings were also reviewed by hand)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--profile-all", action="store_true", help="also profile the two other datasets")
    parser.add_argument("--resource-files-only", action="store_true",
                        help="only create the resource catalogue + matching rules JSON files, then stop")
    parser.add_argument("--overwrite-resource-files", action="store_true",
                        help="replace existing resource JSON files with the built-in copy (keeps a .bak backup)")
    args = parser.parse_args()

    rep = Report()
    write_resource_files(rep, overwrite=args.overwrite_resource_files)
    if args.resource_files_only:
        return
    rep.add()
    rep.add(f"=== Preprocessing: {args.input.name} ===")
    df = read_csv(args.input)
    profile(df, args.input.name, rep)
    if df.shape != (EXPECTED_ROWS, EXPECTED_COLS):
        rep.add(f"WARNING: expected {EXPECTED_ROWS} x {EXPECTED_COLS}, found {df.shape[0]} x {df.shape[1]}.")
    rep.add("Source: Braghieri, Levy & Makarin (2022), 'Data and Code for: Social Media and Mental Health', ICPSR/OPEN, "
            "doi 10.3886/E175582V1. Population: US college students (stated in the guidebook).")
    check_codebook(df, rep)
    out = build_clean(df, rep)

    rep.add("--- Selected columns and what they mean ---")
    for t, n, meaning, use in SELECTED:
        rep.add(f"  {t}{' / ' + n if n else ''}: {meaning}  -> {use}")
    rep.add("--- Deliberately excluded ---")
    for cols, why in EXCLUDED_NOTES.items():
        rep.add(f"  {cols}: {why}")
    rep.add("--- Distributions of kept columns ---")
    for t, _, _, _ in SELECTED:
        rep.add(f"  {t}: {out[t].value_counts(dropna=False).to_dict()}")
    rep.add(f"Missing values in kept columns: {int(out.isna().sum().sum())} (none replaced; missing would stay <NA>, not 0)")

    coverage(out, rep)
    other_issue = int(df["acha_12months_any_comp"].max())
    rep.add("--- Remaining data-quality issues (not fixed, only flagged) ---")
    rep.add("  * Guidebook says 1-4 coding; data use 0-3 (confirmed via composite scores).")
    rep.add("  * codebook.docx: PHQ-9 item 7 lists code 4 and item 8 lists codes 1,2,2,3 (typos).")
    rep.add("  * Codebook counts for fulltime and acha_services_1/2 are swapped (see MISMATCH lines).")
    rep.add(f"  * acha_12months_any_comp has an extreme value ({other_issue} of 29 conditions in one row); kept, flagged, unused.")
    rep.add("  * The sleep item also covers 'sleeping too much', so it is not a pure insomnia measure.")
    rep.add("  * Survey measures symptoms, not resource needs; no resource labels exist.")

    if args.profile_all:
        profile_other(rep)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    rep.add(f"Saved cleaned dataset: {args.output.relative_to(ROOT) if args.output.is_relative_to(ROOT) else args.output} "
            f"({out.shape[0]} rows x {out.shape[1]} columns)")
    rep.save(args.report)
    print(f"Saved report: {args.report}")


if __name__ == "__main__":
    main()
