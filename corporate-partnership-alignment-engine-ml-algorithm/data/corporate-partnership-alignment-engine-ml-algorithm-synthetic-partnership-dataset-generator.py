
from pathlib import Path
import csv
import random
import re

# ============================================================
# Corporate Partnership Alignment Engine
# Uses cleaned O*NET and HERD datasets as input.
# Synthetic profiles and outcomes are explicitly labelled.
# ============================================================

SEED = 42
COMPANY_COUNT = 120
UNIVERSITY_COUNT = 60
HISTORY_COUNT = 250

random.seed(SEED)
DATA_DIR = Path(__file__).resolve().parent

COMPANY_INPUT = (
    DATA_DIR
    / "corporate-partnership-alignment-engine-ml-algorithm-company-dataset.csv"
)
UNIVERSITY_INPUT = (
    DATA_DIR
    / "corporate-partnership-alignment-engine-ml-algorithm-university-dataset.csv"
)

COMPANY_OUTPUT = (
    "corporate-partnership-alignment-engine-ml-algorithm-synthetic-company-dataset.csv"
)
UNIVERSITY_OUTPUT = (
    "corporate-partnership-alignment-engine-ml-algorithm-synthetic-university-dataset.csv"
)
HISTORY_OUTPUT = (
    "corporate-partnership-alignment-engine-ml-algorithm-synthetic-partnership-history.csv"
)

INDUSTRIES = [
    "Technology",
    "Healthcare and Biotechnology",
    "Manufacturing",
    "Finance",
    "Energy and Environment",
    "Research and Analytics",
]

COLLABORATION_TYPES = [
    "Sponsored research",
    "Graduate recruitment",
    "Corporate training",
    "Applied research project",
    "Internship program",
]

# Used only to create illustrative research topics from skill terms.
# These are generated tags, not verified institutional research areas.
RESEARCH_KEYWORDS = {
    "Artificial Intelligence": [
        "machine learning", "artificial intelligence",
        "computer vision", "natural language processing",
        "data mining", "neural networks",
    ],
    "Cybersecurity": [
        "cybersecurity", "information security",
        "network security", "risk assessment",
    ],
    "Data and Analytics": [
        "data analysis", "statistics", "data science",
        "database", "programming", "mathematics",
    ],
    "Engineering and Automation": [
        "engineering", "robotics", "automation",
        "mechanical", "electrical", "quality control",
    ],
    "Health and Biology": [
        "health", "medical", "biology", "biotechnology",
        "bioinformatics", "clinical",
    ],
    "Environment and Energy": [
        "environment", "energy", "climate",
        "sustainability", "geospatial",
    ],
    "Business and Finance": [
        "finance", "business", "accounting",
        "management", "economics", "risk",
    ],
}


def read_csv(path):
    """Read a CSV while preserving text fields such as IDs and ZIP codes."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file was not found:\n{path}\n"
            "Place this script beside both cleaned CSV files."
        )

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(filename, rows):
    """Write records to a new CSV without changing input files."""
    path = DATA_DIR / filename

    if not rows:
        raise ValueError(f"No records generated for {filename}")

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path.name} ({len(rows)} records)")


def clean_text(value):
    return str(value or "").strip()


def split_semicolon(value):
    return [
        item.strip()
        for item in clean_text(value).split(";")
        if item.strip()
    ]


def unique_case_insensitive(values):
    result = []
    seen = set()

    for value in values:
        value = clean_text(value)
        key = value.casefold()

        if value and key not in seen:
            seen.add(key)
            result.append(value)

    return result


def choose_items(items, minimum=1, maximum=4):
    items = unique_case_insensitive(items)

    if not items:
        return []

    upper = min(maximum, len(items))
    lower = min(minimum, upper)
    count = random.randint(lower, upper)

    return random.sample(items, count)


def join_items(items):
    return "; ".join(items)


def required_column(rows, column, filename):
    if not rows:
        raise ValueError(f"{filename} contains no data rows.")

    if column not in rows[0]:
        raise ValueError(
            f"Required column '{column}' is missing from {filename}. "
            f"Available columns: {', '.join(rows[0].keys())}"
        )


def load_onet_reference():
    """
    Load cleaned O*NET occupation-skill records.
    The source is a skill/occupation reference, not company records.
    """
    rows = read_csv(COMPANY_INPUT)

    required_column(rows, "skill_name", COMPANY_INPUT.name)
    required_column(rows, "occupation_title", COMPANY_INPUT.name)

    valid_rows = []
    for row in rows:
        skill = clean_text(row.get("skill_name"))
        occupation = clean_text(row.get("occupation_title"))

        if skill and occupation:
            valid_rows.append(row)

    if not valid_rows:
        raise ValueError(
            "No usable occupation-skill rows were found in the O*NET file."
        )

    skills = unique_case_insensitive(
        [row["skill_name"] for row in valid_rows]
    )
    occupations = unique_case_insensitive(
        [row["occupation_title"] for row in valid_rows]
    )

    # Map each occupation to skills recorded for that occupation.
    occupation_skills = {}

    for row in valid_rows:
        occupation = clean_text(row.get("occupation_title"))
        skill = clean_text(row.get("skill_name"))

        occupation_skills.setdefault(occupation, []).append(skill)

    for occupation in occupation_skills:
        occupation_skills[occupation] = unique_case_insensitive(
            occupation_skills[occupation]
        )

    print(
        f"Loaded O*NET reference: {len(valid_rows)} rows, "
        f"{len(occupations)} occupation titles, {len(skills)} skill names."
    )

    return skills, occupations, occupation_skills


def load_herd_institutions():
    """
    Use cleaned HERD records for institution identity and location.

    HERD has multiple survey/question records per institution.
    This function selects one metadata record per institution ID.
    It does not interpret survey 'data' values as skills or expertise.
    """
    rows = read_csv(UNIVERSITY_INPUT)

    for column in ("inst_id", "inst_name_long"):
        required_column(rows, column, UNIVERSITY_INPUT.name)

    institutions = {}
    fallback_index = 0

    for row in rows:
        inst_id = clean_text(row.get("inst_id"))
        inst_name = clean_text(row.get("inst_name_long"))

        if not inst_name:
            continue

        if not inst_id:
            # Keep otherwise usable records distinct when no ID is supplied.
            fallback_index += 1
            inst_id = f"HERD-NO-ID-{fallback_index:05d}"

        if inst_id not in institutions:
            institutions[inst_id] = {
                "source_institution_id": inst_id,
                "university_name": inst_name,
                "city": clean_text(row.get("inst_city")),
                "state_code": clean_text(row.get("inst_state_code")),
                "state_name": "",
                "institution_type": "",
                "source_year": clean_text(row.get("year")),
            }

    result = list(institutions.values())

    if not result:
        raise ValueError(
            "No institution names were found in the cleaned HERD dataset."
        )

    print(
        f"Loaded HERD institution metadata: {len(result)} unique institutions."
    )

    return result


def infer_research_tags(skills):
    """Create explicitly synthetic topic tags from skill vocabulary."""
    combined = " ".join(skills).casefold()
    topics = []

    for topic, keywords in RESEARCH_KEYWORDS.items():
        if any(keyword in combined for keyword in keywords):
            topics.append(topic)

    if not topics:
        topics = ["General Applied Research"]

    return unique_case_insensitive(topics)


def generate_companies(skills, occupations, occupation_skills):
    """
    Generate fictional company profiles using the actual O*NET
    vocabulary. Company names, industries and business needs are synthetic.
    """
    rows = []

    if not skills or not occupations:
        raise ValueError("O*NET skill or occupation vocabulary is empty.")

    for i in range(1, COMPANY_COUNT + 1):
        occupation = random.choice(occupations)
        related_skills = occupation_skills.get(occupation, [])

        # Prefer skills associated with the selected occupation.
        candidate_skills = related_skills or skills

        required_skills = choose_items(
            candidate_skills, minimum=2, maximum=5
        )

        # Add skills from the overall reference if the occupation has too few.
        if len(required_skills) < 2:
            extra = [
                skill for skill in skills
                if skill.casefold() not in {
                    item.casefold() for item in required_skills
                }
            ]
            required_skills += choose_items(extra, 2, 2)

        research_areas = infer_research_tags(required_skills)
        industry = random.choice(INDUSTRIES)

        rows.append({
            "record_type": "SYNTHETIC",
            "company_id": f"SYN-C{i:04d}",
            "company_name": f"Fictional Company {i:04d}",
            "industry": industry,
            "company_location": "Synthetic US location",
            "company_description": (
                f"Fictional {industry} organization generated for "
                "prototype testing."
            ),
            "required_skills": join_items(required_skills),
            "job_titles": occupation,
            "technology_stack": join_items(
                choose_items(required_skills, 1, 3)
            ),
            "research_areas": join_items(research_areas),
            "research_projects": join_items([
                f"Synthetic project: {topic}"
                for topic in research_areas
            ]),
            "training_needs": join_items(
                choose_items(required_skills, 1, 3)
            ),
            "collaboration_interests": join_items(
                choose_items(COLLABORATION_TYPES, 2, 3)
            ),
            "onet_occupation_reference": occupation,
            "data_origin": "synthetic_company_profile_using_cleaned_onet_vocabulary",
            "source_attribution": "Project-generated synthetic development record",
            "source_license": "Project dataset license not specified",
            "source_version": "generator seed 42",
            "source_collection_date": "not applicable; synthetic record",
            "verification_status": "synthetic_not_verified",
        })

    return rows


def generate_university_profiles(institutions, skills):
    """
    Retain real HERD institution identity/location fields.
    Generated capability fields are synthetic and must not be treated
    as verified information about the named institution.
    """
    rows = []

    selected = institutions[:]
    random.shuffle(selected)
    selected = selected[:min(UNIVERSITY_COUNT, len(selected))]

    for i, institution in enumerate(selected, start=1):
        graduate_skills = choose_items(skills, 3, 6)
        research_areas = infer_research_tags(graduate_skills)
        faculty_expertise = choose_items(
            research_areas + graduate_skills, 3, 6
        )
        programs = choose_items(
            [
                "Computer Science",
                "Data Science",
                "Engineering",
                "Business Analytics",
                "Biological Sciences",
                "Environmental Science",
                "Statistics",
                "Information Systems",
                "Public Health",
                "Applied Mathematics",
            ],
            2,
            4,
        )

        rows.append({
            "record_type": "HERD_INSTITUTION_WITH_SYNTHETIC_CAPABILITIES",
            "university_id": f"HERD-{institution['source_institution_id']}",
            "source_institution_id": institution["source_institution_id"],
            "university_name": institution["university_name"],
            "city": institution["city"],
            "state_code": institution["state_code"],
            "state_name": institution["state_name"],
            "institution_type": institution["institution_type"],
            "source_year": institution["source_year"],
            "academic_programs": join_items(programs),
            "research_areas": join_items(research_areas),
            "faculty_expertise": join_items(faculty_expertise),
            "graduate_skills": join_items(graduate_skills),
            "research_capability_summary": (
                "Synthetic capability fields for software testing only; "
                "not verified institutional capabilities."
            ),
            "research_activity_band": "NOT_GENERATED",
            "institution_identity_origin": "cleaned_HERD_dataset",
            "capability_data_origin": "synthetic_not_verified",
            "identity_source_attribution": "NCSES HERD FY 2024 public-use data",
            "identity_source_license": "U.S. federal public-use data; no separate license statement identified in guide",
            "identity_source_version": "FY 2024",
            "identity_source_collection_date": "not recorded in checked-in file",
            "capability_source_attribution": "Project-generated synthetic development record",
            "capability_source_license": "Project dataset license not specified",
            "capability_source_version": "generator seed 42",
            "capability_source_collection_date": "not applicable; synthetic record",
            "verification_status": "identity_from_official_HERD;capabilities_synthetic_not_verified",
        })

    return rows


def overlap_score(left, right):
    """Return overlap relative to the company's requested items."""
    left_set = {item.casefold() for item in split_semicolon(left)}
    right_set = {item.casefold() for item in split_semicolon(right)}

    if not left_set:
        return 0.0

    return len(left_set & right_set) / len(left_set)


def generate_partnership_history(companies, universities):
    """
    Create unique company-university pairs and illustrative alignment scores.
    Labels are rule-generated; they are NOT observed partnership outcomes.
    """
    rows = []
    used_pairs = set()
    possible_pairs = len(companies) * len(universities)
    target_count = min(HISTORY_COUNT, possible_pairs)

    if not companies or not universities:
        raise ValueError(
            "Cannot generate partnership pairs without both datasets."
        )

    attempts = 0
    max_attempts = max(1000, target_count * 20)

    while len(rows) < target_count and attempts < max_attempts:
        attempts += 1
        company = random.choice(companies)
        university = random.choice(universities)

        pair = (company["company_id"], university["university_id"])

        if pair in used_pairs:
            continue

        used_pairs.add(pair)

        skill_overlap = overlap_score(
            company["required_skills"],
            university["graduate_skills"],
        )
        research_overlap = overlap_score(
            company["research_areas"],
            university["research_areas"],
        )

        score = round(
            100 * (0.55 * skill_overlap + 0.45 * research_overlap),
            2,
        )

        # Illustrative rule, not a real-world success label.
        outcome = (
            "Positive"
            if score >= 25
            else "No positive outcome in synthetic example"
        )

        rows.append({
            "record_type": "SYNTHETIC",
            "partnership_record_id": f"SYN-P{len(rows) + 1:05d}",
            "company_id": company["company_id"],
            "company_name": company["company_name"],
            "university_id": university["university_id"],
            "university_name": university["university_name"],
            "partnership_type": random.choice(COLLABORATION_TYPES),
            "synthetic_skill_overlap": round(skill_overlap, 4),
            "synthetic_research_overlap": round(research_overlap, 4),
            "illustrative_alignment_score": score,
            "synthetic_outcome_label": outcome,
            "data_origin": (
                "synthetic_rule_generated_not_real_partnership_history"
            ),
        })

    if len(rows) < target_count:
        print(
            f"Warning: generated {len(rows)} of {target_count} "
            "requested unique pairs."
        )

    return rows


def main():
    print("Loading existing cleaned datasets...")

    skills, occupations, occupation_skills = load_onet_reference()
    institutions = load_herd_institutions()

    print("\nGenerating synthetic company profiles...")
    companies = generate_companies(
        skills, occupations, occupation_skills
    )

    print("Creating university profiles from HERD institution records...")
    universities = generate_university_profiles(institutions, skills)

    print("Generating illustrative partnership pairs...")
    history = generate_partnership_history(companies, universities)

    write_csv(COMPANY_OUTPUT, companies)
    write_csv(UNIVERSITY_OUTPUT, universities)
    write_csv(HISTORY_OUTPUT, history)

    print("\nGeneration completed.")
    print(f"Random seed: {SEED}")
    print(f"Companies: {len(companies)}")
    print(f"University profiles: {len(universities)}")
    print(f"Partnership pairs: {len(history)}")

    print("\nImportant limitations:")
    print("- Company profiles are fictional.")
    print("- O*NET provides occupation/skill vocabulary, not company records.")
    print("- University names and location fields come from cleaned HERD data.")
    print("- University capabilities generated here are synthetic.")
    print("- Partnership scores and outcome labels are illustrative, not observed.")
    print("- Do not use these synthetic labels as proof of real-world success.")


if __name__ == "__main__":
    main()
