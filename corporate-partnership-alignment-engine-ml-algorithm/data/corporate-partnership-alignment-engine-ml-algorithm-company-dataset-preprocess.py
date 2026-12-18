
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pandas as pd

# Use the folder containing this Python script.
DATA_DIR = Path(__file__).resolve().parent

SOFTWARE_FILE = DATA_DIR / "software_skills.csv"
ESSENTIAL_FILE = DATA_DIR / "essential_skills.csv"
TRANSFERABLE_FILE = DATA_DIR / "Transferable Skills.xlsx"

COMBINED_FILENAME = (
    "corporate-partnership-alignment-engine-ml-algorithm-company-dataset.csv"
)
CATALOG_FILENAME = "onet-matching-catalog.csv"
IMPORTANCE_THRESHOLD = 3.0


def clean_text(df):
    """Remove leading/trailing spaces and convert blank text to missing values."""
    df = df.copy()

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace("", pd.NA)

    return df


def check_columns(df, required_columns, filename):
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {missing}"
        )


def remove_invalid_rows(df, key_columns):
    """Remove rows missing essential identifying fields."""
    missing = df[key_columns].isna().any(axis=1)
    removed = int(missing.sum())

    return df.loc[~missing].copy(), removed


def clean_software_skills():
    path = SOFTWARE_FILE
    df = pd.read_csv(path, low_memory=False)
    rows_before = len(df)

    required = [
        "O*NET-SOC Code",
        "Title",
        "Workplace Example",
        "Element ID",
        "Element Name",
        "Hot Technology",
        "In Demand",
    ]

    check_columns(df, required, path.name)
    df = clean_text(df)

    df, missing_removed = remove_invalid_rows(
        df, ["O*NET-SOC Code", "Title", "Element Name"]
    )

    # Standardize known yes/no values.
    flag_map = {
        "YES": "Y",
        "TRUE": "Y",
        "1": "Y",
        "NO": "N",
        "FALSE": "N",
        "0": "N",
    }

    for col in ["Hot Technology", "In Demand"]:
        normalized = df[col].astype("string").str.strip().str.upper()
        df[col] = normalized.replace(flag_map)

    rows_before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)

    output = DATA_DIR / "software_skills_cleaned.csv"
    df.to_csv(output, index=False)

    return df, {
        "source_dataset": path.name,
        "rows_before": rows_before,
        "rows_after": len(df),
        "missing_key_rows_removed": missing_removed,
        "duplicates_removed": rows_before_dedup - len(df),
    }


def clean_rated_skills(path):
    """Clean a CSV or Excel dataset containing skill ratings."""
    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, low_memory=False)

    rows_before = len(df)

    required = [
        "O*NET-SOC Code",
        "Title",
        "Element ID",
        "Element Name",
        "Scale ID",
        "Scale Name",
        "Data Value",
    ]

    optional_columns = [
        "N",
        "Standard Error",
        "Lower CI Bound",
        "Upper CI Bound",
        "Recommend Suppress",
        "Not Relevant",
        "Date",
        "Domain Source",
    ]

    check_columns(df, required, path.name)
    df = clean_text(df)

    # Keep a consistent schema if optional fields are absent.
    for col in optional_columns:
        if col not in df.columns:
            df[col] = pd.NA

    df, missing_removed = remove_invalid_rows(
        df,
        ["O*NET-SOC Code", "Title", "Element Name", "Scale Name"],
    )

    numeric_columns = [
        "Data Value",
        "N",
        "Standard Error",
        "Lower CI Bound",
        "Upper CI Bound",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["Recommend Suppress", "Not Relevant"]:
        normalized = df[col].astype("string").str.strip().str.upper()
        df[col] = normalized.replace({
            "YES": "Y",
            "TRUE": "Y",
            "1": "Y",
            "NO": "N",
            "FALSE": "N",
            "0": "N",
        })

    df["Scale Name"] = (
        df["Scale Name"].astype("string").str.strip().str.title()
    )

    rows_before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)

    return df, {
        "source_dataset": path.name,
        "rows_before": rows_before,
        "rows_after": len(df),
        "missing_key_rows_removed": missing_removed,
        "duplicates_removed": rows_before_dedup - len(df),
    }


def to_common_schema(df, source_name, skill_category):
    """Convert rated skill rows into the common combined-dataset format."""
    return pd.DataFrame({
        "occupation_code": df["O*NET-SOC Code"],
        "occupation_title": df["Title"],
        "skill_name": df["Element Name"],
        "element_id": df["Element ID"],
        "skill_category": skill_category,
        "scale_id": df["Scale ID"],
        "scale_name": df["Scale Name"],
        "data_value": df["Data Value"],
        "sample_n": df["N"],
        "standard_error": df["Standard Error"],
        "lower_ci_bound": df["Lower CI Bound"],
        "upper_ci_bound": df["Upper CI Bound"],
        "recommend_suppress": df["Recommend Suppress"],
        "not_relevant": df["Not Relevant"],
        "date": df["Date"],
        "domain_source": df["Domain Source"],
        "workplace_example": pd.NA,
        "hot_technology": pd.NA,
        "in_demand": pd.NA,
        "source_dataset": source_name,
    })


def software_to_common_schema(df, source_name):
    """Convert software skills into the same column structure."""
    return pd.DataFrame({
        "occupation_code": df["O*NET-SOC Code"],
        "occupation_title": df["Title"],
        "skill_name": df["Element Name"],
        "element_id": df["Element ID"],
        "skill_category": "software_skill",
        "scale_id": pd.NA,
        "scale_name": pd.NA,
        "data_value": pd.NA,
        "sample_n": pd.NA,
        "standard_error": pd.NA,
        "lower_ci_bound": pd.NA,
        "upper_ci_bound": pd.NA,
        "recommend_suppress": pd.NA,
        "not_relevant": pd.NA,
        "date": pd.NA,
        "domain_source": pd.NA,
        "workplace_example": df["Workplace Example"],
        "hot_technology": df["Hot Technology"],
        "in_demand": df["In Demand"],
        "source_dataset": source_name,
    })


def filter_important_ratings(df, threshold=IMPORTANCE_THRESHOLD):
    """Keep relevant, publishable O*NET importance ratings at/above threshold."""
    return df[
        df["Scale ID"].astype("string").str.upper().eq("IM")
        & df["Data Value"].ge(threshold)
        & df["Recommend Suppress"].fillna("").astype("string").str.upper().ne("Y")
        & df["Not Relevant"].fillna("").astype("string").str.upper().ne("Y")
    ].copy()


def main():
    # Confirm all three input files exist.
    for path in [
        SOFTWARE_FILE,
        ESSENTIAL_FILE,
        TRANSFERABLE_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"File not found: {path}\n"
                "Keep all three datasets beside this Python script."
            )

    print("Cleaning software skills...")
    software, software_stats = clean_software_skills()

    print("Cleaning essential skills...")
    essential, essential_stats = clean_rated_skills(ESSENTIAL_FILE)
    essential.to_csv(
        DATA_DIR / "essential_skills_cleaned.csv", index=False
    )

    print("Cleaning transferable skills...")
    transferable, transferable_stats = clean_rated_skills(
        TRANSFERABLE_FILE
    )
    transferable.to_csv(
        DATA_DIR / "transferable_skills_cleaned.csv", index=False
    )

    # Combine rows using a shared schema; preserve each source's identity.
    combined = pd.concat(
        [
            software_to_common_schema(
                software, SOFTWARE_FILE.name
            ),
            to_common_schema(
                essential, ESSENTIAL_FILE.name, "essential_skill"
            ),
            to_common_schema(
                transferable,
                TRANSFERABLE_FILE.name,
                "transferable_skill",
            ),
        ],
        ignore_index=True,
        sort=False,
    )

    rows_before_dedup = len(combined)
    combined = combined.drop_duplicates().reset_index(drop=True)

    combined_path = DATA_DIR / COMBINED_FILENAME
    combined.to_csv(combined_path, index=False)

    # Software examples remain occupation-scoped and are not aliases for
    # abstract skill labels. Rated skills use Importance (IM) only.
    software_catalog = software[[
        "O*NET-SOC Code", "Title", "Element Name", "Element ID",
        "Workplace Example", "Hot Technology", "In Demand",
    ]].copy().rename(columns={
        "O*NET-SOC Code": "occupation_code", "Title": "occupation_title",
        "Element Name": "skill_name", "Element ID": "element_id",
        "Workplace Example": "workplace_example", "Hot Technology": "hot_technology",
        "In Demand": "in_demand",
    })
    software_catalog["skill_category"] = "software_skill"
    software_catalog["importance"] = pd.NA
    software_catalog["source_file"] = SOFTWARE_FILE.name
    software_catalog["matching_surface"] = "canonical_element_only"

    rated_catalog = []
    for rated, category, source_file in [
        (essential, "essential_skill", ESSENTIAL_FILE.name),
        (transferable, "transferable_skill", TRANSFERABLE_FILE.name),
    ]:
        selected = filter_important_ratings(rated)
        rated_catalog.append(pd.DataFrame({
            "occupation_code": selected["O*NET-SOC Code"],
            "occupation_title": selected["Title"],
            "skill_name": selected["Element Name"],
            "element_id": selected["Element ID"],
            "workplace_example": pd.NA,
            "hot_technology": pd.NA,
            "in_demand": pd.NA,
            "skill_category": category,
            "importance": selected["Data Value"],
            "source_file": source_file,
            "matching_surface": "exact_canonical_element_only",
        }))
    catalog = pd.concat([software_catalog, *rated_catalog], ignore_index=True)
    catalog["skill_name_normalized"] = catalog["skill_name"].astype("string").str.strip().str.casefold()
    catalog_path = DATA_DIR / CATALOG_FILENAME
    catalog.to_csv(catalog_path, index=False)

    source_manifest = {
        "source": "O*NET Database",
        "publisher": "U.S. Department of Labor, Employment and Training Administration; National Center for O*NET Development",
        "file_versions": {
            "software_skills.csv": "O*NET 31.1 (December 2026)",
            "essential_skills.csv": "O*NET 31.0 (August 2026; most recent content update)",
            "Transferable Skills.xlsx": "O*NET 31.0 (August 2026; most recent content update)",
        },
        "license": "Creative Commons Attribution 4.0 International License",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "This project includes information from the O*NET Database by USDOL/ETA. Used under CC BY 4.0. O*NET® is a trademark of USDOL/ETA. This project modifies and filters some information; USDOL/ETA has not approved, endorsed, or tested these modifications.",
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_snapshot_collection_date": "not recorded in supplied files",
        "importance_filter": {"scale_id": "IM", "threshold_inclusive": IMPORTANCE_THRESHOLD, "exclude_recommend_suppress": "Y", "exclude_not_relevant": "Y"},
        "software_skill_matching": "Workplace examples remain occupation-scoped metadata and are not used as synonym/alias matches; matching uses the canonical Element Name only.",
        "source_files": {
            path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": int(len(frame))}
            for path, frame in [(SOFTWARE_FILE, software), (ESSENTIAL_FILE, essential), (TRANSFERABLE_FILE, transferable)]
        },
        "catalog_file": CATALOG_FILENAME,
        "catalog_sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
        "catalog_rows": int(len(catalog)),
        "importance_threshold_rows": {"essential": int(len(rated_catalog[0])), "transferable": int(len(rated_catalog[1]))},
        "official_row_count_match": {"software": int(len(software)) == 31821, "essential": int(len(essential)) == 18200, "transferable": int(len(transferable)) == 45500},
    }
    (DATA_DIR / "onet-data-lineage.json").write_text(json.dumps(source_manifest, indent=2) + "\n", encoding="utf-8")

    summary = pd.DataFrame([
        software_stats,
        essential_stats,
        transferable_stats,
        {
            "source_dataset": COMBINED_FILENAME,
            "rows_before": rows_before_dedup,
            "rows_after": len(combined),
            "missing_key_rows_removed": 0,
            "duplicates_removed": rows_before_dedup - len(combined),
        },
    ])

    summary.to_csv(DATA_DIR / "cleaning_summary.csv", index=False)

    print("\nCleaning and combination completed!")
    print(f"Output folder: {DATA_DIR}")
    print(f"Software skills: {len(software):,} rows")
    print(f"Essential skills: {len(essential):,} rows")
    print(f"Transferable skills: {len(transferable):,} rows")
    print(f"Combined dataset: {len(combined):,} rows")

    print("\nFiles saved in the same folder:")
    print("  software_skills_cleaned.csv")
    print("  essential_skills_cleaned.csv")
    print("  transferable_skills_cleaned.csv")
    print(f"  {COMBINED_FILENAME}")
    print("  cleaning_summary.csv")
    print(f"  {CATALOG_FILENAME}")


if __name__ == "__main__":
    main()
