
from pathlib import Path
import pandas as pd

# Use the folder containing this Python script.
DATA_DIR = Path(__file__).resolve().parent

SOFTWARE_FILE = DATA_DIR / "software_skills.csv"
ESSENTIAL_FILE = DATA_DIR / "essential_skills.csv"
TRANSFERABLE_FILE = DATA_DIR / "Transferable Skills.xlsx"

COMBINED_FILENAME = (
    "corporate-partnership-alignment-engine-ml-algorithm-company-dataset.csv"
)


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


if __name__ == "__main__":
    main()
