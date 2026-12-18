
from pathlib import Path
import pandas as pd
import json
from datetime import datetime, timezone
import hashlib

# All files are stored in the same data folder as this script.
DATA_DIR = Path(__file__).resolve().parent

INPUT_FILE = DATA_DIR / "herd2024.csv"
OUTPUT_FILE = (
    DATA_DIR
    / "corporate-partnership-alignment-engine-ml-algorithm-university-dataset.csv"
)
SUMMARY_FILE = DATA_DIR / "university_dataset_cleaning_summary.txt"
MANIFEST_FILE = DATA_DIR / "herd2024-lineage.json"


def clean_university_dataset():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}\n"
            "Place herd2024.csv in the same folder as this script."
        )

    print("Loading HERD 2024 university dataset...")

    # Read identifiers as text to preserve leading zeros in ZIP codes
    # and prevent identifiers from being treated as measurements.
    df = pd.read_csv(
        INPUT_FILE,
        dtype={
            # HERD's institution identifiers are identifiers, not measures.
            # Keep every ID/category as text to preserve leading zeroes.
            "inst_id": "string",
            "ncses_inst_id": "string",
            "ipeds_unitid": "string",
            "toi_code": "string",
            "hdg_code": "string",
            "toc_code": "string",
            "column": "string",
            "inst_name_long": "string",
            "inst_city": "string",
            "inst_state_code": "string",
            "inst_zip": "string",
            "questionnaire_no": "string",
            "question": "string",
            "row": "string",
            "med_sch_flag": "string",
            "status": "string",
            "othinfo": "string",
            "othinfo_s": "string",
            "standardized_agency_names": "string",
        },
        low_memory=False,
    )

    original_rows = len(df)
    original_columns = len(df.columns)

    print(f"Original rows: {original_rows:,}")
    print(f"Original columns: {original_columns}")

    # Standardize column names.
    df.columns = df.columns.str.strip()

    # Remove leading/trailing spaces and normalize whitespace in text.
    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for col in text_columns:
        df[col] = (
            df[col]
            .astype("string")
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

        # Treat empty strings and common missing-value markers as missing.
        df[col] = df[col].replace(
            ["", "NA", "N/A", "NULL", "null"],
            pd.NA,
        )

    # Convert fields that are expected to be numeric.
    numeric_columns = [
        "year",
        "hbcu_flag",
        "hhe_flag",
        "data",
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Standardize state abbreviations.
    if "inst_state_code" in df.columns:
        df["inst_state_code"] = (
            df["inst_state_code"].str.upper()
        )

    # Standardize categorical flags without inventing missing values.
    if "med_sch_flag" in df.columns:
        df["med_sch_flag"] = (
            df["med_sch_flag"].str.upper()
        )

    if "status" in df.columns:
        df["status"] = df["status"].str.lower()

    # Remove only exact duplicate records.
    # Do not deduplicate by institution name: one institution can have
    # multiple legitimate survey questions and response categories.
    duplicate_count = int(df.duplicated().sum())
    # HERD's long-form survey rows can legitimately repeat all currently
    # exported fields. Preserve source row cardinality; report duplicates for
    # review instead of deleting potentially valid expenditure observations.

    # Sort for easier inspection while preserving all distinct survey rows.
    sort_columns = [
        col for col in
        ["inst_name_long", "year", "questionnaire_no", "question", "row"]
        if col in df.columns
    ]

    if sort_columns:
        df = df.sort_values(
            by=sort_columns,
            na_position="last",
            kind="stable",
        )

    # Fail closed if an originally valid expenditure value was lost during
    # numeric conversion. Keep the source rows intact (including zero values).
    if "data" in df.columns:
        source_data = pd.read_csv(INPUT_FILE, usecols=["data"], low_memory=False)["data"]
        source_numeric = pd.to_numeric(source_data, errors="coerce")
        output_numeric = pd.to_numeric(df["data"], errors="coerce")
        if int(source_numeric.notna().sum()) != int(output_numeric.notna().sum()):
            raise ValueError("HERD expenditure records were lost during preprocessing")

    # Save the cleaned dataset.
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    manifest = {
        "source_file": INPUT_FILE.name,
        "source_sha256": hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest(),
        "output_file": OUTPUT_FILE.name,
        "output_sha256": hashlib.sha256(OUTPUT_FILE.read_bytes()).hexdigest(),
        "source": "NCSES HERD 2024",
        "data_status": "official_source_processed_locally",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "rows_in": original_rows,
        "rows_out": len(df),
        "exact_duplicate_rows_detected_and_retained": duplicate_count,
        "institution_id_dtype": "string",
        "research_field_columns_preserved": ["question", "row", "column", "data"],
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Create a simple cleaning summary.
    missing_cells = int(df.isna().sum().sum())
    final_rows = len(df)

    summary = [
        "HERD 2024 University Dataset Cleaning Summary",
        "=" * 45,
        f"Input file: {INPUT_FILE.name}",
        f"Output file: {OUTPUT_FILE.name}",
        f"Original rows: {original_rows}",
        f"Original columns: {original_columns}",
        f"Exact duplicate rows detected and retained: {duplicate_count}",
        f"Final rows: {final_rows}",
        f"Lineage manifest: {MANIFEST_FILE.name}",
        f"Final columns: {len(df.columns)}",
        f"Missing cells remaining: {missing_cells}",
        "",
        "Cleaning operations performed:",
        "- Standardized whitespace in text fields",
        "- Converted empty text and common missing markers to null",
        "- Converted selected numeric fields to numeric types",
        "- Standardized state codes and selected categorical flags",
        "- Preserved all source rows; exact duplicates are reported, not removed",
        "- Preserved distinct survey question and category records",
        "- Preserved ZIP codes and institution identifiers as text where applicable",
        "- Sorted records for easier inspection",
        "",
        "Note: Missing values were not automatically filled.",
        "HERD survey rows were not aggregated or removed based on institution name.",
    ]

    SUMMARY_FILE.write_text(
        "\n".join(summary),
        encoding="utf-8",
    )

    print("\nCleaning completed successfully.")
    print(f"Final rows: {final_rows:,}")
    print(f"Exact duplicate rows detected and retained: {duplicate_count:,}")
    print(f"Cleaned dataset: {OUTPUT_FILE}")
    print(f"Cleaning summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    clean_university_dataset()
