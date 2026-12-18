"""HERD FY 2024 expenditure by-field aggregation and source reconciliation.

This uses the standard-form public-use rows present in herd2024.csv. Amounts
are kept in the source's stated unit (thousands of dollars) in the aggregate.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent
SOURCE = DATA_DIR / "herd2024.csv"
OUTPUT = DATA_DIR / "herd2024-research-expenditure-by-field.csv"
REPORT = DATA_DIR / "herd2024-aggregation-validation.json"
UNIVERSITIES = DATA_DIR / "corporate-partnership-alignment-engine-ml-algorithm-synthetic-university-dataset.csv"

QUESTION_BY_SOURCE = {
    "federal": "Federal expenditures by field and agency",
    "nonfederal": "Nonfederal expenditures by field and source",
}


def _detail_rows(question_rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select non-duplicating field rows; retain leaf-level `..., all` fields."""
    rows = set(question_rows["row"].dropna().astype(str))
    subtotal_rows: set[str] = set()
    for label in rows:
        if label.casefold().endswith(", all"):
            prefix = label[:-5]
            if any(other.startswith(prefix + ", ") and other.casefold() != label.casefold() for other in rows):
                subtotal_rows.add(label)
    all_rows = question_rows[question_rows["row"].eq("All")].copy()
    detail = question_rows[~question_rows["row"].eq("All") & ~question_rows["row"].isin(subtotal_rows)].copy()
    return detail, all_rows


def aggregate(source: Path = SOURCE) -> tuple[pd.DataFrame, dict]:
    if not source.is_file():
        raise FileNotFoundError(source)
    required = ["inst_id", "ncses_inst_id", "year", "question", "row", "column", "data", "status"]
    frame = pd.read_csv(
        source,
        usecols=required,
        dtype={column: "string" for column in required},
        low_memory=False,
    )
    frame["status"] = frame["status"].fillna("")
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"HERD source is missing columns: {sorted(missing)}")
    frame = frame[frame["year"].eq("2024")].copy()
    frame["data_thousands"] = pd.to_numeric(frame["data"], errors="coerce")
    # NCSES defines n as unavailable. Keep its status but never aggregate a
    # numeric-looking payload on an unavailable row as an expenditure.
    frame.loc[frame["status"].str.lower().eq("n"), "data_thousands"] = pd.NA
    output_frames = []
    question_checks = {}
    all_totals = {}

    for funding, question in QUESTION_BY_SOURCE.items():
        selected = frame[
            frame["question"].eq(question)
            & frame["column"].eq("Total")
        ].copy()
        details, total_rows = _detail_rows(selected)
        keys = ["inst_id", "ncses_inst_id", "row"]
        agg = details.groupby(keys, dropna=False, as_index=False).agg(
            data_thousands=("data_thousands", lambda values: values.sum(min_count=1)),
            source_status=("status", lambda values: _aggregate_status(values)),
        ).rename(columns={"row": "research_field"})
        agg = agg.rename(columns={
            "data_thousands": f"{funding}_expenditures_thousands",
            "source_status": f"{funding}_status",
        })
        output_frames.append(agg)

        available_details = details[details["data_thousands"].notna() & details["status"].fillna("").str.lower().ne("n")]
        available_totals = total_rows[total_rows["data_thousands"].notna() & total_rows["status"].fillna("").str.lower().ne("n")]
        by_institution = available_details.groupby("inst_id")["data_thousands"].sum(min_count=1)
        official_totals = available_totals.groupby("inst_id")["data_thousands"].sum(min_count=1)
        common = by_institution.index.intersection(official_totals.index)
        difference = (by_institution.loc[common] - official_totals.loc[common]).abs()
        question_checks[funding] = {
            "source_question": question,
            "institutions_with_all_total": int(len(official_totals)),
            "institutions_reconciled": int(len(common)),
            "exact_matches": int((difference < 0.01).sum()),
            "max_absolute_difference_thousands": float(difference.max()) if len(difference) else None,
            "detail_total_thousands": float(by_institution.sum()),
            "official_all_row_total_thousands": float(official_totals.sum()),
        }
        all_totals[funding] = total_rows[["inst_id", "ncses_inst_id", "data_thousands", "status"]].rename(
            columns={"data_thousands": f"{funding}_all_total_thousands", "status": f"{funding}_all_status"}
        )
        if len(common) == 0 or (difference >= 0.01).any():
            raise ValueError(f"HERD {funding} detail fields do not reconcile to official All rows")

    merged = output_frames[0].merge(output_frames[1], on=["inst_id", "ncses_inst_id", "research_field"], how="outer")
    merged["total_expenditures_thousands"] = merged[["federal_expenditures_thousands", "nonfederal_expenditures_thousands"]].sum(axis=1, min_count=1)
    merged["total_status"] = merged.apply(lambda row: _aggregate_status([row.get("federal_status"), row.get("nonfederal_status")]), axis=1)
    merged["fiscal_year"] = 2024
    merged["source_question_federal"] = QUESTION_BY_SOURCE["federal"]
    merged["source_question_nonfederal"] = QUESTION_BY_SOURCE["nonfederal"]
    merged["source_status_semantics"] = "blank=reported;i=imputed;e=estimated;n=unavailable"
    merged = merged.sort_values(["inst_id", "research_field"], kind="stable").reset_index(drop=True)

    federal_all = all_totals["federal"].drop_duplicates("inst_id").set_index("inst_id")
    nonfederal_all = all_totals["nonfederal"].drop_duplicates("inst_id").set_index("inst_id")
    total = federal_all[["federal_all_total_thousands"]].join(nonfederal_all[["nonfederal_all_total_thousands"]], how="outer")
    total["total_all_expenditures_thousands"] = total[["federal_all_total_thousands", "nonfederal_all_total_thousands"]].sum(axis=1, min_count=1)

    report = {
        "source_file": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_attribution": "National Center for Science and Engineering Statistics (NCSES), Higher Education Research and Development Survey, FY 2024 public-use data",
        "source_version": "FY 2024",
        "license": "U.S. federal public-use statistical data; no separate license statement identified in the data guide",
        "unit": "thousands of current U.S. dollars",
        "status_codes": {"blank": "normal response", "i": "computer imputed", "e": "estimated by NCSES", "n": "data unavailable"},
        "coverage_note": "The checked-in file contains standard-form records; the separate FY 2024 short-form microdata file is not present.",
        "source_records_2024": int(len(frame)),
        "institution_count_in_source": int(frame["inst_id"].nunique()),
        "aggregated_institution_field_rows": int(len(merged)),
        "question_reconciliation": question_checks,
        "published_survey_total_comparison": {
            "field_total_thousands_from_checked_in_standard_form_file": float(total["total_all_expenditures_thousands"].sum()),
            "all_population_published_total_billions": 117.7,
            "comparison_status": "coverage differs: published total includes standard and short-form populations; checked-in file is standard form only",
        },
    }
    return merged, report


def _aggregate_status(values) -> str:
    values = list(values)
    states = {str(value).strip().lower() for value in values if pd.notna(value) and str(value).strip()}
    if not states:
        return "reported" if any(pd.notna(value) for value in values) else "not_reported"
    if "not_reported" in states and len(states) > 1:
        return "partial"
    if "partially_unavailable" in states or ("n" in states and len(states) > 1):
        return "partially_unavailable"
    if "n" in states or "unavailable" in states:
        return "unavailable"
    if "i" in states or "imputed" in states:
        return "imputed"
    if "e" in states or "estimated" in states:
        return "estimated"
    if states == {"not_reported"}:
        return "not_reported"
    return "reported"


def attach_to_university_profiles(
    aggregates: pd.DataFrame,
    profiles_path: Path = UNIVERSITIES,
) -> dict:
    profiles = pd.read_csv(profiles_path, dtype={"source_institution_id": "string", "university_id": "string"})
    characteristics = pd.read_csv(
        SOURCE,
        usecols=["inst_id", "hbcu_flag", "hhe_flag", "med_sch_flag", "toc_code"],
        dtype={"inst_id": "string", "hbcu_flag": "string", "hhe_flag": "string", "med_sch_flag": "string", "toc_code": "string"},
        low_memory=False,
    ).drop_duplicates()
    characteristic_columns = ["hbcu_flag", "hhe_flag", "med_sch_flag", "toc_code"]
    inconsistent = characteristics.groupby("inst_id")[characteristic_columns].nunique(dropna=False).max(axis=1)
    if (inconsistent > 1).any():
        raise ValueError("HERD institution characteristics conflict within a source institution ID")
    characteristics = characteristics.drop_duplicates("inst_id")
    characteristics["_join_id"] = characteristics["inst_id"].str.lstrip("0")
    source_ids = set(aggregates["inst_id"].astype(str).str.lstrip("0"))
    profiles["_join_id"] = profiles["source_institution_id"].str.lstrip("0")
    missing = profiles.loc[~profiles["_join_id"].isin(source_ids), "source_institution_id"].astype(str).tolist()
    if missing:
        raise ValueError(f"No HERD expenditure record for university source IDs: {missing}")
    index = aggregates.copy()
    index["_join_id"] = index["inst_id"].astype(str).str.lstrip("0")
    characteristic_map = characteristics.set_index("_join_id")
    attached = []
    for _, profile in profiles.iterrows():
        rows = index[index["_join_id"].eq(profile["_join_id"])]
        fields = []
        for _, row in rows.iterrows():
            fields.append({
                "field": str(row["research_field"]),
                "federal_usd": _as_usd(row.get("federal_expenditures_thousands")),
                "nonfederal_usd": _as_usd(row.get("nonfederal_expenditures_thousands")),
                "total_usd": _as_usd(row.get("total_expenditures_thousands")),
                "federal_status": _status_value(row.get("federal_status")),
                "nonfederal_status": _status_value(row.get("nonfederal_status")),
            })
        profile["herd_research_expenditures_by_field"] = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
        profile["herd_research_expenditure_status"] = "source_rows_attached;reported_and_imputed_values_distinguished"
        profile["herd_source_attribution"] = "NCSES HERD FY 2024 public-use data"
        profile["herd_source_version"] = "FY 2024"
        profile["herd_collection_date"] = "unknown for checked-in source file"
        profile["herd_verification_status"] = "official_source_rows;field_totals_reconciled"
        profile["herd_source_license"] = "U.S. federal public-use data; no separate license statement identified in guide"
        profile["herd_source_collection_date"] = "unknown for checked-in source file"
        profile["identity_source_attribution"] = "NCSES HERD FY 2024 public-use data"
        profile["identity_source_license"] = "U.S. federal public-use data; no separate license statement identified in guide"
        profile["identity_source_version"] = "FY 2024"
        profile["identity_source_collection_date"] = "unknown for checked-in source file"
        profile["identity_verification_status"] = "official_source_identity"
        profile["capability_source_attribution"] = "Project-generated synthetic development record"
        profile["capability_source_license"] = "Project dataset license not specified"
        profile["capability_source_version"] = "generator seed 42"
        profile["capability_source_collection_date"] = "not applicable; synthetic record"
        profile["capability_verification_status"] = "synthetic_not_verified"
        profile["verification_status"] = "identity_official_HERD;capabilities_synthetic_not_verified"
        source_id = profile["_join_id"]
        for source_column, output_column in [
            ("hbcu_flag", "herd_hbcu_flag"),
            ("hhe_flag", "herd_hhe_flag"),
            ("med_sch_flag", "herd_med_sch_flag"),
            ("toc_code", "herd_type_of_control_code"),
        ]:
            profile[output_column] = characteristic_map.at[source_id, source_column]
        profile["herd_research_expenditures_total_usd"] = sum(
            item["total_usd"] for item in fields if item["total_usd"] is not None
        )
        attached.append(profile)
    result = pd.DataFrame(attached).drop(columns=["_join_id"])
    result.to_csv(profiles_path, index=False)
    return {"profile_count": len(result), "profile_count_with_herd": len(result), "unmatched_source_ids": missing}


def _as_usd(value):
    return None if pd.isna(value) else int(round(float(value) * 1000))


def _status_value(value):
    return "not_reported" if pd.isna(value) else str(value)


def main():
    aggregated, report = aggregate()
    aggregated.to_csv(OUTPUT, index=False)
    attached = attach_to_university_profiles(aggregated)
    report["university_profile_attachment"] = attached
    report["aggregate_output_file"] = OUTPUT.name
    report["aggregate_output_sha256"] = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": OUTPUT.name, "rows": len(aggregated), **attached, "report": REPORT.name}, indent=2))


if __name__ == "__main__":
    main()
