"""Validate and stage source-attributed company profiles without inventing facts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


REQUIRED = {
    "company_id", "company_name", "industry", "company_location", "company_description",
    "required_skills", "research_areas", "training_needs", "collaboration_interests",
    "source_name", "source_url", "source_license", "source_version", "collection_date",
    "verification_scope", "verification_status", "reviewer_id", "review_status",
}
PROFILE_COLUMNS = [
    "company_id", "company_name", "industry", "company_location", "company_description",
    "required_skills", "research_areas", "training_needs", "collaboration_interests",
]
PROVENANCE_COLUMNS = [
    "source_name", "source_url", "source_license", "source_version", "collection_date",
    "verification_scope", "verification_status", "reviewer_id", "review_status",
]


def validate_and_stage(source: Path, output: Path):
    profiles = pd.read_csv(source, dtype="string", keep_default_na=False)
    if missing := REQUIRED - set(profiles.columns):
        raise ValueError(f"Verified source data is missing columns: {sorted(missing)}")
    if profiles.empty:
        raise ValueError("No company profiles to stage")
    if profiles["company_id"].str.strip().eq("").any() or profiles["company_name"].str.strip().eq("").any():
        raise ValueError("Company IDs and names are required")
    if profiles["company_id"].duplicated().any():
        raise ValueError("Company IDs must be unique in the source batch")
    if "replaces_company_id" not in profiles:
        profiles["replaces_company_id"] = ""
    for column in ["source_name", "source_url", "source_license", "source_version", "collection_date", "verification_scope", "verification_status"]:
        if profiles[column].str.strip().eq("").any():
            raise ValueError(f"Every profile requires {column}")
    if not profiles["source_url"].str.startswith(("https://", "http://")).all():
        raise ValueError("Each source_url must be an HTTP(S) citation to its source record")
    if not profiles["verification_status"].str.casefold().eq("verified").all():
        raise ValueError("This importer stages source-verified records only; keep synthetic/unverified records in the existing dataset")
    if not profiles["review_status"].str.casefold().eq("approved").all() or profiles["reviewer_id"].str.strip().eq("").any():
        raise ValueError("Every source profile requires explicit approval status and a reviewer ID before staging")
    staged = profiles[PROFILE_COLUMNS + PROVENANCE_COLUMNS + ["replaces_company_id"]].copy()
    staged.insert(0, "record_type", "VERIFIED_SOURCE_ATTRIBUTED")
    staged["data_origin"] = staged["source_name"]
    staged.to_csv(output, index=False)
    return {"records": len(staged), "output": str(output), "status": "staged_for_review; not merged into active scoring dataset"}


def activate_reviewed_profiles(staged_path: Path, active_path: Path, synthetic_path: Path):
    staged = pd.read_csv(staged_path, dtype="string", keep_default_na=False)
    if "record_type" not in staged or not staged.record_type.eq("VERIFIED_SOURCE_ATTRIBUTED").all():
        raise ValueError("Only source-attributed staged profiles can be activated")
    synthetic = pd.read_csv(synthetic_path, dtype="string", keep_default_na=False)
    active = pd.read_csv(active_path, dtype="string", keep_default_na=False) if active_path.exists() else synthetic.copy()
    if "company_id" not in active or active["company_id"].duplicated().any():
        raise ValueError("Active dataset has invalid or duplicate company IDs")
    for _, profile in staged.iterrows():
        record = {column: "" for column in set(active.columns) | set(staged.columns) | {"source_attribution", "source_collection_date"}}
        record.update(profile.to_dict())
        record["source_attribution"] = profile["source_name"]
        record["source_collection_date"] = profile["collection_date"]
        record["data_origin"] = profile["source_name"]
        replace_id = profile.get("replaces_company_id", "").strip()
        if replace_id:
            candidates = active.index[active.company_id.eq(replace_id)].tolist()
            if len(candidates) != 1 or str(active.loc[candidates[0]].get("record_type", "")).upper() != "SYNTHETIC":
                raise ValueError(f"Replacement target must identify one existing synthetic profile: {replace_id}")
            record["company_id"] = profile["company_id"]
            active = active.drop(index=candidates[0])
        if active.company_id.eq(record["company_id"]).any():
            raise ValueError(f"Verified company ID already exists in active profiles: {record['company_id']}")
        active = pd.concat([active, pd.DataFrame([record])], ignore_index=True).fillna("")
    active = active.sort_values("company_id", kind="stable").reset_index(drop=True)
    active.to_csv(active_path, index=False)
    return {"active_records": int(len(active)), "verified_records": int(active.record_type.eq("VERIFIED_SOURCE_ATTRIBUTED").sum()), "synthetic_records": int(active.record_type.eq("SYNTHETIC").sum()), "active_file": str(active_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "verified-company-profiles-staged.csv")
    parser.add_argument("--activate-reviewed", action="store_true", help="Activate source-attributed rows after review; each row must pass validation and replacements must name a synthetic company_id explicitly")
    args = parser.parse_args()
    print(validate_and_stage(args.source, args.output))
    if args.activate_reviewed:
        active = Path(__file__).resolve().parent / "company-profiles-active.csv"
        synthetic = Path(__file__).resolve().parent / "corporate-partnership-alignment-engine-ml-algorithm-synthetic-company-dataset.csv"
        print(activate_reviewed_profiles(args.output, active, synthetic))


if __name__ == "__main__":
    main()
