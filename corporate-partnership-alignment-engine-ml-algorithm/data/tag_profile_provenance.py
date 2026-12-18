"""Add explicit provenance state to the existing development profiles."""
from pathlib import Path

import pandas as pd


DATA = Path(__file__).resolve().parent
COMPANIES = DATA / "corporate-partnership-alignment-engine-ml-algorithm-synthetic-company-dataset.csv"


def tag_companies(path: Path = COMPANIES):
    frame = pd.read_csv(path, dtype={"company_id": "string"}, keep_default_na=False)
    if len(frame) != 120 or not frame["record_type"].eq("SYNTHETIC").all():
        raise ValueError("Expected the existing 120 explicitly synthetic company profiles")
    provenance = {
        "source_attribution": "Project-generated synthetic development record",
        "source_license": "Project dataset license not specified",
        "source_version": "generator seed 42; O*NET occupational vocabulary references are not company evidence",
        "source_collection_date": "not applicable; synthetic record",
        "verification_status": "synthetic_not_verified",
        "onet_reference_version": "Software Skills 31.1; Essential and Transferable Skills 31.0",
        "onet_reference_license": "CC BY 4.0; see onet-data-lineage.json",
    }
    for column, value in provenance.items():
        frame[column] = value
    frame.to_csv(path, index=False)
    return len(frame)


if __name__ == "__main__":
    print(f"Tagged {tag_companies()} existing synthetic company profiles; no profile content changed")
