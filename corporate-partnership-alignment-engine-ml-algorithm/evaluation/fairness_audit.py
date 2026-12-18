"""Exposure audit utilities; requires actual recommendation logs and profile metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


GROUP_FIELDS = ["region", "control_type", "hbcu_status", "hhe_status", "medical_school_status", "size_band"]

STATE_REGIONS = {
    **dict.fromkeys("CT ME MA NH RI VT".split(), "Northeast"),
    **dict.fromkeys("NJ NY PA".split(), "Northeast"),
    **dict.fromkeys("IL IN MI OH WI".split(), "Midwest"),
    **dict.fromkeys("IA KS MN MO NE ND SD".split(), "Midwest"),
    **dict.fromkeys("DE DC FL GA MD NC SC VA WV".split(), "South"),
    **dict.fromkeys("AL KY MS TN AR LA OK TX".split(), "South"),
    **dict.fromkeys("AZ CO ID MT NV NM UT WY".split(), "West"),
    **dict.fromkeys("AK CA HI OR WA".split(), "West"),
}


def prepare_profile_groups(profiles: pd.DataFrame) -> pd.DataFrame:
    """Derive documented audit groups from available HERD metadata."""
    result = profiles.copy()
    result["region"] = result.get("state_code", pd.Series(index=result.index, dtype="string")).astype("string").str.upper().map(STATE_REGIONS).fillna("unknown")
    control = result.get("herd_type_of_control_code", pd.Series(index=result.index, dtype="string")).astype("string")
    result["control_type"] = control.map({"1": "public", "2": "private"}).fillna("unknown")
    for field, source, mapping in [
        ("hbcu_status", "herd_hbcu_flag", {"0": "no", "1": "yes"}),
        ("hhe_status", "herd_hhe_flag", {"0": "no", "1": "yes"}),
        ("medical_school_status", "herd_med_sch_flag", {"F": "no", "T": "yes", "N": "unknown"}),
    ]:
        values = result.get(source, pd.Series(index=result.index, dtype="string")).astype("string").str.upper()
        result[field] = values.map(mapping).fillna("unknown")
    expenditure = pd.to_numeric(result.get("herd_research_expenditures_total_usd"), errors="coerce")
    known = expenditure.dropna()
    if len(known) >= 3 and known.nunique() >= 3:
        lower, upper = known.quantile([1 / 3, 2 / 3]).tolist()
        result["size_band"] = expenditure.map(lambda value: "unknown" if pd.isna(value) else ("smaller" if value <= lower else ("middle" if value <= upper else "larger")))
    else:
        result["size_band"] = "unknown"
    return result[["university_id", *GROUP_FIELDS]]


def audit_exposure(recommendations: pd.DataFrame, profiles: pd.DataFrame, k=5):
    required_recs = {"query_id", "university_id", "rank"}
    required_profiles = {"university_id", *GROUP_FIELDS}
    if missing := required_recs - set(recommendations):
        raise ValueError(f"Recommendation logs missing columns: {sorted(missing)}")
    if missing := required_profiles - set(profiles):
        raise ValueError(f"Profile metadata missing columns: {sorted(missing)}")
    if profiles["university_id"].duplicated().any():
        raise ValueError("Profile metadata must have one row per university")
    recs = recommendations[recommendations["rank"].le(k)].merge(profiles, on="university_id", how="left", validate="many_to_one")
    inventory = profiles.copy()
    fields = {}
    for field in GROUP_FIELDS:
        inventory_known = inventory[field].notna() & inventory[field].astype(str).str.strip().ne("")
        logged_known = recs[field].notna() & recs[field].astype(str).str.strip().ne("")
        groups = {}
        total_exposure = 0.0
        for value, group_recs in recs[logged_known].groupby(field, dropna=False):
            exposure = float(np.reciprocal(np.log2(group_recs["rank"].astype(float) + 1)).sum())
            total_exposure += exposure
            groups[str(value)] = {"candidate_count": int((inventory[field].astype(str) == str(value)).sum()), "top_k_recommendations": int(len(group_recs)), "discounted_exposure": exposure}
        if total_exposure:
            for values in groups.values():
                values["exposure_share"] = values["discounted_exposure"] / total_exposure
        shares = [value["exposure_share"] for value in groups.values() if "exposure_share" in value]
        fields[field] = {
            "candidate_profile_coverage": float(inventory_known.mean()) if len(inventory) else None,
            "recommendation_log_group_coverage": float(logged_known.mean()) if len(recs) else None,
            "exposure_hhi": float(sum(share * share for share in shares)) if shares else None,
            "groups": groups,
        }
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "top_k": k,
        "candidate_count": int(len(profiles)),
        "recommendation_count": int(len(recs)),
        "coverage_and_exposure_are_reported_separately": True,
        "group_fields": fields,
        "limitations": "Institution metadata coverage and exposure are descriptive, not causal evidence of algorithmic discrimination. MSI is represented only by available HBCU/HHE indicators; these do not cover all MSI designations.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recommendations", type=Path)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_exposure(pd.read_csv(args.recommendations), pd.read_csv(args.profiles))
    result["recommendations_sha256"] = hashlib.sha256(args.recommendations.read_bytes()).hexdigest()
    result["profiles_sha256"] = hashlib.sha256(args.profiles.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
