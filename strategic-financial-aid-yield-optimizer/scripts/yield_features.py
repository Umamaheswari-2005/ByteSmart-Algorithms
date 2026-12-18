"""Shared feature definitions for the Strategic Financial Aid Yield model.

Used by BOTH the synthetic dataset generator (training) and the API (serving),
so the two can never drift apart (remediation A-03, A-05).

Nothing here changes the numbers the original code produced: the mappings,
rounding and clipping are copied unchanged from the original generator, and the
regenerated datasets are checked byte-for-byte against the original hashes.
"""
import numpy as np

# Ordinal tier codes used by the trained model. Prompt A (CL-10) found the
# ordering unjustified; it is kept unchanged here because changing it requires
# retraining and a human decision (see remediation report).
TIER_MAPPING = {
    "Community College": 0,
    "Regional Comprehensive": 1,
    "R2 Doctoral": 2,
    "R1 Research": 3,
    "Liberal Arts College": 4,
}

LOCALE_CATEGORIES = ["City", "Suburb", "Town", "Rural"]
# pandas.get_dummies(drop_first=True) drops the alphabetically first category
# and appends the remaining dummies in alphabetical order.
LOCALE_BASELINE = "City"
LOCALE_DUMMY_CATEGORIES = sorted(c for c in LOCALE_CATEGORIES if c != LOCALE_BASELINE)

# Training-time aid rules (original generator L110-115, L506-519).
# PROVISIONAL at serving time pending reviewer decision Q3.
MAX_AID_SHARE_OF_COA = 0.95
NPIR_INCOME_FLOOR = 1000
NPIR_CLIP_MAX = 5.0

# Ordered model inputs, by name. Serving aligns to the model manifest by name.
MODEL_FEATURES = [
    "is_in_state", "student_aid_index", "adjusted_gross_income", "first_gen", "pell_eligible",
    "hs_gpa", "sat_act_percentile", "institutional_tier", "cost_of_attendance", "miles_from_campus",
    "fafsa_month_sin", "fafsa_month_cos", "demonstrated_interest", "merit_scholarship_amt",
    "need_grant_amt", "net_price", "net_price_to_income_ratio", "financial_aid_discount_rate",
    "unmet_financial_need_gap", "engagement_velocity",
] + [f"urban_centric_locale_{c}" for c in LOCALE_DUMMY_CATEGORIES]

DERIVED_FIELDS = ["net_price", "net_price_to_income_ratio", "financial_aid_discount_rate", "unmet_financial_need_gap"]


class FeatureAlignmentError(ValueError):
    """Raised when produced features and expected model features differ by name."""


def derive(cost_of_attendance, merit, need, sai, agi):
    """Derived aid quantities, computed exactly as in training.

    Works on scalars or numpy arrays. Returns a dict with total_aid_package,
    net_price, net_price_to_income_ratio (raw, before log1p),
    financial_aid_discount_rate and unmet_financial_need_gap.
    """
    coa = np.asarray(cost_of_attendance, dtype=float)
    total = np.clip(np.asarray(merit, dtype=float) + np.asarray(need, dtype=float), 0,
                    coa * MAX_AID_SHARE_OF_COA).round(0)
    net_price = np.clip(coa - total, 0, None).round(0)
    npir = (coa - total) / np.clip(np.asarray(agi, dtype=float), NPIR_INCOME_FLOOR, None)
    npir = np.clip(npir, 0, NPIR_CLIP_MAX).round(4)
    fadr = (total / coa).round(4)
    ufng = np.clip(coa - (np.asarray(sai, dtype=float) + total), 0, None).round(0)
    out = {"total_aid_package": total, "net_price": net_price, "net_price_to_income_ratio": npir,
           "financial_aid_discount_rate": fadr, "unmet_financial_need_gap": ufng}
    if np.ndim(coa) == 0:
        out = {k: float(v) for k, v in out.items()}
    return out


def encode(df):
    """Encode raw applicant columns into model columns (tier code, locale dummies, log1p NPIR).

    Only transforms the columns present; never adds placeholder values.
    """
    out = df.copy()
    if "institutional_tier" in out.columns:
        out["institutional_tier"] = out["institutional_tier"].map(TIER_MAPPING)
    if "urban_centric_locale" in out.columns:
        locale = out.pop("urban_centric_locale")
        for cat in LOCALE_DUMMY_CATEGORIES:
            out[f"urban_centric_locale_{cat}"] = (locale == cat).astype(int)
    if "net_price_to_income_ratio" in out.columns:
        out["net_price_to_income_ratio"] = np.log1p(out["net_price_to_income_ratio"])
    return out


def check_alignment(produced_columns, expected_columns):
    """Raise FeatureAlignmentError unless both name sets are identical."""
    produced, expected = list(produced_columns), list(expected_columns)
    missing = [c for c in expected if c not in produced]
    extra = [c for c in produced if c not in expected]
    if missing or extra:
        raise FeatureAlignmentError(
            f"Feature mismatch between preprocessing and model: missing={missing} unexpected={extra}")


def align(df, expected_columns):
    """Return df with columns in the expected order, after an exact name check."""
    check_alignment(df.columns, expected_columns)
    return df[list(expected_columns)]
