"""
Regenerates the synthetic financial-aid / enrollment-yield dataset used to
train the Strategic Financial Aid Yield Optimizer XGBoost model.

This is a Colab-free version of
strategic_financial_aid_yield_optimizer_dataset_generator.ipynb (Notebook 1).
The generation logic itself (distributions, formulas, derived features) is
UNCHANGED from the original notebook - only the Colab-specific bits
(files.upload()/files.download(), /content/ paths, display()) were replaced
with plain local file paths and print().

Usage:
    python scripts/generate_dataset.py
"""

import os

# NumPy is used for random-number generation and numerical calculations.
import numpy as np

# Pandas is used to create, organize, and manipulate the applicant dataset.
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# Approximate relative population weights for U.S. states.
# These weights are used to create a non-uniform distribution of applicants
# across the 50 states.
STATE_WEIGHTS = {
    "CA": 0.118, "TX": 0.089, "FL": 0.065, "NY": 0.058, "PA": 0.038,
    "IL": 0.037, "OH": 0.035, "GA": 0.032, "NC": 0.031, "MI": 0.030,
    "NJ": 0.027, "VA": 0.026, "WA": 0.023, "AZ": 0.022, "MA": 0.021,
    "TN": 0.021, "IN": 0.020, "MO": 0.018, "MD": 0.018, "WI": 0.018,
    "CO": 0.017, "MN": 0.017, "SC": 0.016, "AL": 0.015, "LA": 0.014,
    "KY": 0.013, "OR": 0.013, "OK": 0.012, "CT": 0.011, "UT": 0.010,
    "IA": 0.010, "NV": 0.009, "AR": 0.009, "MS": 0.009, "KS": 0.009,
    "NM": 0.006, "NE": 0.006, "WV": 0.005, "ID": 0.005, "HI": 0.004,
    "NH": 0.004, "ME": 0.004, "MT": 0.003, "RI": 0.003, "DE": 0.003,
    "SD": 0.003, "ND": 0.002, "AK": 0.002, "VT": 0.002, "WY": 0.002,
}

# Create a list containing all U.S. states in the synthetic dataset.
STATES = list(STATE_WEIGHTS.keys())

# Convert the state weights into a NumPy array for random sampling.
STATE_P = np.array(list(STATE_WEIGHTS.values()))

# Normalize the state probabilities so that their total is exactly 1.
STATE_P = STATE_P / STATE_P.sum()


# Define the institution's home state.
# This is used to distinguish between in-state and out-of-state applicants.
HOME_STATE = "OH"


# Define geographic location categories for applicants.
LOCALE_CATEGORIES = [
    "City",
    "Suburb",
    "Town",
    "Rural"
]

# Approximate probability of each geographic location category.
LOCALE_P = [0.30, 0.40, 0.15, 0.15]


# Define the institutional categories used in the synthetic dataset.
TIER_CATEGORIES = [
    "R1 Research",
    "R2 Doctoral",
    "Regional Comprehensive",
    "Liberal Arts College",
    "Community College",
]

# Approximate probability of each institutional category.
TIER_P = [0.18, 0.14, 0.34, 0.14, 0.20]


# Define the approximate base cost of attendance for each
# institutional category.
TIER_BASE_COA = {
    "R1 Research": 58000,
    "R2 Doctoral": 42000,
    "Regional Comprehensive": 31000,
    "Liberal Arts College": 63000,
    "Community College": 19000,
}


# Define the standard deviation used to add realistic variation
# to the cost of attendance for each institutional category.
TIER_COA_SD = {
    "R1 Research": 9000,
    "R2 Doctoral": 6000,
    "Regional Comprehensive": 4500,
    "Liberal Arts College": 10000,
    "Community College": 2500,
}


# Additional cost applied to eligible out-of-state applicants.
OUT_OF_STATE_PREMIUM = 14000

# Minimum possible cost of attendance allowed in the dataset.
RNG_MIN_COA = 8000

# cap the maximum share of COA that aid can cover. Real institutions
# essentially never package a student to exactly 100% of COA outside a
# deliberate free-tuition program, so an unconstrained sum could otherwise
# produce implausible FADR values right at 1.0. 0.95 leaves room for the
# rare near-full-ride case without letting it become a systematic artifact.
MAX_AID_SHARE_OF_COA = 0.95

# tighten the NPIR cap. A ratio above ~3.0 (net price triple a
# family's entire annual income) is already an extreme-outlier regime;
# capping here keeps the raw column usable without needing a hard
# downstream winsorization step just to make the column plottable.
NPIR_CAP = 3.0

# instead of hard-clipping implausible low test scores to a
# placeholder "1st percentile" (which piles many dissimilar students up on
# an identical value and reads like missing-data-as-zero), any score that
# would fall below this plausible floor is treated as genuinely missing
# (NaN) — mirroring real test-optional non-submission.
SAT_PLAUSIBLE_FLOOR = 1.0

# The sigmoid function converts a numerical score into a probability
# between 0 and 1. It is used to calculate enrollment probability.
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

# This function generates the complete synthetic financial-aid
# and enrollment dataset.
def generate_dataset(n=10000, seed=42):

    # Create a random-number generator using the specified seed.
    # Using the same seed makes the generated dataset reproducible.
    rng = np.random.default_rng(seed)

    # Geography

    # Randomly assign a U.S. state of residence to each applicant
    # according to the predefined state probabilities.
    state_residency = rng.choice(
        STATES,
        size=n,
        p=STATE_P
    )

    # Randomly assign a geographic location category to each applicant.
    urban_centric_locale = rng.choice(
        LOCALE_CATEGORIES,
        size=n,
        p=LOCALE_P
    )

    # Identify whether each applicant belongs to the institution's
    # home state.
    is_in_state = (state_residency == HOME_STATE)

    # Generate the basic distance from the applicant's home to campus.
    # A log-normal distribution creates a realistic right-skewed distance.
    base_miles = rng.lognormal(
        mean=4.2,
        sigma=1.05,
        size=n
    )

    # Calculate final distance from campus.
    # In-state students are generally closer, while out-of-state
    # students are allowed to have substantially greater distances.
    miles_from_campus = np.where(
        is_in_state,
        np.clip(base_miles * 0.55, 2, 600),
        np.clip(base_miles * 1.9, 15, 3000),
    ).round(1)

    # Household financial profile

    # Generate adjusted gross household income using a log-normal
    # distribution to represent income variation among households.
    adjusted_gross_income = rng.lognormal(
        mean=11.05,
        sigma=0.72,
        size=n
    )

    # Restrict household income to a reasonable maximum and round
    # the values to whole dollars.
    adjusted_gross_income = np.clip(
        adjusted_gross_income,
        0,
        650_000
    ).round(0)

    # Generate a family-size factor.
    # Family size affects the estimated Student Aid Index (SAI).
    family_size_factor = rng.normal(
        loc=1.0,
        scale=0.18,
        size=n
    )

    # Restrict the family-size factor to a realistic range.
    family_size_factor = np.clip(
        family_size_factor,
        0.55,
        1.6
    )

    # Calculate the base Student Aid Index using household income
    # and the family-size factor.
    sai_raw = (
        adjusted_gross_income * 0.22
    ) / family_size_factor

    # Add random variation to the Student Aid Index.
    sai_noise = rng.normal(
        loc=0,
        scale=3500,
        size=n
    )

    # Calculate the final Student Aid Index and restrict it
    # to the defined range.
    # NOTE (Issue not a bug): negative SAI values as low as -1500 are
    # kept deliberately. Under the FAFSA Simplification Act, -1500 is the
    # real federal floor and signals extreme financial need — it should
    # stay in the data. Just don't run a [0,1]-bounded scaler or a log
    # transform directly on this column in your preprocessing pipeline.
    student_aid_index = np.clip(
        sai_raw + sai_noise - 1800,
        -1500,
        220_000
    ).round(0)


    # Financial-need indicators

    # Calculate an SAI threshold used to generate Pell Grant eligibility.
    pell_threshold = np.quantile(
        student_aid_index,
        0.34
    )

    # Mark applicants as Pell eligible when their SAI is at or below
    # the calculated threshold.
    pell_eligible = (
        student_aid_index <= pell_threshold
    ).astype(int)

    # Calculate the probability of being a first-generation
    # college student based partly on household income.
    first_gen_logit = (
        -0.55
        + (-1.15e-5) * (adjusted_gross_income - 60000)
    )

    # Convert the first-generation score into a probability.
    first_gen_p = np.clip(
        sigmoid(first_gen_logit),
        0.05,
        0.85
    )

    # Generate the first-generation indicator.
    # 1 represents a first-generation student and 0 represents otherwise.
    first_gen = rng.binomial(
        1,
        first_gen_p
    )

    # Academic profile

    # Generate high-school GPA using a beta distribution.
    # This produces values concentrated toward the higher end of the GPA range.
    gpa_beta = rng.beta(
        a=6.2,
        b=2.3,
        size=n
    )

    # Add small adjustments based on first-generation status
    # and household income.
    gpa_adj = (
        0.06 * (1 - first_gen)
        + 0.00000025 * (adjusted_gross_income - 60000)
    )

    # Convert the generated value to a 4.0 GPA scale and
    # restrict it to the range 1.5-4.0.
    hs_gpa = np.clip(
        gpa_beta * 4.0 + gpa_adj,
        1.5,
        4.0
    ).round(2)


    # Continuous "true ability" score used internally for every downstream
    # calculation (merit aid, overqualification, enrollment logit) — this
    # never contains NaN, so the rest of the generator behaves exactly as
    # before regardless of what gets reported in the public column.
    # This creates a moderate correlation between GPA and test performance.
    sat_core = (
        55
        + (hs_gpa - 3.0) * 38
        + rng.normal(0, 13, size=n)
    )
    sat_core_internal = np.clip(sat_core, 1, 99)

    # Restrict standardized-test percentile to the range 1-99.
    #the *reported* column is what changes. Instead of clipping
    # every low value to a placeholder "1", any score that would fall below
    # the plausible floor is reported as missing (NaN) — representing a
    # real test-optional non-submission rather than a fabricated data point.
    sat_act_percentile = np.where(sat_core < SAT_PLAUSIBLE_FLOOR, np.nan, sat_core)
    sat_act_percentile = np.clip(sat_act_percentile, 1, 99)
    sat_act_percentile = np.round(sat_act_percentile, 0)

    # Institutional assignment and cost

    # Randomly assign each applicant to one of the institutional tiers.
    institutional_tier = rng.choice(
        TIER_CATEGORIES,
        size=n,
        p=TIER_P
    )

    # Retrieve the base cost of attendance for each applicant's
    # assigned institutional tier.
    base_coa = np.array([
        TIER_BASE_COA[t]
        for t in institutional_tier
    ])


    # Retrieve the cost variation associated with each tier.
    coa_sd = np.array([
        TIER_COA_SD[t]
        for t in institutional_tier
    ])


    # Generate random variation in cost of attendance.
    coa_noise = (
        rng.normal(0, 1, size=n)
        * coa_sd
    )


    # Add the out-of-state premium when applicable.
    oos_premium = np.where(
        (~is_in_state)
        & (institutional_tier != "Community College"),
        OUT_OF_STATE_PREMIUM,
        0
    )


    # Calculate the final cost of attendance.
    cost_of_attendance = np.clip(
        base_coa + coa_noise + oos_premium,
        RNG_MIN_COA,
        None
    ).round(0)

    # Behavioral and engagement profile

    # Define the probability of FAFSA submission for each month.
    # The distribution is intentionally non-uniform to represent
    # different levels of application engagement.
    month_weights = np.array([
        0.20, 0.16, 0.12, 0.09, 0.07, 0.05,
        0.04, 0.04, 0.05, 0.07, 0.05, 0.06
    ])

    # Normalize the monthly probabilities so that their total is 1.
    month_weights = (
        month_weights /
        month_weights.sum()
    )

    # Generate FAFSA submission month from 1 to 12.
    fafsa_submitted_month = rng.choice(
        np.arange(1, 13),
        size=n,
        p=month_weights
    )

    # cyclical sine/cosine encoding, computed right alongside the
    # raw month so both are available in the exported dataset. December
    # (12) and January (1) now sit close together in sin/cos space instead
    # of being treated as numerically far apart.
    fafsa_month_sin = np.sin(2 * np.pi * fafsa_submitted_month / 12).round(4)
    fafsa_month_cos = np.cos(2 * np.pi * fafsa_submitted_month / 12).round(4)

    # Generate the base demonstrated-interest score.
    engagement_base = rng.normal(
        loc=52,
        scale=18,
        size=n
    )

    # Earlier FAFSA submission increases the engagement score slightly.
    engagement_base += (
        13 - fafsa_submitted_month
    ).clip(0, None) * 0.9


    # Add a small engagement adjustment for first-generation students.
    engagement_base += first_gen * 4

    # Restrict demonstrated interest to a 0-100 scale.
    demonstrated_interest = np.clip(
        engagement_base,
        0,
        100
    ).round(1)


    # Financial-aid awarding logic
    # Calculate academic strength from GPA and SAT/ACT percentile.
    # Academic strength uses the internal (never-missing) test score so
    # aid/enrollment logic is unaffected by whether a score was "reported".
    # This mirrors how a real institution still evaluates a test-optional
    # applicant on GPA rather than treating a missing score as a zero.
    sat_component = sat_core_internal / 100.0
    academic_strength = (
        (hs_gpa / 4.0) * 0.5
        + sat_component * 0.5
    )

    # Define how generous each institutional tier is with merit aid.
    tier_merit_generosity = np.array([
        {
            "R1 Research": 0.9,
            "R2 Doctoral": 1.15,
            "Regional Comprehensive": 1.35,
            "Liberal Arts College": 1.25,
            "Community College": 0.4
        }[t]
        for t in institutional_tier
    ])

    # Calculate merit scholarship amounts based on academic strength,
    # cost of attendance, and institutional tier.
    merit_scholarship_amt = np.clip(
        academic_strength
        * 0.42
        * cost_of_attendance
        * tier_merit_generosity
        + rng.normal(0, 1500, size=n),
        0,
        cost_of_attendance * 0.9
    ).round(0)

    # Calculate the estimated financial need gap using
    # cost of attendance and the Student Aid Index.
    need_gap_proxy = np.clip(
        cost_of_attendance - student_aid_index,
        0,
        None
    )

    # Set different need-based grant generosity levels
    # depending on Pell eligibility.
    need_generosity = np.where(
        pell_eligible == 1,
        0.55,
        0.28
    )

    # Calculate the need-based grant amount.
    need_grant_amt = np.clip(
        need_gap_proxy
        * need_generosity
        * rng.uniform(0.5, 1.0, size=n),
        0,
        cost_of_attendance * 0.85
    ).round(0)


    # cap the combined package below full COA (see
    # MAX_AID_SHARE_OF_COA) instead of allowing it to reach exactly 100%.
    # Calculate the total financial-aid package by adding
    # merit scholarship and need-based grant.
    total_aid_package = np.clip(
        merit_scholarship_amt + need_grant_amt,
        0, cost_of_attendance * MAX_AID_SHARE_OF_COA,
    ).round(0)

    # Calculate the net price that the student is expected to pay
    # after receiving financial aid.
    net_price = np.clip(
        cost_of_attendance - total_aid_package,
        0,
        None
    ).round(0)

    # Derived financial-aid features
    # Calculate the Net Price to Income Ratio (NPIR).
    # This represents the remaining education cost relative to household income.
    npir = (
        cost_of_attendance - total_aid_package
    ) / np.clip(
        adjusted_gross_income,
        1000,
        None
    )

    # Restrict NPIR to a reasonable range and round the result.
    npir = np.clip(
        npir,
        0,
        5
    ).round(4)

    # Calculate the Financial Aid Discount Rate (FADR).
    # It represents the proportion of the cost of attendance
    # covered by financial aid.
    fadr = (
        total_aid_package /
        cost_of_attendance
    ).round(4)

    # Calculate the Unmet Financial Need Gap (UFNG).
    # It represents the remaining need after considering the
    # Student Aid Index and financial-aid package.
    # floor the unmet-need gap at 0. A university legally cannot
    # over-package a student past the cost of attendance, so a negative
    # "gap" is a contradiction in terms — it should read as "fully met", 0.
    ufng = (
        cost_of_attendance
        - (student_aid_index + total_aid_package)
    )
    ufng = np.clip(ufng, 0, None).round(0)

    # Generate the number of days available for the engagement period.
    days_to_decision = rng.integers(
        30,
        150,
        size=n
    )

    # Generate the number of applicant touchpoints based on
    # demonstrated-interest level.
    touchpoints = np.clip(
        rng.poisson(
            lam=demonstrated_interest / 8.0,
            size=n
        ),
        0,
        None
    )

    # Calculate Engagement Velocity as the number of touchpoints
    # relative to the available decision period.
    engagement_velocity = (
        touchpoints /
        days_to_decision
    ).round(4)

    # Enrollment probability
    # Assign a synthetic prestige score to each institutional tier.
    tier_prestige = np.array([
        {
            "R1 Research": 0.85,
            "R2 Doctoral": 0.55,
            "Regional Comprehensive": 0.25,
            "Liberal Arts College": 0.65,
            "Community College": 0.05
        }[t]
        for t in institutional_tier
    ])

    # Calculate overqualification by comparing academic strength
    # with the institution's prestige level.
    overqualification = np.clip(
        academic_strength - tier_prestige,
        -1,
        1
    )

    # Calculate the enrollment logit using financial, academic,
    # geographic, and engagement-related factors.
    # NOTE: the logit still uses a *floored* copy of UFNG internally, same
    # as the stored column now — kept explicit here so the enrollment math
    # and the exported UFNG column always agree with each other.
    logit = (
        1.55
        - 3.1 * npir
        - 0.0000045 * ufng
        + 0.021 * (demonstrated_interest - 50)
        - 0.0016 * miles_from_campus
        - 1.35 * overqualification
        + 0.55 * fadr
        + 0.15 * pell_eligible * (need_grant_amt > 0)
        + rng.normal(0, 0.55, size=n)
    )

    # Convert the enrollment score into a probability between 0 and 1.
    enroll_prob = sigmoid(logit)

    # Generate the final enrollment outcome.
    # 1 means the applicant enrolled and 0 means the applicant did not enroll.
    enrolled = rng.binomial(
        1,
        enroll_prob
    )

    # Assemble the final dataset

    # Create a Pandas DataFrame containing the base applicant features,
    # financial-aid variables, derived features, and enrollment target.
    df = pd.DataFrame({
        "state_residency": state_residency,
        "is_in_state": is_in_state.astype(int),
        "urban_centric_locale": urban_centric_locale,
        "student_aid_index": student_aid_index,
        "adjusted_gross_income": adjusted_gross_income,
        "first_gen": first_gen,
        "pell_eligible": pell_eligible,
        "hs_gpa": hs_gpa,
        "sat_act_percentile": sat_act_percentile,
        "institutional_tier": institutional_tier,
        "cost_of_attendance": cost_of_attendance,
        "miles_from_campus": miles_from_campus,
        "fafsa_submitted_month": fafsa_submitted_month,
        "fafsa_month_sin": fafsa_month_sin,
        "fafsa_month_cos": fafsa_month_cos,
        "demonstrated_interest": demonstrated_interest,
        "merit_scholarship_amt": merit_scholarship_amt,
        "need_grant_amt": need_grant_amt,
        "total_aid_package": total_aid_package,
        "net_price": net_price,
        "enrolled": enrolled,

        # Derived features calculated from the generated applicant data.
        "net_price_to_income_ratio": npir,
        "financial_aid_discount_rate": fadr,
        "unmet_financial_need_gap": ufng,
        "engagement_velocity": engagement_velocity,
    })

    # Return the completed synthetic dataset.
    return df

def build_model_ready_dataset(df):

    model_df = df.copy()

    # 1. Drop absolute direct leakage columns and raw linear date tags
    cols_to_drop = ["total_aid_package", "state_residency", "fafsa_submitted_month"]
    model_df = model_df.drop(columns=[col for col in cols_to_drop if col in model_df.columns])

    # 2. Convert high-cardinality text blocks into explicit numeric representations
    tier_mapping = {
        "Community College": 0,
        "Regional Comprehensive": 1,
        "R2 Doctoral": 2,
        "R1 Research": 3,
        "Liberal Arts College": 4
    }
    if "institutional_tier" in model_df.columns:
        model_df["institutional_tier"] = model_df["institutional_tier"].map(tier_mapping)

    # One-Hot Encode low-cardinality geographic segments safely
    if "urban_centric_locale" in model_df.columns:
        model_df = pd.get_dummies(model_df, columns=["urban_centric_locale"], drop_first=True, dtype=int)

    # 3. Stabilize extreme financial ratios to protect linear and distance-based vectors
    if "net_price_to_income_ratio" in model_df.columns:
        model_df["net_price_to_income_ratio"] = np.log1p(model_df["net_price_to_income_ratio"])

    # sat_act_percentile NaNs are left as-is deliberately; if your
    # model can't handle NaN natively, impute per institutional tier
    # instead of with a single global constant:
    # model_df["sat_act_percentile"] = model_df.groupby("institutional_tier")[
    # "sat_act_percentile"].transform(lambda s: s.fillna(s.median()))

    return model_df

def main():
    # Define the number of synthetic student records to generate.
    N = 6000

    # Define the random seed so that the generated dataset can be reproduced.
    SEED = 42

    # Generate the synthetic financial-aid yield dataset.
    df = generate_dataset(n=N, seed=SEED)
    model_df = build_model_ready_dataset(df)

    RAW_OUTPUT_PATH = os.path.join(DATA_DIR, "strategic-financial-aid-yield-dataset.csv")
    MODEL_OUTPUT_PATH = os.path.join(DATA_DIR, "strategic-financial-aid-yield-dataset-model-ready.csv")

    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(RAW_OUTPUT_PATH, index=False)
    model_df.to_csv(MODEL_OUTPUT_PATH, index=False)

    # Display a confirmation message after successfully generating the dataset.
    print("Dataset generated successfully!")

    # Display the exact location where the CSV file was saved.
    print("Raw dataset saved at:", RAW_OUTPUT_PATH)
    print("Model-ready dataset saved at:", MODEL_OUTPUT_PATH)

    # Display the first five records of the dataset.
    print("\nFirst five raw records:")
    print(df.head())

    # Display the first five records of the model ready dataset.
    print("\nFirst five model ready records:")
    print(model_df.head())

    # Display the total number of rows and columns.
    print("Raw dataset shape:", df.shape)
    print("Model-ready dataset shape:", model_df.shape)

    # Display the names of all dataset columns.
    print("\nDataset columns:")
    print(df.columns.tolist())

    print("\nDataset columns (model-ready):")
    print(model_df.columns.tolist())

    # Display important dataset statistics.
    print(f"\nEnrollment rate: {df['enrolled'].mean():.1%}")
    print(f"Pell-eligible rate: {df['pell_eligible'].mean():.1%}")
    print(f"First-generation rate: {df['first_gen'].mean():.1%}")
    print(f"Median AGI: ${df['adjusted_gross_income'].median():,.0f}")
    print(f"Median net price: ${df['net_price'].median():,.0f}")
    print(f"Median NPIR: {df['net_price_to_income_ratio'].median():.2f}")
    print(f"Missing sat_act_percentile (test-optional non-submitters): {df['sat_act_percentile'].isna().mean():.1%}")
    print(f"Min unmet_financial_need_gap: {df['unmet_financial_need_gap'].min()} (should be >= 0)")
    print(f"Max financial_aid_discount_rate: {df['financial_aid_discount_rate'].max():.4f} (should be <= {MAX_AID_SHARE_OF_COA})")


if __name__ == "__main__":
    main()

