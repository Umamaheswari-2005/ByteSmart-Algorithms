# ============================================================
# Converted from Google Colab / Jupyter Notebook via LLM
# Original file : Alumni-Donor-Propensity-Forecaster-synthetic-dataset-generator.ipynb
# LLM model     : openai/gpt-oss-120b
# Pipeline Step 1: Colab to Local
# ============================================================

"""
Standardized Pipeline Implementation
"""
import argparse
from pathlib import Path

# ----------------------------------------------------------------------
# Cell 1: Import the required libraries
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = ROOT / "data" / "Alumni-Donor-Propensity-Forecaster-synthetic-dataset.csv"
# ----------------------------------------------------------------------
# Cell 2: Generate a consistent synthetic alumni dataset
def generate_alumni_dataset(n=5000, random_state=42, reference_year=2026):
    rng = np.random.default_rng(random_state)
    latent_affinity = rng.normal(0, 1, n)
    latent_capacity = rng.normal(0, 1, n)

    graduation_year = rng.integers(1980, 2025, n)
    # Approximate age as years since graduation plus a plausible graduation age.
    age = np.clip(
        (reference_year - graduation_year) + rng.integers(21, 29, n),
        22, 80
    )

    events_attended = rng.binomial(10, 1 / (1 + np.exp(-(-0.1 + 0.55 * latent_affinity))), n)
    emails_received = rng.integers(5, 51, n)
    email_open_probability = 1 / (1 + np.exp(-(-0.25 + 0.65 * latent_affinity)))
    emails_opened = rng.binomial(emails_received, email_open_probability)
    newsletter_click_probability = 1 / (1 + np.exp(-(-1.0 + 0.45 * latent_affinity)))
    newsletter_clicks = rng.binomial(15, newsletter_click_probability)
    volunteer_probability = 1 / (1 + np.exp(-(-0.75 + 0.5 * latent_affinity)))
    volunteer_events = rng.binomial(5, volunteer_probability)
    historical_gift_probability = 1 / (1 + np.exp(-(-1.1 + 0.45 * latent_affinity + 0.35 * latent_capacity)))
    previous_donations = rng.binomial(5, historical_gift_probability)
    # Keep donation amount consistent with donation history.
    total_donation_amount = np.where(
        previous_donations > 0,
        np.maximum(100, rng.lognormal(mean=7.2 + 0.25 * latent_capacity, sigma=0.65, size=n).astype(int)),
        0
    )
    # Here donation_frequency is treated as a count and cannot exceed prior donations.
    donation_frequency = np.array([
        rng.integers(0, count + 1) for count in previous_donations
    ])
    # Use the maximum recency window for alumni who have never donated.
    days_since_last_donation = rng.integers(0, 1001, n)
    days_since_last_donation[previous_donations == 0] = 1000
    days_since_last_interaction = rng.integers(0, 501, n)

    data = pd.DataFrame({
        "alumni_id": np.arange(10001, 10001 + n),
        "graduation_year": graduation_year,
        "age": age,
        "events_attended": events_attended,
        "emails_received": emails_received,
        "emails_opened": emails_opened,
        "newsletter_clicks": newsletter_clicks,
        "volunteer_events": volunteer_events,
        "previous_donations": previous_donations,
        "total_donation_amount": total_donation_amount,
        "donation_frequency": donation_frequency,
        "days_since_last_donation": days_since_last_donation,
        "career_level": rng.choice(["Entry", "Mid", "Senior", "Executive"], n),
        "industry": rng.choice(["Technology", "Finance", "Healthcare", "Education", "Manufacturing", "Other"], n),
        "days_since_last_interaction": days_since_last_interaction,
    })

    # Development-only missingness: records with unavailable/incomplete source
    # coverage remain distinguishable from verified zero-gift histories.
    data["donation_history_status"] = np.where(previous_donations == 0, "verified_zero", "complete")
    unavailable = rng.random(n) < 0.02
    newly_onboarded = (~unavailable) & (rng.random(n) < 0.005)
    incomplete = (~unavailable) & (~newly_onboarded) & (rng.random(n) < 0.025)
    data.loc[unavailable, "donation_history_status"] = "unavailable"
    data.loc[newly_onboarded, "donation_history_status"] = "new_alumnus"
    data.loc[incomplete, "donation_history_status"] = "incomplete"
    missing_history = unavailable | newly_onboarded
    data.loc[missing_history, ["previous_donations", "total_donation_amount", "donation_frequency", "days_since_last_donation"]] = np.nan
    data.loc[incomplete, ["total_donation_amount", "days_since_last_donation"]] = np.nan
    data.loc[rng.random(n) < 0.02, "emails_opened"] = np.nan
    data.loc[rng.random(n) < 0.015, "volunteer_events"] = np.nan
    data.loc[rng.random(n) < 0.01, "career_level"] = None
    data.loc[rng.random(n) < 0.01, "industry"] = None

    # Simulated future outcome. A latent giving-capacity/affinity variable and
    # independent random shocks generate the outcome; current predictors are
    # correlated only indirectly through broad cohort variation and noise.
    # This is synthetic engineering data, never an institutional ground truth.
    cohort_effect = (graduation_year - 2002) / 22
    future_shock = rng.logistic(0, 1, n)
    eta = -1.35 + 0.65 * latent_affinity + 0.38 * latent_capacity + 0.12 * cohort_effect + future_shock * 0.35
    probability = 1 / (1 + np.exp(-eta))
    data["donated_next_12_months"] = (rng.random(n) < probability).astype(int)

    # Fail fast if a synthetic-data rule is accidentally broken later.
    assert (data.loc[data["emails_opened"].notna(), "emails_opened"] <= data.loc[data["emails_opened"].notna(), "emails_received"]).all()
    known_donations = data["previous_donations"].notna() & data["donation_frequency"].notna()
    assert (data.loc[known_donations, "donation_frequency"] <= data.loc[known_donations, "previous_donations"]).all()
    verified_zero = data["donation_history_status"] == "verified_zero"
    assert (data.loc[verified_zero, "total_donation_amount"] == 0).all()
    return data

# ----------------------------------------------------------------------
# STAGE 0 - ARGUMENTS / CONFIGURATION
def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate synthetic alumni donor data.")
    parser.add_argument("--students", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    if args.students < 2:
        parser.error("--students must be at least 2")
    return vars(args)

# ----------------------------------------------------------------------
# STAGE 1 - INPUT
def load_data(config):
    data = generate_alumni_dataset(n=config["students"], random_state=config["seed"])
    print("Dataset generated successfully!")

    # Cell 4: Validate dataset shape and columns, and display first 5 rows
    print("Dataset Shape:", data.shape)
    print("\nColumns in Dataset:")
    print(list(data.columns))
    print(data.head())  # display() converted to print()

    # Cell 5: Validate missing values, duplicates, business rules, and target distribution
    print("Missing Values:")
    print(data.isnull().sum())

    print("\nDuplicate Rows:", data.duplicated().sum())
    print("Emails opened greater than received:", (data["emails_opened"] > data["emails_received"]).sum())
    print("Donation frequency greater than previous donations:", (data["donation_frequency"] > data["previous_donations"]).sum())
    print("Donation amount present when verified-zero history has a nonzero amount:", (data.loc[data["donation_history_status"] == "verified_zero", "total_donation_amount"].notna() & (data.loc[data["donation_history_status"] == "verified_zero", "total_donation_amount"] != 0)).sum())

    print("\nTarget Class Distribution:")
    print(data["donated_next_12_months"].value_counts().sort_index())
    print("Target Class Proportions:")
    print(data["donated_next_12_months"].value_counts(normalize=True).sort_index().round(3))

    return data

# ----------------------------------------------------------------------
# STAGE 2 - PREPROCESSING / FEATURE ENGINEERING
def preprocess_data(raw_data, config):
    # No preprocessing needed for this synthetic dataset.
    processed_data = {"data": raw_data}
    return processed_data

# ----------------------------------------------------------------------
# STAGE 3 - INITIALIZATION / SETUP
def initialize(config, processed_data):
    # Propagate needed artifacts to state.
    state = {"data": processed_data["data"]}
    return state

# ----------------------------------------------------------------------
# STAGE 4 - CORE EXECUTION
def execute(state, processed_data, config):
    # No core execution beyond data generation; return empty results.
    results = {}
    return results

# ----------------------------------------------------------------------
# STAGE 5 - VALIDATION / EVALUATION
def evaluate(state, results, processed_data, config):
    # No evaluation logic defined in the original notebook.
    return {"status": "not_applicable"}

# ----------------------------------------------------------------------
# STAGE 6 - OUTPUT / PERSISTENCE
def generate_output(state, results, evaluation, config):
    # Cell 6: Save the generated dataset as a CSV file
    output_path = Path(config["out"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state["data"].to_csv(output_path, index=False)
    print(f"Dataset saved successfully to: {output_path}")

    # Cell 7: Download the saved CSV file directly to your local computer
    # The original Colab download command is omitted for local execution.
    # files.download("Alumni-Donor-Propensity-Forecaster-synthetic-dataset.csv")
    return {"output_path": output_path}

# ----------------------------------------------------------------------
# STAGE 7 - ORCHESTRATION
def main():
    config = parse_arguments()
    raw_data = load_data(config)
    processed_data = preprocess_data(raw_data, config)
    state = initialize(config, processed_data)
    results = execute(state, processed_data, config)
    evaluation = evaluate(state, results, processed_data, config)
    output = generate_output(state, results, evaluation, config)
    return output

if __name__ == "__main__":
    main()
