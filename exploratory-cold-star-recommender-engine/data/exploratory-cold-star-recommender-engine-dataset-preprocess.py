import pandas as pd
from pathlib import Path

# Get the folder where this script is located
folder_path = Path(__file__).resolve().parent

# Input and output file paths
input_file = folder_path / "course-catalog.csv"
output_file = folder_path / "exploratory-cold-star-recommender-engine-dataset.csv"

# Load dataset
df = pd.read_csv(input_file)

print("Original dataset shape:", df.shape)

# Remove unnecessary columns
columns_to_remove = ["Section Info", "Instructors"]
df.drop(
    columns=columns_to_remove,
    errors="ignore",
    inplace=True
)

# Clean column names
df.columns = df.columns.str.strip()

# Clean text fields
text_columns = df.select_dtypes(include=["object"]).columns

for column in text_columns:
    df[column] = df[column].map(
        lambda value: value.strip() if isinstance(value, str) else value
    )

# Replace empty strings with missing values
df.replace(r"^\s*$", pd.NA, regex=True, inplace=True)

# Remove exact duplicate rows
before_duplicates = len(df)
df.drop_duplicates(inplace=True)
duplicates_removed = before_duplicates - len(df)

# Handle missing descriptions using course title and subject
if "Description" in df.columns:
    missing_description = df["Description"].isna()

    if "Name" in df.columns and "Subject" in df.columns:
        df.loc[missing_description, "Description"] = (
            "Course about "
            + df.loc[missing_description, "Name"].fillna("Unknown course").astype(str)
            + " in "
            + df.loc[missing_description, "Subject"].fillna("Unknown subject").astype(str)
        )
    else:
        df.loc[missing_description, "Description"] = (
            df.loc[missing_description, "Name"].fillna("Unknown course")
            if "Name" in df.columns
            else "Unknown course"
        )

# Remove rows without essential course information
required_columns = [
    column for column in ["Name", "Subject"]
    if column in df.columns
]

if required_columns:
    df.dropna(subset=required_columns, inplace=True)

# Reset row numbering
df.reset_index(drop=True, inplace=True)

# Save the preprocessed dataset
df.to_csv(output_file, index=False, encoding="utf-8")

# Display preprocessing summary
print("\nPreprocessing completed successfully!")
print("Output file:", output_file)
print("Final dataset shape:", df.shape)
print("Exact duplicate rows removed:", duplicates_removed)
print("Removed columns:", columns_to_remove)
print("Remaining missing values:")
print(df.isnull().sum().to_string())

