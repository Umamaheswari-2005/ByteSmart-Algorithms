"""Normalize the official section catalog into course-level records."""
from html import unescape
import hashlib
import json
from pathlib import Path
import re
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "course-catalog.csv"
OUTPUT = HERE / "exploratory-cold-star-recommender-engine-dataset.csv"

def clean(value):
    if pd.isna(value): return ""
    return re.sub(r"\s+", " ", unescape(str(value)).replace("\xa0", " ")).strip()

def preprocess(source=SOURCE, output=OUTPUT):
    df = pd.read_csv(source, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    for col in df.select_dtypes(include=["object", "str"]):
        df[col] = df[col].map(clean)
    if "Subject" in df:
        df["Subject"] = df["Subject"].str.upper().str.replace(r"\s+", "", regex=True)
    df = df.drop(columns=[c for c in ("Section Info", "Instructors") if c in df], errors="ignore")
    required = [c for c in ("Name", "Subject") if c in df]
    df = df[df[required].ne("").all(axis=1)] if required else df
    # Group section rows by the same identity fields used by the model. Credits
    # and delivery are descriptive attributes, not separate course identities.
    df["_name_key"] = df["Name"].map(lambda value: re.sub(r"\s+", " ", value.casefold()).strip())
    if "Description" in df:
        df["_description_key"] = df["Description"].map(lambda value: re.sub(r"\s+", " ", value.casefold()).strip())
    identity = [c for c in ("Year", "Term", "Subject", "Number", "_name_key", "_description_key") if c in df]
    aggregations = {}
    for column in df.columns:
        if column in identity:
            continue
        if column in {"Name", "Description"}:
            aggregations[column] = "first"
        else:
            aggregations[column] = lambda values: "; ".join(sorted(set(filter(None, values))))
    df = df.groupby(identity, dropna=False, as_index=False).agg(aggregations)
    df = df.drop(columns=["_name_key", "_description_key"], errors="ignore")
    df.to_csv(output, index=False, encoding="utf-8")
    manifest = {"source_file": Path(source).name, "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(), "catalog_file": Path(output).name, "catalog_sha256": hashlib.sha256(Path(output).read_bytes()).hexdigest(), "rows": len(df)}
    Path(output).with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return df

if __name__ == "__main__":
    frame = preprocess()
    print(f"Wrote {len(frame)} course records to {OUTPUT}")
