"""
Preprocess the RAW validated datasets into clean, ML-ready versions.
Fixes every issue documented in docs/eda_notes.md:

Ratings:
  - rating: string -> float (Finding 1)
  - timestamp: string epoch-ms -> real datetime (Finding 2)

Metadata:
  - price: literal "None" string -> true NaN -> float (Finding 5)
  - categories: filtered to a manually-built genre whitelist (Finding 7)
  - details: JSON string -> re-serialized to a CLEAN JSON string (kept
    as a string, not a native dict/struct column) -- confirmed via
    direct inspection that 3 of 373 keys (Subtitles, Producers, Studio)
    have inconsistent value types across rows (sometimes a plain string,
    sometimes a list) which makes this field fundamentally unsuitable
    for a rigid columnar/struct type.
  - bought_together, author: dropped (~100% null, Finding 4)
  - title, store, description, features: mojibake/encoding fixed via
    ftfy (Finding 7); missing values flagged via companion _missing
    columns rather than silently left as NaN or dropped

Usage:
    python -m src.data.preprocess
"""
import json
import ftfy
import pandas as pd

GENRE_WHITELIST = {
    "Drama", "Comedy", "Action & Adventure", "Action", "Adventure",
    "Documentary", "Kids & Family", "Kids", "Horror", "Science Fiction",
    "Science Fiction & Fantasy", "Fantasy", "Anime", "Anime & Manga",
    "Animation", "Musicals", "Musicals & Performing Arts",
    "Music Videos & Concerts", "Romance", "Suspense",
    "Mystery & Thrillers", "Sports", "Westerns", "Foreign Films",
    "Art House & International", "Exercise & Fitness",
}

def null_report(df, label):
    print(f"\n--- Null report: {label} ---")
    print(df.isnull().mean().sort_values(ascending=False).to_string())

def preprocess_ratings():
    print("Loading raw ratings...")
    df = pd.read_parquet("data/raw/movies_tv_ratings.parquet")
    print(f"Loaded {len(df)} rows")

    df["rating"] = df["rating"].astype(float)
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="ms")

    null_report(df, "ratings (after cleaning)")

    df.to_parquet("data/processed/ratings_clean.parquet", index=False)
    print("Saved data/processed/ratings_clean.parquet")
    return df

def filter_to_genre_whitelist(categories):
    if categories is None:
        return []
    return [c for c in categories if c in GENRE_WHITELIST]

def parse_details(details_str):
    """Re-serialize details to a CLEAN JSON STRING, not a live dict.
    3 of 373 keys have inconsistent value types (str vs list) across
    rows, which pyarrow cannot represent as one rigid struct column."""
    try:
        result = json.loads(details_str)
        result = result if isinstance(result, dict) else {}
    except (json.JSONDecodeError, TypeError):
        result = {}
    return json.dumps(result)

def clean_scalar_text(value):
    if isinstance(value, str):
        return ftfy.fix_text(value).strip()
    return value

def clean_array_text(value):
    if value is None:
        return value
    try:
        return [ftfy.fix_text(str(v)).strip() if isinstance(v, str) else v for v in value]
    except TypeError:
        return value

def add_missing_flag(df, column):
    df[f"{column}_missing"] = df[column].isnull()
    return df

def preprocess_metadata():
    print("Loading raw metadata...")
    df = pd.read_parquet("data/raw/movies_tv_metadata.parquet")
    print(f"Loaded {len(df)} rows")

    null_report(df, "metadata (raw, before cleaning)")

    df["price_clean"] = df["price"].replace("None", pd.NA)
    df["price_clean"] = pd.to_numeric(df["price_clean"], errors="coerce")

    df["genres"] = df["categories"].apply(filter_to_genre_whitelist)
    df["num_genres"] = df["genres"].apply(len)
    print("Items with at least 1 recognized genre:", (df["num_genres"] > 0).sum(), "/", len(df))
    print("Items with zero recognized genres:", (df["num_genres"] == 0).sum())

    df["details_parsed"] = df["details"].apply(parse_details)

    for col in ["title", "store"]:
        df[col] = df[col].apply(clean_scalar_text)
    for col in ["description", "features"]:
        df[col] = df[col].apply(clean_array_text)

    for col in ["title", "store", "description", "features", "categories"]:
        df = add_missing_flag(df, col)

    df = df.drop(columns=["bought_together", "author"])

    null_report(df, "metadata (after cleaning)")

    df.to_parquet("data/processed/metadata_clean.parquet", index=False)
    print("Saved data/processed/metadata_clean.parquet")
    return df

def run():
    preprocess_ratings()
    preprocess_metadata()

if __name__ == "__main__":
    run()
