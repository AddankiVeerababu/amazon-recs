"""
Validate the RAW ingested datasets (ratings + item metadata) against
schemas describing what we actually expect from the source, including
its quirks -- rating/timestamp stored as numeric-looking strings, and
price nulls disguised as the literal string "None".

Usage:
    python -m src.data.validate
"""
import pandera.pandas as pa
from pandera.pandas import Column, Check, DataFrameSchema
import pandas as pd

RATINGS_SCHEMA = DataFrameSchema(
    {
        "user_id": Column(str, nullable=False),
        "parent_asin": Column(str, nullable=False),
        "rating": Column(str, Check.isin(["1.0", "2.0", "3.0", "4.0", "5.0"]), nullable=False),
        "timestamp": Column(str, nullable=False),
    },
    strict=True,
)

METADATA_SCHEMA = DataFrameSchema(
    {
        "main_category": Column(str, nullable=True),
        "title": Column(str, nullable=True),
        "average_rating": Column(float, nullable=True),
        "rating_number": Column(float, nullable=True),
        "features": Column(object, nullable=True),
        "description": Column(object, nullable=True),
        "price": Column(str, nullable=False),  # "None" string, not a true null -- see eda_notes.md Finding 5
        "images": Column(object, nullable=False),
        "videos": Column(object, nullable=False),
        "store": Column(str, nullable=True),
        "categories": Column(object, nullable=True),
        "details": Column(str, nullable=False),
        "parent_asin": Column(str, nullable=False, unique=True),
        "bought_together": Column(str, nullable=True),
        "subtitle": Column(str, nullable=True),
        "author": Column(str, nullable=True),
    },
    strict=True,
)

def validate_ratings():
    print("Loading raw ratings...")
    df = pd.read_parquet("data/raw/movies_tv_ratings.parquet")
    print(f"Loaded {len(df)} rating rows, validating...")
    RATINGS_SCHEMA.validate(df, lazy=True)
    print("Ratings validation PASSED.")

def validate_metadata():
    print("Loading raw metadata...")
    df = pd.read_parquet("data/raw/movies_tv_metadata.parquet")
    print(f"Loaded {len(df)} metadata rows, validating...")
    METADATA_SCHEMA.validate(df, lazy=True)
    print("Metadata validation PASSED.")

def run():
    try:
        validate_ratings()
        validate_metadata()
    except pa.errors.SchemaErrors as exc:
        print("VALIDATION FAILED:")
        print(exc.failure_cases)
        raise

if __name__ == "__main__":
    run()
