"""
Trains and saves a popularity fallback list, used when the ALS model
has no embedding for a user (cold-start -- see Finding 23/25).

Filters to items with a real, non-null title -- an earlier version
picked purely by rating volume and surfaced items with missing titles
(confirmed via direct query: all 4 default fallback items had NULL
titles in dim_movie), which is useless for a real UI even though it
was a mathematically valid "popular item."

Usage:
    python -m src.models.train_popularity_fallback
"""
import json
import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine, text
import os

RATINGS_PATH = "data/processed/ratings_clean.parquet"
OUT_PATH = Path("models/popularity_fallback.json")

DB_HOST = os.environ.get("RECS_DB_HOST", "localhost")
DB_PORT = os.environ.get("RECS_DB_PORT", "5433")
DATABASE_URL = f"postgresql+psycopg2://recs_user:recs_password@{DB_HOST}:{DB_PORT}/amazon_recs"


def run(min_ratings: int = 50, top_n: int = 100):
    print("Loading ratings...")
    ratings = pd.read_parquet(RATINGS_PATH)

    print("Loading items WITH real titles from dim_movie...")
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        result = conn.execute(text("SELECT parent_asin FROM dim_movie WHERE title IS NOT NULL AND title != ''"))
        titled_items = {row[0] for row in result}
    print(f"{len(titled_items)} items have real titles")

    stats = ratings.groupby("parent_asin")["rating"].agg(["count", "mean"])
    stats = stats[stats["count"] >= min_ratings]
    stats = stats[stats.index.isin(titled_items)]  # the actual fix

    global_mean = ratings["rating"].mean()
    stats["score"] = (
        (stats["count"] / (stats["count"] + min_ratings)) * stats["mean"]
        + (min_ratings / (stats["count"] + min_ratings)) * global_mean
    )
    top_items = stats.sort_values("score", ascending=False).head(top_n).index.tolist()

    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(top_items, f)

    print(f"Saved {len(top_items)} fallback items (all with real titles) to {OUT_PATH}")
    print("Sample:", top_items[:5])


if __name__ == "__main__":
    run()