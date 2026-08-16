"""
Load cleaned data (data/processed/*.parquet) into the Postgres
dimensional schema (fact_ratings, dim_movie, dim_user).

Usage (run one function at a time to verify each table independently):
    python -c "from src.data.load_to_postgres import load_dim_movie; load_dim_movie()"
    python -c "from src.data.load_to_postgres import load_dim_user; load_dim_user()"
    python -c "from src.data.load_to_postgres import load_fact_ratings; load_fact_ratings()"
"""
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

import os

# Defaults are correct for running on Windows (host machine, connecting
# to the Docker container's remapped port 5433). Inside the Airflow
# container, these are overridden via environment variables set in
# docker-compose.yml, since container-to-container networking uses the
# Docker service name ("postgres") and the container-internal port
# (5432), not the host-remapped port. Discovered via Finding 17 --
# psycopg2.OperationalError: connection refused when this file''s
# hardcoded localhost:5433 was used unchanged inside the Airflow task.
DB_PARAMS = dict(
    host=os.environ.get("RECS_DB_HOST", "localhost"),
    port=int(os.environ.get("RECS_DB_PORT", "5433")),
    dbname=os.environ.get("RECS_DB_NAME", "amazon_recs"),
    user=os.environ.get("RECS_DB_USER", "recs_user"),
    password=os.environ.get("RECS_DB_PASSWORD", "recs_password"),
)

def get_conn():
    return psycopg2.connect(**DB_PARAMS)

def load_dim_movie():
    print("Loading metadata_clean.parquet...")
    df = pd.read_parquet("data/processed/metadata_clean.parquet")
    print(f"Loaded {len(df)} rows, building records...")

    records = []
    for row in df.itertuples(index=False):
        records.append((
            row.parent_asin,
            row.title if isinstance(row.title, str) else None,
            row.main_category if isinstance(row.main_category, str) else None,
            float(row.average_rating) if pd.notnull(row.average_rating) else None,
            int(row.rating_number) if pd.notnull(row.rating_number) else None,
            float(row.price_clean) if pd.notnull(row.price_clean) else None,
            int(row.num_genres),
            list(row.genres) if row.genres is not None and len(row.genres) > 0 else [],
        ))

    print(f"Inserting {len(records)} rows into dim_movie...")
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE dim_movie CASCADE;")
            execute_values(
                cur,
                "INSERT INTO dim_movie "
                "(parent_asin, title, main_category, average_rating, rating_number, price, num_genres, genres) "
                "VALUES %s",
                records,
                page_size=5000,
            )
        conn.commit()
        print(f"Loaded {len(records)} rows into dim_movie")
    finally:
        conn.close()

def compute_activity_tier(num_ratings):
    if num_ratings >= 500:
        return "power_user"
    elif num_ratings >= 100:
        return "active"
    elif num_ratings >= 20:
        return "casual"
    return "new"

def get_first_genre(genres):
    """Return the first genre in an array-like (list or numpy array),
    or None if empty/missing. Deliberately checks len() rather than
    isinstance(genres, list) -- Parquet round-trips Python lists into
    numpy.ndarray, which isinstance(..., list) silently fails to catch
    (found via Finding 10 -- 100% null favorite_genre bug)."""
    if genres is None:
        return None
    if len(genres) == 0:
        return None
    return genres[0]

def load_dim_user():
    print("Loading ratings_clean.parquet to build user profiles...")
    ratings = pd.read_parquet("data/processed/ratings_clean.parquet")
    metadata = pd.read_parquet("data/processed/metadata_clean.parquet")[["parent_asin", "genres"]]

    print("Computing per-user stats...")
    user_stats = ratings.groupby("user_id").agg(
        num_ratings=("rating", "count"),
        avg_rating_given=("rating", "mean"),
    ).reset_index()

    print("Computing favorite genre per user (highest-rated item's first genre)...")
    top_rated = (
        ratings.sort_values("rating", ascending=False)
        .drop_duplicates(subset="user_id", keep="first")
        .merge(metadata, on="parent_asin", how="left")
    )
    top_rated["favorite_genre"] = top_rated["genres"].apply(get_first_genre)
    user_stats = user_stats.merge(top_rated[["user_id", "favorite_genre"]], on="user_id", how="left")
    user_stats["activity_tier"] = user_stats["num_ratings"].apply(compute_activity_tier)

    print(f"Built profiles for {len(user_stats)} users, inserting...")
    records = [
        (
            row.user_id,
            int(row.num_ratings),
            float(row.avg_rating_given),
            row.activity_tier,
            row.favorite_genre if isinstance(row.favorite_genre, str) else None,
        )
        for row in user_stats.itertuples(index=False)
    ]

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE dim_user;")
            execute_values(
                cur,
                "INSERT INTO dim_user "
                "(user_id, num_ratings, avg_rating_given, activity_tier, favorite_genre) "
                "VALUES %s",
                records,
                page_size=5000,
            )
        conn.commit()
        print(f"Loaded {len(records)} rows into dim_user")
    finally:
        conn.close()

def load_fact_ratings():
    print("Loading ratings_clean.parquet...")
    df = pd.read_parquet("data/processed/ratings_clean.parquet")
    print(f"Loaded {len(df)} rows, building records...")

    records = [
        (row.user_id, row.parent_asin, float(row.rating), row.timestamp, row.timestamp.date())
        for row in df.itertuples(index=False)
    ]

    print(f"Inserting {len(records)} rows into fact_ratings (this will take a while -- 7.4M rows)...")
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE fact_ratings;")
            execute_values(
                cur,
                "INSERT INTO fact_ratings (user_id, parent_asin, rating, rated_at, date_key) VALUES %s",
                records,
                page_size=10000,
            )
        conn.commit()
        print(f"Loaded {len(records)} rows into fact_ratings")
    finally:
        conn.close()

if __name__ == "__main__":
    load_dim_movie()
    load_dim_user()
    load_fact_ratings()
