"""
Retrains ALS on the historical dataset PLUS live app_ratings from
Postgres, closing the loop between real user activity and the served
model. Without this, app_ratings are stored but never influence what
users actually see (documented gap, now closed).

App user IDs (integers, e.g. "2") are naturally distinct from
historical dataset user IDs (alphanumeric strings, e.g.
"AGXVBIUFLFGMVLATYXHJYL4A5Q7Q") -- no collision risk when merging.

Usage:
    python -m src.models.retrain_als
"""
import os
import joblib
import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine, text

from src.models.als_model import ALSRecommender

RATINGS_PATH = "data/processed/ratings_clean.parquet"
MODEL_PATH = Path("models/als_production.joblib")

DB_HOST = os.environ.get("RECS_DB_HOST", "localhost")
DB_PORT = os.environ.get("RECS_DB_PORT", "5433")
DATABASE_URL = f"postgresql+psycopg2://recs_user:recs_password@{DB_HOST}:{DB_PORT}/amazon_recs"


def load_app_ratings() -> pd.DataFrame:
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        result = conn.execute(text("SELECT user_id, parent_asin, rating, rated_at FROM app_ratings"))
        rows = result.fetchall()
    df = pd.DataFrame(rows, columns=["user_id", "parent_asin", "rating", "timestamp"])
    df["user_id"] = df["user_id"].astype(str)  # match historical dataset's string user_id type
    return df


def run():
    print("Loading historical ratings...")
    historical = pd.read_parquet(RATINGS_PATH)[["user_id", "parent_asin", "rating", "timestamp"]]
    print(f"  {len(historical)} historical ratings")

    print("Loading live app ratings from Postgres...")
    app_ratings = load_app_ratings()
    print(f"  {len(app_ratings)} live app ratings from {app_ratings['user_id'].nunique()} users")

    combined = pd.concat([historical, app_ratings], ignore_index=True)
    print(f"Combined training set: {len(combined)} ratings")

    print("Retraining ALS...")
    model = ALSRecommender(factors=64, iterations=15)
    model.fit(combined)

    joblib.dump(model, MODEL_PATH)
    print(f"Saved retrained model to {MODEL_PATH}")

    # Sanity check: does an app user (if any rated something) now get
    # real recommendations instead of empty results?
    if len(app_ratings) > 0:
        sample_app_user = app_ratings["user_id"].iloc[0]
        recs = model.recommend(sample_app_user, k=5)
        print(f"Sanity check -- recs for app user {sample_app_user}: {recs}")


if __name__ == "__main__":
    run()