"""
Trains the final ALS model on the FULL dataset (not a sample) and saves
it for serving via the API. ALS was chosen for serving over Item-KNN
(which scored slightly better offline) because it is far lighter to
serve: two small dense matrices vs. a full sparse similarity search at
request time -- a real production latency/memory tradeoff, documented
in docs/model_comparison.md.

Usage:
    python -m src.models.train_final_model
"""
import joblib
import pandas as pd
from pathlib import Path

from src.models.train_and_compare import ALSRecommender

RATINGS_PATH = "data/processed/ratings_clean.parquet"
MODEL_DIR = Path("models")


def run():
    MODEL_DIR.mkdir(exist_ok=True)
    print("Loading FULL ratings dataset...")
    ratings = pd.read_parquet(RATINGS_PATH)
    print(f"Training on {len(ratings)} ratings, {ratings['user_id'].nunique()} users, {ratings['parent_asin'].nunique()} items")

    model = ALSRecommender(factors=64, iterations=15)
    model.fit(ratings)

    out_path = MODEL_DIR / "als_production.joblib"
    joblib.dump(model, out_path)
    print(f"Saved production model to {out_path}")

    # Quick sanity check: recommend for one real user
    sample_user = ratings["user_id"].iloc[0]
    recs = model.recommend(sample_user, k=10)
    print(f"Sanity check -- recs for {sample_user}: {recs}")


if __name__ == "__main__":
    run()