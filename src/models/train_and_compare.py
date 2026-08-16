"""
Trains and evaluates all 6 recommendation models on the same temporal
train/test split, logs to MLflow, writes a comparison table.

Usage:
    python -m src.models.train_and_compare
"""
import numpy as np
import pandas as pd
import mlflow
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from src.models.als_model import ALSRecommender
from src.models.lgbm_ranker import LightGBMRankerRecommender
from src.models.two_tower import TwoTowerRecommender

from src.models.evaluation import evaluate_model

RATINGS_PATH = "data/processed/ratings_clean.parquet"


def temporal_train_test_split(ratings: pd.DataFrame, test_frac: float = 0.2):
    ratings = ratings.sort_values("timestamp")
    cutoff_idx = int(len(ratings) * (1 - test_frac))
    cutoff_ts = ratings.iloc[cutoff_idx]["timestamp"]
    train = ratings[ratings["timestamp"] < cutoff_ts]
    test = ratings[ratings["timestamp"] >= cutoff_ts]
    return train, test


def build_relevance_sets(test_df: pd.DataFrame, like_threshold: float = 4.0) -> dict:
    liked = test_df[test_df["rating"] >= like_threshold]
    return liked.groupby("user_id")["parent_asin"].apply(set).to_dict()


class PopularityRecommender:
    def __init__(self, min_ratings: int = 20):
        self.min_ratings = min_ratings
        self.ranked_items_ = []

    def fit(self, ratings_df: pd.DataFrame):
        stats = ratings_df.groupby("parent_asin")["rating"].agg(["count", "mean"])
        stats = stats[stats["count"] >= self.min_ratings]
        global_mean = ratings_df["rating"].mean()
        stats["score"] = (
            (stats["count"] / (stats["count"] + self.min_ratings)) * stats["mean"]
            + (self.min_ratings / (stats["count"] + self.min_ratings)) * global_mean
        )
        self.ranked_items_ = stats.sort_values("score", ascending=False).index.tolist()
        return self

    def recommend(self, user_id, k: int = 20, exclude: set = None) -> list:
        exclude = exclude or set()
        return [m for m in self.ranked_items_ if m not in exclude][:k]


class ItemKNNRecommender:
    """
    Item-based collaborative filtering: find items similar to what a
    user already rated highly, using cosine similarity over the sparse
    user-item matrix. First genuinely PERSONALIZED model in the
    comparison -- expected to meaningfully beat the Popularity floor.
    """

    def __init__(self, n_neighbors: int = 20, min_item_ratings: int = 10):
        self.n_neighbors = n_neighbors
        self.min_item_ratings = min_item_ratings
        self.model_ = None
        self.item_ids_ = []
        self.item_id_to_idx_ = {}
        self.user_id_to_idx_ = {}
        self.user_item_matrix_ = None

    def fit(self, ratings_df: pd.DataFrame):
        # Filter to items with enough ratings -- keeps the similarity
        # matrix computation tractable and avoids noisy neighbors from
        # items with only 1-2 ratings.
        item_counts = ratings_df["parent_asin"].value_counts()
        valid_items = item_counts[item_counts >= self.min_item_ratings].index
        df = ratings_df[ratings_df["parent_asin"].isin(valid_items)]

        user_ids = df["user_id"].unique()
        item_ids = df["parent_asin"].unique()
        self.user_id_to_idx_ = {u: i for i, u in enumerate(user_ids)}
        self.item_id_to_idx_ = {m: i for i, m in enumerate(item_ids)}
        self.item_ids_ = list(item_ids)

        rows = df["user_id"].map(self.user_id_to_idx_)
        cols = df["parent_asin"].map(self.item_id_to_idx_)
        self.user_item_matrix_ = csr_matrix(
            (df["rating"], (rows, cols)), shape=(len(user_ids), len(item_ids))
        )

        self.model_ = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=-1)
        self.model_.fit(self.user_item_matrix_.T)
        return self

    def recommend(self, user_id, k: int = 20, exclude: set = None) -> list:
        exclude = exclude or set()
        if user_id not in self.user_id_to_idx_:
            return []

        u_idx = self.user_id_to_idx_[user_id]
        user_row = self.user_item_matrix_[u_idx].toarray().ravel()
        rated_indices = np.nonzero(user_row)[0]
        if len(rated_indices) == 0:
            return []

        top_rated = sorted(rated_indices, key=lambda i: -user_row[i])[:10]
        candidate_scores = {}
        for item_idx in top_rated:
            distances, neighbor_indices = self.model_.kneighbors(
                self.user_item_matrix_.T[item_idx], n_neighbors=self.n_neighbors + 1
            )
            for dist, n_idx in zip(distances.ravel(), neighbor_indices.ravel()):
                if n_idx == item_idx:
                    continue
                similarity = 1 - dist
                candidate_scores[n_idx] = candidate_scores.get(n_idx, 0) + similarity * user_row[item_idx]

        ranked = sorted(candidate_scores.items(), key=lambda kv: -kv[1])
        result = []
        for idx, _ in ranked:
            item_id = self.item_ids_[idx]
            if item_id not in exclude:
                result.append(item_id)
            if len(result) >= k:
                break
        return result


def run(sample_frac: float = None):
    mlflow.set_tracking_uri("http://localhost:5001")
    mlflow.set_experiment("amazon-recs")

    print("Loading ratings...")
    ratings = pd.read_parquet(RATINGS_PATH)

    if sample_frac:
        sampled_users = ratings["user_id"].drop_duplicates().sample(frac=sample_frac, random_state=42)
        ratings = ratings[ratings["user_id"].isin(sampled_users)]
        print(f"Sampled down to {len(ratings)} ratings ({sample_frac*100:.0f}% of users) for fast dev loop")

    print(f"Using {len(ratings)} ratings total")

    train_df, test_df = temporal_train_test_split(ratings)
    print(f"Train: {len(train_df)} rows, Test: {len(test_df)} rows")

    train_seen = train_df.groupby("user_id")["parent_asin"].apply(set).to_dict()
    relevant = build_relevance_sets(test_df)
    eval_users = list(relevant.keys())[:2000]
    print(f"Evaluating on {len(eval_users)} users")

    results = {}

    als_model = ALSRecommender(factors=64, iterations=15)

    models = {
        "popularity": PopularityRecommender(min_ratings=20),
        "item_knn": ItemKNNRecommender(n_neighbors=20, min_item_ratings=10),
        "als": als_model,
        "lightgbm": LightGBMRankerRecommender(als_model=als_model, n_negatives=4, candidate_pool_size=2000),
        "two_tower": TwoTowerRecommender(embedding_dim=32, epochs=5),
    }

    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        with mlflow.start_run(run_name=name):
            model.fit(train_df)
            print("Generating recommendations...")
            recs = {u: model.recommend(u, k=20, exclude=train_seen.get(u, set())) for u in eval_users}
            print("Evaluating...")
            metrics = evaluate_model(recs, relevant, k_values=(10, 20))
            for k, v in metrics.items():
                print(f"  {k}: {v}")
            mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in metrics.items() if isinstance(v, (int, float))})
            mlflow.log_param("model_type", name)
            results[name] = metrics

    comparison = pd.DataFrame(results).T.sort_values("ndcg@10", ascending=False)
    comparison.to_csv("models/model_comparison.csv")
    print("\n=== Comparison ===")
    print(comparison)

    return comparison


if __name__ == "__main__":
    run(sample_frac=0.1)