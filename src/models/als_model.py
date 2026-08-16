"""
ALS (Alternating Least Squares) recommender -- extracted into its own
lightweight module so it can be imported without pulling in mlflow
(and mlflow''s heavy dependency tree: Flask, SQLAlchemy, etc.) which
train_and_compare.py needs for experiment tracking but retrain_als.py
does not need at all. Avoids adding mlflow to the Airflow container
just to satisfy an unused import (see docs/eda_notes.md Finding 32).
"""
import pandas as pd
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares


class ALSRecommender:
    """
    Implicit-feedback matrix factorization via Alternating Least
    Squares. Treats any rating as a positive implicit signal
    (confidence weighted by rating magnitude) rather than modeling the
    exact rating value. This is the standard approach for fast
    candidate generation at scale -- also serves as the stage-1
    candidate generator in the planned two-stage production system
    (ALS narrows the full catalog to ~200 candidates, a reranker then
    orders the final top-k from those).
    """

    def __init__(self, factors: int = 64, regularization: float = 0.01, iterations: int = 15):
        self.model_ = AlternatingLeastSquares(
            factors=factors, regularization=regularization, iterations=iterations, random_state=42
        )
        self.user_id_to_idx_ = {}
        self.idx_to_item_id_ = {}
        self.user_item_matrix_ = None

    def fit(self, ratings_df: pd.DataFrame):
        user_ids = ratings_df["user_id"].unique()
        item_ids = ratings_df["parent_asin"].unique()
        self.user_id_to_idx_ = {u: i for i, u in enumerate(user_ids)}
        item_id_to_idx = {m: i for i, m in enumerate(item_ids)}
        self.idx_to_item_id_ = {i: m for m, i in item_id_to_idx.items()}

        rows = ratings_df["user_id"].map(self.user_id_to_idx_)
        cols = ratings_df["parent_asin"].map(item_id_to_idx)
        confidence = 1 + 4 * ratings_df["rating"].values
        self.user_item_matrix_ = csr_matrix(
            (confidence, (rows, cols)), shape=(len(user_ids), len(item_ids))
        )

        self.model_.fit(self.user_item_matrix_)
        return self

    def recommend(self, user_id, k: int = 20, exclude: set = None) -> list:
        if user_id not in self.user_id_to_idx_:
            return []
        u_idx = self.user_id_to_idx_[user_id]
        ids, scores = self.model_.recommend(
            u_idx, self.user_item_matrix_[u_idx], N=k, filter_already_liked_items=True
        )
        return [self.idx_to_item_id_[i] for i in ids]