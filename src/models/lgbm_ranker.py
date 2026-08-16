"""
LightGBM Ranker: learning-to-rank using engineered user/item features
PLUS a genuine collaborative-filtering signal (ALS embedding dot
product), added after diagnosing that popularity-only features caused
weak performance (see docs/eda_notes.md Finding 20).

Usage:
    from src.models.lgbm_ranker import LightGBMRankerRecommender
"""
import numpy as np
import pandas as pd
import lightgbm as lgb


def build_user_item_stats(train_df: pd.DataFrame):
    user_stats = train_df.groupby("user_id")["rating"].agg(
        user_num_ratings="count", user_avg_rating="mean"
    )
    item_stats = train_df.groupby("parent_asin")["rating"].agg(
        item_num_ratings="count", item_avg_rating="mean"
    )
    return user_stats, item_stats


class LightGBMRankerRecommender:
    FEATURE_COLS = [
        "user_num_ratings", "user_avg_rating",
        "item_num_ratings", "item_avg_rating",
        "als_score",
    ]

    def __init__(self, als_model=None, n_negatives: int = 4, candidate_pool_size: int = 2000, **lgb_params):
        """
        als_model: a FITTED ALSRecommender instance (see
        matrix_factorization pattern in train_and_compare.py). Its
        learned embeddings are used as a genuine collaborative-
        filtering feature -- see Finding 20 for why this was needed.
        """
        self.als_model = als_model
        self.n_negatives = n_negatives
        self.candidate_pool_size = candidate_pool_size
        default_params = dict(
            objective="lambdarank", metric="ndcg", n_estimators=200,
            learning_rate=0.05, num_leaves=31, random_state=42, verbosity=-1,
        )
        default_params.update(lgb_params)
        self.model_ = lgb.LGBMRanker(**default_params)
        self.user_stats_ = None
        self.item_stats_ = None
        self.candidate_pool_ = []

    def _als_scores_batch(self, df: pd.DataFrame) -> np.ndarray:
        """
        Vectorized ALS dot-product scores for an entire dataframe at
        once, instead of a per-row Python loop. The earlier row-by-row
        df.apply() version took 1076s to fit on just a 1% data sample
        (confirmed by direct timing, see docs/eda_notes.md Finding 21)
        -- fully impractical at real scale. This version does ONE
        vectorized lookup + ONE batched matrix multiply for the whole
        dataframe.
        """
        n = len(df)
        if self.als_model is None:
            return np.zeros(n)

        item_id_to_idx = {v: k for k, v in self.als_model.idx_to_item_id_.items()}

        u_idx = df["user_id"].map(self.als_model.user_id_to_idx_)
        i_idx = df["parent_asin"].map(item_id_to_idx)

        known = u_idx.notna() & i_idx.notna()
        scores = np.zeros(n)

        if known.any():
            u_idx_known = u_idx[known].astype(int).values
            i_idx_known = i_idx[known].astype(int).values
            user_vecs = self.als_model.model_.user_factors[u_idx_known]
            item_vecs = self.als_model.model_.item_factors[i_idx_known]
            # row-wise dot product for each (user, item) pair, vectorized
            dots = np.einsum("ij,ij->i", user_vecs, item_vecs)
            scores[known.values] = dots

        return scores

    def _build_training_set(self, train_df: pd.DataFrame):
        all_items = train_df["parent_asin"].unique()
        n_items = len(all_items)
        rows = []

        positives = train_df[["user_id", "parent_asin", "rating"]].values.tolist()
        rows.extend(tuple(r) for r in positives)

        for user_id, user_df in train_df.groupby("user_id"):
            seen = set(user_df["parent_asin"])
            n_needed = min(self.n_negatives * len(user_df), n_items - len(seen))
            if n_needed <= 0:
                continue

            collected = []
            attempts = 0
            while len(collected) < n_needed and attempts < 5:
                candidates = np.random.choice(all_items, size=n_needed * 2, replace=True)
                for c in candidates:
                    if c not in seen and c not in collected:
                        collected.append(c)
                        if len(collected) >= n_needed:
                            break
                attempts += 1

            for item in collected:
                rows.append((user_id, item, 0.0))

        training_df = pd.DataFrame(rows, columns=["user_id", "parent_asin", "label"])
        training_df = training_df.sort_values("user_id").reset_index(drop=True)
        return training_df

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.merge(self.user_stats_, on="user_id", how="left")
        df = df.merge(self.item_stats_, on="parent_asin", how="left")
        for col in ["user_num_ratings", "user_avg_rating", "item_num_ratings", "item_avg_rating"]:
            df[col] = df[col].fillna(0)
        df["als_score"] = self._als_scores_batch(df)
        return df

    def fit(self, train_df: pd.DataFrame):
        self.user_stats_, self.item_stats_ = build_user_item_stats(train_df)

        pop = train_df["parent_asin"].value_counts()
        self.candidate_pool_ = pop.head(self.candidate_pool_size).index.tolist()

        print("  Building training set with negative sampling...")
        training_df = self._build_training_set(train_df)
        print("  Adding features (including ALS embedding score)...")
        training_df = self._add_features(training_df)

        group_sizes = training_df.groupby("user_id", sort=False).size().tolist()

        print(f"  Training LightGBM on {len(training_df)} rows, {len(group_sizes)} groups...")
        self.model_.fit(training_df[self.FEATURE_COLS], training_df["label"], group=group_sizes)
        return self

    def recommend(self, user_id, k: int = 20, exclude: set = None) -> list:
        exclude = exclude or set()
        candidates = [c for c in self.candidate_pool_ if c not in exclude]
        if not candidates:
            return []

        cand_df = pd.DataFrame({"user_id": user_id, "parent_asin": candidates})
        cand_df = self._add_features(cand_df)

        scores = self.model_.predict(cand_df[self.FEATURE_COLS])
        ranked = cand_df.assign(score=scores).sort_values("score", ascending=False)
        return ranked["parent_asin"].head(k).tolist()