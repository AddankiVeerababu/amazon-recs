"""
Two-Tower Neural Network: a user-tower and item-tower each embed their
input into a shared latent space; score = dot product of the two
embeddings. This is the architecture behind most large-scale production
recommenders (YouTube, Google Play) -- at serving time, item embeddings
can be precomputed once and searched via fast nearest-neighbor lookup,
unlike LightGBM which needs a live feature row scored per candidate.

Usage:
    from src.models.two_tower import TwoTowerRecommender
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class InteractionDataset(Dataset):
    def __init__(self, user_idx: np.ndarray, item_idx: np.ndarray, labels: np.ndarray):
        self.user_idx = torch.as_tensor(user_idx, dtype=torch.long)
        self.item_idx = torch.as_tensor(item_idx, dtype=torch.long)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.user_idx[i], self.item_idx[i], self.labels[i]


class Tower(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embedding(idx)
        x = self.mlp(x)
        return F.normalize(x, dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 32):
        super().__init__()
        self.user_tower = Tower(num_users, embedding_dim)
        self.item_tower = Tower(num_items, embedding_dim)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        u = self.user_tower(user_idx)
        i = self.item_tower(item_idx)
        return (u * i).sum(dim=-1)


class TwoTowerRecommender:
    def __init__(self, embedding_dim: int = 32, epochs: int = 5, lr: float = 1e-3,
                 batch_size: int = 4096, neg_ratio: int = 4, like_threshold: float = 4.0):
        self.embedding_dim = embedding_dim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.neg_ratio = neg_ratio
        self.like_threshold = like_threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.user_id_to_idx_ = {}
        self.item_id_to_idx_ = {}
        self.idx_to_item_id_ = {}
        self.model_ = None
        self._item_embeddings = None

    def _prepare_training_data(self, ratings_df: pd.DataFrame):
        """
        Vectorized negative sampling -- learned from Finding 21: NEVER
        loop per-row/per-user in Python for something this size.
        Global random negative sampling (not per-user exclusion-checked)
        is the standard, fast approach for implicit two-tower training;
        a small fraction of "negatives" accidentally being true
        positives is an accepted, well-known approximation at this
        scale, not a bug.
        """
        positives = ratings_df[ratings_df["rating"] >= self.like_threshold].copy()
        positives["user_idx"] = positives["user_id"].map(self.user_id_to_idx_)
        positives["item_idx"] = positives["parent_asin"].map(self.item_id_to_idx_)
        positives = positives.dropna(subset=["user_idx", "item_idx"])

        n_pos = len(positives)
        n_items = len(self.item_id_to_idx_)

        neg_users = np.repeat(positives["user_idx"].values, self.neg_ratio)
        neg_items = np.random.randint(0, n_items, size=n_pos * self.neg_ratio)

        all_user_idx = np.concatenate([positives["user_idx"].values, neg_users]).astype(np.int64)
        all_item_idx = np.concatenate([positives["item_idx"].values, neg_items]).astype(np.int64)
        all_labels = np.concatenate([np.ones(n_pos), np.zeros(n_pos * self.neg_ratio)])

        return all_user_idx, all_item_idx, all_labels

    def fit(self, ratings_df: pd.DataFrame):
        user_ids = ratings_df["user_id"].unique()
        item_ids = ratings_df["parent_asin"].unique()
        self.user_id_to_idx_ = {u: i for i, u in enumerate(user_ids)}
        self.item_id_to_idx_ = {m: i for i, m in enumerate(item_ids)}
        self.idx_to_item_id_ = {i: m for m, i in self.item_id_to_idx_.items()}

        print("  Preparing training data (vectorized negative sampling)...")
        user_idx, item_idx, labels = self._prepare_training_data(ratings_df)
        print(f"  {len(labels)} training examples ({int(labels.sum())} positive, {int((1-labels).sum())} negative)")

        dataset = InteractionDataset(user_idx, item_idx, labels)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model_ = TwoTowerModel(len(user_ids), len(item_ids), self.embedding_dim).to(self.device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        loss_fn = nn.BCEWithLogitsLoss()

        self.model_.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            n_batches = 0
            for u, i, y in loader:
                u, i, y = u.to(self.device), i.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                scores = self.model_(u, i)
                loss = loss_fn(scores, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1
            print(f"  Epoch {epoch + 1}/{self.epochs}: loss={total_loss / n_batches:.4f}")

        self.model_.eval()
        with torch.no_grad():
            all_item_idx = torch.arange(len(item_ids), device=self.device)
            self._item_embeddings = self.model_.item_tower(all_item_idx)

        return self

    def recommend(self, user_id, k: int = 20, exclude: set = None) -> list:
        exclude = exclude or set()
        if user_id not in self.user_id_to_idx_:
            return []

        u_idx = torch.tensor([self.user_id_to_idx_[user_id]], device=self.device)
        with torch.no_grad():
            user_emb = self.model_.user_tower(u_idx)
            scores = (user_emb @ self._item_embeddings.T).squeeze(0)

        top_indices = torch.argsort(scores, descending=True).cpu().numpy()
        result = []
        for idx in top_indices:
            item_id = self.idx_to_item_id_[int(idx)]
            if item_id not in exclude:
                result.append(item_id)
            if len(result) >= k:
                break
        return result