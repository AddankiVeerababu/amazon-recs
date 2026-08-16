"""
Shared evaluation metrics for the 6-model recommender comparison.
Every model is scored with these same functions so results are
directly comparable.

Usage:
    from src.models.evaluation import evaluate_model
"""
import numpy as np


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    top_k = set(recommended[:k])
    return len(top_k & relevant) / len(relevant)


def ndcg_at_k(recommended: list, relevant: set, k: int) -> float:
    dcg = 0.0
    for i, item in enumerate(recommended[:k]):
        if item in relevant:
            dcg += 1.0 / np.log2(i + 2)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(recommended: list, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    hits, score = 0, 0.0
    for i, item in enumerate(recommended[:k]):
        if item in relevant:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(relevant), k)


def evaluate_model(user_recommendations: dict, user_relevant_items: dict, k_values=(10, 20)) -> dict:
    """
    user_recommendations: {user_id: [ranked item_ids]}
    user_relevant_items:  {user_id: {item_ids the user actually liked in the held-out test set}}
    """
    results = {}
    users = [u for u in user_recommendations if u in user_relevant_items and user_relevant_items[u]]

    for k in k_values:
        recalls = [recall_at_k(user_recommendations[u], user_relevant_items[u], k) for u in users]
        ndcgs = [ndcg_at_k(user_recommendations[u], user_relevant_items[u], k) for u in users]
        results[f"recall@{k}"] = float(np.mean(recalls)) if recalls else 0.0
        results[f"ndcg@{k}"] = float(np.mean(ndcgs)) if ndcgs else 0.0

    maps = [average_precision_at_k(user_recommendations[u], user_relevant_items[u], 10) for u in users]
    results["map@10"] = float(np.mean(maps)) if maps else 0.0
    results["num_users_evaluated"] = len(users)
    return results