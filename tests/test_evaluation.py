"""Unit tests for evaluation metrics -- run with: pytest tests/test_evaluation.py -v"""
import pytest
from src.models.evaluation import recall_at_k, ndcg_at_k, average_precision_at_k, evaluate_model


def test_recall_at_k_perfect_match():
    assert recall_at_k([1, 2, 3, 4, 5], {1, 2, 3}, k=5) == 1.0


def test_recall_at_k_partial_match():
    assert recall_at_k([1, 2, 3], {1, 2, 3, 4}, k=3) == pytest.approx(0.75)


def test_recall_at_k_empty_relevant():
    assert recall_at_k([1, 2, 3], set(), k=3) == 0.0


def test_ndcg_at_k_ranks_matter():
    relevant = {3}
    assert ndcg_at_k([3, 1, 2], relevant, k=3) > ndcg_at_k([1, 2, 3], relevant, k=3)


def test_average_precision_at_k():
    recommended = [1, 2, 3, 4]
    relevant = {1, 3}
    expected = (1 / 1 + 2 / 3) / 2
    assert average_precision_at_k(recommended, relevant, k=4) == pytest.approx(expected)


def test_evaluate_model_aggregates_across_users():
    recs = {1: [10, 20, 30], 2: [40, 50, 60]}
    relevant = {1: {10}, 2: {99}}
    result = evaluate_model(recs, relevant, k_values=(3,))
    assert result["recall@3"] == pytest.approx(0.5)
    assert result["num_users_evaluated"] == 2