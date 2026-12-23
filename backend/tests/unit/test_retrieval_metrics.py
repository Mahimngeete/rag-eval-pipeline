"""Retrieval metrics against values calculated by hand (worked arithmetic in comments)."""

from __future__ import annotations

import math

import pytest

from app.services.evaluation import retrieval_metrics as rm

# Ranked list of 5 retrieved items with graded relevance; 3 relevant items exist in total
# (grades 2, 1 and 3 - the grade-3 item was never retrieved).
GRADES = [0, 2, 0, 1, 0]
IDEAL = [2, 1, 3]


def approx(x: float) -> object:
    return pytest.approx(x, abs=1e-6)


def test_hand_calculated_at_5():
    k = 5
    assert rm.hit_at_k(GRADES, IDEAL, k) == 1.0
    assert rm.precision_at_k(GRADES, IDEAL, k) == approx(2 / 5)  # 2 relevant in top 5
    assert rm.recall_at_k(GRADES, IDEAL, k) == approx(2 / 3)  # of R = 3
    assert rm.reciprocal_rank(GRADES, IDEAL, k) == approx(1 / 2)  # first relevant at rank 2
    # AP@5 = (P@2 * 1 + P@4 * 1) / min(R, k) = (1/2 + 2/4) / 3 = 1/3
    assert rm.average_precision(GRADES, IDEAL, k) == approx(1 / 3)
    # DCG = (2^2-1)/log2(3) + (2^1-1)/log2(5);  IDCG = (2^3-1)/log2(2) + 3/log2(3) + 1/log2(4)
    dcg = 3 / math.log2(3) + 1 / math.log2(5)
    idcg = 7 / 1 + 3 / math.log2(3) + 1 / 2
    assert rm.ndcg_at_k(GRADES, IDEAL, k) == approx(dcg / idcg)
    assert rm.ndcg_at_k(GRADES, IDEAL, k) == approx(0.247367)


def test_hand_calculated_at_1_and_3():
    assert rm.compute_all(GRADES, IDEAL, [1]) == {
        "hit@1": 0.0,
        "precision@1": 0.0,
        "recall@1": 0.0,
        "mrr@1": 0.0,
        "map@1": 0.0,
        "ndcg@1": 0.0,
    }
    k3 = rm.compute_all(GRADES, IDEAL, [3])
    assert k3["hit@3"] == 1.0
    assert k3["precision@3"] == approx(1 / 3)
    assert k3["recall@3"] == approx(1 / 3)
    assert k3["mrr@3"] == approx(0.5)
    assert k3["map@3"] == approx((1 / 2) / 3)  # only P@2 counts, normalised by min(3, 3)
    assert k3["ndcg@3"] == approx((3 / math.log2(3)) / (7 + 3 / math.log2(3) + 0.5))


def test_perfect_ranking_scores_one():
    grades = [3, 2, 1]
    for name, fn in rm.METRICS.items():
        assert fn(grades, [1, 2, 3], 3) == approx(1.0), name


def test_fewer_results_than_k_count_as_misses():
    # Only one item retrieved, and it is the only relevant one.
    assert rm.precision_at_k([1], [1], 3) == approx(1 / 3)  # denominator stays k
    assert rm.recall_at_k([1], [1], 3) == 1.0
    assert rm.average_precision([1], [1], 3) == 1.0  # min(R=1, k=3) = 1
    assert rm.ndcg_at_k([1], [1], 3) == 1.0
    assert rm.hit_at_k([], [1], 3) == 0.0


def test_graded_ndcg_rewards_putting_the_best_item_first():
    better = rm.ndcg_at_k([3, 1], [3, 1], 2)
    worse = rm.ndcg_at_k([1, 3], [3, 1], 2)
    assert better == 1.0 and worse < better
    # Binary metrics cannot tell the two rankings apart - that is what NDCG is for.
    assert rm.precision_at_k([3, 1], [3, 1], 2) == rm.precision_at_k([1, 3], [3, 1], 2)


def test_map_uses_min_r_k_normalisation():
    # R = 5 relevant items but k = 2: a perfect top-2 must score 1, not 2/5.
    assert rm.average_precision([1, 1], [1] * 5, 2) == 1.0


def test_undefined_without_relevant_items_or_bad_k():
    with pytest.raises(rm.UndefinedMetricError):
        rm.precision_at_k([0, 0], [], 2)
    with pytest.raises(rm.UndefinedMetricError):
        rm.hit_at_k([1], [0, 0], 1)  # grade-0 items are not relevant
    with pytest.raises(rm.UndefinedMetricError):
        rm.recall_at_k([1], [1], 0)
    with pytest.raises(ValueError):
        rm.ndcg_at_k([1], [-1, 1], 1)
