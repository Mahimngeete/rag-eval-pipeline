"""Ranked-retrieval metrics. Pure functions over graded relevance lists.

Inputs
------
``grades``      relevance grade of each *retrieved* item, in rank order (0 = not relevant).
``ideal``       grades of *every* relevant item in the evaluated corpus (any order). Its
                length is R, the number of relevant items; it also defines the ideal DCG.
``k``           cut-off. Items beyond position k are ignored. If fewer than k items were
                retrieved, the missing positions count as non-relevant (the denominators
                of Precision@k still use k: retrieving fewer items is not rewarded).

Binary metrics treat grade > 0 as relevant. Graded metrics (NDCG) use the grade.

Definitions (standard IR; see DEVELOPMENT.md "Evaluation metrics"):
    Hit@k        1 if any relevant item is in the top k, else 0
    Precision@k  (# relevant in top k) / k
    Recall@k     (# relevant in top k) / R
    RR@k         1 / rank of the first relevant item within the top k (0 if none); MRR = mean
    AP@k         (1 / min(R, k)) * sum_{i<=k} Precision@i * rel_i ;  MAP = mean of AP@k
    NDCG@k       DCG@k / IDCG@k,  DCG = sum_i (2^g_i - 1) / log2(i + 1)  (exponential gain)

All metrics are undefined when R == 0 (nothing relevant exists): callers must exclude such
questions instead of scoring them 0 or 1.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


class UndefinedMetricError(ValueError):
    """Raised when a metric is not defined for the inputs (no relevant items, k < 1)."""


def _check(ideal: Sequence[int], k: int) -> int:
    if k < 1:
        raise UndefinedMetricError(f"k must be >= 1 (got {k})")
    if any(g < 0 for g in ideal):
        raise ValueError("grades must be >= 0")
    r = sum(1 for g in ideal if g > 0)
    if r == 0:
        raise UndefinedMetricError("no relevant items: retrieval metrics are undefined")
    return r


def _rel(grades: Sequence[int], k: int) -> list[int]:
    top = [1 if g > 0 else 0 for g in grades[:k]]
    return top + [0] * (k - len(top))


def hit_at_k(grades: Sequence[int], ideal: Sequence[int], k: int) -> float:
    _check(ideal, k)
    return 1.0 if any(_rel(grades, k)) else 0.0


def precision_at_k(grades: Sequence[int], ideal: Sequence[int], k: int) -> float:
    _check(ideal, k)
    return sum(_rel(grades, k)) / k


def recall_at_k(grades: Sequence[int], ideal: Sequence[int], k: int) -> float:
    r = _check(ideal, k)
    return min(1.0, sum(_rel(grades, k)) / r)


def reciprocal_rank(grades: Sequence[int], ideal: Sequence[int], k: int) -> float:
    _check(ideal, k)
    for i, rel in enumerate(_rel(grades, k), start=1):
        if rel:
            return 1.0 / i
    return 0.0


def average_precision(grades: Sequence[int], ideal: Sequence[int], k: int) -> float:
    r = _check(ideal, k)
    rels = _rel(grades, k)
    hits, total = 0, 0.0
    for i, rel in enumerate(rels, start=1):
        if rel:
            hits += 1
            total += hits / i
    return total / min(r, k)


def dcg(grades: Sequence[int], k: int) -> float:
    return sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(grades[:k], start=1))


def ndcg_at_k(grades: Sequence[int], ideal: Sequence[int], k: int) -> float:
    _check(ideal, k)
    idcg = dcg(sorted(ideal, reverse=True), k)
    return dcg(grades, k) / idcg


METRICS = {
    "hit": hit_at_k,
    "precision": precision_at_k,
    "recall": recall_at_k,
    "mrr": reciprocal_rank,
    "map": average_precision,
    "ndcg": ndcg_at_k,
}


def compute_all(grades: Sequence[int], ideal: Sequence[int], ks: Sequence[int]) -> dict[str, float]:
    """``{"hit@1": .., "precision@3": .., "mrr@5": .., ...}`` for every metric and k."""
    out: dict[str, float] = {}
    for k in ks:
        for name, fn in METRICS.items():
            out[f"{name}@{k}"] = round(fn(grades, ideal, k), 6)
    return out
