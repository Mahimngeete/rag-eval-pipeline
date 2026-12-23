"""Reciprocal Rank Fusion (Cormack et al., 2009), weighted.

    rrf(d) = sum_i  w_i / (k + rank_i(d))        rank is 1-based; absent lists contribute 0

Ties are broken by the best individual rank, then by id, so results are deterministic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class FusedItem:
    id: str
    score: float
    ranks: dict[str, int]  # list name -> 1-based rank in that list


def rrf(
    rankings: dict[str, Sequence[str]], *, k: int = 60, weights: dict[str, float] | None = None
) -> list[FusedItem]:
    if k <= 0:
        raise ValueError("RRF k must be positive")
    weights = weights or {}
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, ids in rankings.items():
        w = weights.get(name, 1.0)
        seen: set[str] = set()
        rank = 0
        for item in ids:
            if item in seen:  # a list must not vote twice for the same item
                continue
            seen.add(item)
            rank += 1
            ranks.setdefault(item, {})[name] = rank
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
    fused = [FusedItem(i, scores[i], ranks[i]) for i in scores]
    fused.sort(key=lambda f: (-f.score, min(f.ranks.values()), f.id))
    return fused
