"""Reciprocal Rank Fusion: score(d) = sum over rankers of 1/(k + rank(d)).
Simple, parameter-light, and robust when signals have incomparable score
scales (BM25 vs cosine) — the standard first hybrid ranker."""
from __future__ import annotations


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60,
                           weights: list[float] | None = None) -> list[tuple[str, float]]:
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])
