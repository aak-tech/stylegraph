"""Hybrid engine: BM25 (lexical) + vector similarity (semantic/visual), fused
with RRF. Optionally downweights listings the fraud service flags."""
from __future__ import annotations

from stylegraph.search.fusion import reciprocal_rank_fusion


class HybridSearchEngine:
    def __init__(self, lexical_index, vector_store, embedder,
                 risk_scorer=None, risk_penalty: float = 0.5):
        self.lexical = lexical_index
        self.vectors = vector_store
        self.embedder = embedder
        self.risk_scorer = risk_scorer      # callable item_id -> risk in [0,1]
        self.risk_penalty = risk_penalty

    def _apply_risk(self, fused: list[tuple[str, float]]) -> list[tuple[str, float]]:
        if self.risk_scorer is None:
            return fused
        adjusted = [(i, s * (1 - self.risk_penalty * self.risk_scorer(i))) for i, s in fused]
        return sorted(adjusted, key=lambda x: -x[1])

    def search_text(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        lex = [i for i, _ in self.lexical.search(query, top_k=top_k * 3)]
        sem = [i for i, _ in self.vectors.search(self.embedder.embed_text(query), top_k=top_k * 3)]
        fused = reciprocal_rank_fusion([lex, sem])[: top_k * 2]
        return self._apply_risk(fused)[:top_k]

    def search_image(self, image_path, top_k: int = 10) -> list[tuple[str, float]]:
        sem = self.vectors.search(self.embedder.embed_image(image_path), top_k=top_k * 2)
        return self._apply_risk(sem)[:top_k]
