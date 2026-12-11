"""Vector store abstraction.

Production backend: Milvus (pymilvus). Fallback: exact-search in-memory store
(NumPy cosine similarity) with identical interface, so search/recsys code and
tests never need Milvus running. For ~44K catalog vectors, exact search is
actually fine; Milvus earns its keep at millions of vectors / concurrent QPS.
"""
from __future__ import annotations

import numpy as np

from stylegraph.config import settings


class InMemoryVectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self._ids: list[str] = []
        self._vecs: np.ndarray = np.zeros((0, dim), dtype=np.float32)

    def upsert(self, ids: list[str], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape != (len(ids), self.dim):
            raise ValueError(f"expected {(len(ids), self.dim)}, got {vectors.shape}")
        keep = [i for i, _id in enumerate(self._ids) if _id not in set(ids)]
        self._ids = [self._ids[i] for i in keep] + list(ids)
        self._vecs = np.vstack([self._vecs[keep], vectors]) if keep else vectors.copy()

    def search(self, query: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        if len(self._ids) == 0:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        qn = q / (np.linalg.norm(q) + 1e-12)
        vn = self._vecs / (np.linalg.norm(self._vecs, axis=1, keepdims=True) + 1e-12)
        sims = vn @ qn
        top = np.argsort(-sims)[:top_k]
        return [(self._ids[i], float(sims[i])) for i in top]

    def __len__(self) -> int:
        return len(self._ids)


class MilvusVectorStore:
    """Thin Milvus wrapper with the same interface. Requires pymilvus + a
    running Milvus (docker compose up)."""

    def __init__(self, collection: str, dim: int, uri: str):
        from pymilvus import MilvusClient  # lazy import

        self.dim = dim
        self.collection = collection
        self.client = MilvusClient(uri=uri)
        if not self.client.has_collection(collection):
            self.client.create_collection(
                collection_name=collection, dimension=dim, metric_type="COSINE",
                auto_id=False, id_type="string", max_length=64,
            )

    def upsert(self, ids: list[str], vectors: np.ndarray) -> None:
        rows = [{"id": i, "vector": v.tolist()} for i, v in zip(ids, np.asarray(vectors))]
        self.client.upsert(collection_name=self.collection, data=rows)

    def search(self, query: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        res = self.client.search(
            collection_name=self.collection, data=[np.asarray(query).tolist()], limit=top_k
        )
        return [(hit["id"], float(hit["distance"])) for hit in res[0]]


def get_vector_store(collection: str, dim: int | None = None):
    dim = dim or settings.embedding_dim
    if settings.milvus_uri:
        try:
            return MilvusVectorStore(collection, dim, settings.milvus_uri)
        except Exception as exc:  # pragma: no cover
            print(f"[vector_store] Milvus unavailable ({exc}); using in-memory store")
    return InMemoryVectorStore(dim)
