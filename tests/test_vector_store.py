import numpy as np

from stylegraph.stores.vector_store import InMemoryVectorStore


def test_upsert_and_search_returns_nearest():
    vs = InMemoryVectorStore(dim=4)
    vs.upsert(["a", "b", "c"], np.eye(4)[:3].astype(np.float32))
    hits = vs.search(np.array([1, 0.1, 0, 0]), top_k=2)
    assert hits[0][0] == "a" and len(hits) == 2


def test_upsert_overwrites_existing_id():
    vs = InMemoryVectorStore(dim=2)
    vs.upsert(["x"], np.array([[1.0, 0.0]]))
    vs.upsert(["x"], np.array([[0.0, 1.0]]))
    assert len(vs) == 1
    assert vs.search(np.array([0, 1]), 1)[0][1] > 0.99
