from stylegraph.search.fusion import reciprocal_rank_fusion
from stylegraph.search.lexical import LocalBM25Index


def test_rrf_prefers_docs_ranked_high_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    ids = [i for i, _ in fused]
    assert set(ids[:2]) == {"a", "b"}
    assert ids.index("d") > ids.index("c") or "c" in ids


def test_rrf_weights_shift_ranking():
    fused = reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0, 3.0])
    assert fused[0][0] == "b"


def test_bm25_finds_relevant_item(catalog):
    idx = LocalBM25Index(catalog)
    target = catalog.iloc[0]
    hits = idx.search(target["title"], top_k=5)
    assert target["item_id"] in [i for i, _ in hits]
