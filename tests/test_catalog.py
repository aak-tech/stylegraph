from stylegraph.catalog.attribute_head import AttributeHead
from stylegraph.catalog.embedder import HistogramEmbedder


def test_embedder_is_normalized_and_deterministic(catalog, sample_root):
    e = HistogramEmbedder()
    p = sample_root / catalog.iloc[0]["image_path"]
    v1, v2 = e.embed_image(p), e.embed_image(p)
    assert abs((v1 ** 2).sum() - 1) < 1e-5
    assert (v1 == v2).all()


def test_attribute_head_beats_chance(catalog, sample_root):
    e = HistogramEmbedder()
    sub = catalog.head(150)
    emb = e.embed_images([sample_root / p for p in sub["image_path"]])
    head = AttributeHead(["color"])
    metrics = head.fit(emb, {"color": sub["color"].tolist()})
    # color is directly encoded in histogram embeddings -> should be high
    assert metrics["color"] > 0.6
    preds = head.predict(emb[:5])
    assert len(preds["color"]) == 5
