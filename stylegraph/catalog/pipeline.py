"""Catalog digitization pipeline: image -> embedding -> vector store,
attribute head -> structured attributes -> feature store (stand-in for
Postgres/Mongo in local mode)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from stylegraph.catalog.attribute_head import AttributeHead
from stylegraph.stores.feature_store import FeatureStore
from stylegraph.stores.vector_store import get_vector_store


def digitize_catalog(catalog: pd.DataFrame, image_root: Path, embedder,
                     feature_store: FeatureStore):
    paths = [image_root / p for p in catalog["image_path"]]
    embeddings = embedder.embed_images(paths)

    vstore = get_vector_store("catalog_clip", dim=embeddings.shape[1])
    vstore.upsert(catalog["item_id"].tolist(), embeddings)

    head = AttributeHead(["category", "color", "pattern"])
    metrics = head.fit(embeddings, {a: catalog[a].tolist()
                                    for a in ["category", "color", "pattern"]})
    preds = head.predict(embeddings)

    structured = catalog[["item_id", "title", "price"]].copy()
    for attr, values in preds.items():
        structured[f"pred_{attr}"] = values
    feature_store.write_table("catalog_structured", structured)
    feature_store.materialize(structured, key_col="item_id")

    return vstore, head, metrics, embeddings
