"""Lexical search. Production backend: Elasticsearch BM25. Fallback: local
BM25 (rank_bm25) over title+description with the same interface."""
from __future__ import annotations

import re

import pandas as pd
from rank_bm25 import BM25Okapi

from stylegraph.config import settings

_token = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _token.findall(text.lower())


class LocalBM25Index:
    def __init__(self, catalog: pd.DataFrame):
        self.ids = catalog["item_id"].tolist()
        corpus = (catalog["title"].fillna("") + " " + catalog["description"].fillna(""))
        self.bm25 = BM25Okapi([tokenize(t) for t in corpus])

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = scores.argsort()[::-1][:top_k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]


class ElasticsearchIndex:  # pragma: no cover - needs live ES
    def __init__(self, catalog: pd.DataFrame, index: str = "catalog"):
        from elasticsearch import Elasticsearch, helpers

        self.es = Elasticsearch(settings.elasticsearch_url)
        self.index = index
        if not self.es.indices.exists(index=index):
            self.es.indices.create(index=index)
        helpers.bulk(self.es, ({"_index": index, "_id": r["item_id"], "_source": r}
                               for r in catalog.to_dict(orient="records")))
        self.es.indices.refresh(index=index)

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        res = self.es.search(index=self.index, size=top_k, query={
            "multi_match": {"query": query, "fields": ["title^2", "description"]}})
        return [(h["_id"], float(h["_score"])) for h in res["hits"]["hits"]]


def get_lexical_index(catalog: pd.DataFrame):
    if settings.elasticsearch_url:
        try:
            return ElasticsearchIndex(catalog)
        except Exception as exc:  # pragma: no cover
            print(f"[search] Elasticsearch unavailable ({exc}); using local BM25")
    return LocalBM25Index(catalog)
