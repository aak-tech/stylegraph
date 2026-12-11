"""Single-process API gateway exposing all four services:
  POST /search        (text or image query -> hybrid results)
  GET  /recommend/{user_id}
  GET  /risk-score/{item_id}
  GET  /catalog/{item_id}
  GET  /health, GET /metrics

On startup it trains everything from data/sample (or STYLEGRAPH_DATA) so the
demo is one command: `make serve`. In production each service is its own
container (see services/ Dockerfiles + docker-compose.yml)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile

from stylegraph.catalog.embedder import get_embedder
from stylegraph.catalog.pipeline import digitize_catalog
from stylegraph.config import settings
from stylegraph.fraud.features import build_fraud_features
from stylegraph.fraud.model import FraudModel
from stylegraph.fraud.synthetic_labels import inject_fraud
from stylegraph.monitoring.metrics import REC_COVERAGE, instrument
from stylegraph.recsys.reranker import Reranker, make_pair_features
from stylegraph.recsys.two_tower import TwoTowerModel
from stylegraph.search.engine import HybridSearchEngine
from stylegraph.search.lexical import get_lexical_index
from stylegraph.stores.feature_store import FeatureStore

from contextlib import asynccontextmanager

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _bootstrap()
    yield


app = FastAPI(title="StyleGraph", version="0.1.0", lifespan=lifespan)
instrument(app)


def _bootstrap():
    root = Path(settings.data_dir) / "sample"
    catalog = pd.read_csv(root / "catalog.csv")
    txn = pd.read_csv(root / "transactions.csv")
    embedder = get_embedder()
    fs = FeatureStore()

    vstore, head, _, _ = digitize_catalog(catalog, root, embedder, fs)

    fraud_df = inject_fraud(build_fraud_features(catalog, root))
    fraud = FraudModel()
    fraud.fit(fraud_df)
    risk = fraud.score_map(fraud_df)

    engine = HybridSearchEngine(get_lexical_index(catalog), vstore, embedder,
                                risk_scorer=lambda i: risk.get(i, 0.0))

    tt = TwoTowerModel(epochs=3)
    tt.fit(txn)
    # train reranker on retrieved candidates labeled by held-out purchases
    cutoff = pd.to_datetime(txn["ts"]).quantile(0.8)
    past = txn[pd.to_datetime(txn["ts"]) <= cutoff]
    future = txn[pd.to_datetime(txn["ts"]) > cutoff]
    pairs, labels = [], []
    future_set = set(zip(future["user_id"], future["item_id"]))
    for uid in past["user_id"].unique()[:80]:
        for iid, score in tt.retrieve(uid, top_k=20):
            pairs.append({"user_id": uid, "item_id": iid, "retrieval_score": score})
            labels.append(1 if (uid, iid) in future_set else 0)
    pair_df = make_pair_features(pd.DataFrame(pairs), catalog, past)
    reranker = Reranker()
    reranker.fit(pair_df, np.array(labels))

    state.update(catalog=catalog, txn=txn, engine=engine, tt=tt, reranker=reranker,
                 risk=risk, root=root)


@app.get("/health")
def health():
    return {"status": "ok", "items": len(state.get("catalog", []))}


@app.post("/search")
async def search(q: str | None = None, top_k: int = 10,
                 image: UploadFile | None = File(default=None)):
    engine: HybridSearchEngine = state["engine"]
    if image is not None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            shutil.copyfileobj(image.file, f)
            results = engine.search_image(f.name, top_k=top_k)
    elif q:
        results = engine.search_text(q, top_k=top_k)
    else:
        raise HTTPException(422, "provide ?q= text or an image upload")
    catalog = state["catalog"].set_index("item_id")
    return [{"item_id": i, "score": s, "title": catalog.loc[i, "title"],
             "price": float(catalog.loc[i, "price"]),
             "risk": state["risk"].get(i, 0.0)} for i, s in results]


@app.get("/recommend/{user_id}")
def recommend(user_id: str, top_k: int = 10):
    tt: TwoTowerModel = state["tt"]
    candidates = tt.retrieve(user_id, top_k=50)
    if not candidates:
        raise HTTPException(404, f"unknown user {user_id}")
    pairs = pd.DataFrame([{"user_id": user_id, "item_id": i, "retrieval_score": s}
                          for i, s in candidates])
    feats = make_pair_features(pairs, state["catalog"], state["txn"])
    ranked = state["reranker"].rerank(feats, top_k=top_k)
    ranked = ranked.merge(state["catalog"][["item_id", "title"]], on="item_id")
    REC_COVERAGE.set(len(set(ranked["item_id"])) / len(state["catalog"]))
    return ranked[["item_id", "title", "price", "rerank_score"]].to_dict(orient="records")


@app.get("/risk-score/{item_id}")
def risk_score(item_id: str):
    if item_id not in state["risk"]:
        raise HTTPException(404, f"unknown item {item_id}")
    score = state["risk"][item_id]
    return {"item_id": item_id, "risk_score": score, "flagged": score > 0.5}


@app.get("/catalog/{item_id}")
def catalog_item(item_id: str):
    df = state["catalog"]
    row = df[df.item_id == item_id]
    if row.empty:
        raise HTTPException(404, f"unknown item {item_id}")
    return row.iloc[0].to_dict()
