"""End-to-end demo: runs all seven phases against data/sample and prints a
lifecycle report. This is the fastest way to see the whole platform work."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from data.ingest.quality_checks import run_checks
from stylegraph.catalog.embedder import get_embedder
from stylegraph.catalog.pipeline import digitize_catalog
from stylegraph.fraud.features import build_fraud_features
from stylegraph.fraud.model import FraudModel
from stylegraph.fraud.synthetic_labels import inject_fraud
from stylegraph.monitoring.drift import drift_report
from stylegraph.monitoring.tracking import track_run
from stylegraph.recsys.events import get_event_bus, update_popularity
from stylegraph.recsys.reranker import Reranker, make_pair_features
from stylegraph.recsys.two_tower import TwoTowerModel
from stylegraph.search.engine import HybridSearchEngine
from stylegraph.search.lexical import get_lexical_index

ROOT = Path("data/sample")


def main() -> None:
    catalog = pd.read_csv(ROOT / "catalog.csv")
    txn = pd.read_csv(ROOT / "transactions.csv")

    print("== Phase 1: data quality ==")
    report = run_checks(catalog, txn, ROOT)
    for k, v in report.items():
        if not k.startswith("_"):
            print(f"  {'PASS' if v['passed'] else 'FAIL'}  {k}: {v['detail']}")
    assert report["_all_passed"]

    print("\n== Phase 2: catalog digitization ==")
    embedder = get_embedder()
    from stylegraph.stores.feature_store import FeatureStore
    with track_run("catalog", {"embedder": type(embedder).__name__}) as log:
        vstore, head, metrics, embeddings = digitize_catalog(
            catalog, ROOT, embedder, FeatureStore())
        log(metrics)
    print(f"  embedder={type(embedder).__name__}, vectors indexed={len(catalog)}")
    print(f"  attribute-head holdout accuracy: {json.dumps(metrics)}")

    print("\n== Phase 5 (trained early so search can use risk): fraud ==")
    fraud_df = inject_fraud(build_fraud_features(catalog, ROOT))
    fraud = FraudModel()
    with track_run("fraud", {"model": "lightgbm"}) as log:
        log(fraud.fit(fraud_df))
    print(f"  synthetic-label metrics: {json.dumps(fraud.metrics)}")
    risk = fraud.score_map(fraud_df)

    print("\n== Phase 3: hybrid search ==")
    engine = HybridSearchEngine(get_lexical_index(catalog), vstore, embedder,
                                risk_scorer=lambda i: risk.get(i, 0.0))
    for q in ["red dress", "blue sneakers"]:
        hits = engine.search_text(q, top_k=3)
        titles = [catalog.set_index('item_id').loc[i, 'title'] for i, _ in hits]
        print(f"  '{q}' -> {titles}")
    img_hits = engine.search_image(ROOT / catalog.iloc[0]["image_path"], top_k=3)
    print(f"  image search (query={catalog.iloc[0]['title']}) -> "
          f"{[catalog.set_index('item_id').loc[i, 'title'] for i, _ in img_hits]}")

    print("\n== Phase 4: personalization ==")
    tt = TwoTowerModel(epochs=4)
    with track_run("two_tower", {"dim": tt.dim, "epochs": tt.epochs}) as log:
        losses = tt.fit(txn)
        log({"final_loss": losses[-1]})
    print(f"  two-tower loss: {losses[0]:.3f} -> {losses[-1]:.3f}")

    cutoff = pd.to_datetime(txn["ts"]).quantile(0.8)
    past = txn[pd.to_datetime(txn["ts"]) <= cutoff]
    future = txn[pd.to_datetime(txn["ts"]) > cutoff]
    future_set = set(zip(future["user_id"], future["item_id"]))
    pairs, labels = [], []
    for uid in past["user_id"].unique():
        for iid, s in tt.retrieve(uid, top_k=20):
            pairs.append({"user_id": uid, "item_id": iid, "retrieval_score": s})
            labels.append(1 if (uid, iid) in future_set else 0)
    feats = make_pair_features(pd.DataFrame(pairs), catalog, past)
    rr = Reranker()
    rr.fit(feats, np.array(labels))
    demo_user = past["user_id"].iloc[0]
    top = rr.rerank(feats[feats.user_id == demo_user], top_k=5)
    fav = pd.read_csv(ROOT / "users.csv").set_index("user_id").loc[demo_user, "fav_category"]
    print(f"  {demo_user} (fav={fav}) -> {top['item_id'].tolist()}")
    cats = catalog.set_index('item_id').loc[top['item_id'], 'category'].tolist()
    print(f"  recommended categories: {cats}")

    bus = get_event_bus()
    for iid in top["item_id"].head(3):
        bus.produce("interactions", {"user_id": demo_user, "item_id": iid, "event": "click"})
    pop = update_popularity(bus.consume())
    print(f"  streaming popularity update: {dict(pop)}")

    print("\n== Phase 7: drift check ==")
    ref = {"price": catalog["price"].to_numpy()}
    cur = {"price": catalog["price"].to_numpy() * 1.6}  # simulate inflation drift
    dr = drift_report(ref, cur, embeddings, embeddings + 0.05)
    print(f"  price PSI={dr['features']['price']['psi']:.3f} "
          f"(alert={dr['features']['price']['alert']}), "
          f"retrain_recommended={dr['retrain_recommended']}")

    print("\nAll phases ran end-to-end.")


if __name__ == "__main__":
    main()
