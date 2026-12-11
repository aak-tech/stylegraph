import numpy as np
import pandas as pd

from stylegraph.recsys.events import InMemoryEventBus, update_popularity
from stylegraph.recsys.reranker import Reranker, make_pair_features
from stylegraph.recsys.two_tower import TwoTowerModel


def test_two_tower_loss_decreases(txn):
    tt = TwoTowerModel(epochs=3, seed=1)
    losses = tt.fit(txn.head(1500))
    assert losses[-1] < losses[0]


def test_two_tower_retrieves_affinity_category(txn, catalog):
    tt = TwoTowerModel(epochs=8, seed=1)
    tt.fit(txn)
    users = pd.read_csv("data/sample/users.csv")
    u = users.iloc[0]
    recs = [i for i, _ in tt.retrieve(u["user_id"], top_k=10)]
    cats = catalog.set_index("item_id").loc[recs, "category"]
    # 70% of training txns follow fav_category, so it should dominate top-10
    assert (cats == u["fav_category"]).mean() >= 0.5


def test_reranker_trains_and_ranks(txn, catalog):
    tt = TwoTowerModel(epochs=2, seed=0)
    tt.fit(txn.head(2000))
    pairs = []
    for uid in txn["user_id"].unique()[:20]:
        pairs += [{"user_id": uid, "item_id": i, "retrieval_score": s}
                  for i, s in tt.retrieve(uid, top_k=10)]
    feats = make_pair_features(pd.DataFrame(pairs), catalog, txn)
    labels = np.random.default_rng(0).integers(0, 2, len(feats))
    rr = Reranker()
    rr.fit(feats, labels)
    top = rr.rerank(feats, top_k=5)
    assert len(top) == 5 and top["rerank_score"].is_monotonic_decreasing


def test_event_bus_popularity_update():
    bus = InMemoryEventBus()
    bus.produce("t", {"item_id": "x", "event": "click"})
    bus.produce("t", {"item_id": "x", "event": "purchase"})
    bus.produce("t", {"item_id": "y", "event": "view"})
    pop = update_popularity(bus.consume())
    assert pop["x"] == 2 and "y" not in pop
