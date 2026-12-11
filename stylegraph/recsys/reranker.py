"""LightGBM re-ranker over retrieved candidates: cheap retrieval -> precise
re-ranking, the standard production recommender pattern.

Features per (user, item) pair: retrieval score, price vs user's mean spend,
user's affinity for the item's category, item popularity, item recency of
interaction. Labels: 1 if the pair appears in held-out future transactions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

FEATURES = ["retrieval_score", "price_ratio", "category_affinity",
            "item_popularity", "days_since_last_txn"]


def build_user_profiles(txn: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    t = txn.merge(catalog[["item_id", "category", "price"]], on="item_id",
                  suffixes=("", "_cat"))
    price_col = "price_cat" if "price_cat" in t else "price"
    profiles = t.groupby("user_id").agg(mean_spend=(price_col, "mean")).reset_index()
    cat_counts = (t.groupby(["user_id", "category"]).size()
                    .rename("n").reset_index())
    cat_counts["category_affinity"] = cat_counts.groupby("user_id")["n"].transform(
        lambda s: s / s.sum())
    return profiles, cat_counts


def make_pair_features(pairs: pd.DataFrame, catalog: pd.DataFrame,
                       txn: pd.DataFrame) -> pd.DataFrame:
    profiles, cat_aff = build_user_profiles(txn, catalog)
    df = pairs.merge(catalog[["item_id", "category", "price"]], on="item_id")
    df = df.merge(profiles, on="user_id", how="left")
    df = df.merge(cat_aff[["user_id", "category", "category_affinity"]],
                  on=["user_id", "category"], how="left")
    pop = txn["item_id"].value_counts().rename("item_popularity")
    df = df.merge(pop, left_on="item_id", right_index=True, how="left")
    last = pd.to_datetime(txn["ts"]).max()
    item_last = txn.assign(ts=pd.to_datetime(txn["ts"])).groupby("item_id")["ts"].max()
    df["days_since_last_txn"] = (last - df["item_id"].map(item_last)).dt.total_seconds() / 86400
    df["price_ratio"] = df["price"] / df["mean_spend"].replace(0, np.nan)
    for c in FEATURES:
        if c not in df:
            df[c] = 0.0
    df[FEATURES] = df[FEATURES].fillna(0.0)
    return df


class Reranker:
    def __init__(self):
        self.model = LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                    num_leaves=15, verbose=-1)

    def fit(self, feature_df: pd.DataFrame, labels: np.ndarray) -> None:
        self.model.fit(feature_df[FEATURES], labels)

    def rerank(self, feature_df: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
        scores = self.model.predict_proba(feature_df[FEATURES])[:, 1]
        out = feature_df.assign(rerank_score=scores)
        return out.sort_values("rerank_score", ascending=False).head(top_k)
