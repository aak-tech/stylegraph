"""Fraud/trust feature engineering from listing + seller behavior.

Features:
  price_dev        — |price - category median| / category median
  posting_velocity — listings by the same seller within a 1-day window
  image_dup_count  — how many other listings share this listing's perceptual hash
  account_ratio    — seller listing volume / account age in days (burst sellers)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

FRAUD_FEATURES = ["price_dev", "posting_velocity", "image_dup_count", "account_ratio"]


def average_hash(path: str | Path, hash_size: int = 8) -> int:
    """Perceptual aHash: resize to 8x8 grayscale, threshold at mean -> 64-bit int."""
    img = np.asarray(Image.open(path).convert("L").resize((hash_size, hash_size)),
                     dtype=np.float32)
    bits = (img > img.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def build_fraud_features(catalog: pd.DataFrame, image_root: Path,
                         listing_ts: pd.Series | None = None,
                         account_age_days: pd.Series | None = None) -> pd.DataFrame:
    df = catalog.copy()
    rng = np.random.default_rng(0)
    if listing_ts is None:
        base = pd.Timestamp("2026-01-01")
        df["listing_ts"] = [base + pd.Timedelta(hours=int(h))
                            for h in rng.integers(0, 24 * 60, len(df))]
    else:
        df["listing_ts"] = pd.to_datetime(listing_ts)
    df["account_age_days"] = (account_age_days if account_age_days is not None
                              else rng.integers(1, 1000, len(df)))

    med = df.groupby("category")["price"].transform("median")
    df["price_dev"] = (df["price"] - med).abs() / med

    df = df.sort_values(["seller_id", "listing_ts"])
    df["posting_velocity"] = (
        df.groupby("seller_id")["listing_ts"]
          .transform(lambda s: s.diff().dt.total_seconds().lt(86400).rolling(5, min_periods=1).sum())
          .fillna(0)
    )

    df["phash"] = [average_hash(image_root / p) for p in df["image_path"]]
    dup = df["phash"].value_counts()
    df["image_dup_count"] = df["phash"].map(dup) - 1

    volume = df.groupby("seller_id")["item_id"].transform("count")
    df["account_ratio"] = volume / df["account_age_days"].clip(lower=1)
    return df.sort_index()
