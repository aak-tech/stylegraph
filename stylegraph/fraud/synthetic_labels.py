"""Synthetic fraud label injection — no public resale-fraud dataset exists, so
we perturb a sample of listings to mimic three documented fraud patterns and
label them. LIMITATION (state this in any writeup): the model learns these
injected patterns, so reported precision/recall measure recovery of the
simulation, not real-world fraud performance. The value is the pipeline and
feature engineering, not the absolute metrics.

Patterns injected on a fraud_rate fraction of listings:
  1. price anomaly    — price slashed to 10–30% of category median (too-good-to-be-true)
  2. duplicate repost — image hash copied from another listing (stolen photos)
  3. burst account    — account_age set to 1–5 days with high posting velocity
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def inject_fraud(features: pd.DataFrame, fraud_rate: float = 0.08,
                 seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = features.copy()
    df["is_fraud"] = 0
    n_fraud = int(len(df) * fraud_rate)
    idx = rng.choice(df.index, n_fraud, replace=False)
    patterns = rng.integers(0, 3, n_fraud)

    med = df.groupby("category")["price"].transform("median")
    for i, pat in zip(idx, patterns):
        df.loc[i, "is_fraud"] = 1
        if pat == 0:
            df.loc[i, "price"] = float(med.loc[i]) * rng.uniform(0.1, 0.3)
        elif pat == 1:
            donor = rng.choice(df.index)
            df.loc[i, "phash"] = df.loc[donor, "phash"]
        else:
            df.loc[i, "account_age_days"] = int(rng.integers(1, 6))
            df.loc[i, "posting_velocity"] = float(rng.integers(4, 10))

    # recompute features affected by injection
    med = df.groupby("category")["price"].transform("median")
    df["price_dev"] = (df["price"] - med).abs() / med
    dup = df["phash"].value_counts()
    df["image_dup_count"] = df["phash"].map(dup) - 1
    volume = df.groupby("seller_id")["item_id"].transform("count")
    df["account_ratio"] = volume / df["account_age_days"].clip(lower=1)
    return df
