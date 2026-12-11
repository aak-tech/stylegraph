"""Generate a small synthetic marketplace: catalog CSV + product images (solid
color swatches with pattern noise, so CLIP-or-fallback embeddings carry real
signal), users, and transactions with learnable structure (users have category
+ price-band affinity). Mirrors the schema the real Kaggle pipelines produce,
so every downstream service runs unchanged on real data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "sample"

CATEGORIES = ["tshirt", "dress", "jeans", "sneakers", "jacket", "handbag"]
COLORS = {"red": (200, 40, 40), "blue": (40, 70, 200), "black": (25, 25, 25),
          "white": (235, 235, 235), "green": (40, 160, 80), "yellow": (230, 200, 40)}
PATTERNS = ["solid", "striped", "dotted"]
PRICE_MEDIAN = {"tshirt": 15, "dress": 45, "jeans": 40, "sneakers": 60, "jacket": 80, "handbag": 55}


def make_image(color: tuple, pattern: str, rng: np.ndarray, path: Path) -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8) + np.array(color, dtype=np.uint8)
    if pattern == "striped":
        img[::8, :, :] = 255 - img[::8, :, :]
    elif pattern == "dotted":
        img[::10, ::10, :] = 255 - img[::10, ::10, :]
    img = np.clip(img.astype(int) + rng, 0, 255).astype(np.uint8)
    Image.fromarray(img).save(path)


def generate(n_items: int = 600, n_users: int = 150, n_txn: int = 6000, seed: int = 7):
    rng = np.random.default_rng(seed)
    img_dir = OUT / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # --- catalog ---
    rows = []
    for i in range(n_items):
        cat = CATEGORIES[i % len(CATEGORIES)]
        color = list(COLORS)[rng.integers(len(COLORS))]
        pattern = PATTERNS[rng.integers(len(PATTERNS))]
        price = round(float(PRICE_MEDIAN[cat] * rng.lognormal(0, 0.35)), 2)
        img_path = f"images/item_{i:04d}.png"
        make_image(COLORS[color], pattern, rng.integers(-12, 12, (64, 64, 3)), OUT / img_path)
        rows.append({
            "item_id": f"item_{i:04d}",
            "title": f"{color} {pattern} {cat}",
            "description": f"A {pattern} {color} {cat}, everyday wear.",
            "category": cat, "color": color, "pattern": pattern,
            "price": price, "image_path": img_path,
            "seller_id": f"seller_{rng.integers(60):03d}",
        })
    catalog = pd.DataFrame(rows)

    # --- users with affinities ---
    users = pd.DataFrame({
        "user_id": [f"user_{u:04d}" for u in range(n_users)],
        "fav_category": [CATEGORIES[u % len(CATEGORIES)] for u in range(n_users)],
        "price_band": rng.choice(["low", "mid", "high"], n_users).tolist(),
    })

    # --- transactions: 70% follow user affinity, 30% random ---
    band_bounds = {"low": (0, 35), "mid": (25, 70), "high": (55, 10**9)}
    txns = []
    ts = pd.Timestamp("2026-01-01")
    for _ in range(n_txn):
        u = users.iloc[int(rng.integers(n_users))]
        if rng.random() < 0.7:
            lo, hi = band_bounds[u["price_band"]]
            pool = catalog[(catalog.category == u["fav_category"])
                           & catalog.price.between(lo, hi)]
            if pool.empty:
                pool = catalog[catalog.category == u["fav_category"]]
        else:
            pool = catalog
        item = pool.iloc[int(rng.integers(len(pool)))]
        ts += pd.Timedelta(minutes=int(rng.integers(1, 90)))
        txns.append({"user_id": u["user_id"], "item_id": item["item_id"],
                     "ts": ts.isoformat(), "price": item["price"], "event": "purchase"})
    txn = pd.DataFrame(txns)

    catalog.to_csv(OUT / "catalog.csv", index=False)
    users.to_csv(OUT / "users.csv", index=False)
    txn.to_csv(OUT / "transactions.csv", index=False)
    print(f"wrote {len(catalog)} items, {len(users)} users, {len(txn)} txns -> {OUT}")


if __name__ == "__main__":
    kwargs = {}
    if len(sys.argv) > 1:
        kwargs["n_items"] = int(sys.argv[1])
    generate(**kwargs)
