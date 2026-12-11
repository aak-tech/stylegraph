"""Feature store: offline = Parquet (training), online = Redis (serving).
Fallback online store is a dict with the same interface. Values are flat
dicts of floats/strings, keyed by entity id (user or item)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from stylegraph.config import settings


class InMemoryOnlineStore:
    def __init__(self):
        self._d: dict[str, dict] = {}

    def put(self, key: str, features: dict) -> None:
        self._d[key] = features

    def get(self, key: str) -> dict | None:
        return self._d.get(key)


class RedisOnlineStore:
    def __init__(self, url: str):
        import redis  # lazy

        self.r = redis.from_url(url)

    def put(self, key: str, features: dict) -> None:
        self.r.set(f"feat:{key}", json.dumps(features))

    def get(self, key: str) -> dict | None:
        raw = self.r.get(f"feat:{key}")
        return json.loads(raw) if raw else None


class FeatureStore:
    """Offline: versioned Parquet tables. Online: key-value lookups."""

    def __init__(self, offline_dir: str | Path | None = None):
        self.offline_dir = Path(offline_dir or Path(settings.data_dir) / "feature_store")
        self.offline_dir.mkdir(parents=True, exist_ok=True)
        self.online = InMemoryOnlineStore()
        if settings.redis_url:
            try:
                self.online = RedisOnlineStore(settings.redis_url)
            except Exception as exc:  # pragma: no cover
                print(f"[feature_store] Redis unavailable ({exc}); using in-memory store")

    # ---- offline ----
    def write_table(self, name: str, df: pd.DataFrame) -> Path:
        path = self.offline_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        return path

    def read_table(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.offline_dir / f"{name}.parquet")

    # ---- online materialization ----
    def materialize(self, df: pd.DataFrame, key_col: str) -> int:
        n = 0
        for rec in df.to_dict(orient="records"):
            key = str(rec.pop(key_col))
            self.online.put(key, rec)
            n += 1
        return n
