"""Data quality checks for the catalog + transactions tables.
Each check returns (name, passed, detail). `run_checks` returns a report dict;
fail the pipeline if any `severity=error` check fails."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CATALOG_REQUIRED = ["item_id", "title", "category", "color", "price", "image_path"]
TXN_REQUIRED = ["user_id", "item_id", "ts"]


def check_required_columns(df: pd.DataFrame, required: list[str]):
    missing = [c for c in required if c not in df.columns]
    return "required_columns", not missing, f"missing: {missing}" if missing else "ok"


def check_no_duplicate_ids(df: pd.DataFrame, col: str):
    dupes = int(df[col].duplicated().sum())
    return "duplicate_ids", dupes == 0, f"{dupes} duplicate {col}"


def check_missing_rate(df: pd.DataFrame, col: str, max_rate: float = 0.01):
    rate = float(df[col].isna().mean())
    return f"missing_rate:{col}", rate <= max_rate, f"{rate:.2%} missing (max {max_rate:.0%})"


def check_positive_prices(df: pd.DataFrame):
    bad = int((df["price"] <= 0).sum())
    return "positive_prices", bad == 0, f"{bad} non-positive prices"


def check_images_exist(df: pd.DataFrame, root: Path, sample: int = 500):
    subset = df.sample(min(sample, len(df)), random_state=0)
    missing = sum(1 for p in subset["image_path"] if not (root / p).exists())
    return "images_exist", missing == 0, f"{missing}/{len(subset)} sampled images missing"


def check_txn_items_in_catalog(txn: pd.DataFrame, catalog: pd.DataFrame):
    orphan = int((~txn["item_id"].isin(set(catalog["item_id"]))).sum())
    return "txn_referential_integrity", orphan == 0, f"{orphan} txns reference unknown items"


def run_checks(catalog: pd.DataFrame, txn: pd.DataFrame, image_root: Path) -> dict:
    results = [
        check_required_columns(catalog, CATALOG_REQUIRED),
        check_required_columns(txn, TXN_REQUIRED),
        check_no_duplicate_ids(catalog, "item_id"),
        check_missing_rate(catalog, "category"),
        check_positive_prices(catalog),
        check_images_exist(catalog, image_root),
        check_txn_items_in_catalog(txn, catalog),
    ]
    report = {name: {"passed": ok, "detail": detail} for name, ok, detail in results}
    report["_all_passed"] = all(r["passed"] for k, r in report.items() if not k.startswith("_"))
    return report
