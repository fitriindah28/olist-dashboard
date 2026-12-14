"""Load the raw Olist CSVs and build one clean item-level fact table.

One row = one item sold in one order, enriched with the order's dates,
delivery performance, review score, customer state and product category.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FACT_PATH = PROCESSED_DIR / "fact_items.parquet"
# Plain-CSV copy: used if pyarrow cannot load (e.g. blocked DLL on Windows).
FACT_CSV_PATH = PROCESSED_DIR / "fact_items.csv.gz"

# Months before 2017-01 and after 2018-08 have almost no orders (data
# collection start / cut-off), so they are excluded from every analysis.
START_MONTH = "2017-01-01"
END_MONTH = "2018-08-01"

RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "translation": "product_category_name_translation.csv",
}


def check_raw_files(raw_dir: Path = RAW_DIR) -> list[str]:
    """Return the names of raw files that are missing."""
    return [f for f in RAW_FILES.values() if not (raw_dir / f).exists()]


def load_raw(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    missing = check_raw_files(raw_dir)
    if missing:
        raise FileNotFoundError(
            f"Missing raw files in {raw_dir}: {missing}. "
            "Run `python scripts/download_data.py` first."
        )
    dates = {
        "orders": [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    }
    out = {}
    for key, fname in RAW_FILES.items():
        out[key] = pd.read_csv(raw_dir / fname, parse_dates=dates.get(key, False),
                               encoding="utf-8-sig")
    return out


def build_fact_items(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    orders = raw["orders"].copy()
    orders = orders[~orders["order_status"].isin(["canceled", "unavailable"])]
    orders["month"] = orders["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    orders = orders[(orders["month"] >= START_MONTH) & (orders["month"] <= END_MONTH)]

    delivered = orders["order_delivered_customer_date"]
    orders["delivery_days"] = (delivered - orders["order_purchase_timestamp"]).dt.total_seconds() / 86400
    orders["delay_days"] = (delivered - orders["order_estimated_delivery_date"]).dt.total_seconds() / 86400
    orders["is_delivered"] = delivered.notna()
    orders["is_late"] = np.where(orders["is_delivered"], orders["delay_days"] > 0, np.nan)

    # One review per order (a handful of orders have several; keep the mean).
    reviews = raw["reviews"].groupby("order_id", as_index=False)["review_score"].mean()

    products = raw["products"].merge(raw["translation"], on="product_category_name", how="left")
    products["category"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )
    products = products[["product_id", "category", "product_weight_g"]]

    customers = raw["customers"][["customer_id", "customer_unique_id", "customer_state"]]
    sellers = raw["sellers"][["seller_id", "seller_state"]]

    fact = (
        raw["items"]
        .merge(orders[[
            "order_id", "customer_id", "order_status", "order_purchase_timestamp", "month",
            "delivery_days", "delay_days", "is_delivered", "is_late",
        ]], on="order_id", how="inner")
        .merge(products, on="product_id", how="left")
        .merge(customers, on="customer_id", how="left")
        .merge(sellers, on="seller_id", how="left")
        .merge(reviews, on="order_id", how="left")
    )
    fact["category"] = fact["category"].fillna("unknown")
    fact["revenue"] = fact["price"]
    fact["gmv"] = fact["price"] + fact["freight_value"]
    fact["freight_ratio"] = fact["freight_value"] / fact["price"].where(fact["price"] > 0)
    fact["same_state"] = fact["customer_state"] == fact["seller_state"]
    fact["is_late"] = fact["is_late"].astype("float")
    return fact.drop(columns=["customer_id"])


def load_fact(rebuild: bool = False) -> pd.DataFrame:
    """Load the processed fact table, building it from raw CSVs if needed."""
    if not rebuild:
        if FACT_PATH.exists():
            try:
                return pd.read_parquet(FACT_PATH)
            except Exception:  # pyarrow missing or blocked -> fall back to CSV
                pass
        if FACT_CSV_PATH.exists():
            return _read_fact_csv(FACT_CSV_PATH)
    fact = build_fact_items(load_raw())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    fact.to_csv(FACT_CSV_PATH, index=False, compression="gzip")
    try:
        fact.to_parquet(FACT_PATH, index=False)
    except Exception:
        pass
    return fact


def _read_fact_csv(path: Path) -> pd.DataFrame:
    fact = pd.read_csv(path, parse_dates=["order_purchase_timestamp", "month"])
    for c in ["is_delivered", "same_state"]:
        fact[c] = fact[c].astype(bool)
    return fact
