"""Descriptive aggregates: monthly KPIs and the category x month panel."""
from __future__ import annotations

import pandas as pd


def _agg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = df.groupby(keys)
    out = g.agg(
        revenue=("revenue", "sum"),
        freight=("freight_value", "sum"),
        items=("order_item_id", "size"),
        orders=("order_id", "nunique"),
        customers=("customer_unique_id", "nunique"),
        avg_price=("price", "mean"),
        avg_freight=("freight_value", "mean"),
        review=("review_score", "mean"),
        late_rate=("is_late", "mean"),
        delivery_days=("delivery_days", "mean"),
    ).reset_index()
    out["freight_ratio"] = out["freight"] / out["revenue"]
    out["aov"] = (out["revenue"] + out["freight"]) / out["orders"]
    return out


def monthly_kpis(fact: pd.DataFrame) -> pd.DataFrame:
    m = _agg(fact, ["month"]).sort_values("month")
    m["revenue_mom"] = m["revenue"].pct_change()
    return m


def category_month_panel(fact: pd.DataFrame) -> pd.DataFrame:
    """Every category x every month (missing months filled with zero sales)."""
    panel = _agg(fact, ["category", "month"])
    months = sorted(fact["month"].unique())
    full = pd.MultiIndex.from_product([panel["category"].unique(), months],
                                      names=["category", "month"])
    panel = panel.set_index(["category", "month"]).reindex(full).reset_index()
    for c in ["revenue", "freight", "items", "orders", "customers"]:
        panel[c] = panel[c].fillna(0)
    return panel.sort_values(["category", "month"]).reset_index(drop=True)


def category_summary(fact: pd.DataFrame) -> pd.DataFrame:
    return _agg(fact, ["category"]).sort_values("revenue", ascending=False)


def state_summary(fact: pd.DataFrame) -> pd.DataFrame:
    return _agg(fact, ["customer_state"]).sort_values("revenue", ascending=False)
