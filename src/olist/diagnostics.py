"""Diagnostic layer: *why* is a metric high or low?

Each function returns plain DataFrames / dicts so the dashboard and the AI
agent can both use them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import design, ols


# --------------------------------------------------------------------------- revenue change
def revenue_change_decomposition(monthly: pd.DataFrame, month: pd.Timestamp) -> dict:
    """Split revenue change vs previous month into 'number of orders' and
    'revenue per order' effects (additive, midpoint/Shapley split)."""
    m = monthly.set_index("month")
    prev = month - pd.offsets.MonthBegin(1)
    if prev not in m.index:
        return {}
    o0, o1 = m.loc[prev, "orders"], m.loc[month, "orders"]
    r0, r1 = m.loc[prev, "revenue"] / o0, m.loc[month, "revenue"] / o1
    return {
        "month": month, "prev_month": prev,
        "revenue_prev": m.loc[prev, "revenue"], "revenue": m.loc[month, "revenue"],
        "delta": m.loc[month, "revenue"] - m.loc[prev, "revenue"],
        "effect_orders": (o1 - o0) * (r0 + r1) / 2,
        "effect_revenue_per_order": (r1 - r0) * (o0 + o1) / 2,
    }


def category_contribution(panel: pd.DataFrame, month: pd.Timestamp, top: int = 8) -> pd.DataFrame:
    prev = month - pd.offsets.MonthBegin(1)
    a = panel[panel["month"] == prev].set_index("category")["revenue"]
    b = panel[panel["month"] == month].set_index("category")["revenue"]
    d = (b - a).rename("delta").to_frame()
    d["share_of_change"] = d["delta"] / d["delta"].sum() if d["delta"].sum() else np.nan
    d = d.reindex(d["delta"].abs().sort_values(ascending=False).index).head(top)
    return d.reset_index()


# --------------------------------------------------------------------------- reviews
def _orders(fact: pd.DataFrame) -> pd.DataFrame:
    """Order-level table (reviews, lateness, freight are order properties)."""
    o = fact.groupby("order_id").agg(
        month=("month", "first"),
        review=("review_score", "first"),
        is_late=("is_late", "first"),
        delay_days=("delay_days", "first"),
        delivery_days=("delivery_days", "first"),
        price=("price", "sum"),
        freight=("freight_value", "sum"),
        n_items=("order_item_id", "size"),
        n_sellers=("seller_id", "nunique"),
        same_state=("same_state", "min"),
        customer_state=("customer_state", "first"),
        weight_kg=("product_weight_g", lambda s: s.sum() / 1000),
    ).reset_index()
    o["freight_ratio"] = o["freight"] / o["price"]
    o["low_review"] = (o["review"] <= 2).astype(float)
    return o


def review_by_delay(fact: pd.DataFrame) -> pd.DataFrame:
    o = _orders(fact).dropna(subset=["review", "delay_days"])
    bins = [-np.inf, -10, -3, 0, 3, 10, np.inf]
    labels = [">10 hari lebih cepat", "3–10 hari lebih cepat", "0–3 hari lebih cepat",
              "Telat 0–3 hari", "Telat 3–10 hari", "Telat >10 hari"]
    o["delay_bucket"] = pd.cut(o["delay_days"], bins=bins, labels=labels)
    return o.groupby("delay_bucket", observed=True).agg(
        orders=("order_id", "size"), avg_review=("review", "mean"),
        low_review_rate=("low_review", "mean")).reset_index()


def low_review_drivers(fact: pd.DataFrame) -> pd.DataFrame:
    """Linear probability model: what raises the chance of a 1–2 star review?
    Coefficients are in percentage points of probability."""
    o = _orders(fact).dropna(subset=["review", "is_late", "delivery_days", "freight_ratio"])
    o["multi_seller"] = (o["n_sellers"] > 1).astype(int)
    o["multi_item"] = (o["n_items"] > 1).astype(int)
    o["same_state"] = o["same_state"].astype(int)
    o["log_price"] = np.log(o["price"])
    o["freight_ratio_c"] = o["freight_ratio"].clip(upper=2)
    X = design(o, ["is_late", "delivery_days", "freight_ratio_c", "multi_seller", "multi_item",
                   "same_state", "log_price"], dummies=["month"])
    res = ols(o["low_review"], X, cov="HC1")
    labels = {
        "is_late": "Pesanan telat (vs tepat waktu)",
        "delivery_days": "+1 hari lama pengiriman",
        "freight_ratio_c": "+100% rasio ongkir/harga",
        "multi_seller": "Pesanan dari >1 penjual",
        "multi_item": "Pesanan berisi >1 item",
        "same_state": "Penjual & pembeli satu negara bagian",
        "log_price": "Harga 2,7x lebih mahal (log)",
    }
    rows = [{"driver": labels[k], "effect_pp": res.params[k] * 100,
             "ci_low": res.conf_int().loc[k, 0] * 100, "ci_high": res.conf_int().loc[k, 1] * 100,
             "p_value": res.pvalues[k]} for k in labels]
    return pd.DataFrame(rows).sort_values("effect_pp", ascending=False)


# --------------------------------------------------------------------------- lateness
def late_rate_vs_volume(monthly: pd.DataFrame) -> dict:
    m = monthly.dropna(subset=["late_rate"])
    r = np.corrcoef(m["orders"], m["late_rate"])[0, 1]
    return {"corr_orders_late": r, "worst_months": m.nlargest(3, "late_rate")[["month", "late_rate", "orders"]]}


def late_by_state(fact: pd.DataFrame, min_orders: int = 300) -> pd.DataFrame:
    o = _orders(fact)
    s = o.groupby("customer_state").agg(orders=("order_id", "size"), late_rate=("is_late", "mean"),
                                        delivery_days=("delivery_days", "mean"),
                                        review=("review", "mean")).reset_index()
    return s[s["orders"] >= min_orders].sort_values("late_rate", ascending=False)


# --------------------------------------------------------------------------- freight
def freight_drivers(fact: pd.DataFrame) -> pd.DataFrame:
    """What makes shipping expensive? log(freight) regression at item level."""
    d = fact.dropna(subset=["product_weight_g", "freight_value"]).copy()
    d = d[(d["freight_value"] > 0) & (d["product_weight_g"] > 0)]
    d["log_freight"] = np.log(d["freight_value"])
    d["log_weight"] = np.log(d["product_weight_g"])
    d["log_price"] = np.log(d["price"])
    d["same_state"] = d["same_state"].astype(int)
    res = ols(d["log_freight"], design(d, ["log_weight", "log_price", "same_state"], dummies=["customer_state"]))
    labels = {
        "log_weight": "Berat barang 2x lipat",
        "log_price": "Harga barang 2x lipat",
        "same_state": "Penjual & pembeli satu negara bagian",
    }
    rows = []
    for k, lab in labels.items():
        b = res.params[k]
        pct = (2 ** b - 1) * 100 if k.startswith("log_") else (np.exp(b) - 1) * 100
        rows.append({"driver": lab, "effect_pct": pct})
    return pd.DataFrame(rows)


def freight_by_state(fact: pd.DataFrame, min_items: int = 300) -> pd.DataFrame:
    s = fact.groupby("customer_state").agg(items=("order_item_id", "size"),
                                           avg_freight=("freight_value", "mean"),
                                           freight=("freight_value", "sum"),
                                           revenue=("revenue", "sum")).reset_index()
    s["freight_ratio"] = s["freight"] / s["revenue"]
    return s[s["items"] >= min_items].sort_values("freight_ratio", ascending=False)


# --------------------------------------------------------------------------- automatic detection
def month_story(monthly: pd.DataFrame, panel: pd.DataFrame, month: pd.Timestamp) -> dict:
    """Three-step explanation of one month: condition, trigger, context."""
    m = monthly.set_index("month")
    row = m.loc[month]
    prev = month - pd.offsets.MonthBegin(1)
    d = revenue_change_decomposition(monthly, month)
    mom = row["revenue"] / m.loc[prev, "revenue"] - 1 if prev in m.index else np.nan
    movers = category_contribution(panel, month, top=3) if prev in m.index else pd.DataFrame()
    driver = ("jumlah pesanan" if d and abs(d["effect_orders"]) >= abs(d["effect_revenue_per_order"])
              else "nilai per pesanan")
    top_cat = movers.iloc[0] if len(movers) else None
    trig_title = (f"Didorong oleh {driver}" if d else "Bulan pertama data")
    trig_text = ""
    if d:
        trig_text = (f"Efek jumlah pesanan {d['effect_orders']:+,.0f} BRL, efek nilai per pesanan "
                     f"{d['effect_revenue_per_order']:+,.0f} BRL.")
        if top_cat is not None:
            trig_text += f" Kategori paling berpengaruh: {top_cat['category']} ({top_cat['delta']:+,.0f} BRL)."
    avg_late, avg_rev = monthly["late_rate"].mean(), monthly["review"].mean()
    ctx_bits = []
    if month.month == 11:
        ctx_bits.append("November adalah bulan Black Friday, saat permintaan e-commerce memuncak.")
    ctx_bits.append(f"Keterlambatan {row['late_rate']:.1%} (rata-rata {avg_late:.1%}) dan rating "
                    f"{row['review']:.2f} (rata-rata {avg_rev:.2f}).")
    if row["late_rate"] > avg_late * 1.5:
        ctx_title = "Logistik sedang kewalahan"
    elif month.month == 11:
        ctx_title = "Musim belanja Black Friday"
    elif row["review"] >= avg_rev:
        ctx_title = "Layanan dalam kondisi baik"
    else:
        ctx_title = "Kepuasan pelanggan di bawah rata-rata"
    return {
        "condition_title": f"{month:%B %Y}",
        "condition_text": (f"Omzet BRL {row['revenue']:,.0f}"
                           + (f" ({mom:+.1%} dibanding bulan sebelumnya)" if not np.isnan(mom) else "")
                           + f", dari {int(row['orders']):,} pesanan."),
        "trigger_title": trig_title, "trigger_text": trig_text,
        "context_title": ctx_title, "context_text": " ".join(ctx_bits),
    }


def detect_anomalies(monthly: pd.DataFrame, panel: pd.DataFrame, top: int = 6) -> pd.DataFrame:
    """Months where a KPI deviates most from normal, each with an automatic diagnosis."""
    m = monthly.copy().reset_index(drop=True)
    m["rev_mom"] = m["revenue"].pct_change()
    avg_orders = m["orders"].mean()
    checks = [
        ("rev_mom", 1, "Omzet melonjak"), ("rev_mom", -1, "Omzet anjlok"),
        ("late_rate", 1, "Telat tinggi"), ("review", -1, "Rating turun"),
        ("freight_ratio", 1, "Ongkir mahal"),
    ]
    rows = []
    for col, sign, label in checks:
        s = m[col]
        base = s
        if col == "rev_mom":  # first months are data-collection ramp-up, not real anomalies
            base = s[m["month"] >= pd.Timestamp("2017-04-01")]
        z = (s - base.mean()) / base.std()
        ok = (sign * z) > 1.2
        if col == "rev_mom":
            ok &= m["month"] >= pd.Timestamp("2017-04-01")
        for i in m.index[ok]:
            r = m.loc[i]
            mth = r["month"]
            if col == "rev_mom":
                d = revenue_change_decomposition(monthly, mth)
                drv = "jumlah pesanan" if abs(d["effect_orders"]) >= abs(d["effect_revenue_per_order"]) else "nilai per pesanan"
                cc = category_contribution(panel, mth, top=1)
                why = (f"Omzet {r['rev_mom']:+.0%} dibanding bulan sebelumnya, terutama karena {drv}. "
                       f"Kategori paling berpengaruh: {cc.iloc[0]['category']}.")
                if mth.month == 11:
                    why += " Bertepatan dengan Black Friday."
            elif col == "late_rate":
                why = (f"{r['late_rate']:.0%} pesanan telat (rata-rata {m['late_rate'].mean():.0%}). Volume "
                       f"{int(r['orders']):,} pesanan, {r['orders'] / avg_orders - 1:+.0%} dari rata-rata bulanan, "
                       "sehingga kapasitas pengiriman tertekan.")
            elif col == "review":
                why = (f"Rating rata-rata {r['review']:.2f} (normalnya {m['review'].mean():.2f}). Di bulan yang sama "
                       f"{r['late_rate']:.0%} pesanan telat, penyebab utama rating buruk.")
            else:
                why = (f"Ongkir {r['freight_ratio']:.1%} dari harga barang (rata-rata {m['freight_ratio'].mean():.1%}). "
                       "Pembeli membayar lebih mahal untuk pengiriman.")
            rows.append({"month": mth, "label": label, "score": abs(z[i]), "revenue": r["revenue"],
                         "late_rate": r["late_rate"], "review": r["review"], "diagnosis": why})
    out = pd.DataFrame(rows).sort_values("score", ascending=False).head(top)
    return out.reset_index(drop=True)
