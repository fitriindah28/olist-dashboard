"""Predictive layer.

Two parts, kept separate on purpose:

1. **Baseline forecast** of next month's revenue per category (and in total).
   Several candidate models are compared in an honest walk-forward backtest
   (retrain every month, predict the next one); the dashboard uses whichever
   has the lowest error, and shows the comparison.

2. **Cost scenario** ("if next month's shipping cost / price is X, what
   happens?"). The effect sizes are elasticities estimated with a two-way
   fixed-effects panel regression (category FE + month FE), i.e. *within* a
   category and net of market-wide shocks such as Black Friday. They are
   applied on top of the baseline forecast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .stats import RidgeReg, ols

RIDGE_FEATURES = ["dev3", "mom", "is_nov"]
FILL_MEDIAN: list[str] = []


# --------------------------------------------------------------------------- features
def make_features(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["category", "month"]).copy()
    g = p.groupby("category")
    p["lrev"] = np.log1p(p["revenue"])
    p["lrev_lag1"] = g["lrev"].shift(1)
    p["ma3"] = g["lrev"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    p["mom"] = (p["lrev"] - p["lrev_lag1"]).fillna(0)
    p["dev3"] = p["lrev"] - p["ma3"]
    p["lavg_price"] = np.log(p["avg_price"])
    p["target_month"] = p["month"] + pd.offsets.MonthBegin(1)
    p["is_nov"] = (p["target_month"].dt.month == 11).astype(int)
    p["y"] = g["lrev"].shift(-1)
    return p


def _fill(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in FILL_MEDIAN:
        df[c] = df[c].fillna(ref[c].median())
    return df


def _predict(model: str, train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Predicted log1p(revenue) for the month after each row."""
    if model == "naive":
        return rows["lrev"].to_numpy()
    if model == "ma3":
        return rows["ma3"].to_numpy()
    tr = _fill(train[train["revenue"] > 0], train)
    rr = _fill(rows, train)
    reg = RidgeReg(alpha=10.0).fit(tr[RIDGE_FEATURES], tr["y"] - tr["lrev"], sample_weight=np.sqrt(tr["revenue"]))
    ridge = rr["lrev"].to_numpy() + reg.predict(rr[RIDGE_FEATURES])
    if model == "ridge":
        return ridge
    if model == "blend":
        return 0.5 * ridge + 0.5 * rr["lrev"].to_numpy()
    raise ValueError(model)


MODELS = {
    "naive": "Naive (sama dengan bulan ini)",
    "ma3": "Rata-rata 3 bulan",
    "ridge": "Ridge (momentum + efek November)",
    "blend": "Blend 50% Ridge + 50% Naive",
}


# --------------------------------------------------------------------------- backtest
def backtest(panel: pd.DataFrame, min_train_months: int = 6) -> pd.DataFrame:
    """Walk-forward: for each target month, train only on earlier data."""
    feats = make_features(panel)
    labelled = feats.dropna(subset=["y"])
    target_months = sorted(labelled["target_month"].unique())[min_train_months:]
    rows = []
    for tm in target_months:
        train = labelled[labelled["target_month"] < tm]
        test = labelled[labelled["target_month"] == tm]
        actual = np.expm1(test["y"]).to_numpy()
        for m in MODELS:
            pred = np.clip(np.expm1(_predict(m, train, test)), 0, None)
            rows.append({
                "target_month": tm, "model": m,
                "actual": actual.sum(), "pred": pred.sum(),
                "abs_err_cat": np.abs(pred - actual).sum(),
            })
    return pd.DataFrame(rows)


def backtest_scores(bt: pd.DataFrame) -> pd.DataFrame:
    s = bt.groupby("model").apply(lambda d: pd.Series({
        "WAPE kategori": d["abs_err_cat"].sum() / d["actual"].sum(),
        "MAPE total": (np.abs(d["pred"] - d["actual"]) / d["actual"]).mean(),
    }), include_groups=False)
    s["Model"] = s.index.map(MODELS)
    return s.sort_values("WAPE kategori")


# --------------------------------------------------------------------------- elasticities
@dataclass
class Elasticity:
    coef: dict[str, float]
    se: dict[str, float]
    n_obs: int
    n_categories: int

    def ci(self, k: str) -> tuple[float, float]:
        return self.coef[k] - 1.96 * self.se[k], self.coef[k] + 1.96 * self.se[k]


ELASTICITY_LABELS = {
    "freight_ratio": "Rasio ongkir (ongkir / harga)",
    "lavg_price": "log Harga rata-rata",
    "late_rate": "Tingkat keterlambatan",
}


def estimate_elasticities(panel: pd.DataFrame, top_n: int = 40) -> Elasticity:
    """Two-way FE (category + month), weighted by sqrt(revenue), clustered SE.

    log(revenue) = b1*freight_ratio + b2*log(avg_price) + b3*late_rate + FE
    """
    top = panel.groupby("category")["revenue"].sum().nlargest(top_n).index
    q = panel[panel["category"].isin(top) & (panel["revenue"] > 0)].copy()
    q["ly"] = np.log(q["revenue"])
    q["lavg_price"] = np.log(q["avg_price"])
    cols = ["ly", "freight_ratio", "lavg_price", "late_rate"]
    q = q.dropna(subset=cols)
    x = q[cols].copy()
    for _ in range(30):  # alternating projections = within transformation for 2 FE
        x = x - x.groupby(q["category"]).transform("mean")
        x = x - x.groupby(q["month"]).transform("mean")
    regs = cols[1:]
    res = ols(x["ly"], x[regs], weights=np.sqrt(q["revenue"]), cov="cluster", groups=q["category"])
    return Elasticity(res.params.to_dict(), res.bse.to_dict(), len(q), q["category"].nunique())


# --------------------------------------------------------------------------- forecast + scenario
def forecast_next_month(panel: pd.DataFrame, model: str) -> pd.DataFrame:
    """Baseline forecast for the month after the last month in the panel."""
    feats = make_features(panel)
    last = feats["month"].max()
    train = feats.dropna(subset=["y"])
    rows = feats[feats["month"] == last].copy()
    rows["forecast"] = np.clip(np.expm1(_predict(model, train, rows)), 0, None)
    return rows[["category", "month", "target_month", "revenue", "avg_price", "freight_ratio",
                 "late_rate", "forecast"]]


def apply_scenario(fc: pd.DataFrame, el: Elasticity, freight_ratio_delta_pp: float = 0.0,
                   price_change_pct: float = 0.0, late_rate_delta_pp: float = 0.0) -> pd.DataFrame:
    """Shift the baseline with the estimated elasticities.

    freight_ratio_delta_pp: change in shipping cost as % of price, in percentage points
    price_change_pct: % change in average price
    late_rate_delta_pp: change in late-delivery rate, in percentage points
    """
    out = fc.copy()
    log_effect = (
        el.coef["freight_ratio"] * freight_ratio_delta_pp / 100
        + el.coef["lavg_price"] * np.log1p(price_change_pct / 100)
        + el.coef["late_rate"] * late_rate_delta_pp / 100
    )
    out["scenario"] = out["forecast"] * np.exp(log_effect)
    return out
