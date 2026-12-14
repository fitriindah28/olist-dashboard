"""Prescriptive layer: an AI agent that *decides* by querying the data itself.

The agent is given tools (functions over the real Olist data: KPIs,
diagnostics, forecast, what-if simulation). It chooses which tools to call,
reads the numbers, and returns decisions with the evidence behind them.

Works with the Anthropic API (set ANTHROPIC_API_KEY). Without a key, a
rule-based fallback produces recommendations from the same tools, so the
dashboard still works offline / on a public demo.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import diagnostics as dg
from . import forecast as fc
from .metrics import category_month_panel, category_summary, monthly_kpis, state_summary

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
MAX_TOOL_ROUNDS = 8


def _clean(obj: Any) -> Any:
    """Make pandas / numpy objects JSON-safe and compact."""
    if isinstance(obj, pd.DataFrame):
        return [_clean(r) for r in obj.to_dict(orient="records")]
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m")
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else round(float(obj), 4)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# --------------------------------------------------------------------------- data context + tools
@dataclass
class DataContext:
    fact: pd.DataFrame
    monthly: pd.DataFrame = field(init=False)
    panel: pd.DataFrame = field(init=False)
    best_model: str = field(init=False)
    elasticity: fc.Elasticity = field(init=False)
    scores: pd.DataFrame = field(init=False)

    def __post_init__(self):
        self.monthly = monthly_kpis(self.fact)
        self.panel = category_month_panel(self.fact)
        self.scores = fc.backtest_scores(fc.backtest(self.panel))
        self.best_model = self.scores.index[0]
        self.elasticity = fc.estimate_elasticities(self.panel)

    # ---- tools -----------------------------------------------------------
    def get_kpi_overview(self) -> dict:
        m = self.monthly
        last, prev = m.iloc[-1], m.iloc[-2]
        return {
            "period": f"{m['month'].min():%Y-%m} s/d {m['month'].max():%Y-%m}",
            "currency": "BRL",
            "total_revenue": m["revenue"].sum(), "total_orders": int(m["orders"].sum()),
            "last_month": last["month"],
            "last_month_kpis": {k: last[k] for k in ["revenue", "orders", "aov", "review", "late_rate", "freight_ratio"]},
            "mom_change_pct": {k: (last[k] / prev[k] - 1) * 100 for k in ["revenue", "orders", "review", "late_rate"]},
        }

    def get_monthly_trend(self, metrics: list[str] | None = None) -> list:
        allowed = ["revenue", "orders", "aov", "review", "late_rate", "freight_ratio", "delivery_days", "customers"]
        metrics = [x for x in (metrics or ["revenue", "orders", "review", "late_rate"]) if x in allowed]
        return _clean(self.monthly[["month", *metrics]])

    def get_category_table(self, top_n: int = 15, sort_by: str = "revenue") -> list:
        s = category_summary(self.fact)
        if sort_by not in s.columns:
            sort_by = "revenue"
        cols = ["category", "revenue", "orders", "avg_price", "freight_ratio", "review", "late_rate"]
        return _clean(s.sort_values(sort_by, ascending=False)[cols].head(int(top_n)))

    def get_state_table(self, top_n: int = 15, sort_by: str = "revenue") -> list:
        s = state_summary(self.fact)
        if sort_by not in s.columns:
            sort_by = "revenue"
        cols = ["customer_state", "revenue", "orders", "freight_ratio", "review", "late_rate", "delivery_days"]
        return _clean(s.sort_values(sort_by, ascending=False)[cols].head(int(top_n)))

    def get_diagnostics(self, topic: str, month: str | None = None) -> Any:
        if topic == "reviews":
            return {"review_by_delivery_delay": _clean(dg.review_by_delay(self.fact)),
                    "low_review_drivers_pp": _clean(dg.low_review_drivers(self.fact))}
        if topic == "lateness":
            v = dg.late_rate_vs_volume(self.monthly)
            return {"corr_monthly_orders_vs_late_rate": v["corr_orders_late"],
                    "worst_months": _clean(v["worst_months"]),
                    "worst_states": _clean(dg.late_by_state(self.fact).head(8))}
        if topic == "freight":
            return {"freight_drivers": _clean(dg.freight_drivers(self.fact)),
                    "states_highest_freight_ratio": _clean(dg.freight_by_state(self.fact).head(8))}
        if topic == "revenue_change":
            mth = pd.Timestamp(month) if month else self.monthly["month"].max()
            return {"decomposition": _clean(dg.revenue_change_decomposition(self.monthly, mth)),
                    "top_category_movers": _clean(dg.category_contribution(self.panel, mth))}
        return {"error": f"unknown topic {topic!r}; use reviews, lateness, freight, revenue_change"}

    def get_forecast(self, top_n: int = 10) -> dict:
        f = fc.forecast_next_month(self.panel, self.best_model)
        top = f.sort_values("forecast", ascending=False).head(int(top_n))
        return {
            "model": fc.MODELS[self.best_model],
            "backtest_mape_total": self.scores.loc[self.best_model, "MAPE total"],
            "target_month": f["target_month"].iloc[0],
            "revenue_this_month": f["revenue"].sum(),
            "forecast_next_month_total": f["forecast"].sum(),
            "by_category": _clean(top[["category", "revenue", "forecast"]]),
        }

    def simulate_scenario(self, freight_ratio_delta_pp: float = 0, price_change_pct: float = 0,
                          late_rate_delta_pp: float = 0, categories: list[str] | None = None) -> dict:
        base = fc.forecast_next_month(self.panel, self.best_model)
        mask = base["category"].isin(categories) if categories else np.ones(len(base), bool)
        sc = base.copy()
        sc.loc[mask, "forecast"] = fc.apply_scenario(base[mask], self.elasticity, freight_ratio_delta_pp,
                                                     price_change_pct, late_rate_delta_pp)["scenario"]
        el = self.elasticity
        return {
            "inputs": {"freight_ratio_delta_pp": freight_ratio_delta_pp, "price_change_pct": price_change_pct,
                       "late_rate_delta_pp": late_rate_delta_pp, "categories": categories or "all"},
            "baseline_next_month": base["forecast"].sum(),
            "scenario_next_month": sc["forecast"].sum(),
            "change_pct": (sc["forecast"].sum() / base["forecast"].sum() - 1) * 100,
            "elasticities_used": {k: {"coef": el.coef[k], "ci95": el.ci(k)} for k in el.coef},
            "note": "Elasticities are associations within category over time (two-way fixed effects), not a randomized experiment.",
        }


TOOL_SPECS = [
    {"name": "get_kpi_overview", "description": "Headline KPIs for the whole period and the latest month, with month-over-month change.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_monthly_trend", "description": "Monthly time series. Metrics: revenue, orders, aov, review, late_rate, freight_ratio, delivery_days, customers.",
     "input_schema": {"type": "object", "properties": {"metrics": {"type": "array", "items": {"type": "string"}}}}},
    {"name": "get_category_table", "description": "Product categories with revenue, orders, avg price, freight ratio, review, late rate.",
     "input_schema": {"type": "object", "properties": {"top_n": {"type": "integer"}, "sort_by": {"type": "string"}}}},
    {"name": "get_state_table", "description": "Brazilian customer states with revenue, orders, freight ratio, review, late rate, delivery days.",
     "input_schema": {"type": "object", "properties": {"top_n": {"type": "integer"}, "sort_by": {"type": "string"}}}},
    {"name": "get_diagnostics", "description": "Explain WHY a metric is high/low. topic: reviews | lateness | freight | revenue_change (month 'YYYY-MM' optional for revenue_change).",
     "input_schema": {"type": "object", "properties": {"topic": {"type": "string", "enum": ["reviews", "lateness", "freight", "revenue_change"]},
                                                         "month": {"type": "string"}}, "required": ["topic"]}},
    {"name": "get_forecast", "description": "Baseline forecast of next month's revenue (total and top categories) with the backtest error of the model.",
     "input_schema": {"type": "object", "properties": {"top_n": {"type": "integer"}}}},
    {"name": "simulate_scenario", "description": "What-if for next month: change shipping-cost ratio (percentage points), average price (%), late-delivery rate (pp), optionally only for some categories. Returns revenue impact.",
     "input_schema": {"type": "object", "properties": {
         "freight_ratio_delta_pp": {"type": "number"}, "price_change_pct": {"type": "number"},
         "late_rate_delta_pp": {"type": "number"}, "categories": {"type": "array", "items": {"type": "string"}}}}},
]

SYSTEM_PROMPT = """Kamu adalah analis bisnis senior untuk marketplace e-commerce Olist (Brasil, mata uang BRL).
Tugasmu: mengambil KEPUTUSAN berbasis data, bukan sekadar mendeskripsikan.

Cara kerja:
1. Pakai tools untuk mengambil angka nyata. Jangan pernah mengarang angka.
2. Cari masalah/peluang terbesar (deskriptif + diagnostik), cek prediksi bulan depan,
   lalu uji opsi keputusan dengan simulate_scenario sebelum merekomendasikannya.
3. Jawab dalam Bahasa Indonesia, format:
   ## Keputusan yang direkomendasikan
   (3–5 keputusan, urut prioritas; tiap keputusan: apa yang dilakukan, target/angka, dampak yang diperkirakan, bukti dari data)
   ## Risiko & asumsi
   (sebutkan keterbatasan: elastisitas adalah asosiasi, bukan eksperimen; error backtest model)
Singkat, tegas, setiap klaim disertai angka dari tools."""


# --------------------------------------------------------------------------- agent loop
@dataclass
class AgentResult:
    text: str
    trace: list[dict]
    used_llm: bool


def run_agent(ctx: DataContext, question: str, api_key: str | None = None, model: str = DEFAULT_MODEL,
              client: Any = None, on_step: Callable[[dict], None] | None = None) -> AgentResult:
    """Tool-use loop. `client` can be injected (tests); otherwise Anthropic SDK is used."""
    if client is None:
        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            return rule_based_recommendations(ctx)
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

    tools: dict[str, Callable[..., Any]] = {t["name"]: getattr(ctx, t["name"]) for t in TOOL_SPECS}
    messages: list[dict] = [{"role": "user", "content": question}]
    trace: list[dict] = []
    for _ in range(MAX_TOOL_ROUNDS):
        resp = client.messages.create(model=model, max_tokens=4000, system=SYSTEM_PROMPT,
                                      tools=TOOL_SPECS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            text = "\n".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            return AgentResult(text, trace, True)
        results = []
        for block in resp.content:
            if getattr(block, "type", "") != "tool_use":
                continue
            try:
                out = _clean(tools[block.name](**(block.input or {})))
                is_error = False
            except Exception as e:  # tool errors go back to the model, not to the user
                out, is_error = {"error": str(e)}, True
            step = {"tool": block.name, "input": block.input, "output": out}
            trace.append(step)
            if on_step:
                on_step(step)
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(out, ensure_ascii=False, default=str)[:20000],
                            "is_error": is_error})
        messages.append({"role": "user", "content": results})
    return AgentResult("Agen berhenti: batas jumlah langkah tercapai.", trace, True)


# --------------------------------------------------------------------------- offline fallback
def rule_based_recommendations(ctx: DataContext) -> AgentResult:
    """Deterministic decisions from the same tools (used when no API key)."""
    trace = []

    def call(name, **kw):
        out = _clean(getattr(ctx, name)(**kw))
        trace.append({"tool": name, "input": kw, "output": out})
        return out

    rev = call("get_diagnostics", topic="reviews")
    late = call("get_diagnostics", topic="lateness")
    frt = call("get_diagnostics", topic="freight")
    fcast = call("get_forecast")
    sim_late = call("simulate_scenario", late_rate_delta_pp=-5)
    sim_frt = call("simulate_scenario", freight_ratio_delta_pp=-2)

    drivers = {d["driver"]: d["effect_pp"] for d in rev["low_review_drivers_pp"]}
    worst_late = ", ".join(s["customer_state"] for s in late["worst_states"][:3])
    worst_frt = ", ".join(s["customer_state"] for s in frt["states_highest_freight_ratio"][:3])
    same_state = next(d["effect_pct"] for d in frt["freight_drivers"] if "negara bagian" in d["driver"])
    multi = drivers.get("Pesanan dari >1 penjual", 0)

    lo, hi = ctx.elasticity.ci("late_rate")
    late_note = " (efek ke omzet belum signifikan secara statistik; manfaat utamanya di rating)" if lo < 0 < hi else ""

    fcast["target_month"] = pd.Timestamp(fcast["target_month"]).strftime("%b %Y")
    text = f"""#### Keputusan yang direkomendasikan
*(mode offline berbasis aturan — isi ANTHROPIC_API_KEY untuk agen AI penuh)*

1. **Turunkan keterlambatan pengiriman.** Pesanan telat menaikkan peluang rating 1–2 bintang sebesar **{drivers.get('Pesanan telat (vs tepat waktu)', 0):.0f} poin persen**. Keterlambatan berkorelasi dengan volume bulanan (r = {late['corr_monthly_orders_vs_late_rate']:.2f}), jadi tambah kapasitas logistik menjelang bulan ramai. Prioritaskan negara bagian {worst_late}. Simulasi: keterlambatan turun 5 poin → omzet bulan depan **{sim_late['change_pct']:+.1f}%**{late_note}.
2. **Tekan rasio ongkir.** Penjual dan pembeli di negara bagian yang sama membuat ongkir **{abs(same_state):.0f}%** lebih murah. Rekrut penjual lokal di negara bagian dengan rasio ongkir tertinggi ({worst_frt}). Simulasi: rasio ongkir turun 2 poin → omzet **{sim_frt['change_pct']:+.1f}%**.
3. **Gabungkan pengiriman multi-penjual.** Pesanan dari lebih dari satu penjual menaikkan peluang rating buruk sebesar **{multi:.0f} poin**. Perlu konsolidasi atau komunikasi pengiriman terpisah yang lebih jelas.
4. **Rencanakan stok dan kapasitas untuk {fcast['target_month']}.** Prediksi omzet **BRL {fcast['forecast_next_month_total']:,.0f}** (model: {fcast['model']}, error backtest ±{fcast['backtest_mape_total']*100:.0f}%).

#### Risiko & asumsi
- Elastisitas adalah asosiasi dalam kategori dari waktu ke waktu, bukan hasil eksperimen.
- Model prediksi bulanan punya error backtest sekitar ±{fcast['backtest_mape_total']*100:.0f}%. Lonjakan seperti Black Friday sulit ditangkap karena datanya hanya mencakup satu kali November.
"""
    return AgentResult(text, trace, False)


# --------------------------------------------------------------------------- structured brief for the UI
ROLES = {
    "CEO / pemilik bisnis": "omzet",
    "Kepala logistik": "logistik",
    "Kepala marketing & kategori": "kategori",
}


def decision_brief(ctx: DataContext, role: str = "CEO / pemilik bisnis") -> dict:
    """Three decision cards + memo, computed from the same tools the agent uses."""
    late = ctx.get_diagnostics("lateness")
    frt = ctx.get_diagnostics("freight")
    rev = ctx.get_diagnostics("reviews")
    fcast = _clean(ctx.get_forecast(top_n=5))
    fcast["target_month"] = pd.Timestamp(fcast["target_month"]).strftime("%b %Y")
    sim_frt = ctx.simulate_scenario(freight_ratio_delta_pp=-2)
    sim_both = ctx.simulate_scenario(freight_ratio_delta_pp=-2, late_rate_delta_pp=-5)
    worst_late = [s["customer_state"] for s in _clean(late["worst_states"])[:3]]
    worst_frt = [s["customer_state"] for s in _clean(frt["states_highest_freight_ratio"])[:3]]
    late_pp = next(d["effect_pp"] for d in _clean(rev["low_review_drivers_pp"]) if d["driver"].startswith("Pesanan telat"))
    same = next(d["effect_pct"] for d in _clean(frt["freight_drivers"]) if "negara bagian" in d["driver"])
    gain = sim_frt["scenario_next_month"] - sim_frt["baseline_next_month"]
    top_cats = [c["category"] for c in _clean(fcast["by_category"])[:3]]
    worst_month = _clean(late["worst_months"])[0]
    worst_month["month"] = pd.Timestamp(worst_month["month"]).strftime("%b %Y")

    cards = {
        "omzet": dict(kind="good", eyebrow="Keputusan utama",
                      title=f"Turunkan rasio ongkir 2 poin lewat penjual lokal di {', '.join(worst_frt)}",
                      text=f"Simulasi: omzet {fcast['target_month']} naik {sim_frt['change_pct']:+.1f}% "
                           f"(≈ BRL {gain:,.0f}). Penjual satu negara bagian membuat ongkir {abs(same):.0f}% lebih murah."),
        "logistik": dict(kind="info", eyebrow="Peluang layanan",
                         title=f"Tambah kapasitas kurir di {', '.join(worst_late)} sebelum bulan ramai",
                         text=f"Pesanan telat menaikkan peluang rating 1–2 bintang {late_pp:.0f} poin. Puncak telat "
                              f"terjadi {worst_month['month']} ({worst_month['late_rate']:.0%}) saat volume tinggi "
                              f"(r = {late['corr_monthly_orders_vs_late_rate']:.2f})."),
        "kategori": dict(kind="info", eyebrow="Fokus kategori",
                         title=f"Prioritaskan stok {', '.join(top_cats[:2])} untuk {fcast['target_month']}",
                         text=f"Tiga kategori terbesar bulan depan: {', '.join(top_cats)}. Total prediksi omzet "
                              f"BRL {fcast['forecast_next_month_total']:,.0f}."),
    }
    first = ROLES.get(role, "omzet")
    order = [first] + [k for k in ["omzet", "logistik", "kategori"] if k != first]
    chosen = [dict(cards[k]) for k in order[:2]]
    chosen[0]["kind"], chosen[0]["eyebrow"] = "good", "Keputusan utama"
    chosen[1]["kind"] = "info"
    mo = ctx.monthly
    hi = mo[mo["late_rate"] > 0.12]
    chosen.append(dict(kind="warn", eyebrow="Pemicu waspada",
                       title="Bertindak bila keterlambatan bulanan melewati 12%",
                       text=f"Di {len(hi)} bulan yang melewati level itu ({', '.join(f'{x:%b %Y}' for x in hi['month'])}), "
                            f"rating rata-rata turun ke {hi['review'].max():.2f} atau lebih rendah, dibanding "
                            f"{mo.loc[mo['late_rate'] <= 0.12, 'review'].mean():.2f} di bulan lain. Siapkan kurir cadangan "
                            "dan kabari pembeli lebih awal."))
    memo = (f"Prediksi omzet {fcast['target_month']} adalah BRL {fcast['forecast_next_month_total']:,.0f} "
            f"(error uji mundur ±{fcast['backtest_mape_total'] * 100:.0f}%). Dua tuas yang paling terukur dari data "
            f"adalah biaya kirim dan ketepatan pengiriman. Kalau rasio ongkir turun 2 poin dan keterlambatan turun "
            f"5 poin sekaligus, simulasi memperkirakan omzet {sim_both['change_pct']:+.1f}%. Efek ongkir signifikan "
            f"secara statistik, sedangkan efek keterlambatan terutama terlihat di rating, bukan langsung di omzet. "
            f"Semua angka adalah asosiasi dari data historis, bukan hasil eksperimen, jadi uji dulu di satu "
            f"negara bagian sebelum diterapkan menyeluruh.")
    payload = (f"{ctx.monthly['month'].min():%b %Y}–{ctx.monthly['month'].max():%b %Y}, "
               f"{int(ctx.monthly['orders'].sum()):,} pesanan, {ctx.fact['category'].nunique()} kategori, "
               f"model {fc.MODELS[ctx.best_model]}")
    return {"cards": chosen, "memo": memo, "payload": payload}
