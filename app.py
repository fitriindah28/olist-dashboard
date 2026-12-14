"""Olist E-Commerce Analytics Dashboard
Deskriptif · Prediktif · Diagnostik · Preskriptif (AI agent)

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from olist import diagnostics as dg  # noqa: E402
from olist import forecast as fc  # noqa: E402
from olist.agent import DEFAULT_MODEL, DataContext, run_agent  # noqa: E402
from olist.data import check_raw_files, load_fact, FACT_PATH  # noqa: E402
from olist.metrics import category_month_panel, category_summary, monthly_kpis, state_summary  # noqa: E402

st.set_page_config(page_title="Olist Analytics", page_icon="📦", layout="wide")

# Validated categorical palette (slots 1-3) + neutral, see README "Design".
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
BRL = "BRL {:,.0f}"


def brl_short(v: float) -> str:
    return f"BRL {v / 1e6:.2f} jt" if abs(v) >= 1e6 else f"BRL {v / 1e3:,.0f} rb"


def style(fig: go.Figure, height: int = 340, legend: bool = False) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), showlegend=legend,
                      hovermode="x unified" if any(t.type == "scatter" for t in fig.data) else "closest",
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0))
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(title=None)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    fig.update_traces(selector=dict(type="scatter"), line_width=2)
    return fig


def show_table(df: pd.DataFrame, fmt: dict | None = None) -> None:
    """st.dataframe needs pyarrow; if it is missing/blocked, fall back to plain HTML."""
    try:
        import pyarrow  # noqa: F401
        st.dataframe(df.style.format(fmt) if fmt else df, width="stretch", hide_index=True)
    except Exception:
        out = df.copy()
        for c, f in (fmt or {}).items():
            out[c] = out[c].map(f.format)
        st.markdown(out.to_html(index=False, border=0), unsafe_allow_html=True)


# --------------------------------------------------------------------------- data
if check_raw_files() and not FACT_PATH.exists():
    st.error("Data belum ada. Jalankan dulu:\n\n```\npython scripts/download_data.py\npython scripts/build_dataset.py\n```")
    st.stop()


@st.cache_resource(show_spinner="Memuat data & melatih model…")
def get_ctx() -> DataContext:
    return DataContext(load_fact())


ctx = get_ctx()
fact, monthly, panel = ctx.fact, ctx.monthly, ctx.panel
months = list(monthly["month"])

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📦 Olist Analytics")
    st.caption("Data asli marketplace Olist (Brasil), Jan 2017 – Agu 2018. "
               f"{fact['order_id'].nunique():,} pesanan · {len(fact):,} item.")
    rng = st.select_slider("Periode (tab Deskriptif)", options=months, value=(months[0], months[-1]),
                           format_func=lambda d: d.strftime("%b %Y"))
    cats = st.multiselect("Filter kategori (tab Deskriptif)", sorted(fact["category"].unique()))
    st.divider()
    st.subheader("🤖 Agen AI")
    api_key = st.text_input("Anthropic API key", type="password",
                            value=os.getenv("ANTHROPIC_API_KEY", ""),
                            help="Tanpa key, tab Preskriptif memakai mode rule-based.")
    model_name = st.text_input("Model", value=DEFAULT_MODEL)

st.title("Dashboard Analitik E-Commerce Olist")
tab_desc, tab_pred, tab_diag, tab_presc = st.tabs(
    ["📊 Deskriptif", "🔮 Prediktif", "🔍 Diagnostik", "🤖 Preskriptif (AI)"])

# =========================================================================== DESKRIPTIF
with tab_desc:
    f = fact[(fact["month"] >= rng[0]) & (fact["month"] <= rng[1])]
    if cats:
        f = f[f["category"].isin(cats)]
    if f.empty:
        st.warning("Tidak ada data untuk filter ini.")
    else:
        m = monthly_kpis(f)
        c = st.columns(5)
        c[0].metric("Omzet (harga barang)", brl_short(f["revenue"].sum()), help=BRL.format(f["revenue"].sum()))
        c[1].metric("Pesanan", f"{f['order_id'].nunique():,}")
        c[2].metric("Nilai rata-rata pesanan", BRL.format((f["revenue"].sum() + f["freight_value"].sum()) / f["order_id"].nunique()))
        c[3].metric("Rating rata-rata", f"{f.groupby('order_id')['review_score'].first().mean():.2f} ★")
        c[4].metric("Pesanan telat", f"{f.groupby('order_id')['is_late'].first().mean():.1%}")

        l, r = st.columns(2)
        fig = px.line(m, x="month", y="revenue", markers=True, title="Omzet bulanan (BRL)",
                      color_discrete_sequence=[BLUE])
        l.plotly_chart(style(fig), width="stretch")
        fig = px.line(m, x="month", y="orders", markers=True, title="Jumlah pesanan per bulan",
                      color_discrete_sequence=[BLUE])
        r.plotly_chart(style(fig), width="stretch")

        l, r = st.columns(2)
        cs = category_summary(f).head(12).sort_values("revenue")
        fig = px.bar(cs, x="revenue", y="category", orientation="h", title="12 kategori teratas berdasarkan omzet",
                     color_discrete_sequence=[BLUE], hover_data={"orders": True, "review": ":.2f"})
        l.plotly_chart(style(fig, 420), width="stretch")
        ss = state_summary(f).head(12).sort_values("revenue")
        fig = px.bar(ss, x="revenue", y="customer_state", orientation="h",
                     title="12 negara bagian teratas (lokasi pembeli)", color_discrete_sequence=[BLUE],
                     hover_data={"orders": True, "late_rate": ":.1%"})
        r.plotly_chart(style(fig, 420), width="stretch")

        l, r = st.columns(2)
        rv = f.groupby("order_id")["review_score"].first().round().value_counts().sort_index().reset_index()
        rv.columns = ["rating", "pesanan"]
        fig = px.bar(rv, x="rating", y="pesanan", title="Sebaran rating ulasan", color_discrete_sequence=[BLUE])
        l.plotly_chart(style(fig), width="stretch")
        fig = px.line(m, x="month", y="freight_ratio", markers=True, title="Rasio ongkir terhadap harga barang",
                      color_discrete_sequence=[ORANGE])
        fig.update_yaxes(tickformat=".0%")
        r.plotly_chart(style(fig), width="stretch")

        with st.expander("Tabel KPI bulanan"):
            show_table(m)
            st.download_button("Unduh CSV", m.to_csv(index=False), "kpi_bulanan.csv")

# =========================================================================== PREDIKTIF
with tab_pred:
    st.markdown("**Pertanyaan:** kalau bulan tertentu biayanya sekian, bulan depannya akan seperti apa?")
    base_opts = months[5:]
    c1, c2, c3, c4 = st.columns(4)
    base_month = c1.selectbox("Bulan dasar", base_opts, index=len(base_opts) - 1,
                              format_func=lambda d: d.strftime("%b %Y"))
    hist = panel[panel["month"] <= base_month]
    base_row = monthly.set_index("month").loc[base_month]
    fr_now = round(base_row["freight_ratio"] * 100, 1)
    fr_plan = c2.number_input("Rasio ongkir bulan depan (%)", 5.0, 40.0, float(round(fr_now, 1)), 0.5,
                              help=f"Bulan dasar: {fr_now:.1f}% (ongkir ÷ harga barang)")
    price_chg = c3.slider("Perubahan harga rata-rata (%)", -20, 20, 0)
    late_now = round(base_row["late_rate"] * 100, 1)
    late_plan = c4.number_input("Tingkat telat bulan depan (%)", 0.0, 40.0, float(round(late_now, 1)), 0.5,
                                help=f"Bulan dasar: {late_now:.1f}%")

    base_fc = fc.forecast_next_month(hist, ctx.best_model)
    scen = fc.apply_scenario(base_fc, ctx.elasticity, fr_plan - fr_now, price_chg, late_plan - late_now)
    target = base_fc["target_month"].iloc[0]
    actual_next = monthly.set_index("month")["revenue"].get(target)
    mape = ctx.scores.loc[ctx.best_model, "MAPE total"]

    k = st.columns(4)
    k[0].metric(f"Omzet {base_month:%b %Y} (aktual)", BRL.format(base_fc["revenue"].sum()))
    k[1].metric(f"Prediksi {target:%b %Y} (baseline)", BRL.format(base_fc["forecast"].sum()),
                f"{base_fc['forecast'].sum() / base_fc['revenue'].sum() - 1:+.1%} vs bulan dasar")
    k[2].metric("Prediksi dengan skenario biaya", BRL.format(scen["scenario"].sum()),
                f"{scen['scenario'].sum() / base_fc['forecast'].sum() - 1:+.1%} vs baseline")
    k[3].metric(f"Aktual {target:%b %Y}", BRL.format(actual_next) if actual_next is not None else "–",
                f"error baseline {base_fc['forecast'].sum() / actual_next - 1:+.1%}" if actual_next is not None else None,
                delta_color="off")

    # history + backtest + forecast band
    bt = fc.backtest(panel)
    btm = bt[bt["model"] == ctx.best_model]
    fig = go.Figure()
    fig.add_scatter(x=monthly["month"], y=monthly["revenue"], name="Aktual", mode="lines+markers",
                    line_color=BLUE)
    fig.add_scatter(x=btm["target_month"], y=btm["pred"], name="Prediksi backtest (walk-forward)",
                    mode="lines+markers", line=dict(color=GRAY, dash="dot"))
    lo, hi = base_fc["forecast"].sum() * (1 - mape), base_fc["forecast"].sum() * (1 + mape)
    fig.add_scatter(x=[target, target], y=[lo, hi], mode="lines", line=dict(color=ORANGE, width=6),
                    opacity=0.35, name=f"Rentang ±{mape:.0%} (error backtest)")
    fig.add_scatter(x=[target], y=[scen["scenario"].sum()], mode="markers", name="Prediksi skenario",
                    marker=dict(color=ORANGE, size=12, symbol="diamond"))
    fig.update_layout(title="Omzet aktual vs prediksi")
    st.plotly_chart(style(fig, 400, legend=True), width="stretch")

    l, r = st.columns([3, 2])
    top = scen.sort_values("forecast", ascending=False).head(10).iloc[::-1]
    fig = go.Figure()
    fig.add_bar(y=top["category"], x=top["revenue"], orientation="h", name=f"{base_month:%b %Y} aktual",
                marker_color=GRAY)
    fig.add_bar(y=top["category"], x=top["scenario"], orientation="h", name=f"{target:%b %Y} prediksi skenario",
                marker_color=ORANGE)
    fig.update_layout(title="Prediksi per kategori (10 teratas)", barmode="group", bargap=0.25)
    l.plotly_chart(style(fig, 460, legend=True), width="stretch")

    with r:
        st.markdown("**Akurasi model (backtest walk-forward)**")
        sc = ctx.scores.reset_index(drop=True)[["Model", "WAPE kategori", "MAPE total"]]
        show_table(sc, {"WAPE kategori": "{:.1%}", "MAPE total": "{:.1%}"})
        st.caption("Model dilatih ulang tiap bulan hanya dengan data sebelumnya. Dashboard otomatis memakai "
                   "model dengan error terendah.")
        el = ctx.elasticity
        st.markdown("**Efek biaya terhadap omzet** (panel fixed-effect)")
        rows = []
        for key_, lab in fc.ELASTICITY_LABELS.items():
            lo_, hi_ = el.ci(key_)
            rows.append({"Variabel": lab, "Koefisien": el.coef[key_], "CI 95%": f"[{lo_:.2f}, {hi_:.2f}]",
                         "Signifikan": "ya" if (lo_ > 0 or hi_ < 0) else "tidak"})
        show_table(pd.DataFrame(rows), {"Koefisien": "{:.2f}"})
        st.caption(f"Rasio ongkir +1 poin → omzet kategori ≈ {np.expm1(el.coef['freight_ratio'] / 100):+.1%}. "
                   f"Diestimasi dari {el.n_obs} observasi kategori-bulan ({el.n_categories} kategori), "
                   "dikontrol efek kategori & efek bulan. Ini asosiasi, bukan eksperimen.")

# =========================================================================== DIAGNOSTIK
with tab_diag:
    q = st.radio("Apa yang ingin dijelaskan?", [
        "Kenapa omzet bulan X naik/turun?", "Kenapa rating buruk tinggi?",
        "Kenapa keterlambatan tinggi?", "Kenapa ongkir tinggi?"], horizontal=True)

    if q.startswith("Kenapa omzet"):
        mth = st.selectbox("Bulan", months[1:], index=len(months) - 2, format_func=lambda d: d.strftime("%b %Y"))
        d = dg.revenue_change_decomposition(monthly, mth)
        fig = go.Figure(go.Waterfall(
            x=[f"{d['prev_month']:%b %Y}", "Δ jumlah<br>pesanan", "Δ nilai per<br>pesanan", f"{mth:%b %Y}"],
            y=[d["revenue_prev"], d["effect_orders"], d["effect_revenue_per_order"], d["revenue"]],
            measure=["absolute", "relative", "relative", "total"],
            increasing_marker_color=BLUE, decreasing_marker_color=ORANGE, totals_marker_color=GRAY,
            connector_line_color="rgba(128,128,128,0.4)"))
        fig.update_layout(title=f"Dekomposisi perubahan omzet: {d['delta']:+,.0f} BRL")
        l, r = st.columns(2)
        l.plotly_chart(style(fig, 380), width="stretch")
        cc = dg.category_contribution(panel, mth).iloc[::-1]
        fig = px.bar(cc, x="delta", y="category", orientation="h", title="Kategori penyumbang perubahan terbesar",
                     color=np.where(cc["delta"] >= 0, "naik", "turun"),
                     color_discrete_map={"naik": BLUE, "turun": ORANGE})
        r.plotly_chart(style(fig, 380), width="stretch")
        main = "jumlah pesanan" if abs(d["effect_orders"]) >= abs(d["effect_revenue_per_order"]) else "nilai per pesanan"
        st.info(f"Perubahan omzet {mth:%b %Y} terutama didorong oleh **{main}**. "
                f"Efek jumlah pesanan {d['effect_orders']:+,.0f} BRL, efek nilai per pesanan "
                f"{d['effect_revenue_per_order']:+,.0f} BRL.")

    elif q.startswith("Kenapa rating"):
        l, r = st.columns(2)
        rb = dg.review_by_delay(fact)
        fig = px.bar(rb, x="delay_bucket", y="low_review_rate", title="% rating 1–2 bintang menurut ketepatan kirim",
                     color_discrete_sequence=[BLUE], hover_data={"orders": True, "avg_review": ":.2f"})
        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(title=None)
        l.plotly_chart(style(fig, 400), width="stretch")
        dr = dg.low_review_drivers(fact).iloc[::-1]
        fig = go.Figure(go.Bar(y=dr["driver"], x=dr["effect_pp"], orientation="h", marker_color=BLUE,
                               error_x=dict(type="data", symmetric=False, array=dr["ci_high"] - dr["effect_pp"],
                                            arrayminus=dr["effect_pp"] - dr["ci_low"], color=GRAY)))
        fig.update_layout(title="Pengaruh tiap faktor ke peluang rating buruk (poin %)")
        r.plotly_chart(style(fig, 400), width="stretch")
        st.info(f"Penyebab utama rating buruk adalah **keterlambatan**: pesanan telat menaikkan peluang rating 1–2 "
                f"bintang sebesar ~{dr.set_index('driver').loc['Pesanan telat (vs tepat waktu)', 'effect_pp']:.0f} poin persen, "
                "dengan faktor lain dikontrol (regresi probabilitas linear + efek bulan). "
                "Pesanan dari beberapa penjual juga jauh lebih sering mendapat rating buruk.")

    elif q.startswith("Kenapa keterlambatan"):
        v = dg.late_rate_vs_volume(monthly)
        l, r = st.columns(2)
        fig = px.line(monthly, x="month", y="late_rate", markers=True, title="Tingkat keterlambatan per bulan",
                      color_discrete_sequence=[ORANGE])
        fig.update_yaxes(tickformat=".0%")
        l.plotly_chart(style(fig, 340), width="stretch")
        fig = px.scatter(monthly, x="orders", y="late_rate", title=f"Volume pesanan vs keterlambatan (r = {v['corr_orders_late']:.2f})",
                         hover_data={"month": "|%b %Y"}, color_discrete_sequence=[BLUE])
        fig.update_traces(marker_size=10)
        fig.update_yaxes(tickformat=".0%")
        r.plotly_chart(style(fig, 340), width="stretch")
        ls = dg.late_by_state(fact)
        fig = px.bar(ls.head(12), x="customer_state", y="late_rate", title="Negara bagian dengan keterlambatan tertinggi",
                     color_discrete_sequence=[ORANGE], hover_data={"orders": True, "delivery_days": ":.1f"})
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(fig, 320), width="stretch")
        w = v["worst_months"]
        st.info("Keterlambatan memuncak pada " + ", ".join(f"{a:%b %Y} ({b:.0%})" for a, b in zip(w["month"], w["late_rate"]))
                + f". Bulan dengan volume pesanan tinggi cenderung lebih sering telat (r = {v['corr_orders_late']:.2f}), "
                "jadi kapasitas logistik kemungkinan kewalahan. Negara bagian di utara dan timur laut (jauh dari SP) paling sering telat.")

    else:
        l, r = st.columns(2)
        fd = dg.freight_drivers(fact)
        fig = px.bar(fd, x="effect_pct", y="driver", orientation="h", title="Pengaruh terhadap ongkir per item (%)",
                     color_discrete_sequence=[BLUE])
        l.plotly_chart(style(fig, 340), width="stretch")
        fs = dg.freight_by_state(fact).head(12)
        fig = px.bar(fs, x="customer_state", y="freight_ratio", title="Rasio ongkir/harga tertinggi per negara bagian",
                     color_discrete_sequence=[ORANGE], hover_data={"avg_freight": ":.1f", "items": True})
        fig.update_yaxes(tickformat=".0%")
        r.plotly_chart(style(fig, 340), width="stretch")
        same = fd.set_index("driver").loc["Penjual & pembeli satu negara bagian", "effect_pct"]
        st.info(f"Ongkir tinggi terutama karena **jarak**: kalau penjual dan pembeli ada di negara bagian yang sama, "
                f"ongkir {abs(same):.0f}% lebih murah (setelah dikontrol berat & harga). Berat barang yang dua kali lipat "
                f"menaikkan ongkir ~{fd.iloc[0]['effect_pct']:.0f}%.")

# =========================================================================== PRESKRIPTIF
with tab_presc:
    st.markdown("Agen AI menerima **akses ke tools analisis** (KPI, diagnostik, prediksi, simulasi skenario). "
                "Agen sendiri yang memutuskan data apa yang dicek, menguji opsi keputusan dengan simulasi, "
                "lalu merekomendasikan keputusan beserta buktinya.")
    question = st.text_area("Pertanyaan / tujuan bisnis", height=90, value=(
        "Kita ingin menaikkan omzet bulan depan sambil menjaga rating pelanggan. "
        "Keputusan apa yang paling berdampak, dan berapa perkiraan efeknya?"))
    if not api_key:
        st.caption("ℹ️ Belum ada API key. Agen akan berjalan dalam mode rule-based (tanpa LLM).")
    if st.button("🚀 Jalankan agen", type="primary"):
        with st.status("Agen sedang menganalisis data…", expanded=True) as status:
            def show(step):
                st.write(f"🔧 `{step['tool']}` {step['input'] or ''}")
            try:
                res = run_agent(ctx, question, api_key=api_key or None, model=model_name, on_step=show)
            except Exception as e:
                status.update(label="Gagal memanggil API", state="error")
                st.error(f"{type(e).__name__}: {e}")
                st.stop()
            if not res.used_llm:
                for s in res.trace:
                    show(s)
            status.update(label=f"Selesai: {len(res.trace)} pemanggilan tool", state="complete", expanded=False)
        st.markdown(res.text)
        with st.expander("Lihat data mentah yang dipakai agen"):
            for s in res.trace:
                st.markdown(f"**{s['tool']}** `{s['input']}`")
                st.json(s["output"], expanded=False)
