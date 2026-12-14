"""Olist E-Commerce Analytics Dashboard
Deskriptif · Prediktif · Diagnostik · Preskriptif (AI agent)

Run:  python -m streamlit run app.py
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
from olist import ui  # noqa: E402
from olist.agent import DEFAULT_MODEL, ROLES, DataContext, decision_brief, run_agent  # noqa: E402
from olist.data import FACT_CSV_PATH, FACT_PATH, check_raw_files, load_fact  # noqa: E402
from olist.metrics import category_month_panel, category_summary, monthly_kpis, state_summary  # noqa: E402
from olist.ui import AQUA, BLUE, GRAY, INK, ORANGE, insight, panel_header, panel_header_badge, style  # noqa: E402

st.set_page_config(page_title="Olist Analytics", page_icon="📦", layout="wide")
ui.inject_css()
ui.register_plotly_template()

BRL = "BRL {:,.0f}"
CHART_CFG = {"displayModeBar": False}


def brl_short(v: float) -> str:
    return f"BRL {v / 1e6:.2f} jt" if abs(v) >= 1e6 else f"BRL {v / 1e3:,.0f} rb"


def chart(fig: go.Figure, height: int = 320, legend: bool = False) -> None:
    st.plotly_chart(style(fig, height, legend), width="stretch", config=CHART_CFG, theme=None)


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


def pct_change(series: pd.Series) -> float:
    s = series.dropna()
    return s.iloc[-1] / s.iloc[-2] - 1 if len(s) >= 2 and s.iloc[-2] else np.nan


# --------------------------------------------------------------------------- data
if check_raw_files() and not (FACT_PATH.exists() or FACT_CSV_PATH.exists()):
    st.error("Data belum ada. Jalankan `python scripts/download_data.py` lalu `python scripts/build_dataset.py`.")
    st.stop()


@st.cache_resource(show_spinner="Memuat data dan melatih model…")
def get_ctx() -> DataContext:
    return DataContext(load_fact())


ctx = get_ctx()


@st.cache_resource(show_spinner=False)
def get_backtest() -> pd.DataFrame:
    return fc.backtest(ctx.panel)


@st.cache_resource(show_spinner=False)
def get_brief(role: str) -> dict:
    return decision_brief(ctx, role)


@st.cache_resource(show_spinner=False)
def get_diag() -> dict:
    return {"drivers": dg.low_review_drivers(ctx.fact), "by_delay": dg.review_by_delay(ctx.fact),
            "freight": dg.freight_drivers(ctx.fact), "freight_state": dg.freight_by_state(ctx.fact),
            "anomalies": dg.detect_anomalies(ctx.monthly, ctx.panel)}
fact, monthly, panel = ctx.fact, ctx.monthly, ctx.panel
months = list(monthly["month"])

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        f'<div class="side-brand"><div class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none">'
        f'<rect x="3" y="6" width="18" height="14" rx="2.5" fill="{ORANGE}"/>'
        f'<path d="M3 10.5H21M12 6V20" stroke="{INK}" stroke-width="1.8"/></svg></div>'
        f'<div><b>Olist Analytics</b><span>Marketplace Brasil · 2017–2018</span></div></div>',
        unsafe_allow_html=True)
    st.markdown('<p class="side-h">Filter tampilan</p>', unsafe_allow_html=True)
    rng = st.select_slider("Periode", options=months, value=(months[0], months[-1]),
                           format_func=lambda d: d.strftime("%b %Y"))
    cats = st.multiselect("Kategori produk", sorted(fact["category"].unique()), placeholder="Semua kategori")
    st.markdown('<p class="side-note">Filter berlaku untuk tab Ringkasan dan Data. Tab lain selalu memakai '
                'seluruh data supaya model dan diagnosisnya konsisten.</p>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<p class="side-h">Agen AI</p>', unsafe_allow_html=True)
    api_key = st.text_input("Anthropic API key", type="password", value=os.getenv("ANTHROPIC_API_KEY", ""),
                            help="Tanpa key, tab Rekomendasi AI memakai mode rule-based.")
    model_name = st.text_input("Model", value=DEFAULT_MODEL)
    st.divider()
    st.markdown('<p class="side-note">Sumber data: Brazilian E-Commerce Public Dataset by Olist (Kaggle), '
                'CC BY-NC-SA 4.0.</p>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- hero
peak = monthly.loc[monthly["revenue"].idxmax()]
ui.hero(
    "Olist E-Commerce Analytics",
    "Perjalanan omzet marketplace Olist dari bulan ke bulan, lengkap dengan prediksi, penyebab, dan "
    "rekomendasi keputusan dari data transaksi asli.",
    monthly["revenue"], (f"{months[0]:%b %Y}", f"{months[-1]:%b %Y}"),
    [("Pesanan", f"{fact['order_id'].nunique():,}"),
     ("Omzet total", brl_short(fact["revenue"].sum())),
     ("Puncak omzet", f"{peak['month']:%b %Y} (Black Friday)"),
     ("Kategori produk", f"{fact['category'].nunique()}")],
    status=f"Dataset aktif ({months[0]:%b %Y} – {months[-1]:%b %Y})",
    meta=f"{len(months)} periode bulanan · {len(fact):,} item terjual",
)

tab_desc, tab_diag, tab_pred, tab_presc, tab_data = st.tabs([
    ":material/bar_chart: Ringkasan", ":material/troubleshoot: Diagnosis",
    ":material/trending_up: Prediksi & biaya", ":material/auto_awesome: Rekomendasi AI",
    ":material/table_view: Data olahan"])

# =========================================================================== DESKRIPTIF
f = fact[(fact["month"] >= rng[0]) & (fact["month"] <= rng[1])]
if cats:
    f = f[f["category"].isin(cats)]

with tab_desc:
    if f.empty:
        st.warning("Tidak ada data untuk filter ini. Perlebar periode atau kosongkan filter kategori.")
    else:
        m = monthly_kpis(f)
        rev_order = f.groupby("order_id")["review_score"].first()
        ui.kpi_cards([
            dict(label="Omzet (harga barang)", value=brl_short(f["revenue"].sum()), icon="money",
                 delta=pct_change(m["revenue"]), spark=m["revenue"], color=BLUE),
            dict(label="Pesanan", value=f"{f['order_id'].nunique():,}", icon="box",
                 delta=pct_change(m["orders"]), spark=m["orders"], color=BLUE),
            dict(label="Nilai rata-rata pesanan", icon="cart",
                 value=BRL.format((f["revenue"].sum() + f["freight_value"].sum()) / f["order_id"].nunique()),
                 delta=pct_change(m["aov"]), spark=m["aov"], color=BLUE),
            dict(label="Rating rata-rata", value=f"{rev_order.mean():.2f} / 5", icon="star",
                 delta=m["review"].diff().iloc[-1] if len(m) > 1 else np.nan, delta_fmt="{:+.2f}",
                 spark=m["review"], color=AQUA),
            dict(label="Pesanan telat", value=f"{f.groupby('order_id')['is_late'].first().mean():.1%}", icon="truck",
                 delta=m["late_rate"].diff().iloc[-1] if len(m) > 1 else np.nan, delta_fmt="{:+.1%}",
                 good_when="down", spark=m["late_rate"], color=ORANGE),
        ])

        l, r = st.columns([3, 2])
        with l.container(border=True):
            panel_header_badge("Tren omzet dan pesanan", "Omzet bulanan (area) dengan titik puncak ditandai.",
                               "Frekuensi bulanan")
            fig = px.area(m, x="month", y="revenue", markers=True, color_discrete_sequence=[BLUE])
            fig.update_traces(fillcolor="rgba(37,125,224,0.10)", line_width=2,
                              customdata=m[["orders"]],
                              hovertemplate="%{x|%b %Y}<br>BRL %{y:,.0f}<br>%{customdata[0]:,} pesanan<extra></extra>")
            pk = m.loc[m["revenue"].idxmax()]
            fig.add_annotation(x=pk["month"], y=pk["revenue"], text=f"Puncak {pk['month']:%b %Y}",
                               showarrow=True, arrowhead=0, ay=-28, ax=0, font=dict(size=11, color=INK),
                               bgcolor="white", bordercolor=ui.LINE, borderpad=3)
            chart(fig, 330)
        with r.container(border=True):
            panel_header_badge("Rata-rata per kuartal", "Omzet bulanan rata-rata dan tingkat telat per kuartal.")
            qp = m["month"].dt.to_period("Q")
            q = m.assign(kuartal="Q" + qp.dt.quarter.astype(str) + "<br>" + qp.dt.year.astype(str)).groupby("kuartal", sort=False).agg(
                omzet=("revenue", "mean"), telat=("late_rate", "mean")).reset_index()
            fig = px.bar(q, x="kuartal", y="omzet", color_discrete_sequence=[BLUE], custom_data=["telat"])
            fig.update_traces(hovertemplate="%{x}<br>BRL %{y:,.0f} / bulan<br>telat %{customdata[0]:.1%}<extra></extra>")
            chart(fig, 330)

        l, r = st.columns(2)
        with l.container(border=True):
            panel_header_badge("Kategori terlaris", "12 kategori dengan omzet terbesar.",
                               f"{f['category'].nunique()} kategori", "gray")
            cs = category_summary(f).head(12).sort_values("revenue")
            fig = px.bar(cs, x="revenue", y="category", orientation="h", color_discrete_sequence=[BLUE],
                         custom_data=["orders", "review"])
            fig.update_traces(hovertemplate="%{y}<br>BRL %{x:,.0f}<br>%{customdata[0]:,} pesanan · "
                                            "rating %{customdata[1]:.2f}<extra></extra>")
            chart(fig, 400)
        with r.container(border=True):
            ss_all = state_summary(f)
            sp_share = ss_all.set_index("customer_state")["revenue"].get("SP", 0) / ss_all["revenue"].sum()
            panel_header_badge("Negara bagian pembeli", "12 negara bagian dengan omzet terbesar. SP = São Paulo.",
                               f"SP {sp_share:.0%} dari omzet", "gray")
            ss = ss_all.head(12).sort_values("revenue")
            fig = px.bar(ss, x="revenue", y="customer_state", orientation="h", color_discrete_sequence=[BLUE],
                         custom_data=["orders", "late_rate"])
            fig.update_traces(hovertemplate="%{y}<br>BRL %{x:,.0f}<br>%{customdata[0]:,} pesanan · "
                                            "telat %{customdata[1]:.1%}<extra></extra>")
            chart(fig, 400)

        l, r = st.columns(2)
        with l.container(border=True):
            low_share = (rev_order <= 2).mean()
            panel_header_badge("Sebaran rating", "Jumlah pesanan per skor ulasan.",
                               f"{low_share:.0%} rating 1–2★", "orange")
            rv = rev_order.round().value_counts().sort_index().reset_index()
            rv.columns = ["rating", "pesanan"]
            rv["warna"] = np.where(rv["rating"] <= 2, "buruk", "baik")
            fig = px.bar(rv, x="rating", y="pesanan", color="warna",
                         color_discrete_map={"buruk": ORANGE, "baik": BLUE})
            fig.update_traces(hovertemplate="%{x} bintang<br>%{y:,} pesanan<extra></extra>")
            fig.update_xaxes(tickvals=[1, 2, 3, 4, 5], ticktext=["1★", "2★", "3★", "4★", "5★"])
            chart(fig, 280)
        with r.container(border=True):
            panel_header_badge("Rasio ongkir", "Ongkos kirim dibagi harga barang. Makin tinggi, makin mahal bagi pembeli.",
                               f"Rata-rata {m['freight_ratio'].mean():.1%}", "orange")
            fig = px.line(m, x="month", y="freight_ratio", markers=True, color_discrete_sequence=[ORANGE])
            fig.update_traces(hovertemplate="%{x|%b %Y}<br>%{y:.1%}<extra></extra>")
            fig.update_yaxes(tickformat=".0%")
            chart(fig, 280)

# =========================================================================== DIAGNOSTIK
with tab_diag:
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        with c1:
            panel_header("Kenapa omzet bulan ini naik atau turun?",
                         "Pilih satu bulan untuk membedah kondisi, pemicu, dan konteksnya.")
        mth = c2.selectbox("Bedah bulan", months[1:], index=months[1:].index(pd.Timestamp("2017-11-01")),
                           format_func=lambda d: f"{d:%b %Y} · omzet {brl_short(monthly.set_index('month').loc[d, 'revenue'])}")
        ui.story_cards(dg.month_story(monthly, panel, mth))
        d = dg.revenue_change_decomposition(monthly, mth)
        l, r = st.columns(2)
        with l:
            panel_header("Dari mana perubahannya?", "Dipecah menjadi efek jumlah pesanan dan nilai per pesanan.")
            fig = go.Figure(go.Waterfall(
                x=[f"{d['prev_month']:%b %Y}", "Jumlah<br>pesanan", "Nilai per<br>pesanan", f"{mth:%b %Y}"],
                y=[d["revenue_prev"], d["effect_orders"], d["effect_revenue_per_order"], d["revenue"]],
                measure=["absolute", "relative", "relative", "total"],
                increasing_marker_color=BLUE, decreasing_marker_color=ORANGE, totals_marker_color=GRAY,
                connector_line_color=ui.LINE, hovertemplate="BRL %{y:,.0f}<extra></extra>"))
            chart(fig, 320)
        with r:
            panel_header("Kategori penyumbang terbesar", "Biru = naik, oranye = turun, dalam BRL.")
            cc = dg.category_contribution(panel, mth).iloc[::-1]
            fig = px.bar(cc, x="delta", y="category", orientation="h",
                         color=np.where(cc["delta"] >= 0, "naik", "turun"),
                         color_discrete_map={"naik": BLUE, "turun": ORANGE})
            fig.update_traces(hovertemplate="%{y}<br>%{x:+,.0f} BRL<extra></extra>")
            chart(fig, 320)

    diag = get_diag()
    dr = diag["drivers"]
    late_pp = dr.set_index("driver").loc["Pesanan telat (vs tepat waktu)", "effect_pp"]
    l, r = st.columns(2)
    with l.container(border=True):
        panel_header_badge("Kenapa rating buruk?", "Persentase rating 1–2 bintang menurut selisih tanggal tiba "
                           "dengan estimasi.", f"Telat: +{late_pp:.0f} poin", "orange")
        rb = diag["by_delay"].copy()
        rb["delay_bucket"] = rb["delay_bucket"].astype(str).str.replace(" hari ", " hari<br>", regex=False)
        rb["telat"] = rb["delay_bucket"].astype(str).str.startswith("Telat")
        fig = px.bar(rb, x="delay_bucket", y="low_review_rate", color="telat",
                     color_discrete_map={True: ORANGE, False: BLUE}, custom_data=["orders"])
        fig.update_traces(hovertemplate="%{x}<br>%{y:.0%} rating buruk<br>%{customdata[0]:,} pesanan<extra></extra>")
        fig.update_yaxes(tickformat=".0%")
        chart(fig, 330)
    with r.container(border=True):
        panel_header_badge("Faktor pemicu rating buruk", "Kenaikan peluang rating 1–2★ dalam poin persen, "
                           "dengan rentang kepercayaan 95%.", "Regresi + efek bulan", "gray")
        d2 = dr.iloc[::-1]
        fig = go.Figure(go.Bar(y=d2["driver"], x=d2["effect_pp"], orientation="h", marker_color=BLUE,
                               error_x=dict(type="data", symmetric=False, array=d2["ci_high"] - d2["effect_pp"],
                                            arrayminus=d2["effect_pp"] - d2["ci_low"], color=GRAY),
                               hovertemplate="%{y}<br>%{x:+.1f} poin persen<extra></extra>"))
        chart(fig, 330)

    v = dg.late_rate_vs_volume(monthly)
    fd = diag["freight"].copy()
    same = fd.set_index("driver").loc["Penjual & pembeli satu negara bagian", "effect_pct"]
    l, r = st.columns(2)
    with l.container(border=True):
        panel_header_badge("Kenapa pengiriman telat?", "Satu titik = satu bulan. Makin banyak pesanan, makin "
                           "sering telat.", f"Korelasi r = {v['corr_orders_late']:+.2f}")
        fig = px.scatter(monthly, x="orders", y="late_rate", color_discrete_sequence=[BLUE], custom_data=["month"],
                         trendline=None)
        b1, b0 = np.polyfit(monthly["orders"], monthly["late_rate"], 1)
        xs = np.linspace(monthly["orders"].min(), monthly["orders"].max(), 2)
        fig.add_scatter(x=xs, y=b0 + b1 * xs, mode="lines", line=dict(color=GRAY, dash="dash", width=1.5),
                        hoverinfo="skip")
        fig.update_traces(selector=dict(mode="markers"), marker=dict(size=11, line=dict(color="white", width=1.5)),
                          hovertemplate="%{customdata[0]|%b %Y}<br>%{x:,} pesanan<br>%{y:.1%} telat<extra></extra>")
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(hovermode="closest")
        chart(fig, 320)
    with r.container(border=True):
        panel_header_badge("Kenapa ongkir mahal?", "Rasio ongkir/harga per negara bagian. Utara & timur laut "
                           "jauh dari pusat penjual di SP.", f"Satu negara bagian: {same:+.0f}%", "green")
        fs = diag["freight_state"].head(12)
        fig = px.bar(fs, x="customer_state", y="freight_ratio", color_discrete_sequence=[ORANGE],
                     custom_data=["avg_freight"])
        fig.update_traces(hovertemplate="%{x}<br>%{y:.1%} dari harga<br>rata-rata BRL %{customdata[0]:.1f}<extra></extra>")
        fig.update_yaxes(tickformat=".0%")
        chart(fig, 320)

    with st.container(border=True):
        panel_header_badge("Deteksi otomatis: bulan paling ekstrem & penyebabnya",
                           "Sistem memindai omzet, keterlambatan, rating, dan ongkir, lalu menandai bulan yang "
                           "paling menyimpang dari normal beserta diagnosisnya.", "Otomatis", "gray")
        ui.anomaly_table(diag["anomalies"])

# =========================================================================== PREDIKTIF
with tab_pred:
    left, right = st.columns([2, 5])
    with left.container(border=True):
        panel_header("Parameter simulasi", "Atur rencana biaya bulan depan, lihat dampaknya ke omzet.")
        base_opts = months[5:]
        base_month = st.selectbox("Bulan dasar", base_opts, index=len(base_opts) - 1,
                                  format_func=lambda d: d.strftime("%B %Y"))
        hist = panel[panel["month"] <= base_month]
        base_row = monthly.set_index("month").loc[base_month]
        fr_now = round(base_row["freight_ratio"] * 100, 1)
        late_now = round(base_row["late_rate"] * 100, 1)
        fr_plan = st.slider("Rasio ongkir bulan depan (%)", 5.0, 30.0, float(fr_now), 0.5,
                            help=f"Bulan dasar: {fr_now:.1f}% (ongkir ÷ harga barang)")
        price_chg = st.slider("Perubahan harga rata-rata (%)", -20, 20, 0)
        late_plan = st.slider("Tingkat telat bulan depan (%)", 0.0, 30.0, float(late_now), 0.5,
                              help=f"Bulan dasar: {late_now:.1f}%")

        base_fc = fc.forecast_next_month(hist, ctx.best_model)
        scen = fc.apply_scenario(base_fc, ctx.elasticity, fr_plan - fr_now, price_chg, late_plan - late_now)
        target = base_fc["target_month"].iloc[0]
        actual_next = monthly.set_index("month")["revenue"].get(target)
        mape = ctx.scores.loc[ctx.best_model, "MAPE total"]
        b_sum, s_sum, a_sum = base_fc["forecast"].sum(), scen["scenario"].sum(), base_fc["revenue"].sum()
        freight_cost = s_sum * fr_plan / 100
        ui.summary_box([
            (f"Prediksi {target:%b %Y} (tanpa perubahan)", brl_short(b_sum), ""),
            ("Prediksi dengan skenario", brl_short(s_sum), "o"),
            ("Dampak skenario", f"{s_sum - b_sum:+,.0f} BRL", "g" if s_sum >= b_sum else "o"),
            ("Perkiraan total ongkir pembeli", brl_short(freight_cost), ""),
        ])

    with right.container(border=True):
        panel_header_badge(
            "Omzet aktual, uji mundur, dan prediksi",
            "Garis abu-abu: prediksi model untuk bulan yang sudah lewat, dibuat hanya dengan data sebelum bulan itu.",
            f"Error uji mundur ±{mape:.0%}", "gray")
        bt = get_backtest()
        btm = bt[bt["model"] == ctx.best_model]
        lo, hi = b_sum * (1 - mape), b_sum * (1 + mape)
        fig = go.Figure()
        fig.add_scatter(x=monthly["month"], y=monthly["revenue"], name="Aktual", mode="lines+markers",
                        line_color=BLUE, hovertemplate="BRL %{y:,.0f}")
        fig.add_scatter(x=btm["target_month"], y=btm["pred"], name="Prediksi model (uji mundur)",
                        mode="lines+markers", line=dict(color=GRAY, dash="dot"), hovertemplate="BRL %{y:,.0f}")
        fig.add_scatter(x=[base_month, target, target, base_month],
                        y=[a_sum, hi, lo, a_sum], fill="toself", mode="lines", fillcolor="rgba(244,114,48,0.12)",
                        line=dict(width=0), name=f"Rentang ±{mape:.0%}", hoverinfo="skip")
        fig.add_scatter(x=[base_month, target], y=[a_sum, s_sum], mode="lines", line=dict(color=ORANGE, dash="dash"),
                        showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=[target], y=[s_sum], mode="markers", name="Prediksi skenario",
                        marker=dict(color=ORANGE, size=13, symbol="diamond", line=dict(color="white", width=2)),
                        hovertemplate="BRL %{y:,.0f}")
        chart(fig, 420, legend=True)
        k = st.columns(3)
        delta_cards = [
            (f"Aktual {base_month:%b %Y}", BRL.format(a_sum), "bulan dasar"),
            (f"Prediksi {target:%b %Y}", BRL.format(s_sum), f"{s_sum / a_sum - 1:+.1%} vs bulan dasar"),
            (f"Aktual {target:%b %Y}", BRL.format(actual_next) if actual_next is not None else "belum ada data",
             f"model meleset {b_sum / actual_next - 1:+.1%}" if actual_next is not None else "di luar periode data"),
        ]
        for col, (lab, val, sub) in zip(k, delta_cards):
            col.markdown(f'<div class="kpi"><div class="lab">{lab}</div><div class="val" style="font-size:1.25rem">'
                         f'{val}</div><div class="dl flat">{sub}</div></div>', unsafe_allow_html=True)

    l, r = st.columns([3, 2])
    with l.container(border=True):
        panel_header("Prediksi per kategori", "10 kategori terbesar: aktual bulan dasar vs prediksi skenario.")
        top = scen.sort_values("forecast", ascending=False).head(10).iloc[::-1]
        fig = go.Figure()
        fig.add_bar(y=top["category"], x=top["revenue"], orientation="h", name=f"{base_month:%b %Y} aktual",
                    marker_color=GRAY, hovertemplate="BRL %{x:,.0f}<extra></extra>")
        fig.add_bar(y=top["category"], x=top["scenario"], orientation="h", name=f"{target:%b %Y} prediksi",
                    marker_color=ORANGE, hovertemplate="BRL %{x:,.0f}<extra></extra>")
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
        chart(fig, 440, legend=True)
    with r:
        with st.container(border=True):
            panel_header("Akurasi model", "Semakin kecil error, semakin baik. Model teratas dipakai otomatis.")
            sc = ctx.scores.reset_index(drop=True)[["Model", "WAPE kategori", "MAPE total"]]
            show_table(sc, {"WAPE kategori": "{:.1%}", "MAPE total": "{:.1%}"})
        with st.container(border=True):
            el = ctx.elasticity
            panel_header_badge("Efek biaya terhadap omzet",
                               "Asosiasi dari data, dikontrol efek kategori dan efek bulan.",
                               f"Ongkir +1 poin → {np.expm1(el.coef['freight_ratio'] / 100):+.1%}", "orange")
            rows = []
            for key_, lab in fc.ELASTICITY_LABELS.items():
                lo_, hi_ = el.ci(key_)
                rows.append({"Variabel": lab, "Koefisien": el.coef[key_], "CI 95%": f"[{lo_:.2f}, {hi_:.2f}]",
                             "Signifikan": "ya" if (lo_ > 0 or hi_ < 0) else "tidak"})
            show_table(pd.DataFrame(rows), {"Koefisien": "{:.2f}"})

# =========================================================================== PRESKRIPTIF
with tab_presc:
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        with c1:
            panel_header("Mesin keputusan AI",
                         "Sistem membaca data historis, hasil diagnosis, dan simulasi biaya, lalu merumuskan "
                         "keputusan sesuai peran yang dipilih.")
        role = c2.selectbox("Peran", list(ROLES), label_visibility="collapsed")
        brief = get_brief(role)
        st.markdown(f'<div class="payload"><span><b>Data yang dibaca:</b> {brief["payload"]}</span>'
                    f'<span class="ok">✓ Terhubung</span></div>', unsafe_allow_html=True)
        ui.decision_cards(brief["cards"])
        with st.container(border=True):
            panel_header("Memo rekomendasi")
            st.markdown(f'<div class="memo">{brief["memo"]}</div>', unsafe_allow_html=True)

    with st.container(border=True):
        panel_header("Tanya agen AI",
                     "Agen memilih sendiri data yang perlu dicek (KPI, diagnosis, prediksi, simulasi), menguji "
                     "beberapa opsi, lalu menjawab dengan bukti angka.")
        c1, c2 = st.columns([5, 1])
        question = c1.text_input("Pertanyaan", label_visibility="collapsed", placeholder=(
            "Contoh: Kalau ongkir di negara bagian utara turun 3 poin, berapa tambahan omzet bulan depan?"))
        run = c2.button("Tanya AI", type="primary", width="stretch")
        st.caption("Mode: agen AI (Claude)" if api_key else
                   "Mode: rule-based. Isi API key Anthropic di sidebar untuk jawaban dari agen AI.")
    if run:
        q_text = question or ("Kita ingin menaikkan omzet bulan depan sambil menjaga rating pelanggan. "
                              "Keputusan apa yang paling berdampak, dan berapa perkiraan efeknya?")
        with st.status("Agen sedang menganalisis data…", expanded=True) as status:
            def show(step):
                st.write(f"Memanggil `{step['tool']}` {step['input'] or ''}")
            try:
                res = run_agent(ctx, q_text, api_key=api_key or None, model=model_name, on_step=show)
            except Exception as e:
                status.update(label="Agen gagal memanggil API", state="error")
                st.error(f"{type(e).__name__}: {e}. Periksa API key dan nama model di sidebar.")
                st.stop()
            if not res.used_llm:
                for s in res.trace:
                    show(s)
            status.update(label=f"Selesai: {len(res.trace)} pemanggilan tool", state="complete", expanded=False)
        with st.container(border=True):
            st.markdown(res.text)
        with st.expander("Lihat data yang dipakai agen"):
            for s in res.trace:
                st.markdown(f"**{s['tool']}** `{s['input']}`")
                st.json(s["output"], expanded=False)

# =========================================================================== DATA
with tab_data:
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        with c1:
            panel_header("Dataset olahan",
                         "Hasil penggabungan 8 tabel Olist (pesanan, item, produk, ulasan, pelanggan, penjual), "
                         "dibersihkan dan diringkas per bulan atau per kategori. Mengikuti filter di sidebar.")
        view = c2.segmented_control("Tampilan", ["Per bulan", "Per kategori", "Per negara bagian"],
                                    default="Per bulan", label_visibility="collapsed") or "Per bulan"
        search = st.text_input("Cari", placeholder="Cari bulan (mis. 2018-03), kategori, atau negara bagian…",
                               label_visibility="collapsed")
        if f.empty:
            st.info("Tidak ada data untuk filter ini.")
        else:
            if view == "Per bulan":
                tbl = monthly_kpis(f)
                tbl.insert(0, "periode", tbl.pop("month").dt.strftime("%Y-%m"))
            elif view == "Per kategori":
                tbl = category_summary(f)
            else:
                tbl = state_summary(f)
            tbl = tbl.rename(columns={
                "revenue": "omzet", "freight": "ongkir", "items": "item", "orders": "pesanan",
                "customers": "pelanggan", "avg_price": "harga_rata2", "avg_freight": "ongkir_rata2",
                "review": "rating", "late_rate": "telat", "delivery_days": "hari_kirim",
                "freight_ratio": "rasio_ongkir", "aov": "nilai_pesanan", "revenue_mom": "omzet_mom",
                "category": "kategori", "customer_state": "negara_bagian"})
            if search:
                key = tbl.columns[0]
                tbl = tbl[tbl[key].astype(str).str.contains(search, case=False)]
            fmt = {c: "{:,.0f}" for c in ["omzet", "ongkir", "item", "pesanan", "pelanggan"] if c in tbl}
            fmt.update({c: "{:,.2f}" for c in ["harga_rata2", "ongkir_rata2", "nilai_pesanan", "rating", "hari_kirim"] if c in tbl})
            fmt.update({c: "{:.1%}" for c in ["telat", "rasio_ongkir", "omzet_mom"] if c in tbl})
            show_table(tbl.fillna(np.nan), fmt)
            st.download_button("Unduh CSV", tbl.to_csv(index=False), f"olist_{view.lower().replace(' ', '_')}.csv",
                               icon=":material/download:")
