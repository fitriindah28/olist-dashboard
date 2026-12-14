"""Visual layer: theme CSS, Plotly template and small HTML components."""
from __future__ import annotations

import html

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# Palette ------------------------------------------------------------------
INK = "#13293d"        # deep route-map navy (hero, headings)
INK_SOFT = "#4a5d70"   # secondary text
SURFACE = "#f3f6f9"    # page background
CARD = "#ffffff"
LINE = "#dfe6ee"       # borders, grid
BLUE = "#257de0"       # series 1 (validated categorical slot 1)
ORANGE = "#f47230"     # series 2 (validated slot 2) - forecast / scenario / attention
AQUA = "#00b894"       # series 3 (validated slot 3) - positive change
GRAY = "#9aa8b6"       # baseline / comparison
GOOD, BAD = "#0a8a5f", "#c8432b"   # delta text (always with an arrow, never color alone)
FONT = "Plus Jakarta Sans"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {{
  font-family: '{FONT}', system-ui, sans-serif !important;
}}
.stApp {{ background: {SURFACE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1320px; }}
h1, h2, h3, h4 {{ color: {INK}; letter-spacing: -0.01em; }}

/* Sidebar */
[data-testid="stSidebar"] {{ background: {CARD}; border-right: 1px solid {LINE}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
.side-brand {{ display:flex; gap:.7rem; align-items:center; margin:.2rem 0 1rem; }}
.side-brand .logo {{ width:40px; height:40px; border-radius:10px; background:{INK};
  display:grid; place-items:center; }}
.side-brand b {{ color:{INK}; font-size:1.05rem; display:block; line-height:1.2; }}
.side-brand span {{ color:{INK_SOFT}; font-size:.8rem; }}
.stMarkdown p.side-note {{ font-size:.8rem; color:{INK_SOFT}; line-height:1.5; }}
.stMarkdown p.side-h {{ font-weight:700; color:{INK}; font-size:.92rem; margin:.4rem 0 .2rem; }}

/* Hero */
.hero {{ position:relative; overflow:hidden; background:{INK}; color:#fff; border-radius:18px;
  padding:1.6rem 2rem 1.3rem; margin-bottom:1.1rem; }}
.hero h1 {{ color:#fff; font-size:2.05rem; font-weight:800; margin:0 0 .35rem; padding:0; line-height:1.15; }}
.hero p {{ color:#c4d3e2; margin:0; font-size:.98rem; max-width:62ch; line-height:1.55; }}
.hero .route {{ margin-top:.9rem; overflow:visible; }}
.hero .route-labels {{ display:flex; justify-content:space-between; color:#8fa6bd; font-size:.75rem; margin-top:.2rem; }}
.hero .facts {{ display:flex; flex-wrap:wrap; gap:1.6rem; margin-top:1rem; color:#c4d3e2; font-size:.86rem; }}
.hero .facts b {{ color:#fff; font-weight:700; }}

/* Tabs as a segmented control */
.stTabs [role="tablist"] {{ gap:.35rem; background:{CARD}; padding:.35rem; border-radius:12px;
  border:1px solid {LINE}; width:fit-content; }}
.stTabs [role="tab"] {{ display:flex; align-items:center; height:2.4rem; padding:0 1.2rem !important; margin:0 !important; border-radius:9px; color:{INK_SOFT};
  font-weight:600; background:transparent; }}
.stTabs [role="tab"]::after, .stTabs [role="tab"]::before {{ display:none !important; }}
.stTabs [role="tab"] {{ border:none !important; box-shadow:none !important; }}
.stTabs [role="tab"] p {{ font-size:.92rem; font-weight:600; }}
.stTabs [role="tab"][aria-selected="true"] {{ background:{INK} !important; }}
.stTabs [role="tab"][aria-selected="true"] p {{ color:#fff !important; }}
.stTabs [role="tablist"] > :not([role="tab"]) {{ display:none !important; }}
.stTabs [role="tab"] > :not([data-testid="stMarkdownContainer"]) {{ display:none !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none; }}
.stTabs [role="tabpanel"] {{ padding-top:1.1rem; }}

/* Bordered containers = panels */
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {{
  background:{CARD}; border-color:{LINE} !important; border-radius:14px; padding:1rem 1.1rem .6rem; }}
.stMarkdown p.panel-title {{ font-weight:700; color:{INK}; font-size:1rem; margin:0; line-height:1.4; }}
.stMarkdown p.panel-sub {{ color:{INK_SOFT}; font-size:.84rem; margin:.15rem 0 .1rem; line-height:1.45; max-width:72ch; }}

/* KPI cards */
.kpis {{ display:grid; grid-template-columns:repeat(5, minmax(0,1fr)); gap:.8rem; margin-bottom:1rem; }}
@media (max-width: 1100px) {{ .kpis {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
.kpi {{ background:{CARD}; border:1px solid {LINE}; border-radius:14px; padding:.9rem 1rem .6rem; }}
.kpi .lab {{ color:{INK_SOFT}; font-size:.82rem; font-weight:600; }}
.kpi .val {{ color:{INK}; font-size:1.55rem; font-weight:800; margin:.15rem 0 .1rem;
  font-variant-numeric: tabular-nums; white-space:nowrap; }}
.kpi .dl {{ font-size:.78rem; font-weight:600; font-variant-numeric: tabular-nums; }}
.kpi .dl.good {{ color:{GOOD}; }} .kpi .dl.bad {{ color:{BAD}; }} .kpi .dl.flat {{ color:{INK_SOFT}; }}
.kpi .dl span {{ color:{INK_SOFT}; font-weight:500; }}
.kpi svg {{ display:block; margin-top:.35rem; }}

/* Insight callout */
.insight {{ border-left:4px solid {BLUE}; background:#eaf3fd; border-radius:10px; padding:.85rem 1.1rem;
  color:{INK}; font-size:.93rem; line-height:1.6; margin:.4rem 0 .6rem; }}
.insight.warn {{ border-color:{ORANGE}; background:#fff1e9; }}

/* Scenario result */
.big-forecast {{ display:flex; flex-wrap:wrap; gap:2.2rem; align-items:flex-end; }}
.big-forecast .n {{ font-size:2rem; font-weight:800; color:{INK}; font-variant-numeric: tabular-nums; line-height:1.1; }}
.big-forecast .l {{ font-size:.82rem; color:{INK_SOFT}; font-weight:600; }}
.big-forecast .d {{ font-size:.85rem; font-weight:600; }}

/* Agent */
.agent-out {{ background:{CARD}; border:1px solid {LINE}; border-radius:14px; padding:1.2rem 1.5rem; }}

/* Badges, panel header row */
.ph {{ display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; }}
.badge {{ display:inline-block; white-space:nowrap; font-size:.76rem; font-weight:700; padding:.22rem .6rem;
  border-radius:999px; background:#e8f1fc; color:#1b5fae; }}
.badge.orange {{ background:#fff0e7; color:#b34a17; }}
.badge.green {{ background:#e3f6ef; color:#0a7a54; }}
.badge.gray {{ background:#eef2f6; color:{INK_SOFT}; }}
.hero .top {{ display:flex; align-items:center; gap:.8rem; margin-bottom:1rem; }}
.hero .logo {{ width:42px; height:42px; border-radius:11px; background:#1f3c57; display:grid; place-items:center; }}
.hero .pill {{ font-size:.75rem; font-weight:700; color:#bff0d9; background:rgba(0,184,148,.16);
  padding:.25rem .65rem; border-radius:999px; }}
.hero .pill::before {{ content:"●"; margin-right:.35rem; color:{AQUA}; }}
.hero .meta {{ font-size:.8rem; color:#8fa6bd; }}

/* KPI icon chip */
.kpi .head {{ display:flex; justify-content:space-between; align-items:center; }}
.kpi .ico {{ width:30px; height:30px; border-radius:8px; display:grid; place-items:center; }}

/* Story cards (diagnosis) */
.story {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:.9rem; margin:.3rem 0 .4rem; }}
@media (max-width: 1000px) {{ .story {{ grid-template-columns:1fr; }} }}
.story .c {{ border:1px solid {LINE}; border-radius:12px; padding:1rem 1.1rem; background:#fbfcfe; }}
.story .c.mid {{ background:#fffaf2; border-color:#f6dfb8; }}
.story .c.end {{ background:#f3f8ff; border-color:#cfe2fb; }}
.story .step {{ font-size:.78rem; font-weight:700; color:{BLUE}; }}
.story .c.mid .step {{ color:#b06a12; }}
.story h4 {{ font-size:1.05rem; margin:.35rem 0 .4rem; color:{INK}; padding:0; }}
.story p {{ font-size:.86rem; color:{INK_SOFT}; line-height:1.55; margin:0; }}

/* Anomaly table */
.atable {{ width:100%; border-collapse:collapse; font-size:.87rem; }}
.atable th {{ text-align:left; font-size:.78rem; color:{INK_SOFT}; font-weight:700; padding:.6rem .7rem;
  background:#f5f8fb; border-bottom:1px solid {LINE}; }}
.atable td {{ padding:.75rem .7rem; border-bottom:1px solid {LINE}; vertical-align:top; color:{INK}; }}
.atable td.num {{ font-variant-numeric: tabular-nums; white-space:nowrap; }}
.atable td.why {{ color:{INK_SOFT}; line-height:1.5; }}

/* Decision cards */
.decisions {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:.9rem; margin:.6rem 0 .9rem; }}
@media (max-width: 1000px) {{ .decisions {{ grid-template-columns:1fr; }} }}
.dcard {{ border-radius:12px; padding:1rem 1.1rem; border:1px solid; }}
.dcard.good {{ background:#eefaf5; border-color:#b8e8d4; }}
.dcard.info {{ background:#f1f7ff; border-color:#cbe0fa; }}
.dcard.warn {{ background:#fff8ec; border-color:#f4d9a6; }}
.dcard .e {{ font-size:.78rem; font-weight:700; }}
.dcard.good .e {{ color:#0a7a54; }} .dcard.info .e {{ color:#1b5fae; }} .dcard.warn .e {{ color:#a35d0c; }}
.dcard h4 {{ font-size:1.02rem; color:{INK}; margin:.35rem 0 .45rem; padding:0; line-height:1.35; }}
.dcard p {{ font-size:.86rem; color:{INK_SOFT}; margin:0; line-height:1.55; }}
.payload {{ display:flex; justify-content:space-between; gap:1rem; font-size:.84rem; color:{INK_SOFT};
  background:#f5f8fb; border:1px solid {LINE}; border-radius:10px; padding:.65rem .9rem; }}
.payload b {{ color:{INK}; }} .payload .ok {{ color:#0a7a54; font-weight:700; white-space:nowrap; }}
.memo {{ font-size:.93rem; line-height:1.7; color:{INK}; max-width:95ch; padding-bottom:.5rem; }}
.agent-answer h2 {{ font-size:1.15rem; }}

/* Dark summary box (prediction) */
.summary {{ background:{INK}; border-radius:12px; padding:1rem 1.2rem; color:#c4d3e2; margin-top:.4rem; }}
.summary .r {{ display:flex; flex-direction:column; gap:.1rem; padding:.5rem 0; font-size:.82rem; }}
.summary .r + .r {{ border-top:1px solid rgba(255,255,255,.08); }}
.summary b {{ color:#fff; font-size:1.3rem; white-space:nowrap; font-variant-numeric: tabular-nums; }}
.summary b.o {{ color:#ffa46f; }} .summary b.g {{ color:#5fe0b5; }}
table {{ font-variant-numeric: tabular-nums; }}
:focus-visible {{ outline:2px solid {BLUE} !important; outline-offset:2px; }}
</style>
"""



ICONS = {
    "money": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="6" width="20" height="12" rx="2"/><circle cx="12" cy="12" r="2.5"/></svg>',
    "box": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 7l9-4 9 4-9 4-9-4z"/><path d="M3 7v10l9 4 9-4V7"/><path d="M12 11v10"/></svg>',
    "cart": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="9" cy="20" r="1.5"/><circle cx="18" cy="20" r="1.5"/><path d="M2 3h3l2.5 12h11L21 7H6"/></svg>',
    "star": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z"/></svg>',
    "truck": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 6h11v10H2zM13 10h4l4 3v3h-8"/><circle cx="6" cy="18" r="1.8"/><circle cx="17" cy="18" r="1.8"/></svg>',
}


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# Plotly -------------------------------------------------------------------
def register_plotly_template() -> None:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=f"{FONT}, system-ui, sans-serif", color=INK_SOFT, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[BLUE, ORANGE, AQUA, GRAY],
        margin=dict(l=8, r=8, t=8, b=8),
        hoverlabel=dict(bgcolor=CARD, bordercolor=LINE, font=dict(family=FONT, color=INK, size=12)),
        xaxis=dict(showgrid=False, linecolor=LINE, ticks="", title=None),
        yaxis=dict(gridcolor=LINE, zeroline=False, linecolor="rgba(0,0,0,0)", title=None),
        legend=dict(orientation="h", yanchor="top", y=-0.14, x=0, font=dict(color=INK_SOFT)),
        bargap=0.35,
    )
    pio.templates["olist"] = t
    pio.templates.default = "plotly_white+olist"


def style(fig: go.Figure, height: int = 320, legend: bool = False) -> go.Figure:
    has_line = any(tr.type == "scatter" for tr in fig.data)
    fig.update_layout(height=height, showlegend=legend, title=None,
                      hovermode="x unified" if has_line else "closest")
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=None)
    fig.update_traces(selector=dict(type="scatter", mode="lines+markers"), line_width=2, marker_size=6)
    fig.update_traces(selector=dict(type="bar"), marker_cornerradius=4, marker_line_width=0)
    return fig


# HTML components ------------------------------------------------------------
def _sparkline(values, color: str, w: int = 180, h: int = 34) -> str:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return ""
    lo, hi = v.min(), v.max()
    rng = hi - lo or 1
    xs = np.linspace(2, w - 2, len(v))
    ys = h - 3 - (v - lo) / rng * (h - 6)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"2,{h} " + pts + f" {w - 2},{h}"
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" preserveAspectRatio="none" aria-hidden="true">'
            f'<polygon points="{area}" fill="{color}" opacity="0.10"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" vector-effect="non-scaling-stroke"/>'
            f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3" fill="{color}"/></svg>')


def kpi_cards(items: list[dict]) -> None:
    """items: label, value, delta (float, fraction), good_when ('up'|'down'), spark (list), color, note."""
    cards = []
    for it in items:
        d = it.get("delta")
        if d is None or np.isnan(d):
            dl = '<div class="dl flat">&nbsp;</div>'
        else:
            up = d > 0
            good = up if it.get("good_when", "up") == "up" else not up
            cls = "flat" if abs(d) < 0.005 else ("good" if good else "bad")
            arrow = "▲" if up else "▼"
            fmt = it.get("delta_fmt", "{:+.1%}")
            dl = f'<div class="dl {cls}">{arrow} {fmt.format(d)} <span>vs bulan lalu</span></div>'
        color = it.get("color", BLUE)
        ico = (f'<div class="ico" style="background:{color}1a">{ICONS.get(it.get("icon", ""), "")}</div>'
               .replace("currentColor", color))
        cards.append(
            f'<div class="kpi"><div class="head"><div class="lab">{html.escape(it["label"])}</div>{ico}</div>'
            f'<div class="val">{html.escape(it["value"])}</div>{dl}'
            f'{_sparkline(it.get("spark", []), it.get("color", BLUE))}</div>')
    st.markdown(f'<div class="kpis">{"".join(cards)}</div>', unsafe_allow_html=True)


def hero(title: str, subtitle: str, route_values, route_labels: tuple[str, str], facts: list[tuple[str, str]],
         status: str = "", meta: str = "") -> None:
    """Dark header with a 'delivery route': one stop per month, height = revenue."""
    v = np.asarray(route_values, dtype=float)
    w, h = 1000, 92
    xs = np.linspace(8, w - 8, len(v))
    ys = h - 10 - (v - v.min()) / ((v.max() - v.min()) or 1) * (h - 44)
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    stops = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{INK}" stroke="#7fb4ef" stroke-width="1.6"/>'
                    for x, y in zip(xs, ys))
    peak = int(np.argmax(v))
    parcel = (f'<g transform="translate({xs[peak] - 9:.1f},{ys[peak] - 26:.1f})">'
              f'<rect width="18" height="15" rx="2.5" fill="{ORANGE}"/>'
              f'<path d="M0 5 H18 M9 0 V15" stroke="{INK}" stroke-width="1.4"/></g>')
    svg = (f'<svg class="route" viewBox="0 0 {w} {h}" width="100%" height="{h}" preserveAspectRatio="none" '
           f'role="img" aria-label="Rute omzet bulanan">'
           f'<polyline points="{path}" fill="none" stroke="#7fb4ef" stroke-width="2" stroke-dasharray="6 6" '
           f'vector-effect="non-scaling-stroke"/>{stops}{parcel}</svg>')
    facts_html = "".join(f"<div>{html.escape(k)} <b>{html.escape(val)}</b></div>" for k, val in facts)
    st.markdown(
        f'<div class="hero"><div class="top"><div class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none">'
        f'<rect x="3" y="6" width="18" height="14" rx="2.5" fill="{ORANGE}"/><path d="M3 10.5H21M12 6V20" stroke="{INK}" '
        f'stroke-width="1.8"/></svg></div><span class="pill">{html.escape(status)}</span>'
        f'<span class="meta">{html.escape(meta)}</span></div><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p>{svg}'
        f'<div class="route-labels"><span>{route_labels[0]}</span><span>{route_labels[1]}</span></div>'
        f'<div class="facts">{facts_html}</div></div>', unsafe_allow_html=True)


def panel_header(title: str, sub: str | None = None) -> None:
    s = f'<p class="panel-sub">{html.escape(sub)}</p>' if sub else ""
    st.markdown(f'<p class="panel-title">{html.escape(title)}</p>{s}', unsafe_allow_html=True)


def insight(text_html: str, warn: bool = False) -> None:
    st.markdown(f'<div class="insight{" warn" if warn else ""}">{text_html}</div>', unsafe_allow_html=True)


def panel_header_badge(title: str, sub: str | None = None, badge: str | None = None, tone: str = "") -> None:
    b = f'<span class="badge {tone}">{html.escape(badge)}</span>' if badge else ""
    s = f'<p class="panel-sub">{html.escape(sub)}</p>' if sub else ""
    st.markdown(f'<div class="ph"><div><p class="panel-title">{html.escape(title)}</p>{s}</div>{b}</div>',
                unsafe_allow_html=True)


def story_cards(st_: dict) -> None:
    st.markdown(
        '<div class="story">'
        f'<div class="c"><div class="step">1. Kondisi terukur</div><h4>{html.escape(st_["condition_title"])}</h4>'
        f'<p>{html.escape(st_["condition_text"])}</p></div>'
        f'<div class="c mid"><div class="step">2. Pemicu</div><h4>{html.escape(st_["trigger_title"])}</h4>'
        f'<p>{html.escape(st_["trigger_text"])}</p></div>'
        f'<div class="c end"><div class="step">3. Konteks</div><h4>{html.escape(st_["context_title"])}</h4>'
        f'<p>{html.escape(st_["context_text"])}</p></div></div>', unsafe_allow_html=True)


ANOMALY_TONE = {"Omzet melonjak": "green", "Omzet anjlok": "orange", "Telat tinggi": "orange",
                "Rating turun": "orange", "Ongkir mahal": ""}


def anomaly_table(df) -> None:
    rows = "".join(
        f'<tr><td class="num"><b>{r.month:%b %Y}</b></td>'
        f'<td><span class="badge {ANOMALY_TONE.get(r.label, "")}">{html.escape(r.label)}</span></td>'
        f'<td class="num">BRL {r.revenue:,.0f}</td><td class="num">{r.late_rate:.1%}</td>'
        f'<td class="num">{r.review:.2f}</td><td class="why">{html.escape(r.diagnosis)}</td></tr>'
        for r in df.itertuples())
    st.markdown('<table class="atable"><thead><tr><th>Bulan</th><th>Kejadian</th><th>Omzet</th><th>Telat</th>'
                f'<th>Rating</th><th>Diagnosis penyebab</th></tr></thead><tbody>{rows}</tbody></table>',
                unsafe_allow_html=True)


def decision_cards(cards: list[dict]) -> None:
    items = "".join(f'<div class="dcard {c["kind"]}"><div class="e">{html.escape(c["eyebrow"])}</div>'
                    f'<h4>{html.escape(c["title"])}</h4><p>{html.escape(c["text"])}</p></div>' for c in cards)
    st.markdown(f'<div class="decisions">{items}</div>', unsafe_allow_html=True)


def summary_box(rows: list[tuple[str, str, str]]) -> None:
    """rows: (label, value, tone) with tone '', 'o' (orange) or 'g' (green)."""
    r = "".join(f'<div class="r"><span>{html.escape(a)}</span><b class="{t}">{html.escape(b)}</b></div>' for a, b, t in rows)
    st.markdown(f'<div class="summary">{r}</div>', unsafe_allow_html=True)
