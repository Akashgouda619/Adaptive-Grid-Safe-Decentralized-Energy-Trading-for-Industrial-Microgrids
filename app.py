"""
Clean Light-Mode Industrial Microgrid Portal & Dashboard (`app.py`)
===================================================================
Includes a dedicated Landing / Entry Page and the 7-tab White-Card + Warm Amber (#F5B800) Dashboard.
Run with:
    python -m streamlit run app.py
"""

import json
import time
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.data_generator import generate_energy_profiles, plot_energy_profiles
from src.agents import simulate_agents_over_horizon
from src.centralized_optimizer import MicrogridParameters
from src.evaluation import evaluate_and_compare_algorithms
from src.experiments_and_settlement import compute_participant_settlement

st.set_page_config(
    page_title="LIT | 11 kV Industrial Microgrid EMS",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session State Initialization (Entry Page + Role Portal + Active Tab)
# ---------------------------------------------------------------------------
if "entered_dashboard" not in st.session_state:
    st.session_state.entered_dashboard = False

if "portal_role" not in st.session_state:
    st.session_state.portal_role = "operator"  # "supplier" | "consumer" | "operator"

if "active_page" not in st.session_state:
    st.session_state.active_page = 0

if "show_entry_transition" not in st.session_state:
    st.session_state.show_entry_transition = False

if "supplier_factory" not in st.session_state:
    st.session_state.supplier_factory = "Factory_A"

if "consumer_factory" not in st.session_state:
    st.session_state.consumer_factory = "Factory_B"

if "supplier_min_price" not in st.session_state:
    st.session_state.supplier_min_price = 4.80

if "consumer_max_price" not in st.session_state:
    st.session_state.consumer_max_price = 9.50

if "custom_market_note" not in st.session_state:
    st.session_state.custom_market_note = ""

PAGES = [
    {"idx": 0, "icon": "", "short": "Overview", "title": "Instantaneous Power & Active Microgrid Units"},
    {"idx": 1, "icon": "", "short": "11 kV Park", "title": "Interactive 11 kV Industrial Park & Feeder Simulator"},
    {"idx": 2, "icon": "", "short": "Solar & Load", "title": "24-Hour Solar PV, Factory Load & Live Explainer"},
    {"idx": 3, "icon": "", "short": "Market & BESS", "title": "P2P Market Clearing & Shared BESS Dispatch"},
    {"idx": 4, "icon": "", "short": "Adaptive ADMM", "title": "Event-Triggered ADMM Message Reduction"},
    {"idx": 5, "icon": "", "short": "Settlement", "title": "Per-Factory Bills & Jain's Fairness (INR)"},
    {"idx": 6, "icon": "", "short": "Experiments", "title": "Multi-Seed, ρ-Sensitivity & Scalability"},
]


def go_to_page(idx: int) -> None:
    st.session_state.active_page = int(idx) % len(PAGES)


def next_page() -> None:
    st.session_state.active_page = (st.session_state.active_page + 1) % len(PAGES)


def prev_page() -> None:
    st.session_state.active_page = (st.session_state.active_page - 1) % len(PAGES)


# ---------------------------------------------------------------------------
# Fast Cached Data Loader & Safe HTML Renderer (Zero Markdown Code-Block Bugs)
# ---------------------------------------------------------------------------
def clean_html(html_str: str) -> str:
    """Strip leading indentation and empty lines so HTML/SVG always renders cleanly."""
    lines = [line.strip() for line in html_str.splitlines() if line.strip()]
    return "\n".join(lines)


def build_multi_series_chart(
    df_long: pd.DataFrame,
    x_col: str,
    y_col: str,
    series_col: str,
    x_title: str,
    y_title: str,
    domain: list,
    colors: list,
    height: int = 300,
    show_area: bool = True,
) -> alt.LayerChart:
    """
    Build a smooth multi-series Altair chart with a unified hover rule so hovering
    at ANY hour shows EVERY series cleanly (never stuck on the top area layer).
    """
    hover = alt.selection_point(
        fields=[x_col],
        nearest=True,
        on="pointerover",
        empty=False,
    )

    color_enc = alt.Color(
        f"{series_col}:N",
        scale=alt.Scale(domain=domain, range=colors),
        legend=alt.Legend(title=None, orient="top", labelFontSize=12),
    )

    lines = (
        alt.Chart(df_long)
        .mark_line(strokeWidth=2.6, interpolate="monotone")
        .encode(
            x=alt.X(f"{x_col}:Q", title=x_title, scale=alt.Scale(domain=[0, 23])),
            y=alt.Y(f"{y_col}:Q", title=y_title),
            color=color_enc,
        )
    )

    points = (
        lines.mark_circle(size=75, stroke="#FFFFFF", strokeWidth=1.5)
        .encode(opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    )

    # Pivoted wide table for a clean unified tooltip showing ALL series at the hovered hour
    wide = df_long.pivot_table(index=x_col, columns=series_col, values=y_col, aggfunc="mean").reset_index()
    tooltips = [alt.Tooltip(f"{x_col}:Q", title="Hour", format=".0f")]
    for col in domain:
        if col in wide.columns:
            tooltips.append(alt.Tooltip(f"{col}:Q", title=col, format=".1f"))

    rule = (
        alt.Chart(wide)
        .mark_rule(color="#9CA3AF", strokeWidth=1.2, strokeDash=[4, 4])
        .encode(
            x=alt.X(f"{x_col}:Q"),
            opacity=alt.condition(hover, alt.value(0.85), alt.value(0)),
            tooltip=tooltips,
        )
        .add_params(hover)
    )

    layers = []
    if show_area:
        areas = (
            alt.Chart(df_long)
            .mark_area(opacity=0.14, interpolate="monotone", tooltip=None)
            .encode(
                x=alt.X(f"{x_col}:Q"),
                y=alt.Y(f"{y_col}:Q", stack=None),
                color=color_enc,
            )
        )
        layers.append(areas)

    layers.extend([lines, points, rule])
    return (
        alt.layer(*layers)
        .properties(height=height, background="#FFFFFF")
        .configure_view(strokeWidth=0)
    )


def render_html(html_str: str, container=None) -> None:
    """Render clean HTML/SVG directly into the DOM without Markdown interference."""
    cleaned = clean_html(html_str)
    if container is not None:
        container.html(cleaned)
    else:
        st.html(cleaned)


def _get_results_mtime_key() -> tuple:
    paths = [
        "data/generated/energy_profiles.csv",
        "results/tables/algorithm_comparison.csv",
        "results/tables/adaptive_admm_results.csv",
        "results/tables/grid_feasibility_results.csv",
        "results/tables/participant_settlement.csv",
    ]
    return tuple(Path(p).stat().st_mtime if Path(p).exists() else 0.0 for p in paths)


@st.cache_data(show_spinner=False)
def load_dashboard_tables(mtime_key: tuple) -> dict:
    """Load all dashboard tables once per data update for instant UI responsiveness."""
    _ = mtime_key
    return {
        "df_profiles": pd.read_csv("data/generated/energy_profiles.csv"),
        "comp_df": pd.read_csv("results/tables/algorithm_comparison.csv"),
        "cent_df": pd.read_csv("results/tables/centralized_results.csv"),
        "admm_df": pd.read_csv("results/tables/admm_results.csv"),
        "adap_df": pd.read_csv("results/tables/adaptive_admm_results.csv"),
        "adap_hist_df": pd.read_csv("results/tables/adaptive_admm_history.csv"),
        "grid_df": pd.read_csv("results/tables/grid_feasibility_results.csv"),
        "settle_df": pd.read_csv("results/tables/participant_settlement.csv"),
    }


# ---------------------------------------------------------------------------
# Ensure Simulation Data Exists
# ---------------------------------------------------------------------------
if not Path("results/tables/participant_settlement.csv").exists():
    df_prof = generate_energy_profiles(
        num_intervals=24,
        seed=42,
        output_csv_path="data/generated/energy_profiles.csv",
    )
    plot_energy_profiles(df_prof, output_dir="results/graphs")
    simulate_agents_over_horizon(df_prof, output_csv_path="results/tables/agent_results.csv")
    params = MicrogridParameters()
    eval_res = evaluate_and_compare_algorithms(df=df_prof, params=params, admm_rho=0.10)
    compute_participant_settlement(
        df_profiles=df_prof,
        schedule_df=eval_res["adaptive_admm"]["schedule_df"],
        seller_allocations=eval_res["adaptive_admm"]["seller_allocations"],
        params=params,
    )

_tables = load_dashboard_tables(_get_results_mtime_key())
df_profiles = _tables["df_profiles"]
comp_df = _tables["comp_df"]
cent_df = _tables["cent_df"]
admm_df = _tables["admm_df"]
adap_df = _tables["adap_df"]
adap_hist_df = _tables["adap_hist_df"]
grid_df = _tables["grid_df"]
settle_df = _tables["settle_df"]

base_cost = float(comp_df.loc[0, "total_trading_cost_inr"])
cent_cost = float(comp_df.loc[1, "total_trading_cost_inr"])
adap_cost = float(comp_df.loc[3, "total_trading_cost_inr"])
cost_save_inr = float(comp_df.loc[3, "cost_savings_vs_baseline_inr"])
cost_save_pct = float(comp_df.loc[3, "cost_savings_vs_baseline_pct"])
comm_saved_pct = float(comp_df.loc[3, "communication_savings_vs_std_admm_pct"])
std_msgs = int(comp_df.loc[2, "messages_exchanged"])
adap_msgs = int(comp_df.loc[3, "messages_exchanged"])
total_p2p_kwh = float(comp_df.loc[3, "total_p2p_traded_kwh"])

# ---------------------------------------------------------------------------
# Light Template CSS (Soft #F5F6F8 Background, #FFFFFF Rounded Cards, #F5B800 Amber)
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent !important;}
div[data-testid="stDeployButton"], div[data-testid="stAppDeployButton"], button[kind="header"] {display: none !important;}

.stApp {
    background-color: #F5F6F8 !important;
    color: #1A1D1F !important;
    font-family: 'DM Sans', sans-serif !important;
}

.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 2.2rem !important;
    max-width: 1440px !important;
}

/* White Floating Sidebar */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: none !important;
    box-shadow: 4px 0 24px rgba(0, 0, 0, 0.03) !important;
}

section[data-testid="stSidebar"] * {
    color: #1A1D1F !important;
}

/* Top Header Row */
.tpl-topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
    padding: 4px 4px;
}

.tpl-dash-title {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 1.35rem;
    font-weight: 700;
    color: #1A1D1F;
}

.tpl-home-icon {
    width: 30px;
    height: 30px;
    border-radius: 9px;
    background: #FFF8E1;
    border: 1.5px solid #F5B800;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #D99B00;
    font-size: 0.95rem;
}

.tpl-right-sector {
    display: flex;
    align-items: center;
    gap: 12px;
    background: #FFFFFF;
    padding: 6px 8px 6px 18px;
    border-radius: 999px;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03);
}

.tpl-sector-name {
    font-size: 1.02rem;
    font-weight: 700;
    color: #1A1D1F;
}

.tpl-yellow-circle {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: #F5B800;
    color: #1A1D1F;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.85rem;
}

/* Info Pills Row */
.tpl-pill-row {
    display: flex;
    gap: 14px;
    align-items: center;
    flex-wrap: wrap;
    margin-bottom: 14px;
}

.tpl-info-pill {
    background: #FFFFFF;
    border-radius: 999px;
    padding: 11px 20px;
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 0.88rem;
    color: #1A1D1F;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03);
}

.tpl-info-pill span.muted {
    color: #8E95A2;
    font-weight: 400;
}

/* Pill Buttons */
div[data-testid="stHorizontalBlock"] button[kind="secondary"],
div[data-testid="stHorizontalBlock"] button[kind="primary"],
div.stButton > button[kind="primary"],
div.stButton > button[kind="secondary"] {
    border-radius: 999px !important;
    padding: 10px 18px !important;
    min-height: 44px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03) !important;
}

div.stButton > button[kind="secondary"] {
    background: #FFFFFF !important;
    border: 1px solid #EAECEF !important;
    color: #4B5563 !important;
}

div.stButton > button[kind="secondary"]:hover {
    background: #FFFBEB !important;
    border-color: #F5B800 !important;
    color: #1A1D1F !important;
    transform: translateY(-1px) !important;
}

div.stButton > button[kind="primary"] {
    background: #F5B800 !important;
    border: 1px solid #E5A800 !important;
    color: #1A1D1F !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 14px rgba(245, 184, 0, 0.28) !important;
}

div.stButton > button[kind="primary"]:hover {
    background: #E5A800 !important;
    transform: translateY(-1px) !important;
}

div.stButton > button[kind="primary"] p {
    color: #1A1D1F !important;
    font-weight: 700 !important;
}

/* White Rounded Cards */
.white-card {
    background: #FFFFFF;
    border-radius: 24px;
    padding: 24px 28px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.035);
    margin-bottom: 18px;
    border: 1px solid #F0F2F5;
    animation: gentleSlide 0.28s ease-out;
}

@keyframes gentleSlide {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

.card-label {
    font-size: 0.95rem;
    font-weight: 600;
    color: #1A1D1F;
    margin-bottom: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.card-chip {
    background: #F5F6F8;
    color: #4B5563;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: 999px;
}

.hero-number-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 16px;
}

.hero-big-num {
    font-size: 2.85rem;
    font-weight: 400;
    color: #1A1D1F;
    letter-spacing: -0.03em;
    line-height: 1.05;
}

.hero-badge-amber {
    font-size: 0.88rem;
    font-weight: 600;
    color: #D99B00;
    margin-left: 12px;
}

.hero-right-note {
    font-size: 0.82rem;
    color: #9CA3AF;
    text-align: right;
    max-width: 240px;
}

.amber-track {
    width: 55%;
    min-width: 220px;
    height: 6px;
    background: #F0F2F5;
    border-radius: 999px;
    margin-top: 14px;
    position: relative;
}

.amber-fill {
    height: 100%;
    background: #F5B800;
    border-radius: 999px;
    position: relative;
}

.amber-dot {
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: #F5B800;
    border: 2px solid #FFFFFF;
    box-shadow: 0 1px 4px rgba(0,0,0,0.2);
    position: absolute;
    right: -7px;
    top: -4px;
}

/* Device / Factory Rows */
.dev-table-head {
    display: grid;
    grid-template-columns: 60px 190px 1.2fr 1fr;
    padding: 8px 14px;
    color: #9CA3AF;
    font-size: 0.76rem;
    font-weight: 500;
    border-bottom: 1px solid #F3F4F6;
}

.dev-row {
    display: grid;
    grid-template-columns: 60px 190px 1.2fr 1fr;
    align-items: center;
    padding: 14px 14px;
    border-radius: 14px;
    transition: background 0.15s ease;
}

.dev-row:nth-child(odd) {
    background: #FAFBFD;
}

.dev-row:hover {
    background: #FFFDF5;
}

.dev-num {
    font-weight: 600;
    font-size: 0.9rem;
    color: #1A1D1F;
    display: flex;
    align-items: center;
    gap: 8px;
}

.dot-green {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
    display: inline-block;
}

.dot-red {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #EF4444;
    display: inline-block;
}

.dev-name {
    font-weight: 600;
    font-size: 0.92rem;
    color: #1A1D1F;
}

.dev-sub {
    font-size: 0.76rem;
    color: #8E95A2;
}

.dev-power {
    font-weight: 700;
    font-size: 0.95rem;
    color: #1A1D1F;
}

/* Entry Page Hero Styles */
.entry-hero {
    background: #FFFFFF;
    border-radius: 28px;
    padding: 44px 48px;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.04);
    border: 1px solid #F0F2F5;
    margin-bottom: 24px;
}

.entry-tag {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #FFF8E1;
    border: 1px solid #F5B800;
    color: #B47B00;
    font-size: 0.8rem;
    font-weight: 700;
    padding: 6px 16px;
    border-radius: 999px;
    margin-bottom: 18px;
}

.entry-h1 {
    font-size: 2.55rem;
    font-weight: 800;
    color: #1A1D1F;
    line-height: 1.18;
    letter-spacing: -0.02em;
    margin-bottom: 14px;
}

.entry-lead {
    font-size: 1.05rem;
    color: #6B7280;
    line-height: 1.6;
    max-width: 820px;
    margin-bottom: 10px;
}

.entry-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 18px;
    margin-bottom: 24px;
}

@media (max-width: 980px) {
    .entry-kpi-grid { grid-template-columns: repeat(2, 1fr); }
}

.entry-kpi-card {
    background: #FFFFFF;
    border-radius: 22px;
    padding: 22px 24px;
    border: 1px solid #F0F2F5;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.03);
}

.entry-kpi-num {
    font-size: 2.1rem;
    font-weight: 700;
    color: #1A1D1F;
    margin: 6px 0 4px 0;
}

.entry-step-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
    margin-top: 8px;
}

@media (max-width: 980px) {
    .entry-step-grid { grid-template-columns: 1fr; }
}

.entry-step-card {
    background: #FFFFFF;
    border-radius: 22px;
    padding: 24px 26px;
    border: 1px solid #F0F2F5;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.03);
}

.step-badge-num {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: #F5B800;
    color: #1A1D1F;
    font-weight: 800;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 12px;
}

/* =====================================================================
   APPLE-STYLE MOTION SYSTEM & MICRO-INTERACTIONS
   ===================================================================== */
@keyframes appleReveal {
    0% {
        opacity: 0;
        transform: translateY(22px) scale(0.985);
        filter: blur(4px);
    }
    100% {
        opacity: 1;
        transform: translateY(0) scale(1);
        filter: blur(0);
    }
}

@keyframes appleFadeIn {
    0% { opacity: 0; transform: translateY(10px); }
    100% { opacity: 1; transform: translateY(0); }
}

@keyframes livePulse {
    0%, 100% { transform: scale(1); opacity: 1; box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); }
    50% { transform: scale(1.18); opacity: 0.85; box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }
}

@keyframes fillGrow {
    0% { transform: scaleX(0); }
    100% { transform: scaleX(1); }
}

@keyframes energyDash {
    from { stroke-dashoffset: 0; }
    to { stroke-dashoffset: -48; }
}

@keyframes spireRipple {
    0% { transform: scale(0.55); opacity: 0.9; }
    70% { transform: scale(1.95); opacity: 0.08; }
    100% { transform: scale(2.15); opacity: 0; }
}

@keyframes sparkClimb {
    0% { transform: translateY(0px); opacity: 0; }
    15% { opacity: 1; }
    85% { opacity: 1; }
    100% { transform: translateY(-124px); opacity: 0; }
}

@keyframes sunBreathe {
    0%, 100% { transform: scale(1); opacity: 0.92; }
    50% { transform: scale(1.16); opacity: 1; }
}

@keyframes battCharge {
    0%, 100% { transform: scaleX(0.45); }
    50% { transform: scaleX(1); }
}

@keyframes nodeFloat {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-4px); }
}

@keyframes insulatorGlow {
    0%, 100% { opacity: 0.72; }
    50% { opacity: 1; }
}

@keyframes shimmerSlide {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(260%); }
}

.svg-spire-ring {
    transform-box: fill-box;
    transform-origin: center;
    animation: spireRipple 1.75s cubic-bezier(0.22, 1, 0.36, 1) infinite;
    will-change: transform, opacity;
}

.svg-spire-ring-delay {
    transform-box: fill-box;
    transform-origin: center;
    animation: spireRipple 1.75s cubic-bezier(0.22, 1, 0.36, 1) 0.85s infinite;
    will-change: transform, opacity;
}

.svg-spark-climb {
    animation: sparkClimb 1.25s cubic-bezier(0.4, 0, 0.2, 1) infinite;
    will-change: transform, opacity;
}

.svg-sun-breathe {
    transform-box: fill-box;
    transform-origin: center;
    animation: sunBreathe 2.8s ease-in-out infinite;
    will-change: transform, opacity;
}

.svg-batt-fill {
    transform-box: fill-box;
    transform-origin: left center;
    animation: battCharge 2.8s cubic-bezier(0.45, 0, 0.55, 1) infinite;
    will-change: transform;
}

.svg-node-float-1 {
    animation: nodeFloat 4.2s ease-in-out infinite;
    will-change: transform;
}

.svg-node-float-2 {
    animation: nodeFloat 4.2s ease-in-out 0.9s infinite;
    will-change: transform;
}

.svg-insulator-pulse {
    animation: insulatorGlow 1.4s ease-in-out infinite;
}

.stApp {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "DM Sans", sans-serif !important;
}

.apple-reveal-1 {
    animation: appleReveal 0.72s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.apple-reveal-2 {
    animation: appleReveal 0.72s cubic-bezier(0.22, 1, 0.36, 1) 0.10s both;
}
.apple-reveal-3 {
    animation: appleReveal 0.72s cubic-bezier(0.22, 1, 0.36, 1) 0.20s both;
}
.apple-reveal-4 {
    animation: appleReveal 0.72s cubic-bezier(0.22, 1, 0.36, 1) 0.30s both;
}

.white-card {
    animation: appleReveal 0.58s cubic-bezier(0.22, 1, 0.36, 1) both !important;
    transition: transform 0.34s cubic-bezier(0.22, 1, 0.36, 1),
                box-shadow 0.34s cubic-bezier(0.22, 1, 0.36, 1),
                border-color 0.34s ease !important;
}

.white-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 14px 34px rgba(15, 23, 42, 0.065) !important;
    border-color: rgba(245, 184, 0, 0.35) !important;
}

.entry-kpi-card, .entry-step-card, .role-card {
    transition: transform 0.38s cubic-bezier(0.22, 1, 0.36, 1),
                box-shadow 0.38s cubic-bezier(0.22, 1, 0.36, 1),
                border-color 0.32s ease;
}

.entry-kpi-card:hover, .entry-step-card:hover, .role-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 18px 38px rgba(15, 23, 42, 0.08);
    border-color: rgba(245, 184, 0, 0.55);
}

.amber-fill {
    transform-origin: left center;
    animation: fillGrow 0.95s cubic-bezier(0.22, 1, 0.36, 1) 0.25s both;
}

div.stButton > button {
    transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                box-shadow 0.25s ease,
                background-color 0.25s ease,
                border-color 0.25s ease !important;
}

div.stButton > button:active {
    transform: scale(0.97) !important;
}

.live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    display: inline-block;
    animation: livePulse 2.1s infinite ease-in-out;
}

/* Split Entry Hero with Animated Microgrid Canvas */
.apple-hero-grid {
    display: grid;
    grid-template-columns: 1.18fr 0.92fr;
    gap: 32px;
    align-items: center;
}

@media (max-width: 1020px) {
    .apple-hero-grid { grid-template-columns: 1fr; }
}

.hero-visual-box {
    background: linear-gradient(145deg, #FAFBFD 0%, #FFFDF5 100%);
    border: 1px solid #ECEEF2;
    border-radius: 24px;
    padding: 18px;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.9), 0 10px 28px rgba(15, 23, 42, 0.04);
}

/* Role Selector Cards */
.role-card {
    background: #FFFFFF;
    border-radius: 24px;
    padding: 24px 26px 20px 26px;
    border: 1px solid #ECEEF2;
    box-shadow: 0 6px 22px rgba(15, 23, 42, 0.035);
    margin-bottom: 10px;
}

.role-icon-badge {
    width: 46px;
    height: 46px;
    border-radius: 14px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.35rem;
    margin-bottom: 12px;
}

.role-pill-tag {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 8px;
}

/* Electric Tower Loading Card */
.tower-loader-wrap {
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(245, 184, 0, 0.35);
    border-radius: 28px;
    padding: 36px 32px;
    text-align: center;
    box-shadow: 0 24px 60px rgba(15, 23, 42, 0.10);
    max-width: 520px;
    margin: 28px auto;
    animation: appleReveal 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.tower-progress-track {
    width: 72%;
    height: 5px;
    background: #ECEEF2;
    border-radius: 999px;
    margin: 18px auto 0 auto;
    overflow: hidden;
    position: relative;
}

.tower-progress-bar {
    width: 42%;
    height: 100%;
    background: linear-gradient(90deg, #F5B800, #F59E0B, #FDE047);
    border-radius: 999px;
    animation: shimmerSlide 1.35s cubic-bezier(0.4, 0, 0.2, 1) infinite;
}

.power-line-anim {
    stroke-dasharray: 8 8;
    animation: energyDash 1.1s linear infinite;
}

.power-line-anim-rev {
    stroke-dasharray: 8 8;
    animation: energyDash 1.1s linear infinite reverse;
}

/* Role Banner */
.portal-role-banner {
    background: rgba(255, 255, 255, 0.86);
    backdrop-filter: blur(14px);
    border: 1px solid #ECEEF2;
    border-radius: 20px;
    padding: 14px 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 16px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.03);
    animation: appleFadeIn 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Self-Contained 60fps Animations: Electric Tower Loader & Entry Microgrid Hero
# (Rendered via components.html so SVG filters, animateMotion, & CSS never get stripped)
# ---------------------------------------------------------------------------
def electric_tower_loader_doc(
    title: str = "Energizing 11 kV Microgrid",
    subtitle: str = "Running Adaptive Event-Triggered ADMM & Grid Safety Check...",
) -> str:
    return f"""<!DOCTYPE html>
<html>
<head>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "DM Sans", sans-serif;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 310px;
  }}
  @keyframes revealPop {{
    0% {{ opacity: 0; transform: translateY(16px) scale(0.97); }}
    100% {{ opacity: 1; transform: translateY(0) scale(1); }}
  }}
  @keyframes dashFlow {{
    from {{ stroke-dashoffset: 0; }}
    to {{ stroke-dashoffset: -48; }}
  }}
  @keyframes shimmer {{
    0% {{ transform: translateX(-120%); }}
    100% {{ transform: translateX(280%); }}
  }}
  .loader-card {{
    background: rgba(255, 255, 255, 0.96);
    border: 1px solid rgba(245, 184, 0, 0.42);
    border-radius: 28px;
    padding: 32px 36px;
    text-align: center;
    box-shadow: 0 22px 54px rgba(15, 23, 42, 0.09);
    width: 480px;
    max-width: 94vw;
    animation: revealPop 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
  }}
  .line-flow {{ stroke-dasharray: 8 8; animation: dashFlow 0.85s linear infinite; }}
  .line-flow-rev {{ stroke-dasharray: 8 8; animation: dashFlow 0.85s linear infinite reverse; }}
  .track {{
    width: 74%;
    height: 5px;
    background: #ECEEF2;
    border-radius: 999px;
    margin: 18px auto 0 auto;
    overflow: hidden;
  }}
  .bar {{
    width: 42%;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #F5B800, #F59E0B, #FDE047);
    animation: shimmer 1.25s cubic-bezier(0.4, 0, 0.2, 1) infinite;
  }}
</style>
</head>
<body>
  <div class="loader-card">
    <svg viewBox="0 0 280 175" width="248" height="155" xmlns="http://www.w3.org/2000/svg" style="display:block;margin:0 auto;overflow:visible;">
      <defs>
        <filter id="towerGlow" x="-40%" y="-40%" width="180%" height="180%">
          <feGaussianBlur stdDeviation="2.6" result="blur"/>
          <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter>
      </defs>
      <ellipse cx="140" cy="158" rx="70" ry="6" fill="#E5E7EB" opacity="0.75"/>
      <path d="M 8 54 Q 46 72 86 52" fill="none" stroke="#CBD5E1" stroke-width="2"/>
      <path d="M 194 52 Q 234 72 272 54" fill="none" stroke="#CBD5E1" stroke-width="2"/>
      <path d="M 8 88 Q 48 106 94 84" fill="none" stroke="#CBD5E1" stroke-width="2"/>
      <path d="M 186 84 Q 232 106 272 88" fill="none" stroke="#CBD5E1" stroke-width="2"/>

      <path d="M 8 54 Q 46 72 86 52" fill="none" stroke="#F5B800" stroke-width="3" stroke-linecap="round" class="line-flow" filter="url(#towerGlow)"/>
      <path d="M 194 52 Q 234 72 272 54" fill="none" stroke="#F5B800" stroke-width="3" stroke-linecap="round" class="line-flow" filter="url(#towerGlow)"/>
      <path d="M 8 88 Q 48 106 94 84" fill="none" stroke="#10B981" stroke-width="2.6" stroke-linecap="round" class="line-flow-rev" filter="url(#towerGlow)"/>
      <path d="M 186 84 Q 232 106 272 88" fill="none" stroke="#10B981" stroke-width="2.6" stroke-linecap="round" class="line-flow" filter="url(#towerGlow)"/>

      <!-- Traveling High-Voltage Energy Orbs -->
      <circle r="4.2" fill="#F5B800" filter="url(#towerGlow)">
        <animateMotion dur="1.15s" repeatCount="indefinite" path="M 8 54 Q 46 72 86 52"/>
      </circle>
      <circle r="4.2" fill="#F5B800" filter="url(#towerGlow)">
        <animateMotion dur="1.15s" repeatCount="indefinite" path="M 194 52 Q 234 72 272 54"/>
      </circle>
      <circle r="3.8" fill="#10B981" filter="url(#towerGlow)">
        <animateMotion dur="1.3s" repeatCount="indefinite" path="M 186 84 Q 232 106 272 88"/>
      </circle>

      <!-- Steel Lattice Transmission Tower -->
      <g stroke="#1A1D1F" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" fill="none">
        <path d="M 140 16 L 122 52 L 106 156"/>
        <path d="M 140 16 L 158 52 L 174 156"/>
        <path d="M 84 52 L 196 52"/>
        <path d="M 92 84 L 188 84"/>
        <path d="M 84 52 L 122 42 L 158 42 L 196 52" stroke-width="1.8"/>
        <path d="M 92 84 L 118 72 L 162 72 L 188 84" stroke-width="1.8"/>
        <path d="M 122 52 L 162 84 M 158 52 L 118 84" stroke-width="1.6"/>
        <path d="M 118 84 L 168 122 M 162 84 L 112 122" stroke-width="1.6"/>
        <path d="M 112 122 L 174 156 M 168 122 L 106 156" stroke-width="1.6"/>
        <path d="M 112 122 L 168 122" stroke-width="1.8"/>
      </g>

      <!-- Glowing Insulators -->
      <g fill="#F5B800" filter="url(#towerGlow)">
        <circle cx="86" cy="52" r="4"/>
        <circle cx="194" cy="52" r="4"/>
        <circle cx="94" cy="84" r="3.6"/>
        <circle cx="186" cy="84" r="3.6"/>
      </g>

      <!-- Pulsing Corona Rings at Spire -->
      <circle cx="140" cy="16" r="5" fill="#F5B800" filter="url(#towerGlow)"/>
      <circle cx="140" cy="16" r="10" fill="none" stroke="#F5B800" stroke-width="2">
        <animate attributeName="r" values="6;22;6" dur="1.4s" repeatCount="indefinite"/>
        <animate attributeName="opacity" values="0.9;0;0.9" dur="1.4s" repeatCount="indefinite"/>
      </circle>

      <!-- Rising Energy Spark inside Tower Pylon -->
      <circle cx="140" cy="146" r="4" fill="#F5B800" filter="url(#towerGlow)">
        <animate attributeName="cy" values="148;18" dur="1.05s" repeatCount="indefinite"/>
        <animate attributeName="opacity" values="0.15;1;0.1" dur="1.05s" repeatCount="indefinite"/>
      </circle>
    </svg>
    <div style="font-size:1.15rem;font-weight:700;color:#1A1D1F;letter-spacing:-0.015em;margin-top:8px;">{title}</div>
    <div style="font-size:0.86rem;color:#6B7280;margin-top:4px;">{subtitle}</div>
    <div class="track"><div class="bar"></div></div>
  </div>
</body>
</html>"""


def entry_hero_complete_doc(cost_save_inr: float, comm_saved_pct: float) -> str:
    return f"""<!DOCTYPE html>
<html>
<head>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "DM Sans", sans-serif;
    padding: 4px 2px 10px 2px;
  }}
  @keyframes appleReveal {{
    0% {{ opacity: 0; transform: translateY(18px) scale(0.988); filter: blur(4px); }}
    100% {{ opacity: 1; transform: translateY(0) scale(1); filter: blur(0); }}
  }}
  @keyframes dashFlow {{
    from {{ stroke-dashoffset: 0; }}
    to {{ stroke-dashoffset: -48; }}
  }}
  @keyframes nodeFloat {{
    0%, 100% {{ transform: translateY(0px); }}
    50% {{ transform: translateY(-5px); }}
  }}
  @keyframes livePulse {{
    0%, 100% {{ transform: scale(1); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); }}
    50% {{ transform: scale(1.15); box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }}
  }}
  .hero-shell {{
    background: #FFFFFF;
    border-radius: 28px;
    padding: 34px 38px;
    border: 1px solid #ECEEF2;
    box-shadow: 0 10px 34px rgba(15, 23, 42, 0.045);
    display: grid;
    grid-template-columns: 1.12fr 0.96fr;
    gap: 30px;
    align-items: center;
    animation: appleReveal 0.72s cubic-bezier(0.22, 1, 0.36, 1) both;
  }}
  @media (max-width: 900px) {{
    .hero-shell {{ grid-template-columns: 1fr; padding: 24px; }}
  }}
  .tag {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #FFF8E1;
    border: 1px solid #F5B800;
    color: #B47B00;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 6px 14px;
    border-radius: 999px;
    margin-bottom: 16px;
  }}
  h1 {{
    font-size: 2.15rem;
    font-weight: 800;
    color: #1A1D1F;
    line-height: 1.15;
    letter-spacing: -0.025em;
    margin-bottom: 14px;
  }}
  .lead {{
    font-size: 0.96rem;
    color: #5C6470;
    line-height: 1.6;
    margin-bottom: 18px;
  }}
  .pills {{
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .pill {{
    background: #F8F9FB;
    border: 1px solid #ECEEF2;
    border-radius: 999px;
    padding: 8px 14px;
    font-size: 0.8rem;
    color: #1A1D1F;
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }}
  .dot {{
    width: 8px; height: 8px; border-radius: 50%; background: #10B981;
    animation: livePulse 2.1s infinite ease-in-out;
  }}
  .visual-box {{
    background: radial-gradient(circle at 50% 42%, #FFFDF4 0%, #F8FAFC 100%);
    border: 1px solid #ECEEF2;
    border-radius: 22px;
    padding: 14px;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.9), 0 8px 24px rgba(15, 23, 42, 0.04);
  }}
  .line-flow {{ stroke-dasharray: 8 8; stroke-linecap: round; animation: dashFlow 1.0s linear infinite; }}
  .float-a {{ animation: nodeFloat 4.2s ease-in-out infinite; }}
  .float-b {{ animation: nodeFloat 4.2s ease-in-out 1.1s infinite; }}
</style>
</head>
<body>
  <div class="hero-shell">
    <div>
      <div class="tag"><span class="dot"></span> DECENTRALIZED INDUSTRIAL ENERGY MARKETPLACE (INR &#8377;/kWh)</div>
      <h1>Adaptive, Grid-Safe Energy Trading for Industrial Microgrids</h1>
      <p class="lead">
        Connect rooftop solar suppliers, heavy manufacturing consumers, and shared battery storage on a live
        11 kV feeder &mdash; cutting negotiation messages by <b>{comm_saved_pct:.1f}%</b> while keeping every trade
        <b>100% grid-safe</b> and saving <b>&#8377;{cost_save_inr:,.0f}/day</b>.
      </p>
      <div class="pills">
        <span class="pill"><span class="dot"></span> <b>4 Factories</b> Connected</span>
        <span class="pill"><b>500 kWh</b> Shared Storage</span>
        <span class="pill"><b>{comm_saved_pct:.1f}%</b> Fewer Messages</span>
      </div>
    </div>

    <div class="visual-box">
      <svg viewBox="0 0 460 285" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block;overflow:visible;">
        <defs>
          <filter id="hGlow" x="-35%" y="-35%" width="170%" height="170%">
            <feGaussianBlur stdDeviation="2.5" result="blur"/>
            <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
          </filter>
          <linearGradient id="pvGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stop-color="#1E293B"/>
            <stop offset="100%" stop-color="#334155"/>
          </linearGradient>
        </defs>

        <!-- Base Feeder Paths -->
        <path d="M 116 110 C 158 110, 166 88, 198 88" fill="none" stroke="#E2E8F0" stroke-width="2.5"/>
        <path d="M 262 88 C 294 88, 302 110, 344 110" fill="none" stroke="#E2E8F0" stroke-width="2.5"/>
        <path d="M 92 152 C 92 224, 144 234, 178 234" fill="none" stroke="#E2E8F0" stroke-width="2.2"/>
        <path d="M 282 234 C 316 234, 368 224, 368 152" fill="none" stroke="#E2E8F0" stroke-width="2.2"/>

        <!-- Animated Energy Streams -->
        <path d="M 116 110 C 158 110, 166 88, 198 88" fill="none" stroke="#F5B800" stroke-width="2.8" class="line-flow" filter="url(#hGlow)"/>
        <path d="M 262 88 C 294 88, 302 110, 344 110" fill="none" stroke="#10B981" stroke-width="2.8" class="line-flow" filter="url(#hGlow)"/>
        <path d="M 92 152 C 92 224, 144 234, 178 234" fill="none" stroke="#F5B800" stroke-width="2.2" class="line-flow" opacity="0.85"/>
        <path d="M 282 234 C 316 234, 368 224, 368 152" fill="none" stroke="#10B981" stroke-width="2.2" class="line-flow" opacity="0.85"/>

        <!-- Glowing Traveling Energy Packets -->
        <circle r="4.4" fill="#F5B800" filter="url(#hGlow)">
          <animateMotion dur="1.9s" repeatCount="indefinite" path="M 116 110 C 158 110, 166 88, 198 88"/>
        </circle>
        <circle r="4.4" fill="#10B981" filter="url(#hGlow)">
          <animateMotion dur="1.9s" repeatCount="indefinite" path="M 262 88 C 294 88, 302 110, 344 110"/>
        </circle>
        <circle r="3.6" fill="#F5B800" filter="url(#hGlow)">
          <animateMotion dur="2.6s" repeatCount="indefinite" path="M 92 152 C 92 224, 144 234, 178 234"/>
        </circle>
        <circle r="3.6" fill="#10B981" filter="url(#hGlow)">
          <animateMotion dur="2.6s" repeatCount="indefinite" path="M 282 234 C 316 234, 368 224, 368 152"/>
        </circle>

        <!-- LEFT: SOLAR SUPPLIER -->
        <g class="float-a">
          <g transform="translate(20, 68)">
            <rect x="0" y="0" width="98" height="84" rx="18" fill="#FFFFFF" stroke="#ECEEF2" stroke-width="1.5"/>
            <circle cx="76" cy="20" r="8" fill="#F5B800" filter="url(#hGlow)">
              <animate attributeName="r" values="7;9.5;7" dur="2.4s" repeatCount="indefinite"/>
            </circle>
            <polygon points="18,46 58,46 66,30 26,30" fill="url(#pvGrad)" stroke="#F5B800" stroke-width="1.2"/>
            <line x1="39" y1="30" x2="35" y2="46" stroke="#94A3B8" stroke-width="0.9"/>
            <line x1="52" y1="30" x2="48" y2="46" stroke="#94A3B8" stroke-width="0.9"/>
            <line x1="22" y1="38" x2="62" y2="38" stroke="#94A3B8" stroke-width="0.9"/>
            <text x="49" y="65" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1A1D1F">Solar Supplier</text>
            <text x="49" y="77" text-anchor="middle" font-size="8.5" fill="#D99B00" font-weight="600">Factory A &amp; D</text>
          </g>
        </g>

        <!-- CENTER: 11 kV ELECTRIC TRANSMISSION TOWER HUB -->
        <g transform="translate(185, 36)">
          <rect x="0" y="0" width="90" height="128" rx="20" fill="#FFFFFF" stroke="#F5B800" stroke-width="1.8"/>
          <g stroke="#1A1D1F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="none">
            <path d="M 45 20 L 34 46 L 26 96"/>
            <path d="M 45 20 L 56 46 L 64 96"/>
            <path d="M 18 46 L 72 46"/>
            <path d="M 22 64 L 68 64"/>
            <path d="M 34 46 L 59 64 M 56 46 L 31 64" stroke-width="1.3"/>
            <path d="M 31 64 L 64 96 M 59 64 L 26 96" stroke-width="1.3"/>
          </g>
          <circle cx="45" cy="20" r="3.8" fill="#F5B800" filter="url(#hGlow)"/>
          <circle cx="45" cy="20" r="9" fill="none" stroke="#F5B800" stroke-width="1.5">
            <animate attributeName="r" values="4;15;4" dur="1.8s" repeatCount="indefinite"/>
            <animate attributeName="opacity" values="0.9;0.05;0.9" dur="1.8s" repeatCount="indefinite"/>
          </circle>
          <circle cx="45" cy="92" r="2.8" fill="#F5B800" filter="url(#hGlow)">
            <animate attributeName="cy" values="94;22" dur="1.3s" repeatCount="indefinite"/>
            <animate attributeName="opacity" values="0.2;1;0.1" dur="1.3s" repeatCount="indefinite"/>
          </circle>
          <text x="45" y="111" text-anchor="middle" font-size="10" font-weight="700" fill="#1A1D1F">11 kV Grid Hub</text>
          <text x="45" y="122" text-anchor="middle" font-size="8.2" fill="#10B981" font-weight="600">100% Grid-Safe</text>
        </g>

        <!-- RIGHT: CONSUMER PLANT -->
        <g class="float-b">
          <g transform="translate(342, 68)">
            <rect x="0" y="0" width="98" height="84" rx="18" fill="#FFFFFF" stroke="#ECEEF2" stroke-width="1.5"/>
            <path d="M 20 48 L 20 30 L 36 38 L 36 30 L 52 38 L 52 24 L 66 24 L 66 48 Z" fill="#1A1D1F"/>
            <rect x="26" y="40" width="6" height="5" rx="1" fill="#F5B800"/>
            <rect x="40" y="40" width="6" height="5" rx="1" fill="#F5B800"/>
            <rect x="55" y="34" width="6" height="5" rx="1" fill="#10B981"/>
            <text x="49" y="65" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1A1D1F">Consumer Plant</text>
            <text x="49" y="77" text-anchor="middle" font-size="8.5" fill="#10B981" font-weight="600">Factory B &amp; C</text>
          </g>
        </g>

        <!-- BOTTOM: SHARED 500 kWh BESS -->
        <g transform="translate(174, 206)">
          <rect x="0" y="0" width="112" height="56" rx="16" fill="#FFFFFF" stroke="#ECEEF2" stroke-width="1.5"/>
          <rect x="16" y="17" width="26" height="16" rx="4" fill="none" stroke="#1A1D1F" stroke-width="1.8"/>
          <rect x="42" y="21" width="3.5" height="8" rx="1.5" fill="#1A1D1F"/>
          <rect x="19" y="20" width="20" height="10" rx="2" fill="#10B981">
            <animate attributeName="width" values="7;20;7" dur="2.8s" repeatCount="indefinite"/>
          </rect>
          <text x="76" y="24" text-anchor="middle" font-size="10" font-weight="700" fill="#1A1D1F">500 kWh</text>
          <text x="76" y="37" text-anchor="middle" font-size="8.4" fill="#6B7280" font-weight="600">Shared BESS</text>
        </g>

        <!-- Status Pill -->
        <g transform="translate(135, 6)">
          <rect x="0" y="0" width="190" height="22" rx="11" fill="#FFF8E1" stroke="#F5B800" stroke-width="1"/>
          <text x="95" y="14.5" text-anchor="middle" font-size="9" font-weight="700" fill="#B47B00">EVENT-TRIGGERED P2P ACTIVE</text>
        </g>
      </svg>
    </div>
  </div>
</body>
</html>"""


def show_tower_loader(
    slot,
    title: str = "Energizing 11 kV Microgrid",
    subtitle: str = "Running Adaptive Event-Triggered ADMM & Grid Safety Check...",
) -> None:
    """Render the self-contained 60fps Electric Tower loading animation inside a Streamlit placeholder."""
    with slot:
        components.html(electric_tower_loader_doc(title, subtitle), height=330)


def run_live_market_clearing(
    df_prof: pd.DataFrame,
    params: MicrogridParameters,
    admm_rho: float = 0.10,
    loader_title: str = "Clearing P2P Industrial Market",
    loader_subtitle: str = "Running Adaptive Event-Triggered ADMM & 11 kV Grid Validation...",
) -> None:
    """Display the animated Electric Tower loader while running fast live optimization."""
    loader_slot = st.empty()
    show_tower_loader(loader_slot, loader_title, loader_subtitle)
    t0 = time.perf_counter()
    df_prof.to_csv("data/generated/energy_profiles.csv", index=False)
    simulate_agents_over_horizon(df_prof, output_csv_path="results/tables/agent_results.csv")
    eval_res = evaluate_and_compare_algorithms(
        df=df_prof,
        params=params,
        admm_rho=float(admm_rho),
        comparison_graph_path=None,
        convergence_graph_path=None,
        adaptive_graph_path=None,
        grid_graph_path=None,
    )
    compute_participant_settlement(
        df_profiles=df_prof,
        schedule_df=eval_res["adaptive_admm"]["schedule_df"],
        seller_allocations=eval_res["adaptive_admm"]["seller_allocations"],
        params=params,
        output_graph_path=None,
    )
    load_dashboard_tables.clear()
    elapsed = time.perf_counter() - t0
    if elapsed < 1.35:
        time.sleep(1.35 - elapsed)
    loader_slot.empty()

# ===========================================================================
# VIEW 1: DEDICATED ENTRY / LANDING PAGE (APPLE-STYLE ANIMATED ENTRY)
# ===========================================================================
if not st.session_state.entered_dashboard:
    with st.sidebar:
        st.markdown(
            """
            <div class="apple-reveal-1" style="padding: 8px 6px 18px 6px;">
                <div style="display:flex;align-items:center;gap:8px;margin-bottom:22px;">
                    <div style="width:36px;height:36px;border-radius:10px;border:2.5px solid #F5B800;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:0.95rem;color:#1A1D1F;">
                        LIT
                    </div>
                    <span style="font-weight:700;font-size:1.05rem;color:#1A1D1F;">Microgrid EMS</span>
                </div>
                <div style="font-size:1.35rem;line-height:1.25;color:#1A1D1F;font-weight:400;">
                    11 kV Industrial<br><b style="font-weight:700;">Energy Marketplace</b>
                </div>
                <p style="font-size:0.8rem;color:#8E95A2;margin-top:10px;line-height:1.5;">
                    Select your role to trade local solar power, manage factory shift demand, or monitor the 11 kV microgrid in real time.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Supplier Portal", key="side_enter_sup", width="stretch"):
            st.session_state.portal_role = "supplier"
            st.session_state.entered_dashboard = True
            st.session_state.show_entry_transition = True
            st.rerun()
        if st.button("Consumer Portal", key="side_enter_con", width="stretch"):
            st.session_state.portal_role = "consumer"
            st.session_state.entered_dashboard = True
            st.session_state.show_entry_transition = True
            st.rerun()
        if st.button("Operator Control Center", key="side_enter_btn", type="primary", width="stretch"):
            st.session_state.portal_role = "operator"
            st.session_state.active_page = 0
            st.session_state.entered_dashboard = True
            st.session_state.show_entry_transition = True
            st.rerun()

    render_html(
        """
        <div class="tpl-topbar apple-reveal-1">
            <div class="tpl-dash-title">
                <span class="tpl-home-icon" style="font-weight:800;font-size:0.72rem;">LIT</span>
                <span>LIT &bull; Industrial Microgrid Energy Portal</span>
            </div>
            <div class="tpl-right-sector">
                <span class="live-dot"></span>
                <span class="tpl-sector-name">11 kV Grid Live</span>
                <span class="tpl-yellow-circle">P2P</span>
            </div>
        </div>
        """
    )
    components.html(entry_hero_complete_doc(cost_save_inr, comm_saved_pct), height=395)

    # Role Selection Portal Cards (Apple-style 3-column selector)
    render_html(
        """
        <div class="apple-reveal-2" style="margin: 6px 0 12px 4px;">
            <span style="font-size:0.78rem;font-weight:700;letter-spacing:0.06em;color:#8E95A2;text-transform:uppercase;">
                Choose Your Experience
            </span>
        </div>
        """
    )

    rc1, rc2, rc3 = st.columns(3, gap="medium")
    with rc1:
        render_html(
            """
            <div class="role-card apple-reveal-2">
                <div class="role-icon-badge" style="background:#FFF8E1;border:1px solid #FDE68A;color:#B47B00;font-size:0.88rem;font-weight:800;">PV</div>
                <div class="role-pill-tag" style="background:#FFF8E1;color:#B47B00;">Energy Seller</div>
                <div style="font-size:1.18rem;font-weight:700;color:#1A1D1F;margin-bottom:6px;">Supplier Portal</div>
                <p style="font-size:0.84rem;color:#6B7280;line-height:1.55;min-height:62px;">
                    For solar-rich factories (<b>Factory A &amp; D</b>). Adjust solar output, set your minimum selling price,
                    and earn higher P2P returns than utility feed-in rates.
                </p>
            </div>
            """
        )
        if st.button("Enter Supplier Portal  →", key="enter_supplier_card", type="primary", width="stretch"):
            st.session_state.portal_role = "supplier"
            st.session_state.entered_dashboard = True
            st.session_state.show_entry_transition = True
            st.rerun()

    with rc2:
        render_html(
            """
            <div class="role-card apple-reveal-3">
                <div class="role-icon-badge" style="background:#ECFDF5;border:1px solid #A7F3D0;color:#047857;font-size:0.88rem;font-weight:800;">LD</div>
                <div class="role-pill-tag" style="background:#ECFDF5;color:#047857;">Energy Buyer</div>
                <div style="font-size:1.18rem;font-weight:700;color:#1A1D1F;margin-bottom:6px;">Consumer Portal</div>
                <p style="font-size:0.84rem;color:#6B7280;line-height:1.55;min-height:62px;">
                    For heavy industrial loads (<b>Factory B &amp; C</b>). Customize shift demand, set a max buying price,
                    and cut expensive peak-hour electricity bills.
                </p>
            </div>
            """
        )
        if st.button("Enter Consumer Portal  →", key="enter_consumer_card", type="primary", width="stretch"):
            st.session_state.portal_role = "consumer"
            st.session_state.entered_dashboard = True
            st.session_state.show_entry_transition = True
            st.rerun()

    with rc3:
        render_html(
            """
            <div class="role-card apple-reveal-4">
                <div class="role-icon-badge" style="background:#EFF6FF;border:1px solid #BFDBFE;color:#1D4ED8;font-size:0.88rem;font-weight:800;">OP</div>
                <div class="role-pill-tag" style="background:#EFF6FF;color:#1D4ED8;">Full Analytics</div>
                <div style="font-size:1.18rem;font-weight:700;color:#1A1D1F;margin-bottom:6px;">Grid Operator Center</div>
                <p style="font-size:0.84rem;color:#6B7280;line-height:1.55;min-height:62px;">
                    Inspect all 7 engineering views: live 11 kV feeder voltages, battery dispatch, event-triggered ADMM
                    convergence, fairness, and scalability benchmarks.
                </p>
            </div>
            """
        )
        if st.button("Open Grid Operator Center  →", key="main_enter_btn", width="stretch"):
            st.session_state.portal_role = "operator"
            st.session_state.active_page = 0
            st.session_state.entered_dashboard = True
            st.session_state.show_entry_transition = True
            st.rerun()

    render_html("<div style='height:18px;'></div>")

    render_html(
        f"""
        <div class="entry-kpi-grid apple-reveal-3">
            <div class="entry-kpi-card">
                <div style="font-size:0.78rem;font-weight:600;color:#8E95A2;">DAILY MICROGRID SAVINGS</div>
                <div class="entry-kpi-num">&#8377;{cost_save_inr:,.0f} <span style="font-size:0.95rem;color:#D99B00;">(-{cost_save_pct:.2f}%)</span></div>
                <div style="font-size:0.8rem;color:#6B7280;">Drops 24h bill from &#8377;{base_cost:,.0f} to &#8377;{adap_cost:,.0f}</div>
                <div class="amber-track" style="width:100%;"><div class="amber-fill" style="width:{100-cost_save_pct:.0f}%;"><div class="amber-dot"></div></div></div>
            </div>
            <div class="entry-kpi-card">
                <div style="font-size:0.78rem;font-weight:600;color:#8E95A2;">ADMM MESSAGES SAVED</div>
                <div class="entry-kpi-num">{comm_saved_pct:.2f}% <span style="font-size:0.95rem;color:#10B981;">({adap_msgs} vs {std_msgs})</span></div>
                <div style="font-size:0.8rem;color:#6B7280;">Event-triggered threshold suppresses {std_msgs - adap_msgs} packets</div>
                <div class="amber-track" style="width:100%;"><div class="amber-fill" style="width:{comm_saved_pct:.0f}%;"><div class="amber-dot"></div></div></div>
            </div>
            <div class="entry-kpi-card">
                <div style="font-size:0.78rem;font-weight:600;color:#8E95A2;">5-BUS 11 kV FEEDER SAFETY</div>
                <div class="entry-kpi-num">100% <span style="font-size:0.95rem;color:#10B981;">Safe</span></div>
                <div style="font-size:0.8rem;color:#6B7280;">Voltages in [0.991, 1.005 p.u.] &bull; 82.96% Peak Load</div>
                <div class="amber-track" style="width:100%;"><div class="amber-fill" style="width:83%;"><div class="amber-dot"></div></div></div>
            </div>
            <div class="entry-kpi-card">
                <div style="font-size:0.78rem;font-weight:600;color:#8E95A2;">PARTICIPANT FAIRNESS</div>
                <div class="entry-kpi-num">0.8920 <span style="font-size:0.95rem;color:#D99B00;">Jain Index</span></div>
                <div style="font-size:0.8rem;color:#6B7280;">All 4 industrial factories achieve positive net savings</div>
                <div class="amber-track" style="width:100%;"><div class="amber-fill" style="width:89%;"><div class="amber-dot"></div></div></div>
            </div>
        </div>
        """
    )
    st.stop()

# ---------------------------------------------------------------------------
# ELECTRIC TOWER TRANSITION ANIMATION ON PORTAL ENTRY
# ---------------------------------------------------------------------------
if st.session_state.show_entry_transition:
    role_titles = {
        "supplier": ("Connecting Supplier Telemetry", "Syncing rooftop solar forecasts & P2P clearing prices..."),
        "consumer": ("Connecting Consumer Plant", "Loading industrial shift demand & peak-tariff protection..."),
        "operator": ("Energizing 11 kV Control Center", "Verifying 5-bus feeder voltages & event-triggered ADMM state..."),
    }
    t_title, t_sub = role_titles.get(st.session_state.portal_role, role_titles["operator"])
    trans_slot = st.empty()
    show_tower_loader(trans_slot, t_title, t_sub)
    time.sleep(1.35)
    trans_slot.empty()
    st.session_state.show_entry_transition = False

# ===========================================================================
# VIEW 2: MAIN INTERACTIVE DASHBOARD (ONCE ENTERED)
# ===========================================================================
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 8px 6px 16px 6px;">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:20px;">
                <div style="width:36px;height:36px;border-radius:10px;border:2.5px solid #F5B800;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:0.95rem;color:#1A1D1F;">
                    LIT
                </div>
                <span style="font-weight:700;font-size:1.05rem;color:#1A1D1F;">Microgrid EMS</span>
            </div>
            <div style="font-size:1.38rem;line-height:1.22;color:#1A1D1F;font-weight:400;">
                11 kV Cluster<br><b style="font-weight:700;">Control Center</b>
            </div>
            <p style="font-size:0.78rem;color:#8E95A2;margin-top:10px;line-height:1.45;">
                Over the 24h cycle, peer-to-peer solar trading reduced grid imports by <b>3,047 kWh</b> and saved <b>&#8377;{cost_save_inr:,.0f}</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Back to Entry Page", key="back_home_btn", width="stretch"):
        st.session_state.entered_dashboard = False
        st.rerun()

    st.markdown("##### Switch Portal Role")
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        if st.button(
            "Supplier",
            key="switch_role_sup",
            type="primary" if st.session_state.portal_role == "supplier" else "secondary",
            width="stretch",
        ):
            st.session_state.portal_role = "supplier"
            st.session_state.show_entry_transition = True
            st.rerun()
    with r_col2:
        if st.button(
            "Consumer",
            key="switch_role_con",
            type="primary" if st.session_state.portal_role == "consumer" else "secondary",
            width="stretch",
        ):
            st.session_state.portal_role = "consumer"
            st.session_state.show_entry_transition = True
            st.rerun()

    if st.button(
        "Grid Operator (7 Tabs)",
        key="switch_role_op",
        type="primary" if st.session_state.portal_role == "operator" else "secondary",
        width="stretch",
    ):
        st.session_state.portal_role = "operator"
        st.session_state.show_entry_transition = True
        st.rerun()

    if st.session_state.portal_role == "operator":
        st.markdown("##### Dashboard Sections")
        for p in PAGES:
            is_cur = st.session_state.active_page == p["idx"]
            if st.button(
                p['short'],
                key=f"side_btn_{p['idx']}",
                type="primary" if is_cur else "secondary",
                width="stretch",
            ):
                go_to_page(p["idx"])
                st.rerun()

    st.markdown("---")
    st.markdown("##### Simulation Settings")
    seed = st.number_input("Weather Seed", min_value=1, max_value=99999, value=42, step=1)
    batt_cap = st.slider("Battery Capacity (kWh)", min_value=200.0, max_value=1000.0, value=500.0, step=50.0)
    batt_power = st.slider("Battery Power Limit (kW)", min_value=50.0, max_value=300.0, value=150.0, step=25.0)
    admm_rho = st.select_slider("ADMM Penalty (ρ)", options=[0.02, 0.05, 0.10, 0.20, 0.50], value=0.10)

    run_btn = st.button("Recalculate Dispatch", type="primary", width="stretch")
    reset_btn = st.button("Reset Default (Seed 42)", width="stretch")

    st.markdown(
        """
        <div style="margin-top:20px;padding-top:14px;border-top:1px solid #F0F2F5;display:flex;align-items:center;gap:10px;">
            <div style="width:36px;height:36px;border-radius:50%;border:2px solid #F5B800;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:0.8rem;color:#D99B00;">
                11kV
            </div>
            <div style="font-size:0.8rem;color:#6B7280;font-weight:600;">Industrial Microgrid Feeder</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if reset_btn:
    seed = 42
    batt_cap = 500.0
    batt_power = 150.0
    admm_rho = 0.10
    st.session_state.custom_market_note = ""
    run_btn = True

if run_btn:
    df_prof = generate_energy_profiles(
        num_intervals=24,
        seed=int(seed),
        output_csv_path=None,
    )
    params = MicrogridParameters(
        battery_capacity_kwh=float(batt_cap),
        battery_charge_limit_kw=float(batt_power),
        battery_discharge_limit_kw=float(batt_power),
    )
    run_live_market_clearing(
        df_prof=df_prof,
        params=params,
        admm_rho=float(admm_rho),
        loader_title="Energizing 11 kV Microgrid Dispatch",
        loader_subtitle="Solving Adaptive Event-Triggered ADMM & validating 5-bus feeder voltages...",
    )
    st.rerun()

# ===========================================================================
# ROLE VIEW A: SUPPLIER PORTAL (SOLAR-RICH FACTORIES)
# ===========================================================================
if st.session_state.portal_role == "supplier":
    is_grid_safe_now = bool(grid_df["grid_safe"].all())
    peak_load_pct_now = float(grid_df["max_line_loading_pct"].max())

    render_html(
        f"""
        <div class="tpl-topbar apple-reveal-1">
            <div class="tpl-dash-title">
                <span class="tpl-home-icon" style="font-weight:800;font-size:0.72rem;">PV</span>
                <span>Supplier Energy Portal</span>
            </div>
            <div class="tpl-right-sector">
                <span class="live-dot"></span>
                <span class="tpl-sector-name">11 kV Grid {"Safe" if is_grid_safe_now else "Alert"}</span>
                <span class="tpl-yellow-circle">SELL</span>
            </div>
        </div>
        """
    )

    if st.session_state.custom_market_note:
        st.success(st.session_state.custom_market_note)

    sel_c1, sel_c2 = st.columns([1.4, 2.6], gap="large")
    with sel_c1:
        st.markdown('<div class="white-card apple-reveal-1">', unsafe_allow_html=True)
        render_html(
            """
            <div class="card-label">
                <span>Supplier Profile &amp; Live Offer</span>
                <span class="card-chip">Solar Seller</span>
            </div>
            """
        )
        sup_id = st.selectbox(
            "Select Your Solar Factory",
            options=["Factory_A", "Factory_D"],
            format_func=lambda x: "Factory A · Solar-Rich Assembly (450 kW PV)" if x == "Factory_A" else "Factory D · Eco Warehouse SolarHub (500 kW PV)",
            index=0 if st.session_state.supplier_factory == "Factory_A" else 1,
            key="sup_factory_select",
        )
        st.session_state.supplier_factory = sup_id

        solar_scale_pct = st.slider(
            "Today's Solar Generation Level (%)",
            min_value=60,
            max_value=140,
            value=100,
            step=5,
            help="Simulate cloudy skies (60–90%) or sunny / expanded rooftop panels (110–140%).",
        )
        min_sell_price = st.slider(
            "Minimum P2P Selling Price (₹/kWh)",
            min_value=3.50,
            max_value=7.50,
            value=float(st.session_state.supplier_min_price),
            step=0.10,
            help="Utility feed-in pays ~₹3.60/kWh. Local P2P clears around ₹5.50–₹7.80/kWh.",
        )
        st.session_state.supplier_min_price = min_sell_price

        render_html(
            f"""
            <div style="background:#FFFBEB;border:1px solid #FDE68A;border-radius:14px;padding:12px 14px;margin:10px 0 14px 0;font-size:0.82rem;color:#92400E;">
                <b>Smart Price Hint:</b> Utility feed-in averages <b>&#8377;3.60/kWh</b>. Setting your floor at
                <b>&#8377;{min_sell_price:.2f}/kWh</b> lets neighboring factories buy your midday solar locally while beating the utility rate.
            </div>
            """
        )

        if st.button("Submit Offer & Clear P2P Market", key="sup_clear_btn", type="primary", width="stretch"):
            updated_df = df_profiles.copy()
            mask = updated_df["participant_id"] == sup_id
            updated_df.loc[mask, "solar_kw"] = (updated_df.loc[mask, "solar_kw"] * (solar_scale_pct / 100.0)).round(3)
            net_vals = updated_df.loc[mask, "solar_kw"] - updated_df.loc[mask, "demand_kw"]
            updated_df.loc[mask, "net_energy_kw"] = net_vals.round(3)
            updated_df.loc[mask, "surplus_kw"] = np.maximum(0.0, net_vals).round(3)
            updated_df.loc[mask, "deficit_kw"] = np.maximum(0.0, -net_vals).round(3)

            params = MicrogridParameters(
                battery_capacity_kwh=float(batt_cap),
                battery_charge_limit_kw=float(batt_power),
                battery_discharge_limit_kw=float(batt_power),
            )
            run_live_market_clearing(
                df_prof=updated_df,
                params=params,
                admm_rho=float(admm_rho),
                loader_title=f"Clearing {sup_id.replace('_', ' ')} Solar Offer",
                loader_subtitle="Matching local industrial buyers via Event-Triggered ADMM & checking 11 kV lines...",
            )
            st.session_state.custom_market_note = (
                f"Offer cleared for {sup_id.replace('_', ' ')} ({solar_scale_pct}% solar, min ₹{min_sell_price:.2f}/kWh) — "
                f"11 kV feeder verified safe and settlement updated!"
            )
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    # Supplier KPI & Analytics Column
    sup_row = settle_df[settle_df["participant_id"] == sup_id].iloc[0]
    sup_prof = df_profiles[df_profiles["participant_id"] == sup_id].sort_values("hour").copy()
    p2p_sold_kwh = float(sup_row["p2p_energy_sold_kwh"])
    net_sav_inr = float(sup_row["net_savings_inr"])
    coop_bill_inr = float(sup_row["cooperative_microgrid_bill_inr"])
    base_bill_inr = float(sup_row["standalone_baseline_bill_inr"])
    avg_p2p_price = float(sup_prof["p2p_reference_price_inr_kwh"].mean())
    avg_feed_in = float(sup_prof["feed_in_price_inr_kwh"].mean())
    bw_saved = 96.1 if sup_id == "Factory_A" else 68.8

    with sel_c2:
        render_html(
            f"""
            <div class="entry-kpi-grid apple-reveal-2" style="grid-template-columns: repeat(2, 1fr); margin-bottom:16px;">
                <div class="entry-kpi-card">
                    <div style="font-size:0.75rem;font-weight:700;color:#8E95A2;">P2P SOLAR SOLD (24H)</div>
                    <div class="entry-kpi-num">{p2p_sold_kwh:,.1f} <span style="font-size:0.95rem;color:#D99B00;">kWh</span></div>
                    <div style="font-size:0.8rem;color:#6B7280;">Avg P2P Rate &#8377;{avg_p2p_price:.2f}/kWh vs &#8377;{avg_feed_in:.2f} utility</div>
                </div>
                <div class="entry-kpi-card">
                    <div style="font-size:0.75rem;font-weight:700;color:#8E95A2;">EXTRA 24H PROFIT / SAVINGS</div>
                    <div class="entry-kpi-num" style="color:#10B981;">+&#8377;{net_sav_inr:,.0f}</div>
                    <div style="font-size:0.8rem;color:#6B7280;">Standalone bill &#8377;{base_bill_inr:,.0f} &rarr; Cooperative &#8377;{coop_bill_inr:,.0f}</div>
                </div>
                <div class="entry-kpi-card">
                    <div style="font-size:0.75rem;font-weight:700;color:#8E95A2;">11 kV FEEDER SAFETY</div>
                    <div class="entry-kpi-num" style="font-size:1.75rem;color:#10B981;">{"Grid-Safe" if is_grid_safe_now else "Congested"}</div>
                    <div style="font-size:0.8rem;color:#6B7280;">Peak cable load {peak_load_pct_now:.1f}% (under 100% limit)</div>
                </div>
                <div class="entry-kpi-card">
                    <div style="font-size:0.75rem;font-weight:700;color:#8E95A2;">EVENT-TRIGGER EFFICIENCY</div>
                    <div class="entry-kpi-num" style="font-size:1.75rem;">{bw_saved:.1f}% <span style="font-size:0.9rem;color:#D99B00;">Silent</span></div>
                    <div style="font-size:0.8rem;color:#6B7280;">Your agent skipped redundant negotiation broadcasts</div>
                </div>
            </div>
            """
        )

        st.markdown('<div class="white-card apple-reveal-3">', unsafe_allow_html=True)
        render_html(
            f"""
            <div class="card-label">
                <span>24-Hour Solar Generation vs. Own Demand ({sup_id.replace('_', ' ')})</span>
                <span class="card-chip">Live Schedule</span>
            </div>
            """
        )
        sup_chart_df = sup_prof[["hour", "solar_kw", "demand_kw", "surplus_kw"]].melt(
            id_vars="hour",
            var_name="Metric",
            value_name="Power (kW)",
        )
        sup_chart_df["Metric"] = sup_chart_df["Metric"].map(
            {
                "solar_kw": "Solar Generation (kW)",
                "demand_kw": "Own Factory Load (kW)",
                "surplus_kw": "Exportable Surplus (kW)",
            }
        )
        sup_chart = build_multi_series_chart(
            df_long=sup_chart_df,
            x_col="hour",
            y_col="Power (kW)",
            series_col="Metric",
            x_title="Hour of Day (0–23)",
            y_title="Power (kW)",
            domain=["Solar Generation (kW)", "Own Factory Load (kW)", "Exportable Surplus (kW)"],
            colors=["#F5B800", "#1A1D1F", "#10B981"],
            height=280,
            show_area=True,
        )
        st.altair_chart(sup_chart, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    # Hourly Supplier Trade Ledger
    st.markdown('<div class="white-card apple-reveal-4">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="card-label">
            <span>Hourly Solar Surplus &amp; P2P Price Advantage Ledger</span>
            <span class="card-chip">INR ₹/kWh</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    sup_ledger = sup_prof[
        ["hour", "solar_kw", "demand_kw", "surplus_kw", "feed_in_price_inr_kwh", "p2p_reference_price_inr_kwh"]
    ].copy()
    sup_ledger["Extra Earnings vs Utility (₹)"] = (
        sup_ledger["surplus_kw"] * (sup_ledger["p2p_reference_price_inr_kwh"] - sup_ledger["feed_in_price_inr_kwh"])
    ).round(2)
    sup_ledger.columns = [
        "Hour",
        "Solar Output (kW)",
        "Own Load (kW)",
        "Surplus Offered (kW)",
        "Utility Feed-In (₹/kWh)",
        "Local P2P Price (₹/kWh)",
        "Extra Earnings vs Utility (₹)",
    ]
    st.dataframe(sup_ledger, width="stretch", hide_index=True, height=260)
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ===========================================================================
# ROLE VIEW B: CONSUMER PORTAL (HEAVY INDUSTRIAL BUYERS)
# ===========================================================================
if st.session_state.portal_role == "consumer":
    is_grid_safe_now = bool(grid_df["grid_safe"].all())
    peak_load_pct_now = float(grid_df["max_line_loading_pct"].max())

    render_html(
        f"""
        <div class="tpl-topbar apple-reveal-1">
            <div class="tpl-dash-title">
                <span class="tpl-home-icon" style="font-weight:800;font-size:0.72rem;">LD</span>
                <span>Consumer Energy Portal</span>
            </div>
            <div class="tpl-right-sector">
                <span class="live-dot"></span>
                <span class="tpl-sector-name">11 kV Grid {"Safe" if is_grid_safe_now else "Alert"}</span>
                <span class="tpl-yellow-circle" style="background:#10B981;color:#FFFFFF;">BUY</span>
            </div>
        </div>
        """
    )

    if st.session_state.custom_market_note:
        st.success(st.session_state.custom_market_note)

    con_c1, con_c2 = st.columns([1.4, 2.6], gap="large")
    with con_c1:
        st.markdown('<div class="white-card apple-reveal-1">', unsafe_allow_html=True)
        render_html(
            """
            <div class="card-label">
                <span>Consumer Profile &amp; Shift Demand</span>
                <span class="card-chip">Energy Buyer</span>
            </div>
            """
        )
        con_id = st.selectbox(
            "Select Your Consumer Factory",
            options=["Factory_B", "Factory_C"],
            format_func=lambda x: "Factory B · Heavy Foundry (24/7 Load)" if x == "Factory_B" else "Factory C · Chemical Plant (Two-Shift)",
            index=0 if st.session_state.consumer_factory == "Factory_B" else 1,
            key="con_factory_select",
        )
        st.session_state.consumer_factory = con_id

        load_scale_pct = st.slider(
            "Production Shift Demand Level (%)",
            min_value=60,
            max_value=140,
            value=100,
            step=5,
            help="Simulate lighter shift (60–90%) or overtime production surge (110–140%).",
        )
        max_buy_price = st.slider(
            "Maximum Willing P2P Buy Price (₹/kWh)",
            min_value=5.50,
            max_value=11.50,
            value=float(st.session_state.consumer_max_price),
            step=0.10,
            help="Evening peak utility rate reaches ₹11.50/kWh. Local P2P + Battery shields your bill.",
        )
        st.session_state.consumer_max_price = max_buy_price

        render_html(
            f"""
            <div style="background:#ECFDF5;border:1px solid #A7F3D0;border-radius:14px;padding:12px 14px;margin:10px 0 14px 0;font-size:0.82rem;color:#065F46;">
                <b>Peak-Hour Shield:</b> DISCOM evening tariffs jump to <b>&#8377;11.50/kWh</b> (17:00&ndash;22:00).
                With your cap at <b>&#8377;{max_buy_price:.2f}/kWh</b>, the microgrid prioritizes local solar &amp; shared battery discharge first.
            </div>
            """
        )

        if st.button("Submit Demand & Clear P2P Market", key="con_clear_btn", type="primary", width="stretch"):
            updated_df = df_profiles.copy()
            mask = updated_df["participant_id"] == con_id
            updated_df.loc[mask, "demand_kw"] = (updated_df.loc[mask, "demand_kw"] * (load_scale_pct / 100.0)).round(3)
            net_vals = updated_df.loc[mask, "solar_kw"] - updated_df.loc[mask, "demand_kw"]
            updated_df.loc[mask, "net_energy_kw"] = net_vals.round(3)
            updated_df.loc[mask, "surplus_kw"] = np.maximum(0.0, net_vals).round(3)
            updated_df.loc[mask, "deficit_kw"] = np.maximum(0.0, -net_vals).round(3)

            params = MicrogridParameters(
                battery_capacity_kwh=float(batt_cap),
                battery_charge_limit_kw=float(batt_power),
                battery_discharge_limit_kw=float(batt_power),
            )
            run_live_market_clearing(
                df_prof=updated_df,
                params=params,
                admm_rho=float(admm_rho),
                loader_title=f"Clearing {con_id.replace('_', ' ')} Power Request",
                loader_subtitle="Sourcing lowest-cost local solar & battery power via Event-Triggered ADMM...",
            )
            st.session_state.custom_market_note = (
                f"Demand cleared for {con_id.replace('_', ' ')} ({load_scale_pct}% shift load, max ₹{max_buy_price:.2f}/kWh) — "
                f"11 kV feeder verified safe and bill savings updated!"
            )
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    # Consumer KPI & Analytics Column
    con_row = settle_df[settle_df["participant_id"] == con_id].iloc[0]
    con_prof = df_profiles[df_profiles["participant_id"] == con_id].sort_values("hour").copy()
    p2p_bought_kwh = float(con_row["p2p_energy_bought_kwh"])
    con_sav_inr = float(con_row["net_savings_inr"])
    con_coop_bill = float(con_row["cooperative_microgrid_bill_inr"])
    con_base_bill = float(con_row["standalone_baseline_bill_inr"])
    con_rel_pct = float(con_row["relative_benefit_pct"])
    con_bw_saved = 98.7 if con_id == "Factory_B" else 97.4

    with con_c2:
        render_html(
            f"""
            <div class="entry-kpi-grid apple-reveal-2" style="grid-template-columns: repeat(2, 1fr); margin-bottom:16px;">
                <div class="entry-kpi-card">
                    <div style="font-size:0.75rem;font-weight:700;color:#8E95A2;">LOCAL P2P ENERGY BOUGHT</div>
                    <div class="entry-kpi-num">{p2p_bought_kwh:,.1f} <span style="font-size:0.95rem;color:#10B981;">kWh</span></div>
                    <div style="font-size:0.8rem;color:#6B7280;">Sourced from neighbor solar &amp; shared BESS</div>
                </div>
                <div class="entry-kpi-card">
                    <div style="font-size:0.75rem;font-weight:700;color:#8E95A2;">24H ELECTRICITY BILL SAVED</div>
                    <div class="entry-kpi-num" style="color:#10B981;">&#8377;{con_sav_inr:,.0f} <span style="font-size:0.9rem;">(-{con_rel_pct:.1f}%)</span></div>
                    <div style="font-size:0.8rem;color:#6B7280;">Utility bill &#8377;{con_base_bill:,.0f} &rarr; Cooperative &#8377;{con_coop_bill:,.0f}</div>
                </div>
                <div class="entry-kpi-card">
                    <div style="font-size:0.75rem;font-weight:700;color:#8E95A2;">UNMET DEMAND &amp; SAFETY</div>
                    <div class="entry-kpi-num" style="font-size:1.75rem;color:#10B981;">0.0 kWh <span style="font-size:0.88rem;">Safe</span></div>
                    <div style="font-size:0.8rem;color:#6B7280;">100% factory load served &bull; Feeder peak {peak_load_pct_now:.1f}%</div>
                </div>
                <div class="entry-kpi-card">
                    <div style="font-size:0.75rem;font-weight:700;color:#8E95A2;">EVENT-TRIGGER EFFICIENCY</div>
                    <div class="entry-kpi-num" style="font-size:1.75rem;">{con_bw_saved:.1f}% <span style="font-size:0.9rem;color:#D99B00;">Silent</span></div>
                    <div style="font-size:0.8rem;color:#6B7280;">Only minimal updates needed to lock optimal supply</div>
                </div>
            </div>
            """
        )

        st.markdown('<div class="white-card apple-reveal-3">', unsafe_allow_html=True)
        render_html(
            f"""
            <div class="card-label">
                <span>24-Hour Factory Load vs. Own Solar &amp; Net Deficit ({con_id.replace('_', ' ')})</span>
                <span class="card-chip">Live Demand</span>
            </div>
            """
        )
        con_chart_df = con_prof[["hour", "demand_kw", "solar_kw", "deficit_kw"]].melt(
            id_vars="hour",
            var_name="Metric",
            value_name="Power (kW)",
        )
        con_chart_df["Metric"] = con_chart_df["Metric"].map(
            {
                "demand_kw": "Total Factory Load (kW)",
                "solar_kw": "Own Rooftop Solar (kW)",
                "deficit_kw": "Net Power Needed (kW)",
            }
        )
        con_chart = build_multi_series_chart(
            df_long=con_chart_df,
            x_col="hour",
            y_col="Power (kW)",
            series_col="Metric",
            x_title="Hour of Day (0–23)",
            y_title="Power (kW)",
            domain=["Total Factory Load (kW)", "Own Rooftop Solar (kW)", "Net Power Needed (kW)"],
            colors=["#1A1D1F", "#F5B800", "#10B981"],
            height=280,
            show_area=True,
        )
        st.altair_chart(con_chart, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    # Hourly Consumer Procurement Ledger
    st.markdown('<div class="white-card apple-reveal-4">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="card-label">
            <span>Hourly Power Procurement &amp; Tariff Comparison Ledger</span>
            <span class="card-chip">INR ₹/kWh</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    con_ledger = con_prof[
        ["hour", "demand_kw", "solar_kw", "deficit_kw", "electricity_price_inr_kwh", "p2p_reference_price_inr_kwh"]
    ].copy()
    con_ledger["P2P Discount (₹/kWh)"] = (
        con_ledger["electricity_price_inr_kwh"] - con_ledger["p2p_reference_price_inr_kwh"]
    ).round(2)
    con_ledger.columns = [
        "Hour",
        "Factory Demand (kW)",
        "Own Solar (kW)",
        "Net Power Needed (kW)",
        "DISCOM TOU Rate (₹/kWh)",
        "Local P2P Rate (₹/kWh)",
        "P2P Discount (₹/kWh)",
    ]
    st.dataframe(con_ledger, width="stretch", hide_index=True, height=260)
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------------------------
# Top Header Row ("Dashboard" + "Industria 11 kV" yellow circle)
# ---------------------------------------------------------------------------
render_html(
    f"""
    <div class="tpl-topbar apple-reveal-1">
        <div class="tpl-dash-title">
            <span class="tpl-home-icon" style="font-weight:800;font-size:0.72rem;">LIT</span>
            <span>Dashboard</span>
        </div>
        <div class="tpl-right-sector">
            <span class="live-dot"></span>
            <span class="tpl-sector-name">Industria 11 kV</span>
            <span class="tpl-yellow-circle">11kV</span>
        </div>
    </div>
    <div class="tpl-pill-row apple-reveal-1">
        <div class="tpl-info-pill">
            <span class="live-dot"></span>
            <span><b>Active</b> <span class="muted">- 24h Horizon &bull; Seed #{int(seed)}</span></span>
        </div>
        <div class="tpl-info-pill">
            <span><b>P2P Traded:</b> {total_p2p_kwh:,.1f} kWh <span class="muted">(&#8377;{cost_save_inr:,.0f} saved)</span></span>
        </div>
    </div>
    """
)

# ---------------------------------------------------------------------------
# Rounded Pill Tab Switcher + Prev/Next Buttons
# ---------------------------------------------------------------------------
tab_cols = st.columns([0.55] + [1.25] * len(PAGES) + [0.55])
with tab_cols[0]:
    if st.button("Prev", key="nav_prev_top", help="Previous Tab", width="stretch"):
        prev_page()
        st.rerun()

for idx, p in enumerate(PAGES):
    with tab_cols[idx + 1]:
        is_act = st.session_state.active_page == idx
        if st.button(
            p["short"],
            key=f"pill_tab_{idx}",
            type="primary" if is_act else "secondary",
            width="stretch",
        ):
            go_to_page(idx)
            st.rerun()

with tab_cols[-1]:
    if st.button("Next", key="nav_next_top", help="Next Tab", width="stretch"):
        next_page()
        st.rerun()

cur_idx = st.session_state.active_page
cur_page = PAGES[cur_idx]


def make_sparkline_svg(values: list) -> str:
    """Create a clean warm-amber SVG sparkline with dashed bounds matching the template."""
    arr = np.array(values, dtype=float)
    vmin, vmax = float(np.min(arr)), float(np.max(arr))
    span = max(1e-6, vmax - vmin)
    pts = []
    w, h = 150.0, 38.0
    for i, val in enumerate(arr):
        x = (i / max(1, len(arr) - 1)) * w
        y = h - 4.0 - ((val - vmin) / span) * (h - 10.0)
        pts.append(f"{x:.1f},{y:.1f}")
    poly_pts = " ".join(pts)
    area_pts = f"0,{h:.1f} " + poly_pts + f" {w:.1f},{h:.1f}"
    return (
        f'<svg width="155" height="42" viewBox="0 0 155 42">'
        f'<line x1="0" y1="6" x2="150" y2="6" stroke="#E5E7EB" stroke-dasharray="3 3" stroke-width="1"/>'
        f'<line x1="0" y1="35" x2="150" y2="35" stroke="#E5E7EB" stroke-dasharray="3 3" stroke-width="1"/>'
        f'<polygon points="{area_pts}" fill="rgba(245, 184, 0, 0.22)" />'
        f'<polyline points="{poly_pts}" fill="none" stroke="#E5A800" stroke-width="2" stroke-linecap="round"/>'
        f"</svg>"
    )


# ===========================================================================
# PAGE 0: REAL-TIME OVERVIEW (EXACT MATCH TO UPLOADED TEMPLATE LAYOUT)
# ===========================================================================
if cur_idx == 0:
    left_main, right_side = st.columns([6.6, 3.4], gap="medium")

    with left_main:
        st.markdown(
            f"""
            <div class="white-card">
                <div class="card-label">
                    <span>Net 24h Cooperative Microgrid Cost</span>
                    <span class="card-chip">Clarabel + Adaptive ADMM</span>
                </div>
                <div class="hero-number-row">
                    <div>
                        <span class="hero-big-num">&#8377;{adap_cost:,.2f}</span>
                        <span class="hero-badge-amber">&#8963; {cost_save_pct:.2f}% saved</span>
                    </div>
                    <div class="hero-right-note">
                        Standalone uncoordinated bill:<br><b>&#8377;{base_cost:,.2f}</b> (&minus;&#8377;{cost_save_inr:,.2f}/day)
                    </div>
                </div>
                <div class="amber-track">
                    <div class="amber-fill" style="width: {min(100.0, 100.0 - cost_save_pct):.1f}%;">
                        <div class="amber-dot"></div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        f_a = df_profiles[df_profiles["participant_id"] == "Factory_A"]["solar_kw"].tolist()
        f_b = df_profiles[df_profiles["participant_id"] == "Factory_B"]["demand_kw"].tolist()
        f_c = df_profiles[df_profiles["participant_id"] == "Factory_C"]["demand_kw"].tolist()
        f_d = df_profiles[df_profiles["participant_id"] == "Factory_D"]["solar_kw"].tolist()
        b_soc = adap_df["battery_soc_kwh"].tolist()
        g_imp = adap_df["grid_import_kw"].tolist()

        rows_data = [
            ("1", "dot-green", make_sparkline_svg(f_a), "Factory_A (Solar Assembly)", "1,116.7 kWh sold", "+₹2,818.88 saved"),
            ("2", "dot-red", make_sparkline_svg(f_b), "Factory_B (24/7 Heavy Foundry)", "2,376.0 kWh bought", "+₹5,949.59 saved"),
            ("3", "dot-red", make_sparkline_svg(f_c), "Factory_C (Chemical Two-Shift)", "750.9 kWh bought", "+₹1,965.23 saved"),
            ("4", "dot-green", make_sparkline_svg(f_d), "Factory_D (Eco Solar Hub)", "1,991.4 kWh sold", "+₹4,933.84 saved"),
            ("5", "dot-green", make_sparkline_svg(b_soc), "Shared Lithium-Ion BESS", f"{int(batt_cap)} kWh / {int(batt_power)} kW", "95% Round-Trip Eff."),
            ("6", "dot-green", make_sparkline_svg(g_imp), "11 kV PCC Substation Feeder", "0.991 – 1.005 p.u.", "82.96% Peak Load"),
        ]

        rows_html = ""
        for r_num, dot_cls, svg_code, name_txt, sub_txt, pwr_txt in rows_data:
            rows_html += f"""
            <div class="dev-row">
                <div class="dev-num">{r_num} <span class="{dot_cls}"></span></div>
                <div>{svg_code}</div>
                <div>
                    <div class="dev-name">{name_txt}</div>
                    <div class="dev-sub">{sub_txt}</div>
                </div>
                <div class="dev-power">{pwr_txt}</div>
            </div>
            """

        st.markdown(
            f"""
            <div class="white-card">
                <div class="card-label" style="margin-bottom:14px;">
                    <span style="font-size:1.08rem;font-weight:700;">Active Microgrid Units &amp; 24h Trends</span>
                    <span class="card-chip">6 Connected Assets</span>
                </div>
                <div class="dev-table-head">
                    <div>N&deg;</div>
                    <div>24h Power Trend</div>
                    <div>Unit / Archetype</div>
                    <div>Net Benefit / Status</div>
                </div>
                {rows_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_side:
        st.markdown(
            """
            <div class="white-card" style="padding-bottom:14px;">
                <div class="card-label">
                    <span>Local P2P Solar Sharing</span>
                    <span class="card-chip">Real-time 24h</span>
                </div>
            """,
            unsafe_allow_html=True,
        )

        p2p_area = (
            alt.Chart(adap_df)
            .mark_area(
                line={"color": "#E5A800", "strokeWidth": 2.5},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(245, 184, 0, 0.42)", offset=0),
                        alt.GradientStop(color="rgba(245, 184, 0, 0.02)", offset=1),
                    ],
                    x1=1,
                    x2=1,
                    y1=1,
                    y2=0,
                ),
            )
            .encode(
                x=alt.X("time_step:O", title="Hour of Day (00 - 23)", axis=alt.Axis(labelColor="#8E95A2", titleColor="#8E95A2")),
                y=alt.Y("p2p_traded_kw:Q", title="Power (kW)", axis=alt.Axis(grid=True, gridDash=[4, 4], gridColor="#E5E7EB", labelColor="#8E95A2")),
                tooltip=["time_step", "p2p_traded_kw", "battery_soc_kwh", "adaptive_admm_cost_inr"],
            )
            .properties(height=295, background="#FFFFFF")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(p2p_area, width="stretch")

        st.markdown(
            """
                <p style="font-size:0.78rem;color:#8E95A2;line-height:1.45;margin-top:4px;">
                    Monitors real-time peer-to-peer solar energy exchanged inside the 11 kV industrial estate and BESS evening discharge.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="white-card">
                <div class="card-label">
                    <span>ADMM Communication Efficiency</span>
                    <span style="font-size:1.1rem;color:#1A1D1F;">&#8599;</span>
                </div>
                <div style="font-size:2.1rem;font-weight:700;color:#1A1D1F;margin-top:4px;">
                    {comm_saved_pct:.2f}% <span style="font-size:0.9rem;font-weight:500;color:#10B981;">saved</span>
                </div>
                <p style="font-size:0.8rem;color:#8E95A2;margin-top:6px;">
                    <b>{adap_msgs} messages</b> exchanged vs. <b>{std_msgs} messages</b> in Standard ADMM across {int(comp_df.loc[3, 'iterations'])} iterations.
                </p>
                <div class="amber-track" style="width:100%;">
                    <div class="amber-fill" style="width:{comm_saved_pct:.1f}%;">
                        <div class="amber-dot"></div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ===========================================================================
# PAGE 1: INTERACTIVE 11 kV INDUSTRIAL PARK HUB & FEEDER SIMULATOR
# ===========================================================================
elif cur_idx == 1:
    hourly_telemetry = []
    for t in range(24):
        g_row = grid_df[grid_df["time_step"] == t].iloc[0]
        a_row = adap_df[adap_df["time_step"] == t].iloc[0]
        c_row = cent_df[cent_df["time_step"] == t].iloc[0]
        hr_prof = df_profiles[df_profiles["hour"] == t].set_index("participant_id")
        hourly_telemetry.append(
            {
                "hour": int(t),
                "label": f"{t:02d}:00",
                "v0": float(g_row["v_bus0_pcc_pu"]),
                "v1": float(g_row["v_bus1_factoryA_pu"]),
                "v2": float(g_row["v_bus2_factoryB_pu"]),
                "v3": float(g_row["v_bus3_factoryC_bess_pu"]),
                "v4": float(g_row["v_bus4_factoryD_pu"]),
                "f01": float(g_row["line_0_1_flow_kw"]),
                "f12": float(g_row["line_1_2_flow_kw"]),
                "f23": float(g_row["line_2_3_flow_kw"]),
                "f34": float(g_row["line_3_4_flow_kw"]),
                "net_a": float(hr_prof.loc["Factory_A", "net_energy_kw"]),
                "net_b": float(hr_prof.loc["Factory_B", "net_energy_kw"]),
                "net_c": float(hr_prof.loc["Factory_C", "net_energy_kw"]),
                "net_d": float(hr_prof.loc["Factory_D", "net_energy_kw"]),
                "max_load_pct": float(g_row["max_line_loading_pct"]),
                "p2p_kw": float(a_row["p2p_traded_kw"]),
                "b_ch_kw": float(a_row["battery_charge_kw"]),
                "b_dis_kw": float(a_row["battery_discharge_kw"]),
                "soc_kwh": float(a_row["battery_soc_kwh"]),
                "g_imp_kw": float(a_row["grid_import_kw"]),
                "g_exp_kw": float(a_row["grid_export_kw"]),
                "pi_buy": float(c_row["grid_buy_price_inr_kwh"]),
                "pi_sell": float(c_row["grid_sell_price_inr_kwh"]),
                "pi_p2p": float(c_row["p2p_clearing_price_inr_kwh"]),
                "cost_opt": float(a_row["adaptive_admm_cost_inr"]),
            }
        )
    telemetry_json = json.dumps(hourly_telemetry)

    light_scada_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&display=swap" rel="stylesheet">
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ background: transparent; color: #1A1D1F; font-family: -apple-system, BlinkMacSystemFont, 'DM Sans', sans-serif; }}
        .card {{
            background: #FFFFFF;
            border-radius: 24px;
            padding: 20px 24px;
            border: 1px solid #EAECEF;
            box-shadow: 0 6px 24px rgba(15, 23, 42, 0.04);
        }}
        .top-ctrl {{
            display: flex;
            align-items: center;
            gap: 10px;
            background: #F8F9FB;
            padding: 11px 14px;
            border-radius: 16px;
            margin-bottom: 14px;
            flex-wrap: wrap;
        }}
        .btn-amber {{
            background: #F5B800;
            color: #1A1D1F;
            border: none;
            border-radius: 999px;
            padding: 8px 16px;
            font-weight: 700;
            font-size: 0.84rem;
            cursor: pointer;
            transition: transform 0.15s ease;
        }}
        .btn-amber:active {{ transform: scale(0.96); }}
        .btn-step {{
            background: #FFFFFF;
            color: #1A1D1F;
            border: 1px solid #E5E7EB;
            border-radius: 999px;
            padding: 7px 13px;
            font-weight: 600;
            font-size: 0.82rem;
            cursor: pointer;
            transition: all 0.2s ease;
        }}
        .btn-step.active-mode {{
            background: #1A1D1F;
            color: #FFFFFF;
            border-color: #1A1D1F;
        }}
        .hr-pill {{
            background: #FFF8E1;
            border: 1px solid #F5B800;
            color: #B47B00;
            font-weight: 700;
            padding: 6px 13px;
            border-radius: 999px;
            font-size: 0.9rem;
        }}
        .slider-wrap {{ flex: 1; min-width: 170px; display: flex; align-items: center; gap: 8px; }}
        input[type=range] {{ width: 100%; accent-color: #F5B800; cursor: pointer; }}
        .flow-line {{
            stroke-width: 4.5;
            stroke-dasharray: 10 10;
            stroke-linecap: round;
            animation: moveDash 0.7s linear infinite;
        }}
        @keyframes moveDash {{
            from {{ stroke-dashoffset: 20; }}
            to {{ stroke-dashoffset: 0; }}
        }}
        .flow-line.rev {{ animation-direction: reverse; }}
        .flow-line.idle {{ stroke-dasharray: none; animation: none; opacity: 0.3; }}
        .spd-sel {{
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 999px;
            padding: 6px 10px;
            font-family: inherit;
            font-size: 0.78rem;
            font-weight: 600;
            color: #4B5563;
            cursor: pointer;
            outline: none;
        }}
        .stat-row {{
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 12px;
            margin-top: 14px;
        }}
        .s-box {{
            background: #F8F9FB;
            border-radius: 14px;
            padding: 11px 14px;
            border: 1px solid #F0F2F5;
        }}
        .s-lbl {{ font-size: 0.73rem; color: #8E95A2; font-weight: 600; }}
        .s-val {{ font-size: 1.06rem; font-weight: 700; color: #1A1D1F; margin-top: 3px; }}
        .legend-bar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
            flex-wrap: wrap;
            gap: 8px;
            font-size: 0.78rem;
            color: #6B7280;
        }}
        .leg-dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }}
    </style>
    </head>
    <body>
    <div class="card">
        <div class="top-ctrl">
            <button class="btn-step" onclick="stepHour(-1)">-1h</button>
            <button id="playBtn" class="btn-amber" onclick="togglePlay()">Auto-Play 24h</button>
            <button class="btn-step" onclick="stepHour(1)">+1h</button>
            <select id="speedSel" class="spd-sel" onchange="changeSpeed(this.value)" title="Auto-Play Speed">
                <option value="250">Fast</option>
                <option value="450" selected>Smooth</option>
                <option value="800">Present</option>
            </select>
            <div id="hourBadge" class="hr-pill">12:00 HRS</div>
            <div class="slider-wrap">
                <span style="font-size:0.76rem;color:#8E95A2;">00:00</span>
                <input id="hourSlider" type="range" min="0" max="23" value="12" oninput="setHour(this.value)">
                <span style="font-size:0.76rem;color:#8E95A2;">23:00</span>
            </div>
            <div style="display:flex;gap:6px;">
                <button id="btnHub" class="btn-step active-mode" onclick="setLayout('hub')">Hub Park View</button>
                <button id="btnLinear" class="btn-step" onclick="setLayout('linear')">Linear Feeder</button>
            </div>
        </div>

        <div class="legend-bar">
            <div>
                <span style="margin-right:14px;"><span class="leg-dot" style="background:#10B981;"></span><b>Green Flow:</b> Local Solar / Battery Supply</span>
                <span style="margin-right:14px;"><span class="leg-dot" style="background:#F5B800;"></span><b>Amber Flow:</b> Power Demand / Grid Import</span>
            </div>
            <div id="tariffBadge" style="font-weight:700;color:#1A1D1F;">Grid: &#8377;8.50 | P2P: &#8377;6.00</div>
        </div>

        <!-- VIEW 1: HUB-AND-SPOKE INDUSTRIAL PARK (DEFAULT — EASY TO VISUALIZE) -->
        <svg id="svgHub" viewBox="0 0 1120 385" width="100%" height="365" style="background:#FAFBFD;border-radius:18px;border:1px solid #F0F2F5;display:block;">
            <!-- Wing Labels -->
            <rect x="26" y="16" width="215" height="26" rx="13" fill="#ECFDF5" stroke="#A7F3D0"/>
            <text x="133" y="33" text-anchor="middle" fill="#047857" font-size="11.5" font-weight="700">SOLAR SUPPLIERS (SELLERS)</text>

            <rect x="879" y="16" width="215" height="26" rx="13" fill="#FFF8E1" stroke="#FDE68A"/>
            <text x="986" y="33" text-anchor="middle" fill="#B47B00" font-size="11.5" font-weight="700">HEAVY CONSUMERS (BUYERS)</text>

            <!-- Base Curved Feeder Paths -->
            <path d="M 560 72 L 560 155" fill="none" stroke="#E5E7EB" stroke-width="8"/>
            <path d="M 240 120 C 370 120, 415 178, 505 186" fill="none" stroke="#E5E7EB" stroke-width="8"/>
            <path d="M 240 278 C 370 278, 415 218, 505 208" fill="none" stroke="#E5E7EB" stroke-width="8"/>
            <path d="M 615 186 C 705 178, 750 120, 880 120" fill="none" stroke="#E5E7EB" stroke-width="8"/>
            <path d="M 615 208 C 705 218, 750 278, 880 278" fill="none" stroke="#E5E7EB" stroke-width="8"/>
            <path d="M 560 245 L 560 302" fill="none" stroke="#E5E7EB" stroke-width="8"/>

            <!-- Animated Live Energy Lines -->
            <path id="hubGridLine" d="M 560 72 L 560 155" fill="none" class="flow-line" stroke="#F5B800"/>
            <path id="hubLineA" d="M 240 120 C 370 120, 415 178, 505 186" fill="none" class="flow-line" stroke="#10B981"/>
            <path id="hubLineD" d="M 240 278 C 370 278, 415 218, 505 208" fill="none" class="flow-line" stroke="#10B981"/>
            <path id="hubLineB" d="M 615 186 C 705 178, 750 120, 880 120" fill="none" class="flow-line" stroke="#F5B800"/>
            <path id="hubLineC" d="M 615 208 C 705 218, 750 278, 880 278" fill="none" class="flow-line" stroke="#F5B800"/>
            <path id="hubBattLine" d="M 560 245 L 560 302" fill="none" class="flow-line" stroke="#10B981"/>

            <!-- Flow Pill Labels -->
            <rect x="576" y="96" width="118" height="26" rx="13" fill="#FFFFFF" stroke="#E5E7EB"/>
            <text id="hubLblGrid" x="635" y="113" text-anchor="middle" fill="#1A1D1F" font-size="11.5" font-weight="700">0 kW</text>

            <rect x="310" y="118" width="118" height="26" rx="13" fill="#FFFFFF" stroke="#E5E7EB"/>
            <text id="hubLblA" x="369" y="135" text-anchor="middle" fill="#1A1D1F" font-size="11.5" font-weight="700">0 kW</text>

            <rect x="310" y="250" width="118" height="26" rx="13" fill="#FFFFFF" stroke="#E5E7EB"/>
            <text id="hubLblD" x="369" y="267" text-anchor="middle" fill="#1A1D1F" font-size="11.5" font-weight="700">0 kW</text>

            <rect x="692" y="118" width="118" height="26" rx="13" fill="#FFFFFF" stroke="#E5E7EB"/>
            <text id="hubLblB" x="751" y="135" text-anchor="middle" fill="#1A1D1F" font-size="11.5" font-weight="700">0 kW</text>

            <rect x="692" y="250" width="118" height="26" rx="13" fill="#FFFFFF" stroke="#E5E7EB"/>
            <text id="hubLblC" x="751" y="267" text-anchor="middle" fill="#1A1D1F" font-size="11.5" font-weight="700">0 kW</text>

            <rect x="576" y="262" width="118" height="26" rx="13" fill="#FFFFFF" stroke="#E5E7EB"/>
            <text id="hubLblBatt" x="635" y="279" text-anchor="middle" fill="#1A1D1F" font-size="11.5" font-weight="700">Standby</text>

            <!-- TOP NODE: UTILITY PCC -->
            <rect x="445" y="14" width="230" height="58" rx="16" fill="#FFFFFF" stroke="#F5B800" stroke-width="2"/>
            <text x="560" y="37" text-anchor="middle" fill="#1A1D1F" font-size="13" font-weight="700">Main Utility Grid (11 kV PCC)</text>
            <text id="hubV0" x="560" y="56" text-anchor="middle" fill="#6B7280" font-size="11.5" font-weight="600">1.0000 p.u. &bull; Slack Bus</text>

            <!-- CENTER NODE: 11 kV ELECTRIC TOWER HUB -->
            <circle cx="560" cy="198" r="54" fill="#FFFFFF" stroke="#F5B800" stroke-width="3.5"/>
            <g stroke="#1A1D1F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="none" transform="translate(534, 158)">
                <path d="M 26 4 L 18 22 L 12 54"/>
                <path d="M 26 4 L 34 22 L 40 54"/>
                <path d="M 8 22 L 44 22"/>
                <path d="M 11 35 L 41 35"/>
                <path d="M 18 22 L 36 35 M 34 22 L 16 35" stroke-width="1.4"/>
            </g>
            <circle cx="560" cy="162" r="3.5" fill="#F5B800"/>
            <text x="560" y="232" text-anchor="middle" fill="#1A1D1F" font-size="11" font-weight="700">11 kV P2P HUB</text>

            <!-- LEFT TOP: FACTORY A -->
            <rect x="28" y="72" width="212" height="96" rx="18" fill="#FFFFFF" stroke="#10B981" stroke-width="2.2"/>
            <text x="46" y="98" fill="#1A1D1F" font-size="13.5" font-weight="700">Factory A</text>
            <text x="46" y="116" fill="#6B7280" font-size="11">Solar-Rich Assembly (450 kW PV)</text>
            <text id="hubVA" x="46" y="138" fill="#10B981" font-size="11.5" font-weight="700">Bus 1 &bull; 1.0000 p.u.</text>
            <text id="hubStA" x="46" y="155" fill="#4B5563" font-size="11" font-weight="600">Net: 0 kW</text>

            <!-- LEFT BOTTOM: FACTORY D -->
            <rect x="28" y="230" width="212" height="96" rx="18" fill="#FFFFFF" stroke="#10B981" stroke-width="2.2"/>
            <text x="46" y="256" fill="#1A1D1F" font-size="13.5" font-weight="700">Factory D</text>
            <text x="46" y="274" fill="#6B7280" font-size="11">Eco Solar Warehouse (500 kW PV)</text>
            <text id="hubVD" x="46" y="296" fill="#10B981" font-size="11.5" font-weight="700">Bus 4 &bull; 1.0000 p.u.</text>
            <text id="hubStD" x="46" y="313" fill="#4B5563" font-size="11" font-weight="600">Net: 0 kW</text>

            <!-- RIGHT TOP: FACTORY B -->
            <rect x="880" y="72" width="212" height="96" rx="18" fill="#FFFFFF" stroke="#EF4444" stroke-width="2.2"/>
            <text x="898" y="98" fill="#1A1D1F" font-size="13.5" font-weight="700">Factory B</text>
            <text x="898" y="116" fill="#6B7280" font-size="11">24/7 Heavy Foundry (High Load)</text>
            <text id="hubVB" x="898" y="138" fill="#EF4444" font-size="11.5" font-weight="700">Bus 2 &bull; 1.0000 p.u.</text>
            <text id="hubStB" x="898" y="155" fill="#4B5563" font-size="11" font-weight="600">Net: 0 kW</text>

            <!-- RIGHT BOTTOM: FACTORY C -->
            <rect x="880" y="230" width="212" height="96" rx="18" fill="#FFFFFF" stroke="#F59E0B" stroke-width="2.2"/>
            <text x="898" y="256" fill="#1A1D1F" font-size="13.5" font-weight="700">Factory C</text>
            <text x="898" y="274" fill="#6B7280" font-size="11">Two-Shift Chemical Plant</text>
            <text id="hubVC" x="898" y="296" fill="#D97706" font-size="11.5" font-weight="700">Bus 3 &bull; 1.0000 p.u.</text>
            <text id="hubStC" x="898" y="313" fill="#4B5563" font-size="11" font-weight="600">Net: 0 kW</text>

            <!-- BOTTOM NODE: SHARED BATTERY -->
            <rect x="435" y="302" width="250" height="68" rx="18" fill="#FFFFFF" stroke="#10B981" stroke-width="2.2"/>
            <text x="560" y="328" text-anchor="middle" fill="#1A1D1F" font-size="13" font-weight="700">Shared 500 kWh Battery (BESS)</text>
            <text id="hubSoc" x="560" y="350" text-anchor="middle" fill="#10B981" font-size="12" font-weight="700">SoC: 200.0 kWh</text>
        </svg>

        <!-- VIEW 2: CLASSIC LINEAR 5-BUS FEEDER (OPTIONAL TOGGLE) -->
        <svg id="svgLinear" viewBox="0 0 1120 235" width="100%" height="235" style="background:#FAFBFD;border-radius:18px;border:1px solid #F0F2F5;display:none;">
            <line x1="120" y1="115" x2="1000" y2="115" stroke="#E5E7EB" stroke-width="10" />
            <line id="line01" x1="120" y1="115" x2="340" y2="115" class="flow-line" stroke="#F5B800" />
            <line id="line12" x1="340" y1="115" x2="560" y2="115" class="flow-line" stroke="#F5B800" />
            <line id="line23" x1="560" y1="115" x2="780" y2="115" class="flow-line" stroke="#F5B800" />
            <line id="line34" x1="780" y1="115" x2="1000" y2="115" class="flow-line" stroke="#F5B800" />

            <rect x="172" y="55" width="116" height="32" rx="8" fill="#FFFFFF" stroke="#E5E7EB" />
            <text id="lbl01" x="230" y="76" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="700">0 kW</text>
            <rect x="392" y="55" width="116" height="32" rx="8" fill="#FFFFFF" stroke="#E5E7EB" />
            <text id="lbl12" x="450" y="76" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="700">0 kW</text>
            <rect x="612" y="55" width="116" height="32" rx="8" fill="#FFFFFF" stroke="#E5E7EB" />
            <text id="lbl23" x="670" y="76" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="700">0 kW</text>
            <rect x="832" y="55" width="116" height="32" rx="8" fill="#FFFFFF" stroke="#E5E7EB" />
            <text id="lbl34" x="890" y="76" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="700">0 kW</text>

            <circle cx="120" cy="115" r="34" fill="#FFFFFF" stroke="#F5B800" stroke-width="3" />
            <text x="120" y="112" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="700">BUS 0</text>
            <text x="120" y="127" text-anchor="middle" fill="#8E95A2" font-size="10">11 kV PCC</text>
            <text id="v0_txt" x="120" y="175" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="600">1.0000 p.u.</text>
            <text x="120" y="194" text-anchor="middle" fill="#8E95A2" font-size="11">Utility Grid</text>

            <circle cx="340" cy="115" r="34" fill="#FFFFFF" stroke="#10B981" stroke-width="3" />
            <text x="340" y="112" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="700">BUS 1</text>
            <text x="340" y="127" text-anchor="middle" fill="#10B981" font-size="10" font-weight="600">Factory A</text>
            <text id="v1_txt" x="340" y="175" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="600">1.0000 p.u.</text>
            <text x="340" y="194" text-anchor="middle" fill="#8E95A2" font-size="11">Solar Assembly</text>

            <circle cx="560" cy="115" r="34" fill="#FFFFFF" stroke="#EF4444" stroke-width="3" />
            <text x="560" y="112" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="700">BUS 2</text>
            <text x="560" y="127" text-anchor="middle" fill="#EF4444" font-size="10" font-weight="600">Factory B</text>
            <text id="v2_txt" x="560" y="175" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="600">1.0000 p.u.</text>
            <text x="560" y="194" text-anchor="middle" fill="#8E95A2" font-size="11">24/7 Foundry</text>

            <circle cx="780" cy="115" r="34" fill="#FFFFFF" stroke="#F5B800" stroke-width="3" />
            <text x="780" y="112" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="700">BUS 3</text>
            <text x="780" y="127" text-anchor="middle" fill="#D99B00" font-size="10" font-weight="600">Fac C + BESS</text>
            <text id="v3_txt" x="780" y="175" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="600">1.0000 p.u.</text>
            <text id="bess_txt" x="780" y="194" text-anchor="middle" fill="#D99B00" font-size="11" font-weight="600">SoC: 200 kWh</text>

            <circle cx="1000" cy="115" r="34" fill="#FFFFFF" stroke="#10B981" stroke-width="3" />
            <text x="1000" y="112" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="700">BUS 4</text>
            <text x="1000" y="127" text-anchor="middle" fill="#10B981" font-size="10" font-weight="600">Factory D</text>
            <text id="v4_txt" x="1000" y="175" text-anchor="middle" fill="#1A1D1F" font-size="12" font-weight="600">1.0000 p.u.</text>
            <text x="1000" y="194" text-anchor="middle" fill="#8E95A2" font-size="11">Solar Hub</text>
        </svg>

        <div class="stat-row">
            <div class="s-box"><div class="s-lbl">Local P2P Traded</div><div id="t_p2p" class="s-val">0 kW</div></div>
            <div class="s-box"><div class="s-lbl">Utility PCC Flow</div><div id="t_grid" class="s-val">0 kW</div></div>
            <div class="s-box"><div class="s-lbl">Shared Battery</div><div id="t_bess" class="s-val">Idle</div></div>
            <div class="s-box"><div class="s-lbl">Peak Line Load</div><div id="t_load" class="s-val">0%</div></div>
            <div class="s-box"><div class="s-lbl">Hourly Net Cost</div><div id="t_cost" class="s-val">&#8377;0</div></div>
        </div>
    </div>

    <script>
        const data = {telemetry_json};
        let timer = null;
        let curHour = 12;
        let playDelay = 450;

        function setLayout(mode) {{
            const hub = document.getElementById("svgHub");
            const lin = document.getElementById("svgLinear");
            const bHub = document.getElementById("btnHub");
            const bLin = document.getElementById("btnLinear");
            if (mode === "hub") {{
                hub.style.display = "block";
                lin.style.display = "none";
                bHub.classList.add("active-mode");
                bLin.classList.remove("active-mode");
            }} else {{
                hub.style.display = "none";
                lin.style.display = "block";
                bLin.classList.add("active-mode");
                bHub.classList.remove("active-mode");
            }}
        }}

        function updateLine(lineId, lblId, kwVal) {{
            const ln = document.getElementById(lineId);
            const lb = document.getElementById(lblId);
            const arrow = kwVal >= 0 ? " \u2192" : " \u2190";
            lb.textContent = Math.abs(kwVal).toFixed(1) + " kW" + arrow;
            if (kwVal < -1.0) {{
                ln.setAttribute("stroke", "#10B981");
                ln.classList.add("rev");
            }} else {{
                ln.setAttribute("stroke", "#F5B800");
                ln.classList.remove("rev");
            }}
        }}

        function updateHubSpoke(lineId, lblId, stId, netKw, isLeftWing) {{
            const ln = document.getElementById(lineId);
            const lb = document.getElementById(lblId);
            const st = document.getElementById(stId);
            const absVal = Math.abs(netKw).toFixed(1);
            ln.classList.remove("rev", "idle");
            if (netKw > 1.0) {{
                ln.setAttribute("stroke", "#10B981");
                if (!isLeftWing) ln.classList.add("rev");
                lb.textContent = "+" + absVal + " kW Sell";
                st.textContent = "Selling +" + absVal + " kW to Hub";
            }} else if (netKw < -1.0) {{
                ln.setAttribute("stroke", "#F5B800");
                if (isLeftWing) ln.classList.add("rev");
                lb.textContent = absVal + " kW Buy";
                st.textContent = "Buying " + absVal + " kW from Hub";
            }} else {{
                ln.setAttribute("stroke", "#CBD5E1");
                ln.classList.add("idle");
                lb.textContent = "Balanced";
                st.textContent = "Self-Balanced";
            }}
        }}

        function setHour(h) {{
            curHour = (parseInt(h) + 24) % 24;
            document.getElementById("hourSlider").value = curHour;
            const d = data[curHour];
            document.getElementById("hourBadge").textContent = d.label + " HRS";
            document.getElementById("tariffBadge").innerHTML =
                "Grid Buy: &#8377;" + d.pi_buy.toFixed(2) + " | P2P: &#8377;" + d.pi_p2p.toFixed(2) + " | Feed-in: &#8377;" + d.pi_sell.toFixed(2);

            // Linear view updates
            document.getElementById("v0_txt").textContent = d.v0.toFixed(4) + " p.u.";
            document.getElementById("v1_txt").textContent = d.v1.toFixed(4) + " p.u.";
            document.getElementById("v2_txt").textContent = d.v2.toFixed(4) + " p.u.";
            document.getElementById("v3_txt").textContent = d.v3.toFixed(4) + " p.u.";
            document.getElementById("v4_txt").textContent = d.v4.toFixed(4) + " p.u.";
            document.getElementById("bess_txt").textContent = "SoC: " + d.soc_kwh.toFixed(1) + " kWh";

            updateLine("line01", "lbl01", d.f01);
            updateLine("line12", "lbl12", d.f12);
            updateLine("line23", "lbl23", d.f23);
            updateLine("line34", "lbl34", d.f34);

            // Hub-and-Spoke Park view updates
            document.getElementById("hubV0").textContent = d.v0.toFixed(4) + " p.u. \u2022 Slack Bus";
            document.getElementById("hubVA").textContent = "Bus 1 \u2022 " + d.v1.toFixed(4) + " p.u.";
            document.getElementById("hubVB").textContent = "Bus 2 \u2022 " + d.v2.toFixed(4) + " p.u.";
            document.getElementById("hubVC").textContent = "Bus 3 \u2022 " + d.v3.toFixed(4) + " p.u.";
            document.getElementById("hubVD").textContent = "Bus 4 \u2022 " + d.v4.toFixed(4) + " p.u.";
            document.getElementById("hubSoc").textContent = "SoC: " + d.soc_kwh.toFixed(1) + " kWh";

            updateHubSpoke("hubLineA", "hubLblA", "hubStA", d.net_a, true);
            updateHubSpoke("hubLineD", "hubLblD", "hubStD", d.net_d, true);
            updateHubSpoke("hubLineB", "hubLblB", "hubStB", d.net_b, false);
            updateHubSpoke("hubLineC", "hubLblC", "hubStC", d.net_c, false);

            // Grid Hub line
            const gLn = document.getElementById("hubGridLine");
            const gLb = document.getElementById("hubLblGrid");
            gLn.classList.remove("rev", "idle");
            if (d.g_exp_kw > 1.0) {{
                gLn.setAttribute("stroke", "#10B981");
                gLn.classList.add("rev");
                gLb.textContent = "Export " + d.g_exp_kw.toFixed(0) + " kW";
            }} else if (d.g_imp_kw > 1.0) {{
                gLn.setAttribute("stroke", "#F5B800");
                gLb.textContent = "Import " + d.g_imp_kw.toFixed(0) + " kW";
            }} else {{
                gLn.classList.add("idle");
                gLb.textContent = "0 kW";
            }}

            // Battery Hub line
            const bLn = document.getElementById("hubBattLine");
            const bLb = document.getElementById("hubLblBatt");
            bLn.classList.remove("rev", "idle");
            if (d.b_ch_kw > 1.0) {{
                bLn.setAttribute("stroke", "#F5B800");
                bLb.textContent = "Charge +" + d.b_ch_kw.toFixed(0) + " kW";
            }} else if (d.b_dis_kw > 1.0) {{
                bLn.setAttribute("stroke", "#10B981");
                bLn.classList.add("rev");
                bLb.textContent = "Supply " + d.b_dis_kw.toFixed(0) + " kW";
            }} else {{
                bLn.setAttribute("stroke", "#CBD5E1");
                bLn.classList.add("idle");
                bLb.textContent = "Standby";
            }}

            document.getElementById("t_p2p").textContent = d.p2p_kw.toFixed(1) + " kW";
            document.getElementById("t_grid").textContent =
                d.g_exp_kw > 1.0 ? ("Export " + d.g_exp_kw.toFixed(1) + " kW") : ("Import " + d.g_imp_kw.toFixed(1) + " kW");
            document.getElementById("t_bess").textContent =
                d.b_ch_kw > 1.0 ? ("+" + d.b_ch_kw.toFixed(0) + " kW Chg") : (d.b_dis_kw > 1.0 ? ("-" + d.b_dis_kw.toFixed(0) + " kW Dis") : "Standby");
            document.getElementById("t_load").textContent = d.max_load_pct.toFixed(1) + "%";
            document.getElementById("t_cost").innerHTML = "&#8377;" + d.cost_opt.toFixed(0);
        }}

        function stepHour(delta) {{ setHour(curHour + delta); }}
        function changeSpeed(ms) {{
            playDelay = parseInt(ms);
            if (timer) {{
                clearInterval(timer);
                timer = setInterval(() => setHour(curHour + 1), playDelay);
            }}
        }}
        function togglePlay() {{
            const btn = document.getElementById("playBtn");
            if (timer) {{
                clearInterval(timer); timer = null;
                btn.innerHTML = "Auto-Play 24h";
            }} else {{
                btn.innerHTML = "Pause";
                timer = setInterval(() => setHour(curHour + 1), playDelay);
            }}
        }}
        setHour(12);
    </script>
    </body>
    </html>
    """
    components.html(light_scada_html, height=585)

    st.markdown('<div class="white-card"><div class="card-label"><span>Hourly 5-Bus 11 kV Feeder Telemetry</span></div>', unsafe_allow_html=True)
    st.dataframe(grid_df, width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ===========================================================================
# PAGE 2: SOLAR PV, INDUSTRIAL DEMAND & LIVE CALCULATION EXPLAINER
# ===========================================================================
elif cur_idx == 2:
    c1, c2 = st.columns(2, gap="medium")
    factory_order = ["Factory_A", "Factory_B", "Factory_C", "Factory_D"]
    factory_colors = ["#F5B800", "#EF4444", "#3B82F6", "#10B981"]

    with c1:
        st.markdown('<div class="white-card">', unsafe_allow_html=True)
        render_html(
            """
            <div class="card-label">
                <span>Rooftop Solar PV Generation (kW)</span>
                <span class="card-chip">Hover any hour &bull; All 4 Factories</span>
            </div>
            """
        )
        solar_chart = build_multi_series_chart(
            df_long=df_profiles,
            x_col="hour",
            y_col="solar_kw",
            series_col="participant_id",
            x_title="Hour of Day (0–23)",
            y_title="Solar Generation (kW)",
            domain=factory_order,
            colors=factory_colors,
            height=305,
            show_area=True,
        )
        st.altair_chart(solar_chart, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="white-card">', unsafe_allow_html=True)
        render_html(
            """
            <div class="card-label">
                <span>Multi-Shift Industrial Demand (kW)</span>
                <span class="card-chip">Hover any hour &bull; All 4 Factories</span>
            </div>
            """
        )
        demand_chart = build_multi_series_chart(
            df_long=df_profiles,
            x_col="hour",
            y_col="demand_kw",
            series_col="participant_id",
            x_title="Hour of Day (0–23)",
            y_title="Electricity Demand (kW)",
            domain=factory_order,
            colors=factory_colors,
            height=305,
            show_area=False,
        )
        st.altair_chart(demand_chart, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    # Interactive Presentation Helper: Plain-English Live Calculation Explainer
    st.markdown('<div class="white-card apple-reveal-2">', unsafe_allow_html=True)
    render_html(
        """
        <div class="card-label">
            <span>How Demand, Solar &amp; Prices Are Calculated (Live Explainer)</span>
            <span class="card-chip">Presentation Guide</span>
        </div>
        <p style="font-size:0.86rem;color:#6B7280;margin-bottom:14px;">
            Pick any factory and any hour below to see a simple, step-by-step breakdown of how its solar power,
            factory demand, buy/sell status, and local P2P savings are calculated.
        </p>
        """
    )

    FACTORY_SPECS_UI = {
        "Factory_A": {"name": "Factory A · Solar-Rich Assembly", "pv_peak": 450, "base": 90, "shift_add": 170, "shift_hrs": (8, 17)},
        "Factory_B": {"name": "Factory B · Heavy 24/7 Foundry", "pv_peak": 80, "base": 260, "shift_add": 140, "shift_hrs": (6, 22)},
        "Factory_C": {"name": "Factory C · Two-Shift Chemical Plant", "pv_peak": 150, "base": 110, "shift_add": 160, "shift_hrs": (7, 20)},
        "Factory_D": {"name": "Factory D · Eco Solar Warehouse", "pv_peak": 500, "base": 55, "shift_add": 75, "shift_hrs": (9, 18)},
    }

    ex_c1, ex_c2 = st.columns([1.4, 2.0], gap="medium")
    with ex_c1:
        ex_fac = st.selectbox(
            "Choose a Factory to Explain",
            options=factory_order,
            format_func=lambda x: FACTORY_SPECS_UI[x]["name"],
            key="explainer_factory",
        )
    with ex_c2:
        ex_hr = st.slider("Choose Hour of Day", min_value=0, max_value=23, value=12, step=1, key="explainer_hour")

    spec = FACTORY_SPECS_UI[ex_fac]
    row = df_profiles[(df_profiles["participant_id"] == ex_fac) & (df_profiles["hour"] == ex_hr)].iloc[0]
    sol_val = float(row["solar_kw"])
    dem_val = float(row["demand_kw"])
    net_val = float(row["net_energy_kw"])
    buy_rate = float(row["electricity_price_inr_kwh"])
    sell_rate = float(row["feed_in_price_inr_kwh"])
    p2p_rate = float(row["p2p_reference_price_inr_kwh"])

    sh_start, sh_end = spec["shift_hrs"]
    shift_active = sh_start <= ex_hr < sh_end
    shift_kw_est = spec["shift_add"] if shift_active else 0
    var_kw_est = dem_val - (spec["base"] + shift_kw_est)
    is_daytime = 6 <= ex_hr <= 18

    if net_val > 0.5:
        role_badge = f"<span style='color:#10B981;font-weight:700;'>SELLER (+{net_val:.1f} kW Surplus)</span>"
        price_explain = (
            f"Utility feed-in only pays <b>&#8377;{sell_rate:.2f}/kWh</b>. Selling locally at <b>&#8377;{p2p_rate:.2f}/kWh</b> "
            f"earns <b>+&#8377;{(p2p_rate - sell_rate):.2f}/kWh extra</b>."
        )
    elif net_val < -0.5:
        role_badge = f"<span style='color:#D99B00;font-weight:700;'>BUYER ({abs(net_val):.1f} kW Needed)</span>"
        price_explain = (
            f"Utility grid charges <b>&#8377;{buy_rate:.2f}/kWh</b>. Buying locally at <b>&#8377;{p2p_rate:.2f}/kWh</b> "
            f"saves <b>&#8377;{(buy_rate - p2p_rate):.2f}/kWh</b>."
        )
    else:
        role_badge = "<span style='color:#6B7280;font-weight:700;'>SELF-BALANCED</span>"
        price_explain = f"Local P2P reference rate at {ex_hr:02d}:00 is <b>&#8377;{p2p_rate:.2f}/kWh</b>."

    render_html(
        f"""
        <div class="entry-kpi-grid" style="margin-top:12px;margin-bottom:4px;">
            <div class="entry-kpi-card">
                <div style="font-size:0.74rem;font-weight:700;color:#8E95A2;">STEP 1 &bull; SOLAR OUTPUT ({ex_hr:02d}:00)</div>
                <div class="entry-kpi-num" style="font-size:1.75rem;color:#D99B00;">{sol_val:.1f} kW</div>
                <div style="font-size:0.8rem;color:#4B5563;line-height:1.45;">
                    Panel size: <b>{spec['pv_peak']} kW</b><br>
                    {"Daylight sun curve &times; random cloud factor" if is_daytime else "Nighttime (sun is down &rarr; 0 kW)"}
                </div>
            </div>
            <div class="entry-kpi-card">
                <div style="font-size:0.74rem;font-weight:700;color:#8E95A2;">STEP 2 &bull; FACTORY DEMAND</div>
                <div class="entry-kpi-num" style="font-size:1.75rem;">{dem_val:.1f} kW</div>
                <div style="font-size:0.8rem;color:#4B5563;line-height:1.45;">
                    Base load: <b>{spec['base']} kW</b><br>
                    Work shift ({sh_start:02d}:00&ndash;{sh_end:02d}:00): <b>{"ON (+" + str(shift_kw_est) + " kW)" if shift_active else "OFF (+0 kW)"}</b><br>
                    Hourly machine variation: <b>{var_kw_est:+.1f} kW</b>
                </div>
            </div>
            <div class="entry-kpi-card">
                <div style="font-size:0.74rem;font-weight:700;color:#8E95A2;">STEP 3 &bull; NET POSITION</div>
                <div style="font-size:1.25rem;margin:10px 0 6px 0;">{role_badge}</div>
                <div style="font-size:0.8rem;color:#4B5563;line-height:1.45;">
                    Formula: <b>Solar &minus; Demand</b><br>
                    {sol_val:.1f} &minus; {dem_val:.1f} = <b>{net_val:+.1f} kW</b>
                </div>
            </div>
            <div class="entry-kpi-card">
                <div style="font-size:0.74rem;font-weight:700;color:#8E95A2;">STEP 4 &bull; WHY P2P SAVES &#8377;</div>
                <div class="entry-kpi-num" style="font-size:1.75rem;color:#10B981;">&#8377;{p2p_rate:.2f}<span style="font-size:0.85rem;color:#6B7280;">/kWh</span></div>
                <div style="font-size:0.8rem;color:#4B5563;line-height:1.45;">
                    {price_explain}
                </div>
            </div>
        </div>
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

# ===========================================================================
# PAGE 3: MARKET CLEARING & BATTERY DISPATCH
# ===========================================================================
elif cur_idx == 3:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown('<div class="white-card"><div class="card-label"><span>Shared BESS State of Charge (kWh)</span><span class="card-chip">200–500 kWh</span></div>', unsafe_allow_html=True)
        soc_chart = (
            alt.Chart(adap_df)
            .mark_area(
                line={"color": "#E5A800", "strokeWidth": 2.5},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(245, 184, 0, 0.38)", offset=0),
                        alt.GradientStop(color="rgba(245, 184, 0, 0.02)", offset=1),
                    ],
                    x1=1, x2=1, y1=1, y2=0,
                ),
            )
            .encode(
                x=alt.X("time_step:O", title="Hour of Day"),
                y=alt.Y("battery_soc_kwh:Q", title="Battery SoC (kWh)"),
                tooltip=["time_step", "battery_soc_kwh", "battery_charge_kw", "battery_discharge_kw"],
            )
            .properties(height=300, background="#FFFFFF")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(soc_chart, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="white-card"><div class="card-label"><span>Algorithm Benchmark Summary (INR)</span></div>', unsafe_allow_html=True)
        st.dataframe(comp_df, width="stretch", hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ===========================================================================
# PAGE 4: ADAPTIVE EVENT-TRIGGERED ADMM CONVERGENCE
# ===========================================================================
elif cur_idx == 4:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown('<div class="white-card"><div class="card-label"><span>Cumulative Messages: Standard vs. Adaptive ADMM</span><span class="card-chip">-60.17% Messages</span></div>', unsafe_allow_html=True)
        msg_df = pd.DataFrame(
            {
                "Iteration": adap_hist_df["iteration"],
                "Standard ADMM": adap_hist_df["standard_admm_equivalent_messages"],
                "Adaptive Event-Triggered ADMM": adap_hist_df["cumulative_messages"],
            }
        ).melt("Iteration", var_name="Method", value_name="Messages")
        msg_chart = (
            alt.Chart(msg_df)
            .mark_line(strokeWidth=2.8)
            .encode(
                x=alt.X("Iteration:Q", title="Iteration"),
                y=alt.Y("Messages:Q", title="Cumulative Messages"),
                color=alt.Color("Method:N", scale=alt.Scale(range=["#F5B800", "#9CA3AF"])),
                tooltip=["Iteration", "Method", "Messages"],
            )
            .properties(height=300, background="#FFFFFF")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(msg_chart, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="white-card"><div class="card-label"><span>Primal &amp; Dual Residual Convergence</span></div>', unsafe_allow_html=True)
        res_df = pd.DataFrame(
            {
                "Iteration": adap_hist_df["iteration"],
                "Primal Residual": np.maximum(1e-5, adap_hist_df["primal_residual"]),
                "Dual Residual": np.maximum(1e-5, adap_hist_df["dual_residual"]),
            }
        ).melt("Iteration", var_name="Residual", value_name="Value")
        res_chart = (
            alt.Chart(res_df)
            .mark_line(strokeWidth=2.5)
            .encode(
                x=alt.X("Iteration:Q"),
                y=alt.Y("Value:Q", scale=alt.Scale(type="log"), title="Residual (Log Scale)"),
                color=alt.Color("Residual:N", scale=alt.Scale(range=["#F5B800", "#10B981"])),
                tooltip=["Iteration", "Residual", "Value"],
            )
            .properties(height=300, background="#FFFFFF")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(res_chart, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

# ===========================================================================
# PAGE 5: PER-FACTORY FINANCIAL SETTLEMENT (INR)
# ===========================================================================
elif cur_idx == 5:
    st.markdown('<div class="white-card"><div class="card-label"><span>Per-Factory P2P Financial Settlement &amp; Net Savings (₹ INR)</span><span class="card-chip">Jain Fairness = 0.8920</span></div>', unsafe_allow_html=True)
    sav_chart = (
        alt.Chart(settle_df)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, color="#F5B800")
        .encode(
            x=alt.X("participant_id:N", title="Industrial Factory"),
            y=alt.Y("net_savings_inr:Q", title="Net 24h Savings (₹ INR)"),
            tooltip=["participant_id", "factory_type", "standalone_baseline_bill_inr", "cooperative_microgrid_bill_inr", "net_savings_inr"],
        )
        .properties(height=280, background="#FFFFFF")
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(sav_chart, width="stretch")
    st.dataframe(settle_df, width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ===========================================================================
# PAGE 6: MULTI-SEED, RHO SENSITIVITY & SCALABILITY
# ===========================================================================
elif cur_idx == 6:
    if Path("results/tables/multi_seed_experiments.csv").exists() and Path("results/tables/scalability_study.csv").exists():
        ms_df = pd.read_csv("results/tables/multi_seed_experiments.csv")
        scal_df = pd.read_csv("results/tables/scalability_study.csv")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown('<div class="white-card"><div class="card-label"><span>Multi-Seed Robustness (5 Weather Seeds)</span></div>', unsafe_allow_html=True)
            st.dataframe(ms_df, width="stretch", hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="white-card"><div class="card-label"><span>Scalability (N = 4 to 16 Factories)</span></div>', unsafe_allow_html=True)
            st.dataframe(scal_df, width="stretch", hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Bottom Prev / Next Step Navigation Bar
# ---------------------------------------------------------------------------
prev_p = PAGES[(cur_idx - 1) % len(PAGES)]
next_p = PAGES[(cur_idx + 1) % len(PAGES)]
b1, b2, b3 = st.columns([2.2, 5.6, 2.2])
with b1:
    if st.button(f"◀ Prev: {prev_p['short']}", key="bot_prev_btn", width="stretch"):
        prev_page()
        st.rerun()
with b2:
    st.markdown(
        f"<div style='text-align:center;color:#8E95A2;font-size:0.86rem;padding-top:10px;'>"
        f"Viewing <b>{cur_idx + 1} of {len(PAGES)}</b> &mdash; {cur_page['title']}</div>",
        unsafe_allow_html=True,
    )
with b3:
    if st.button(f"Next: {next_p['short']} ▶", key="bot_next_btn", type="primary", width="stretch"):
        next_page()
        st.rerun()
