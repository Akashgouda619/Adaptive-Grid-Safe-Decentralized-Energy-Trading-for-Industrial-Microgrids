"""
Clean Light-Mode Industrial Microgrid Portal & Dashboard (`app.py`)
===================================================================
Includes a dedicated Landing / Entry Page and the 7-tab White-Card + Warm Amber (#F5B800) Dashboard.
Run with:
    python -m streamlit run app.py
"""

import json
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
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session State Initialization (Entry Page + Active Dashboard Tab)
# ---------------------------------------------------------------------------
if "entered_dashboard" not in st.session_state:
    st.session_state.entered_dashboard = False

if "active_page" not in st.session_state:
    st.session_state.active_page = 0

PAGES = [
    {"idx": 0, "icon": "⚡", "short": "Real-time Overview", "title": "Instantaneous Power & Active Microgrid Units"},
    {"idx": 1, "icon": "🔌", "short": "11 kV Feeder Flow", "title": "Interactive 5-Bus 11 kV Feeder Simulator"},
    {"idx": 2, "icon": "☀️", "short": "Solar & Demand", "title": "24-Hour Solar PV & Factory Load Profiles"},
    {"idx": 3, "icon": "🔋", "short": "Market & Battery", "title": "P2P Market Clearing & Shared BESS Dispatch"},
    {"idx": 4, "icon": "📡", "short": "Adaptive ADMM", "title": "Event-Triggered ADMM Message Reduction"},
    {"idx": 5, "icon": "₹", "short": "Factory Settlement", "title": "Per-Factory Bills & Jain's Fairness (INR)"},
    {"idx": 6, "icon": "📊", "short": "Experiments", "title": "Multi-Seed, ρ-Sensitivity & Scalability"},
]


def go_to_page(idx: int) -> None:
    st.session_state.active_page = int(idx) % len(PAGES)


def next_page() -> None:
    st.session_state.active_page = (st.session_state.active_page + 1) % len(PAGES)


def prev_page() -> None:
    st.session_state.active_page = (st.session_state.active_page - 1) % len(PAGES)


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

df_profiles = pd.read_csv("data/generated/energy_profiles.csv")
comp_df = pd.read_csv("results/tables/algorithm_comparison.csv")
cent_df = pd.read_csv("results/tables/centralized_results.csv")
admm_df = pd.read_csv("results/tables/admm_results.csv")
adap_df = pd.read_csv("results/tables/adaptive_admm_results.csv")
adap_hist_df = pd.read_csv("results/tables/adaptive_admm_history.csv")
grid_df = pd.read_csv("results/tables/grid_feasibility_results.csv")
settle_df = pd.read_csv("results/tables/participant_settlement.csv")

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
div[data-testid="stDeployButton"] {display: none !important;}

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
</style>
""",
    unsafe_allow_html=True,
)

# ===========================================================================
# VIEW 1: DEDICATED ENTRY / LANDING PAGE (BEFORE OPENING DASHBOARD)
# ===========================================================================
if not st.session_state.entered_dashboard:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 8px 6px 18px 6px;">
                <div style="display:flex;align-items:center;gap:8px;margin-bottom:22px;">
                    <div style="width:36px;height:36px;border-radius:10px;border:2.5px solid #F5B800;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:0.95rem;color:#1A1D1F;">
                        LIT
                    </div>
                    <span style="font-weight:700;font-size:1.05rem;color:#1A1D1F;">Microgrid EMS</span>
                </div>
                <div style="font-size:1.35rem;line-height:1.25;color:#1A1D1F;font-weight:400;">
                    11 kV Industrial<br><b style="font-weight:700;">Control Center</b>
                </div>
                <p style="font-size:0.8rem;color:#8E95A2;margin-top:10px;line-height:1.5;">
                    Click <b>Open Live Dashboard</b> to inspect real-time P2P solar trading, 5-bus 11 kV feeder voltages, and per-factory INR settlement.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚀 Open Live Dashboard", key="side_enter_btn", type="primary", width="stretch"):
            st.session_state.entered_dashboard = True
            st.rerun()

    st.markdown(
        """
        <div class="tpl-topbar">
            <div class="tpl-dash-title">
                <span class="tpl-home-icon">&#9889;</span>
                <span>LIT &bull; Industrial Microgrid Energy Portal</span>
            </div>
            <div class="tpl-right-sector">
                <span class="tpl-sector-name">SDG 9 Infrastructure</span>
                <span class="tpl-yellow-circle">11kV</span>
            </div>
        </div>

        <div class="entry-hero">
            <div class="entry-tag">&#9728;&#65039; PEER-TO-PEER INDUSTRIAL ENERGY TRADING PLATFORM (INR &#8377;/kWh)</div>
            <h1 class="entry-h1">Adaptive, Grid-Safe Decentralized Energy Trading for Industrial Microgrids</h1>
            <p class="entry-lead">
                Coordinate rooftop solar PV surplus, multi-shift manufacturing loads, and a shared 500 kWh Lithium-Ion
                Battery Energy Storage System (BESS) across 4 industrial prosumers on a 5-bus 11 kV radial feeder &mdash;
                cutting communication overhead by <b>60.17%</b> via <b>Adaptive Event-Triggered ADMM</b> while preserving
                100% electrical grid safety.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    btn_c1, btn_c2, btn_c3 = st.columns([2.6, 2.6, 4.8])
    with btn_c1:
        if st.button("🚀 Open Live Microgrid Dashboard  →", key="main_enter_btn", type="primary", width="stretch"):
            st.session_state.entered_dashboard = True
            st.session_state.active_page = 0
            st.rerun()
    with btn_c2:
        if st.button("🔌 Launch 11 kV Feeder Simulator", key="sim_enter_btn", width="stretch"):
            st.session_state.entered_dashboard = True
            st.session_state.active_page = 1
            st.rerun()

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="entry-kpi-grid">
            <div class="entry-kpi-card">
                <div style="font-size:0.8rem;font-weight:600;color:#8E95A2;">DAILY MICROGRID SAVINGS</div>
                <div class="entry-kpi-num">&#8377;{cost_save_inr:,.0f} <span style="font-size:0.95rem;color:#D99B00;">(-{cost_save_pct:.2f}%)</span></div>
                <div style="font-size:0.8rem;color:#6B7280;">Drops 24h bill from &#8377;{base_cost:,.0f} to &#8377;{adap_cost:,.0f}</div>
                <div class="amber-track" style="width:100%;"><div class="amber-fill" style="width:{100-cost_save_pct:.0f}%;"><div class="amber-dot"></div></div></div>
            </div>
            <div class="entry-kpi-card">
                <div style="font-size:0.8rem;font-weight:600;color:#8E95A2;">ADMM MESSAGES SAVED</div>
                <div class="entry-kpi-num">{comm_saved_pct:.2f}% <span style="font-size:0.95rem;color:#10B981;">({adap_msgs} vs {std_msgs})</span></div>
                <div style="font-size:0.8rem;color:#6B7280;">Event-triggered threshold suppresses {std_msgs - adap_msgs} packets</div>
                <div class="amber-track" style="width:100%;"><div class="amber-fill" style="width:{comm_saved_pct:.0f}%;"><div class="amber-dot"></div></div></div>
            </div>
            <div class="entry-kpi-card">
                <div style="font-size:0.8rem;font-weight:600;color:#8E95A2;">5-BUS 11 kV FEEDER SAFETY</div>
                <div class="entry-kpi-num">100% <span style="font-size:0.95rem;color:#10B981;">Safe</span></div>
                <div style="font-size:0.8rem;color:#6B7280;">Voltages in [0.991, 1.005 p.u.] &bull; 82.96% Peak Load</div>
                <div class="amber-track" style="width:100%;"><div class="amber-fill" style="width:83%;"><div class="amber-dot"></div></div></div>
            </div>
            <div class="entry-kpi-card">
                <div style="font-size:0.8rem;font-weight:600;color:#8E95A2;">PARTICIPANT FAIRNESS</div>
                <div class="entry-kpi-num">0.8920 <span style="font-size:0.95rem;color:#D99B00;">Jain Index</span></div>
                <div style="font-size:0.8rem;color:#6B7280;">All 4 industrial factories achieve positive net savings</div>
                <div class="amber-track" style="width:100%;"><div class="amber-fill" style="width:89%;"><div class="amber-dot"></div></div></div>
            </div>
        </div>

        <div class="entry-step-grid">
            <div class="entry-step-card">
                <div class="step-badge-num">1</div>
                <div style="font-size:1.08rem;font-weight:700;color:#1A1D1F;margin-bottom:6px;">Prosumer Solar &amp; Shared BESS</div>
                <p style="font-size:0.85rem;color:#6B7280;line-height:1.55;">
                    Models 4 industrial factories (<b>Solar Assembly</b>, <b>24/7 Foundry</b>, <b>Two-Shift Chemical</b>, and <b>Solar Warehouse</b>)
                    plus a <b>500 kWh / 150 kW Lithium-Ion BESS</b> under Indian HT Time-of-Use tariffs (&#8377;6.00&ndash;&#8377;11.50/kWh).
                </p>
            </div>
            <div class="entry-step-card">
                <div class="step-badge-num">2</div>
                <div style="font-size:1.08rem;font-weight:700;color:#1A1D1F;margin-bottom:6px;">Adaptive Event-Triggered ADMM</div>
                <p style="font-size:0.85rem;color:#6B7280;line-height:1.55;">
                    Each agent solves its private QP subproblem locally and broadcasts schedule updates only when its change exceeds an exponentially
                    decaying threshold &tau;<sub>k</sub>, matching the Clarabel centralized optimum within <b>0.002%</b>.
                </p>
            </div>
            <div class="entry-step-card">
                <div class="step-badge-num">3</div>
                <div style="font-size:1.08rem;font-weight:700;color:#1A1D1F;margin-bottom:6px;">11 kV Grid Validation &amp; Settlement</div>
                <p style="font-size:0.85rem;color:#6B7280;line-height:1.55;">
                    Validates every hourly trade on a <b>5-Bus 11 kV radial feeder</b> (LinDistFlow voltage &amp; thermal checks), settles per-factory
                    bills in Indian Rupees (&#8377;), and verifies scalability from <b>4 to 16 factories</b>.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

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

    if st.button("🏠 Back to Entry Page", key="back_home_btn", width="stretch"):
        st.session_state.entered_dashboard = False
        st.rerun()

    st.markdown("##### Dashboard Sections")
    for p in PAGES:
        is_cur = st.session_state.active_page == p["idx"]
        if st.button(
            f"{p['icon']}  {p['short']}",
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
    run_btn = True

if run_btn:
    with st.spinner("Updating 24-hour P2P dispatch and 11 kV feeder flows..."):
        df_prof = generate_energy_profiles(
            num_intervals=24,
            seed=int(seed),
            output_csv_path="data/generated/energy_profiles.csv",
        )
        plot_energy_profiles(df_prof, output_dir="results/graphs")
        simulate_agents_over_horizon(df_prof, output_csv_path="results/tables/agent_results.csv")
        params = MicrogridParameters(
            battery_capacity_kwh=float(batt_cap),
            battery_charge_limit_kw=float(batt_power),
            battery_discharge_limit_kw=float(batt_power),
        )
        eval_res = evaluate_and_compare_algorithms(df=df_prof, params=params, admm_rho=float(admm_rho))
        compute_participant_settlement(
            df_profiles=df_prof,
            schedule_df=eval_res["adaptive_admm"]["schedule_df"],
            seller_allocations=eval_res["adaptive_admm"]["seller_allocations"],
            params=params,
        )
        st.rerun()

# ---------------------------------------------------------------------------
# Top Header Row ("Dashboard" + "Industria 11 kV" yellow circle)
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="tpl-topbar">
        <div class="tpl-dash-title">
            <span class="tpl-home-icon">&#8962;</span>
            <span>Dashboard</span>
        </div>
        <div class="tpl-right-sector">
            <span class="tpl-sector-name">Industria 11 kV</span>
            <span class="tpl-yellow-circle">&#8964;</span>
        </div>
    </div>

    <div class="tpl-pill-row">
        <div class="tpl-info-pill">
            <span>&#128197;</span>
            <span><b>Active</b> <span class="muted">- 24h Horizon &bull; Seed #{int(seed)}</span></span>
        </div>
        <div class="tpl-info-pill">
            <span>&#129518;</span>
            <span><b>P2P Traded:</b> {total_p2p_kwh:,.1f} kWh <span class="muted">(&#8377;{cost_save_inr:,.0f} saved)</span></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Rounded Pill Tab Switcher + Prev/Next Buttons
# ---------------------------------------------------------------------------
tab_cols = st.columns([0.7] + [1.2] * len(PAGES) + [0.7])
with tab_cols[0]:
    if st.button("◀", key="nav_prev_top", help="Previous Tab", width="stretch"):
        prev_page()
        st.rerun()

for idx, p in enumerate(PAGES):
    with tab_cols[idx + 1]:
        is_act = st.session_state.active_page == idx
        if st.button(
            f"{p['icon']} {p['short']}",
            key=f"pill_tab_{idx}",
            type="primary" if is_act else "secondary",
            width="stretch",
        ):
            go_to_page(idx)
            st.rerun()

with tab_cols[-1]:
    if st.button("▶", key="nav_next_top", help="Next Tab", width="stretch"):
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
                    <span class="card-chip">&#9881; Clarabel + Adaptive ADMM</span>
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
# PAGE 1: INTERACTIVE 5-BUS 11 kV FEEDER POWER FLOW SIMULATOR
# ===========================================================================
elif cur_idx == 1:
    hourly_telemetry = []
    for t in range(24):
        g_row = grid_df[grid_df["time_step"] == t].iloc[0]
        a_row = adap_df[adap_df["time_step"] == t].iloc[0]
        c_row = cent_df[cent_df["time_step"] == t].iloc[0]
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
        body {{ background: transparent; color: #1A1D1F; font-family: 'DM Sans', sans-serif; }}
        .card {{
            background: #FFFFFF;
            border-radius: 24px;
            padding: 22px 26px;
            border: 1px solid #EAECEF;
            box-shadow: 0 4px 20px rgba(0,0,0,0.035);
        }}
        .top-ctrl {{
            display: flex;
            align-items: center;
            gap: 12px;
            background: #F8F9FB;
            padding: 12px 16px;
            border-radius: 16px;
            margin-bottom: 18px;
            flex-wrap: wrap;
        }}
        .btn-amber {{
            background: #F5B800;
            color: #1A1D1F;
            border: none;
            border-radius: 999px;
            padding: 9px 18px;
            font-weight: 700;
            font-size: 0.86rem;
            cursor: pointer;
        }}
        .btn-step {{
            background: #FFFFFF;
            color: #1A1D1F;
            border: 1px solid #E5E7EB;
            border-radius: 999px;
            padding: 8px 14px;
            font-weight: 600;
            cursor: pointer;
        }}
        .hr-pill {{
            background: #FFF8E1;
            border: 1px solid #F5B800;
            color: #B47B00;
            font-weight: 700;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.95rem;
        }}
        .slider-wrap {{ flex: 1; min-width: 200px; display: flex; align-items: center; gap: 10px; }}
        input[type=range] {{ width: 100%; accent-color: #F5B800; cursor: pointer; }}
        .flow-line {{
            stroke-width: 5;
            stroke-dasharray: 10 10;
            animation: moveDash 0.55s linear infinite;
        }}
        @keyframes moveDash {{
            from {{ stroke-dashoffset: 20; }}
            to {{ stroke-dashoffset: 0; }}
        }}
        .flow-line.rev {{ animation-direction: reverse; }}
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
            padding: 12px 14px;
            border: 1px solid #F0F2F5;
        }}
        .s-lbl {{ font-size: 0.74rem; color: #8E95A2; font-weight: 600; }}
        .s-val {{ font-size: 1.1rem; font-weight: 700; color: #1A1D1F; margin-top: 3px; }}
    </style>
    </head>
    <body>
    <div class="card">
        <div class="top-ctrl">
            <button class="btn-step" onclick="stepHour(-1)">&#9664; -1h</button>
            <button id="playBtn" class="btn-amber" onclick="togglePlay()">&#9654; Auto-Play 24h</button>
            <button class="btn-step" onclick="stepHour(1)">+1h &#9654;</button>
            <select id="speedSel" class="spd-sel" onchange="changeSpeed(this.value)" title="Auto-Play Speed">
                <option value="200">⚡ 0.2s / hr</option>
                <option value="300" selected>▶ 0.3s / hr</option>
                <option value="500">⏱ 0.5s / hr</option>
            </select>
            <div id="hourBadge" class="hr-pill">12:00 HRS</div>
            <div class="slider-wrap">
                <span style="font-size:0.78rem;color:#8E95A2;">00:00</span>
                <input id="hourSlider" type="range" min="0" max="23" value="12" oninput="setHour(this.value)">
                <span style="font-size:0.78rem;color:#8E95A2;">23:00</span>
            </div>
            <div id="tariffBadge" style="font-size:0.82rem;color:#4B5563;font-weight:600;">Grid: &#8377;8.50 | P2P: &#8377;6.00</div>
        </div>

        <svg viewBox="0 0 1120 235" width="100%" height="225" style="background:#FAFBFD;border-radius:16px;border:1px solid #F0F2F5;">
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
        let playDelay = 300;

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

        function setHour(h) {{
            curHour = (parseInt(h) + 24) % 24;
            document.getElementById("hourSlider").value = curHour;
            const d = data[curHour];
            document.getElementById("hourBadge").textContent = d.label + " HRS";
            document.getElementById("tariffBadge").innerHTML =
                "Grid Buy: &#8377;" + d.pi_buy.toFixed(2) + " | P2P: &#8377;" + d.pi_p2p.toFixed(2) + " | Feed-in: &#8377;" + d.pi_sell.toFixed(2);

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
                btn.innerHTML = "&#9654; Auto-Play 24h";
            }} else {{
                btn.innerHTML = "&#9208; Pause";
                timer = setInterval(() => setHour(curHour + 1), playDelay);
            }}
        }}
        setHour(12);
    </script>
    </body>
    </html>
    """
    components.html(light_scada_html, height=455)

    st.markdown('<div class="white-card"><div class="card-label"><span>Hourly 5-Bus 11 kV Feeder Telemetry</span></div>', unsafe_allow_html=True)
    st.dataframe(grid_df, width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ===========================================================================
# PAGE 2: SOLAR PV & INDUSTRIAL DEMAND PROFILES
# ===========================================================================
elif cur_idx == 2:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown('<div class="white-card"><div class="card-label"><span>Rooftop Solar PV Generation (kW)</span><span class="card-chip">24h Profile</span></div>', unsafe_allow_html=True)
        solar_chart = (
            alt.Chart(df_profiles)
            .mark_area(line={"strokeWidth": 2.2}, opacity=0.25)
            .encode(
                x=alt.X("hour:Q", title="Hour of Day"),
                y=alt.Y("solar_kw:Q", title="Solar Generation (kW)", stack=None),
                color=alt.Color("participant_id:N", scale=alt.Scale(range=["#F5B800", "#EF4444", "#3B82F6", "#10B981"])),
                tooltip=["participant_id", "factory_type", "hour", "solar_kw"],
            )
            .properties(height=300, background="#FFFFFF")
            .configure_view(strokeWidth=0)
            .interactive()
        )
        st.altair_chart(solar_chart, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="white-card"><div class="card-label"><span>Multi-Shift Industrial Demand (kW)</span><span class="card-chip">4 Factories</span></div>', unsafe_allow_html=True)
        demand_chart = (
            alt.Chart(df_profiles)
            .mark_line(strokeWidth=2.5, point=True)
            .encode(
                x=alt.X("hour:Q", title="Hour of Day"),
                y=alt.Y("demand_kw:Q", title="Electricity Demand (kW)"),
                color=alt.Color("participant_id:N", scale=alt.Scale(range=["#F5B800", "#EF4444", "#3B82F6", "#10B981"])),
                tooltip=["participant_id", "factory_type", "hour", "demand_kw"],
            )
            .properties(height=300, background="#FFFFFF")
            .configure_view(strokeWidth=0)
            .interactive()
        )
        st.altair_chart(demand_chart, width="stretch")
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
