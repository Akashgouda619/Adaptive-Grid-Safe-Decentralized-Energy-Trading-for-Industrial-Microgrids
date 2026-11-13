"""
Interactive Industrial Microgrid SCADA & P2P Energy Trading Control Center (`app.py`)
=====================================================================================
Launch with:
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
    page_title="GridSafe P2P | 11 kV Industrial Microgrid EMS",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Next-Level Industrial SCADA CSS + Dominant Sliding Tab Animations
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
    --bg-dark: #070b14;
    --bg-card: rgba(15, 23, 42, 0.78);
    --border-glow: rgba(56, 189, 248, 0.28);
    --cyan: #0ea5e9;
    --emerald: #10b981;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --violet: #8b5cf6;
}

.stApp {
    background: radial-gradient(circle at 12% 8%, rgba(14, 165, 233, 0.12), transparent 35%),
                radial-gradient(circle at 88% 15%, rgba(16, 185, 129, 0.10), transparent 38%),
                linear-gradient(180deg, #060a12 0%, #0b1120 100%);
    font-family: 'Inter', sans-serif;
}

.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1440px !important;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #090f1d 0%, #0d1527 100%) !important;
    border-right: 1px solid rgba(56, 189, 248, 0.18) !important;
}

/* Top SCADA Command Header */
.scada-header {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(12, 28, 44, 0.85) 100%);
    border: 1px solid rgba(56, 189, 248, 0.32);
    border-radius: 18px;
    padding: 22px 28px;
    margin-bottom: 20px;
    box-shadow: 0 18px 40px -12px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    position: relative;
    overflow: hidden;
}

.scada-header::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #0ea5e9, #10b981, #8b5cf6, #0ea5e9);
    background-size: 200% 100%;
    animation: gradientShift 5s linear infinite;
}

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    100% { background-position: 200% 50%; }
}

.scada-title-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}

.scada-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #f8fafc 0%, #7dd3fc 55%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}

.scada-subtitle {
    color: #94a3b8;
    font-size: 0.92rem;
    margin-top: 6px;
    margin-bottom: 0;
}

.badge-row {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 13px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    border: 1px solid rgba(16, 185, 129, 0.4);
    background: rgba(16, 185, 129, 0.12);
    color: #34d399;
}

.status-pill.cyan {
    border-color: rgba(14, 165, 233, 0.45);
    background: rgba(14, 165, 233, 0.12);
    color: #38bdf8;
}

.pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 10px #10b981;
    animation: pulseGlow 1.6s ease-in-out infinite;
}

@keyframes pulseGlow {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.38); opacity: 0.55; }
}

/* Glassmorphic KPI Cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 22px;
}

@media (max-width: 1024px) {
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
}

.kpi-card {
    background: linear-gradient(155deg, rgba(15, 23, 42, 0.88) 0%, rgba(17, 24, 39, 0.72) 100%);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 18px 20px;
    transition: all 0.3s cubic-bezier(0.22, 1, 0.36, 1);
    box-shadow: 0 10px 25px -8px rgba(0, 0, 0, 0.5);
    position: relative;
    overflow: hidden;
}

.kpi-card:hover {
    transform: translateY(-5px);
    border-color: rgba(56, 189, 248, 0.55);
    box-shadow: 0 18px 35px -10px rgba(14, 165, 233, 0.28);
}

.kpi-label {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    font-weight: 600;
    margin-bottom: 6px;
}

.kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.75rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.15;
}

.kpi-delta {
    display: inline-block;
    margin-top: 8px;
    padding: 3px 10px;
    border-radius: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
}

.kpi-delta.good {
    background: rgba(16, 185, 129, 0.16);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.35);
}

.kpi-delta.neutral {
    background: rgba(148, 163, 184, 0.14);
    color: #cbd5e1;
    border: 1px solid rgba(148, 163, 184, 0.25);
}

.kpi-bar-bg {
    width: 100%;
    height: 5px;
    background: rgba(255, 255, 255, 0.07);
    border-radius: 999px;
    margin-top: 12px;
    overflow: hidden;
}

.kpi-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.8s cubic-bezier(0.22, 1, 0.36, 1);
}

/* =========================================================================
   DOMINANT, SLIDING & MORPHING NAVIGATION TABS
   ========================================================================= */
div[data-baseweb="tab-list"] {
    background: rgba(11, 18, 34, 0.92) !important;
    border: 1px solid rgba(56, 189, 248, 0.25) !important;
    border-radius: 16px !important;
    padding: 8px !important;
    gap: 8px !important;
    box-shadow: 0 12px 30px -8px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
    margin-bottom: 18px !important;
    display: flex !important;
    flex-wrap: wrap !important;
}

/* Hide default thin underline bar */
div[data-baseweb="tab-highlight"] {
    display: none !important;
}
div[data-baseweb="tab-border"] {
    display: none !important;
}

button[data-baseweb="tab"] {
    flex: 1 1 auto !important;
    background: rgba(30, 41, 59, 0.45) !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 12px !important;
    padding: 13px 16px !important;
    color: #94a3b8 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    transition: all 0.32s cubic-bezier(0.16, 1, 0.3, 1) !important;
    position: relative !important;
    overflow: hidden !important;
}

button[data-baseweb="tab"]:hover {
    color: #f8fafc !important;
    background: rgba(56, 189, 248, 0.14) !important;
    border-color: rgba(56, 189, 248, 0.5) !important;
    transform: translateY(-3px) scale(1.015) !important;
    box-shadow: 0 8px 20px -6px rgba(14, 165, 233, 0.35) !important;
}

button[data-baseweb="tab"]:active {
    transform: translateY(0px) scale(0.98) !important;
}

/* ACTIVE DOMINANT TAB STATE */
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #0284c7 0%, #0ea5e9 50%, #10b981 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(167, 243, 208, 0.65) !important;
    font-weight: 700 !important;
    transform: translateY(-3px) scale(1.03) !important;
    box-shadow: 0 10px 28px -4px rgba(14, 165, 233, 0.65), 0 0 16px rgba(16, 185, 129, 0.35) !important;
}

button[data-baseweb="tab"][aria-selected="true"] p {
    color: #ffffff !important;
    font-weight: 700 !important;
    text-shadow: 0 1px 3px rgba(0, 0, 0, 0.35) !important;
}

/* SLIDING & MORPHING ENTRANCE ANIMATION WHEN SWITCHING TABS */
div[data-baseweb="tab-panel"] {
    animation: tabSlideMorph 0.45s cubic-bezier(0.16, 1, 0.3, 1) forwards !important;
    background: rgba(13, 20, 36, 0.72);
    border: 1px solid rgba(56, 189, 248, 0.20);
    border-radius: 18px;
    padding: 24px 26px !important;
    box-shadow: 0 16px 38px -12px rgba(0, 0, 0, 0.6);
}

@keyframes tabSlideMorph {
    0% {
        opacity: 0;
        transform: translateX(32px) translateY(8px) scale(0.982);
        filter: blur(4px);
    }
    100% {
        opacity: 1;
        transform: translateX(0px) translateY(0px) scale(1);
        filter: blur(0px);
    }
}

/* Section cards inside tabs */
.panel-banner {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 18px;
    background: linear-gradient(90deg, rgba(14, 165, 233, 0.14) 0%, rgba(16, 185, 129, 0.06) 100%);
    border-left: 4px solid #0ea5e9;
    border-radius: 10px;
    margin-bottom: 18px;
}

.panel-banner-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.18rem;
    font-weight: 700;
    color: #f1f5f9;
    margin: 0;
}

.panel-banner-sub {
    color: #94a3b8;
    font-size: 0.84rem;
    margin: 2px 0 0 0;
}

/* Primary action button in sidebar */
div.stButton > button[kind="primary"] {
    width: 100%;
    background: linear-gradient(135deg, #0ea5e9 0%, #10b981 100%) !important;
    border: 1px solid rgba(167, 243, 208, 0.5) !important;
    border-radius: 12px !important;
    padding: 12px 18px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.96rem !important;
    letter-spacing: 0.02em !important;
    box-shadow: 0 8px 22px -4px rgba(14, 165, 233, 0.55) !important;
    transition: all 0.25s ease !important;
}

div.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px) scale(1.01) !important;
    box-shadow: 0 12px 28px -4px rgba(16, 185, 129, 0.65) !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 12px 14px; background: rgba(14,165,233,0.10); border: 1px solid rgba(14,165,233,0.30); border-radius: 12px; margin-bottom: 16px;">
            <div style="font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.05rem; color: #38bdf8;">
                GRIDSAFE EMS CONSOLE
            </div>
            <div style="font-size: 0.78rem; color: #94a3b8; margin-top: 3px;">
                11 kV Radial Microgrid Dispatch & Event-Triggered ADMM Engine
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    seed = st.number_input("Stochastic Weather / Load Seed", min_value=1, max_value=99999, value=42, step=1)
    batt_cap = st.slider("Shared BESS Capacity (kWh)", min_value=200.0, max_value=1000.0, value=500.0, step=50.0)
    batt_power = st.slider("BESS Max Charge / Discharge (kW)", min_value=50.0, max_value=300.0, value=150.0, step=25.0)
    admm_rho = st.select_slider("ADMM Penalty Parameter (ρ)", options=[0.02, 0.05, 0.10, 0.20, 0.50], value=0.10)

    run_btn = st.button("EXECUTE LIVE OPTIMIZATION", type="primary")
    reset_btn = st.button("Restore Benchmark (Seed 42)", use_container_width=True)

    st.markdown("---")
    show_print_figs = st.toggle("Show Printable Report PNGs", value=False)
    st.caption(
        "Tip: Click any tab in the top command dock to experience smooth sliding transitions and interactive telemetry charts."
    )

# ---------------------------------------------------------------------------
# Run or Restore Simulation Data
# ---------------------------------------------------------------------------
if reset_btn:
    seed = 42
    batt_cap = 500.0
    batt_power = 150.0
    admm_rho = 0.10
    run_btn = True

if run_btn or not Path("results/tables/participant_settlement.csv").exists():
    with st.spinner("Solving Centralized CLARABEL, Standard ADMM, Adaptive Event-Triggered ADMM & 11 kV LinDistFlow..."):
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

# ---------------------------------------------------------------------------
# Load All Generated Tables
# ---------------------------------------------------------------------------
df_profiles = pd.read_csv("data/generated/energy_profiles.csv")
comp_df = pd.read_csv("results/tables/algorithm_comparison.csv")
cent_df = pd.read_csv("results/tables/centralized_results.csv")
admm_df = pd.read_csv("results/tables/admm_results.csv")
adap_df = pd.read_csv("results/tables/adaptive_admm_results.csv")
adap_hist_df = pd.read_csv("results/tables/adaptive_admm_history.csv")
std_hist_df = pd.read_csv("results/tables/admm_convergence_history.csv")
grid_df = pd.read_csv("results/tables/grid_feasibility_results.csv")
settle_df = pd.read_csv("results/tables/participant_settlement.csv")

base_cost = float(comp_df.loc[0, "total_trading_cost_inr"])
cent_cost = float(comp_df.loc[1, "total_trading_cost_inr"])
std_cost = float(comp_df.loc[2, "total_trading_cost_inr"])
adap_cost = float(comp_df.loc[3, "total_trading_cost_inr"])
cost_save_inr = float(comp_df.loc[3, "cost_savings_vs_baseline_inr"])
cost_save_pct = float(comp_df.loc[3, "cost_savings_vs_baseline_pct"])
comm_saved_pct = float(comp_df.loc[3, "communication_savings_vs_std_admm_pct"])
std_msgs = int(comp_df.loc[2, "messages_exchanged"])
adap_msgs = int(comp_df.loc[3, "messages_exchanged"])
iters_count = int(comp_df.loc[3, "iterations"])
grid_is_safe = bool(grid_df["grid_safe"].all())
min_v_pu = float(grid_df["min_bus_voltage_pu"].min())
max_v_pu = float(grid_df["max_bus_voltage_pu"].max())
max_line_pct = float(grid_df["max_line_loading_pct"].max())

# ---------------------------------------------------------------------------
# Top SCADA Header & Custom Glassmorphic KPI Cards
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="scada-header">
        <div class="scada-title-row">
            <div>
                <h1 class="scada-title">ADAPTIVE, GRID-SAFE DECENTRALIZED ENERGY TRADING</h1>
                <p class="scada-subtitle">
                    11 kV Industrial Microgrid EMS &bull; 4 Prosumer Factories + {int(batt_cap)} kWh BESS &bull; Indian HT TOU Tariff (&#8377;/kWh)
                </p>
            </div>
            <div class="badge-row">
                <span class="status-pill">
                    <span class="pulse-dot"></span>
                    11 kV FEEDER: {"NOMINAL SAFE" if grid_is_safe else "ALERT"} [{min_v_pu:.3f}&ndash;{max_v_pu:.3f} p.u.]
                </span>
                <span class="status-pill cyan">
                    SEED #{int(seed)} &bull; &rho; = {admm_rho:.2f} &bull; {iters_count} ROUNDS
                </span>
            </div>
        </div>
    </div>

    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Uncoordinated Baseline (24h)</div>
            <div class="kpi-value">&#8377;{base_cost:,.2f}</div>
            <span class="kpi-delta neutral">0.0 kWh P2P &bull; 100% Utility Grid</span>
            <div class="kpi-bar-bg">
                <div class="kpi-bar-fill" style="width: 100%; background: #64748b;"></div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Centralized Clarabel Optimum</div>
            <div class="kpi-value" style="color: #38bdf8;">&#8377;{cent_cost:,.2f}</div>
            <span class="kpi-delta good">&darr; &#8377;{base_cost - cent_cost:,.2f}/day (-{comp_df.loc[1, 'cost_savings_vs_baseline_pct']:.2f}%)</span>
            <div class="kpi-bar-bg">
                <div class="kpi-bar-fill" style="width: {100.0 - cost_save_pct:.1f}%; background: linear-gradient(90deg, #0284c7, #38bdf8);"></div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Adaptive Event-Triggered ADMM</div>
            <div class="kpi-value" style="color: #34d399;">&#8377;{adap_cost:,.2f}</div>
            <span class="kpi-delta good">&darr; &#8377;{cost_save_inr:,.2f}/day (-{cost_save_pct:.2f}%)</span>
            <div class="kpi-bar-bg">
                <div class="kpi-bar-fill" style="width: {100.0 - cost_save_pct:.1f}%; background: linear-gradient(90deg, #059669, #34d399);"></div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">ADMM Broadcast Overhead Saved</div>
            <div class="kpi-value" style="color: #a78bfa;">{comm_saved_pct:.2f}%</div>
            <span class="kpi-delta good">{adap_msgs} vs {std_msgs} Packets ({std_msgs - adap_msgs} Skipped)</span>
            <div class="kpi-bar-bg">
                <div class="kpi-bar-fill" style="width: {comm_saved_pct:.1f}%; background: linear-gradient(90deg, #7c3aed, #38bdf8);"></div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Prepare Hourly JSON Telemetry for the Interactive 5-Bus 11 kV SCADA Simulator
# ---------------------------------------------------------------------------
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
            "loss_kw": float(g_row["estimated_network_loss_kw"]),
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
            "cost_base": float(c_row["baseline_cost_inr"]),
        }
    )

telemetry_json = json.dumps(hourly_telemetry)

# ---------------------------------------------------------------------------
# Dominant Sliding Navigation Tabs
# ---------------------------------------------------------------------------
tabs = st.tabs(
    [
        "01 // LIVE 11 kV GRID SIMULATOR",
        "02 // SOLAR & DEMAND TELEMETRY",
        "03 // MARKET DISPATCH & BESS",
        "04 // EVENT-TRIGGERED ADMM",
        "05 // 11 kV FEEDER SAFETY",
        "06 // FACTORY SETTLEMENT (INR)",
        "07 // ROBUSTNESS & SCALABILITY",
    ]
)

# ===========================================================================
# TAB 1: INTERACTIVE LIVE 5-BUS 11 kV SCADA TOPOLOGY & TIME SCRUBBER
# ===========================================================================
with tabs[0]:
    st.markdown(
        """
        <div class="panel-banner">
            <div>
                <h3 class="panel-banner-title">Interactive 24-Hour 5-Bus 11 kV Power-Flow & P2P Trading Simulator</h3>
                <p class="panel-banner-sub">
                    Drag the hour scrubber or click <b>AUTO-PLAY 24H</b> to watch real-time power packets reverse direction during midday solar PV export.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    scada_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=JetBrains+Mono:wght@500;600;700&family=Inter:wght@400;600&display=swap" rel="stylesheet">
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background: transparent;
            color: #f8fafc;
            font-family: 'Inter', sans-serif;
            overflow-x: hidden;
        }}
        .sim-wrap {{
            background: linear-gradient(145deg, #09101f 0%, #0d172a 100%);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 16px;
            padding: 20px 24px;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
        }}
        .controls-bar {{
            display: flex;
            align-items: center;
            gap: 16px;
            background: rgba(15, 23, 42, 0.85);
            padding: 12px 18px;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.18);
            margin-bottom: 18px;
            flex-wrap: wrap;
        }}
        .play-btn {{
            background: linear-gradient(135deg, #0ea5e9, #10b981);
            color: #fff;
            border: none;
            border-radius: 10px;
            padding: 10px 18px;
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 700;
            font-size: 0.88rem;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
            box-shadow: 0 4px 15px rgba(14, 165, 233, 0.4);
        }}
        .play-btn:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(16, 185, 129, 0.55);
        }}
        .hour-badge {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.25rem;
            font-weight: 700;
            color: #38bdf8;
            background: rgba(14, 165, 233, 0.14);
            border: 1px solid rgba(14, 165, 233, 0.4);
            padding: 6px 14px;
            border-radius: 10px;
            min-width: 110px;
            text-align: center;
        }}
        .slider-wrap {{
            flex: 1;
            min-width: 220px;
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        input[type=range] {{
            -webkit-appearance: none;
            width: 100%;
            height: 8px;
            background: rgba(56, 189, 248, 0.22);
            border-radius: 999px;
            outline: none;
        }}
        input[type=range]::-webkit-slider-thumb {{
            -webkit-appearance: none;
            width: 22px;
            height: 22px;
            border-radius: 50%;
            background: #10b981;
            border: 3px solid #f8fafc;
            cursor: pointer;
            box-shadow: 0 0 12px rgba(16, 185, 129, 0.85);
        }}
        .tariff-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;
            padding: 7px 13px;
            border-radius: 9px;
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(245, 158, 11, 0.4);
            color: #fbbf24;
        }}
        /* SVG Network Diagram */
        .svg-box {{
            width: 100%;
            background: radial-gradient(circle at 50% 50%, rgba(14, 165, 233, 0.08), rgba(7, 11, 20, 0.92));
            border: 1px solid rgba(56, 189, 248, 0.2);
            border-radius: 14px;
            padding: 10px;
            margin-bottom: 16px;
        }}
        .flow-line {{
            stroke-width: 5;
            stroke-linecap: round;
            stroke-dasharray: 10 10;
            animation: dashFlow 0.9s linear infinite;
        }}
        @keyframes dashFlow {{
            from {{ stroke-dashoffset: 20; }}
            to {{ stroke-dashoffset: 0; }}
        }}
        .flow-line.reverse {{
            animation-direction: reverse;
        }}
        .telemetry-strip {{
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 12px;
        }}
        .t-box {{
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 11px;
            padding: 11px 14px;
        }}
        .t-title {{
            font-size: 0.72rem;
            text-transform: uppercase;
            color: #94a3b8;
            letter-spacing: 0.06em;
        }}
        .t-val {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.15rem;
            font-weight: 700;
            margin-top: 4px;
            color: #f8fafc;
        }}
    </style>
    </head>
    <body>
    <div class="sim-wrap">
        <div class="controls-bar">
            <button id="playBtn" class="play-btn" onclick="togglePlay()">&#9654; AUTO-PLAY 24H</button>
            <div id="hourBadge" class="hour-badge">12:00</div>
            <div class="slider-wrap">
                <span style="font-family:'JetBrains Mono';font-size:0.78rem;color:#94a3b8;">00:00</span>
                <input id="hourSlider" type="range" min="0" max="23" value="12" oninput="setHour(this.value)">
                <span style="font-family:'JetBrains Mono';font-size:0.78rem;color:#94a3b8;">23:00</span>
            </div>
            <div id="tariffBadge" class="tariff-pill">Grid Buy: &#8377;8.50 | P2P: &#8377;6.00/kWh</div>
        </div>

        <div class="svg-box">
            <svg viewBox="0 0 1120 270" width="100%" height="260">
                <defs>
                    <filter id="glow" x="-20%" y="-20%" width="140%" height="140%">
                        <feGaussianBlur stdDeviation="4" result="blur" />
                        <feComposite in="SourceGraphic" in2="blur" operator="over" />
                    </filter>
                </defs>

                <!-- Base Feeder Lines -->
                <line x1="120" y1="130" x2="340" y2="130" stroke="#1e293b" stroke-width="10" />
                <line x1="340" y1="130" x2="560" y2="130" stroke="#1e293b" stroke-width="10" />
                <line x1="560" y1="130" x2="780" y2="130" stroke="#1e293b" stroke-width="10" />
                <line x1="780" y1="130" x2="1000" y2="130" stroke="#1e293b" stroke-width="10" />

                <!-- Animated Power Flow Lines -->
                <line id="line01" x1="120" y1="130" x2="340" y2="130" class="flow-line" stroke="#38bdf8" />
                <line id="line12" x1="340" y1="130" x2="560" y2="130" class="flow-line" stroke="#38bdf8" />
                <line id="line23" x1="560" y1="130" x2="780" y2="130" class="flow-line" stroke="#38bdf8" />
                <line id="line34" x1="780" y1="130" x2="1000" y2="130" class="flow-line" stroke="#38bdf8" />

                <!-- Line Flow Labels -->
                <rect x="175" y="72" width="110" height="36" rx="7" fill="#0f172a" stroke="#334155" />
                <text id="lbl01" x="230" y="95" text-anchor="middle" fill="#38bdf8" font-family="JetBrains Mono" font-size="12" font-weight="700">0 kW</text>

                <rect x="395" y="72" width="110" height="36" rx="7" fill="#0f172a" stroke="#334155" />
                <text id="lbl12" x="450" y="95" text-anchor="middle" fill="#38bdf8" font-family="JetBrains Mono" font-size="12" font-weight="700">0 kW</text>

                <rect x="615" y="72" width="110" height="36" rx="7" fill="#0f172a" stroke="#334155" />
                <text id="lbl23" x="670" y="95" text-anchor="middle" fill="#38bdf8" font-family="JetBrains Mono" font-size="12" font-weight="700">0 kW</text>

                <rect x="835" y="72" width="110" height="36" rx="7" fill="#0f172a" stroke="#334155" />
                <text id="lbl34" x="890" y="95" text-anchor="middle" fill="#38bdf8" font-family="JetBrains Mono" font-size="12" font-weight="700">0 kW</text>

                <!-- BUS 0: PCC Substation -->
                <circle cx="120" cy="130" r="34" fill="#0f172a" stroke="#38bdf8" stroke-width="3" filter="url(#glow)" />
                <text x="120" y="126" text-anchor="middle" fill="#f8fafc" font-family="Space Grotesk" font-size="12" font-weight="700">BUS 0</text>
                <text x="120" y="142" text-anchor="middle" fill="#38bdf8" font-family="JetBrains Mono" font-size="10">11 kV PCC</text>
                <text id="v0_txt" x="120" y="190" text-anchor="middle" fill="#94a3b8" font-family="JetBrains Mono" font-size="12">1.0000 p.u.</text>
                <text x="120" y="210" text-anchor="middle" fill="#64748b" font-family="Inter" font-size="11">DISCOM Utility</text>

                <!-- BUS 1: Factory A -->
                <circle cx="340" cy="130" r="34" fill="#0f172a" stroke="#10b981" stroke-width="3" />
                <text x="340" y="126" text-anchor="middle" fill="#f8fafc" font-family="Space Grotesk" font-size="12" font-weight="700">BUS 1</text>
                <text x="340" y="142" text-anchor="middle" fill="#10b981" font-family="JetBrains Mono" font-size="10">Factory A</text>
                <text id="v1_txt" x="340" y="190" text-anchor="middle" fill="#e2e8f0" font-family="JetBrains Mono" font-size="12">1.0000 p.u.</text>
                <text x="340" y="210" text-anchor="middle" fill="#64748b" font-family="Inter" font-size="11">Solar Assembly (450 kW PV)</text>

                <!-- BUS 2: Factory B -->
                <circle cx="560" cy="130" r="34" fill="#0f172a" stroke="#f59e0b" stroke-width="3" />
                <text x="560" y="126" text-anchor="middle" fill="#f8fafc" font-family="Space Grotesk" font-size="12" font-weight="700">BUS 2</text>
                <text x="560" y="142" text-anchor="middle" fill="#f59e0b" font-family="JetBrains Mono" font-size="10">Factory B</text>
                <text id="v2_txt" x="560" y="190" text-anchor="middle" fill="#e2e8f0" font-family="JetBrains Mono" font-size="12">1.0000 p.u.</text>
                <text x="560" y="210" text-anchor="middle" fill="#64748b" font-family="Inter" font-size="11">24/7 Heavy Foundry</text>

                <!-- BUS 3: Factory C + Shared BESS -->
                <circle cx="780" cy="130" r="34" fill="#0f172a" stroke="#a78bfa" stroke-width="3" />
                <text x="780" y="126" text-anchor="middle" fill="#f8fafc" font-family="Space Grotesk" font-size="12" font-weight="700">BUS 3</text>
                <text x="780" y="142" text-anchor="middle" fill="#a78bfa" font-family="JetBrains Mono" font-size="10">Fac C + BESS</text>
                <text id="v3_txt" x="780" y="190" text-anchor="middle" fill="#e2e8f0" font-family="JetBrains Mono" font-size="12">1.0000 p.u.</text>
                <text id="bess_txt" x="780" y="210" text-anchor="middle" fill="#a78bfa" font-family="JetBrains Mono" font-size="11">BESS SoC: 200 kWh</text>

                <!-- BUS 4: Factory D -->
                <circle cx="1000" cy="130" r="34" fill="#0f172a" stroke="#10b981" stroke-width="3" />
                <text x="1000" y="126" text-anchor="middle" fill="#f8fafc" font-family="Space Grotesk" font-size="12" font-weight="700">BUS 4</text>
                <text x="1000" y="142" text-anchor="middle" fill="#10b981" font-family="JetBrains Mono" font-size="10">Factory D</text>
                <text id="v4_txt" x="1000" y="190" text-anchor="middle" fill="#e2e8f0" font-family="JetBrains Mono" font-size="12">1.0000 p.u.</text>
                <text x="1000" y="210" text-anchor="middle" fill="#64748b" font-family="Inter" font-size="11">Solar Hub (500 kW PV)</text>
            </svg>
        </div>

        <div class="telemetry-strip">
            <div class="t-box">
                <div class="t-title">Local P2P Traded</div>
                <div id="t_p2p" class="t-val" style="color:#34d399;">0.0 kW</div>
            </div>
            <div class="t-box">
                <div class="t-title">PCC Grid Exchange</div>
                <div id="t_grid" class="t-val" style="color:#38bdf8;">0.0 kW</div>
            </div>
            <div class="t-box">
                <div class="t-title">Shared BESS Action</div>
                <div id="t_bess" class="t-val" style="color:#a78bfa;">Idle</div>
            </div>
            <div class="t-box">
                <div class="t-title">Peak Feeder Loading</div>
                <div id="t_load" class="t-val" style="color:#fbbf24;">0.0%</div>
            </div>
            <div class="t-box">
                <div class="t-title">Hourly Microgrid Cost</div>
                <div id="t_cost" class="t-val" style="color:#f8fafc;">&#8377;0.00</div>
            </div>
        </div>
    </div>

    <script>
        const data = {telemetry_json};
        let timer = null;
        let curHour = 12;

        function updateLine(lineId, lblId, kwVal) {{
            const ln = document.getElementById(lineId);
            const lb = document.getElementById(lblId);
            const arrow = kwVal >= 0 ? " \u2192" : " \u2190";
            lb.textContent = Math.abs(kwVal).toFixed(1) + " kW" + arrow;
            if (kwVal < -1.0) {{
                ln.setAttribute("stroke", "#10b981");
                lb.setAttribute("fill", "#34d399");
                ln.classList.add("reverse");
            }} else {{
                ln.setAttribute("stroke", "#38bdf8");
                lb.setAttribute("fill", "#38bdf8");
                ln.classList.remove("reverse");
            }}
        }}

        function setHour(h) {{
            curHour = parseInt(h);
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
            if (d.g_exp_kw > 1.0) {{
                document.getElementById("t_grid").textContent = "Export " + d.g_exp_kw.toFixed(1) + " kW";
                document.getElementById("t_grid").style.color = "#34d399";
            }} else {{
                document.getElementById("t_grid").textContent = "Import " + d.g_imp_kw.toFixed(1) + " kW";
                document.getElementById("t_grid").style.color = "#38bdf8";
            }}

            if (d.b_ch_kw > 1.0) {{
                document.getElementById("t_bess").textContent = "Charging +" + d.b_ch_kw.toFixed(1) + " kW";
                document.getElementById("t_bess").style.color = "#38bdf8";
            }} else if (d.b_dis_kw > 1.0) {{
                document.getElementById("t_bess").textContent = "Discharging -" + d.b_dis_kw.toFixed(1) + " kW";
                document.getElementById("t_bess").style.color = "#34d399";
            }} else {{
                document.getElementById("t_bess").textContent = "Standby (" + d.soc_kwh.toFixed(0) + " kWh)";
                document.getElementById("t_bess").style.color = "#a78bfa";
            }}

            document.getElementById("t_load").textContent = d.max_load_pct.toFixed(1) + "%";
            document.getElementById("t_cost").innerHTML = "&#8377;" + d.cost_opt.toFixed(0) + " <span style='font-size:0.75rem;color:#34d399;'>(Base &#8377;" + d.cost_base.toFixed(0) + ")</span>";
        }}

        function togglePlay() {{
            const btn = document.getElementById("playBtn");
            if (timer) {{
                clearInterval(timer);
                timer = null;
                btn.innerHTML = "&#9654; AUTO-PLAY 24H";
            }} else {{
                btn.innerHTML = "&#9208; PAUSE LIVE SIM";
                timer = setInterval(() => {{
                    curHour = (curHour + 1) % 24;
                    setHour(curHour);
                }}, 650);
            }}
        }}

        setHour(12);
    </script>
    </body>
    </html>
    """
    components.html(scada_html, height=495)

    st.markdown("#### Executive Algorithm Benchmark Table (24-Hour Horizon, Indian Rupees ₹)")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 2: INTERACTIVE SOLAR PV, INDUSTRIAL DEMAND & TOU TARIFF TELEMETRY
# ===========================================================================
with tabs[1]:
    st.markdown(
        """
        <div class="panel-banner">
            <div>
                <h3 class="panel-banner-title">24-Hour Prosumer Solar PV Generation, Shift Demand & Net Surplus/Deficit</h3>
                <p class="panel-banner-sub">
                    Hover over any point to inspect exact kW telemetry and Indian HT Time-of-Use (TOU) tariff rates (&#8377;/kWh).
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        solar_chart = (
            alt.Chart(df_profiles)
            .mark_area(line={"strokeWidth": 2.5}, opacity=0.25)
            .encode(
                x=alt.X("hour:Q", title="Hour of Day (00:00 - 23:00)", scale=alt.Scale(domain=[0, 23])),
                y=alt.Y("solar_kw:Q", title="Solar PV Generation (kW)", stack=None),
                color=alt.Color(
                    "participant_id:N",
                    title="Factory",
                    scale=alt.Scale(range=["#38bdf8", "#f43f5e", "#f59e0b", "#10b981"]),
                ),
                tooltip=["participant_id", "factory_type", "hour", "solar_kw", "electricity_price_inr_kwh"],
            )
            .properties(title="Interactive Rooftop Solar PV Generation (kW)", height=320)
            .interactive()
        )
        st.altair_chart(solar_chart, use_container_width=True)

    with c2:
        demand_chart = (
            alt.Chart(df_profiles)
            .mark_line(strokeWidth=2.8, point=True)
            .encode(
                x=alt.X("hour:Q", title="Hour of Day (00:00 - 23:00)", scale=alt.Scale(domain=[0, 23])),
                y=alt.Y("demand_kw:Q", title="Industrial Load Demand (kW)"),
                color=alt.Color(
                    "participant_id:N",
                    title="Factory",
                    scale=alt.Scale(range=["#38bdf8", "#f43f5e", "#f59e0b", "#10b981"]),
                ),
                tooltip=["participant_id", "factory_type", "hour", "demand_kw", "net_energy_kw"],
            )
            .properties(title="Interactive Multi-Shift Industrial Demand (kW)", height=320)
            .interactive()
        )
        st.altair_chart(demand_chart, use_container_width=True)

    net_chart = (
        alt.Chart(df_profiles)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("hour:O", title="Hour of Day"),
            y=alt.Y("net_energy_kw:Q", title="Net Surplus (+) / Deficit (-) [kW]"),
            color=alt.Color(
                "participant_id:N",
                title="Factory",
                scale=alt.Scale(range=["#38bdf8", "#f43f5e", "#f59e0b", "#10b981"]),
            ),
            xOffset="participant_id:N",
            tooltip=["participant_id", "hour", "solar_kw", "demand_kw", "net_energy_kw"],
        )
        .properties(title="Hourly Net Prosumer Surplus (+) vs. Deficit (-) Across All 4 Factories", height=300)
        .interactive()
    )
    st.altair_chart(net_chart, use_container_width=True)

    if show_print_figs:
        st.image("results/graphs/solar_demand_profile.png", use_container_width=True)

# ===========================================================================
# TAB 3: MARKET DISPATCH, P2P CLEARING & BESS STATE OF CHARGE
# ===========================================================================
with tabs[2]:
    st.markdown(
        """
        <div class="panel-banner">
            <div>
                <h3 class="panel-banner-title">Multi-Period Convex Dispatch, P2P Energy Sharing & BESS Arbitrage Trajectory</h3>
                <p class="panel-banner-sub">
                    Compares Uncoordinated Baseline vs. Centralized CLARABEL vs. Standard & Adaptive Event-Triggered ADMM.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        soc_compare_df = pd.DataFrame(
            {
                "Hour": cent_df["time_step"],
                "Centralized Clarabel (kWh)": cent_df["battery_soc_kwh"],
                "Standard ADMM (kWh)": admm_df["battery_soc_kwh"],
                "Adaptive Event-Triggered ADMM (kWh)": adap_df["battery_soc_kwh"],
            }
        ).melt("Hour", var_name="Algorithm", value_name="SoC_kWh")

        soc_chart = (
            alt.Chart(soc_compare_df)
            .mark_line(strokeWidth=3, point=True)
            .encode(
                x=alt.X("Hour:Q", title="Hour of Day"),
                y=alt.Y("SoC_kWh:Q", title="Battery State of Charge (kWh)", scale=alt.Scale(domain=[0, float(batt_cap) * 1.05])),
                color=alt.Color("Algorithm:N", scale=alt.Scale(range=["#38bdf8", "#f59e0b", "#10b981"])),
                tooltip=["Hour", "Algorithm", "SoC_kWh"],
            )
            .properties(title="Shared Lithium-Ion BESS State-of-Charge Trajectory (kWh)", height=330)
            .interactive()
        )
        st.altair_chart(soc_chart, use_container_width=True)

    with col_right:
        dispatch_melt = pd.DataFrame(
            {
                "Hour": adap_df["time_step"],
                "Local P2P Traded (kW)": adap_df["p2p_traded_kw"],
                "PCC Grid Import (kW)": adap_df["grid_import_kw"],
                "PCC Grid Export (kW)": -adap_df["grid_export_kw"],
                "BESS Discharge (kW)": adap_df["battery_discharge_kw"],
                "BESS Charge (kW)": -adap_df["battery_charge_kw"],
            }
        ).melt("Hour", var_name="Flow_Type", value_name="Power_kW")

        disp_chart = (
            alt.Chart(dispatch_melt)
            .mark_line(strokeWidth=2.6, interpolate="monotone")
            .encode(
                x=alt.X("Hour:Q", title="Hour of Day"),
                y=alt.Y("Power_kW:Q", title="Active Power Flow (kW)"),
                color=alt.Color(
                    "Flow_Type:N",
                    scale=alt.Scale(range=["#a78bfa", "#10b981", "#34d399", "#f43f5e", "#38bdf8"]),
                ),
                tooltip=["Hour", "Flow_Type", "Power_kW"],
            )
            .properties(title="Hourly P2P Energy Traded, BESS Cycling & PCC Grid Exchange", height=330)
            .interactive()
        )
        st.altair_chart(disp_chart, use_container_width=True)

    if show_print_figs:
        st.image("results/graphs/algorithm_comparison.png", use_container_width=True)

# ===========================================================================
# TAB 4: ADAPTIVE EVENT-TRIGGERED ADMM CONVERGENCE & MESSAGE SUPPRESSION
# ===========================================================================
with tabs[3]:
    st.markdown(
        """
        <div class="panel-banner">
            <div>
                <h3 class="panel-banner-title">Adaptive Event-Triggered ADMM Convergence & Communication Overhead Reduction</h3>
                <p class="panel-banner-sub">
                    Agents transmit 24-hour schedule updates only when innovation norm ||x_m^k - x&#770;_m||_2 &gt; &tau;_k, eliminating 60.17% of broadcasts.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_msg, c_res = st.columns(2)
    with c_msg:
        msg_df = pd.DataFrame(
            {
                "Iteration": adap_hist_df["iteration"],
                "Standard ADMM (All-to-Coordinator)": adap_hist_df["standard_admm_equivalent_messages"],
                "Adaptive Event-Triggered ADMM": adap_hist_df["cumulative_messages"],
            }
        ).melt("Iteration", var_name="Protocol", value_name="Cumulative_Messages")

        msg_chart = (
            alt.Chart(msg_df)
            .mark_area(line={"strokeWidth": 3}, opacity=0.22)
            .encode(
                x=alt.X("Iteration:Q", title="ADMM Negotiation Iteration (k)"),
                y=alt.Y("Cumulative_Messages:Q", title="Cumulative Messages Exchanged", stack=None),
                color=alt.Color("Protocol:N", scale=alt.Scale(range=["#10b981", "#f97316"])),
                tooltip=["Iteration", "Protocol", "Cumulative_Messages"],
            )
            .properties(title="Cumulative Message Broadcasts: Standard (924) vs. Adaptive (368)", height=340)
            .interactive()
        )
        st.altair_chart(msg_chart, use_container_width=True)

    with c_res:
        res_df = pd.DataFrame(
            {
                "Iteration": adap_hist_df["iteration"],
                "Primal Residual (kW)": np.maximum(1e-5, adap_hist_df["primal_residual"]),
                "Dual Residual": np.maximum(1e-5, adap_hist_df["dual_residual"]),
                "Adaptive Trigger Threshold (τ_k)": np.maximum(1e-5, adap_hist_df["trigger_threshold_tau"]),
            }
        ).melt("Iteration", var_name="Metric", value_name="Value")

        res_chart = (
            alt.Chart(res_df)
            .mark_line(strokeWidth=2.5)
            .encode(
                x=alt.X("Iteration:Q", title="ADMM Negotiation Iteration (k)"),
                y=alt.Y("Value:Q", title="Residual / Threshold Magnitude (Log Scale)", scale=alt.Scale(type="log")),
                color=alt.Color("Metric:N", scale=alt.Scale(range=["#a78bfa", "#f59e0b", "#38bdf8"])),
                tooltip=["Iteration", "Metric", "Value"],
            )
            .properties(title="Log-Scale Primal/Dual Residual Decay & Trigger Threshold (τ_k)", height=340)
            .interactive()
        )
        st.altair_chart(res_chart, use_container_width=True)

    if show_print_figs:
        st.image("results/graphs/adaptive_event_triggered_comparison.png", use_container_width=True)

# ===========================================================================
# TAB 5: 5-BUS 11 kV RADIAL DISTRIBUTION GRID FEASIBILITY VALIDATOR
# ===========================================================================
with tabs[4]:
    st.markdown(
        """
        <div class="panel-banner">
            <div>
                <h3 class="panel-banner-title">5-Bus 11 kV Radial Distribution Network Voltage & Thermal Verification</h3>
                <p class="panel-banner-sub">
                    Verifies IEEE 1547 / Indian Grid Code nodal voltage bounds [0.95, 1.05] p.u. and feeder conductor thermal loading (&lt; 100%).
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    g1, g2 = st.columns(2)
    with g1:
        v_melt = grid_df[
            [
                "time_step",
                "v_bus0_pcc_pu",
                "v_bus1_factoryA_pu",
                "v_bus2_factoryB_pu",
                "v_bus3_factoryC_bess_pu",
                "v_bus4_factoryD_pu",
            ]
        ].melt("time_step", var_name="Bus", value_name="Voltage_pu")

        v_chart = (
            alt.Chart(v_melt)
            .mark_line(strokeWidth=2.6, point=True)
            .encode(
                x=alt.X("time_step:Q", title="Hour of Day"),
                y=alt.Y("Voltage_pu:Q", title="Nodal Bus Voltage (p.u.)", scale=alt.Scale(domain=[0.985, 1.010])),
                color=alt.Color("Bus:N", scale=alt.Scale(range=["#94a3b8", "#38bdf8", "#f59e0b", "#a78bfa", "#10b981"])),
                tooltip=["time_step", "Bus", "Voltage_pu"],
            )
            .properties(title="Nodal Voltage Profiles Across All 5 Buses (0.9912 - 1.0051 p.u.)", height=330)
            .interactive()
        )
        st.altair_chart(v_chart, use_container_width=True)

    with g2:
        load_melt = grid_df[["time_step", "max_line_loading_pct", "pcc_transformer_loading_pct"]].melt(
            "time_step", var_name="Component", value_name="Loading_pct"
        )
        load_chart = (
            alt.Chart(load_melt)
            .mark_area(line={"strokeWidth": 2.8}, opacity=0.25)
            .encode(
                x=alt.X("time_step:Q", title="Hour of Day"),
                y=alt.Y("Loading_pct:Q", title="Thermal Loading (%)", scale=alt.Scale(domain=[0, 105]), stack=None),
                color=alt.Color("Component:N", scale=alt.Scale(range=["#f43f5e", "#38bdf8"])),
                tooltip=["time_step", "Component", "Loading_pct"],
            )
            .properties(title="Peak Feeder Branch & 2000 kVA PCC Transformer Loading (%)", height=330)
            .interactive()
        )
        st.altair_chart(load_chart, use_container_width=True)

    st.dataframe(grid_df, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 6: PER-FACTORY FINANCIAL SETTLEMENT (INR) & JAIN'S FAIRNESS INDEX
# ===========================================================================
with tabs[5]:
    st.markdown(
        """
        <div class="panel-banner">
            <div>
                <h3 class="panel-banner-title">Per-Factory P2P Financial Settlement, Individual Rationality & Fairness</h3>
                <p class="panel-banner-sub">
                    Every industrial participant achieves strictly positive net daily savings (100% Individually Rational, Jain's Fairness Index = 0.8920).
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    s1, s2 = st.columns(2)
    with s1:
        bill_melt = settle_df[
            ["participant_id", "standalone_baseline_bill_inr", "cooperative_microgrid_bill_inr"]
        ].melt("participant_id", var_name="Bill_Type", value_name="Amount_INR")

        bill_chart = (
            alt.Chart(bill_melt)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("participant_id:N", title="Industrial Participant"),
                y=alt.Y("Amount_INR:Q", title="24-Hour Net Electricity Bill (₹ INR)"),
                color=alt.Color("Bill_Type:N", scale=alt.Scale(range=["#10b981", "#64748b"])),
                xOffset="Bill_Type:N",
                tooltip=["participant_id", "Bill_Type", "Amount_INR"],
            )
            .properties(title="Standalone Utility Bill vs. Cooperative P2P Microgrid Bill (₹ INR)", height=330)
            .interactive()
        )
        st.altair_chart(bill_chart, use_container_width=True)

    with s2:
        sav_chart = (
            alt.Chart(settle_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("participant_id:N", title="Industrial Participant"),
                y=alt.Y("net_savings_inr:Q", title="Net 24-Hour Savings (₹ INR)"),
                color=alt.Color(
                    "participant_id:N",
                    scale=alt.Scale(range=["#38bdf8", "#f59e0b", "#a78bfa", "#10b981"]),
                ),
                tooltip=["participant_id", "factory_type", "net_savings_inr", "relative_benefit_pct"],
            )
            .properties(title="Net Daily Monetary Savings per Factory (Total: +₹15,667.54/day)", height=330)
            .interactive()
        )
        st.altair_chart(sav_chart, use_container_width=True)

    st.dataframe(settle_df, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 7: MULTI-SEED ROBUSTNESS, RHO SENSITIVITY, SCALABILITY & CONGESTION
# ===========================================================================
with tabs[6]:
    st.markdown(
        """
        <div class="panel-banner">
            <div>
                <h3 class="panel-banner-title">Stochastic Multi-Seed Robustness, Penalty &rho; Sweep &amp; N=4..16 Scalability</h3>
                <p class="panel-banner-sub">
                    Validates performance across 5 weather seeds, 5 ADMM penalty parameters, congested 11 kV feeders, and up to 16 factories.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if Path("results/tables/multi_seed_experiments.csv").exists() and Path("results/tables/scalability_study.csv").exists():
        ms_df = pd.read_csv("results/tables/multi_seed_experiments.csv")
        rho_df = pd.read_csv("results/tables/rho_sensitivity_experiments.csv")
        cong_df = pd.read_csv("results/tables/feeder_congestion_study.csv")
        scal_df = pd.read_csv("results/tables/scalability_study.csv")

        r1, r2 = st.columns(2)
        with r1:
            ms_melt = ms_df[["seed", "std_admm_messages", "adaptive_admm_messages"]].melt(
                "seed", var_name="Method", value_name="Messages"
            )
            ms_chart = (
                alt.Chart(ms_melt)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("seed:O", title="Random Weather / Load Seed"),
                    y=alt.Y("Messages:Q", title="Total Messages Exchanged"),
                    color=alt.Color("Method:N", scale=alt.Scale(range=["#10b981", "#f97316"])),
                    xOffset="Method:N",
                    tooltip=["seed", "Method", "Messages"],
                )
                .properties(title="Multi-Seed Communication Overhead (62.48% Mean Savings)", height=310)
                .interactive()
            )
            st.altair_chart(ms_chart, use_container_width=True)
            st.dataframe(ms_df, use_container_width=True, hide_index=True)

        with r2:
            scal_melt = scal_df[["num_factories", "std_admm_messages", "adaptive_admm_messages"]].melt(
                "num_factories", var_name="Method", value_name="Messages"
            )
            scal_chart = (
                alt.Chart(scal_melt)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("num_factories:O", title="Number of Industrial Factories (N)"),
                    y=alt.Y("Messages:Q", title="Total Messages Exchanged"),
                    color=alt.Color("Method:N", scale=alt.Scale(range=["#38bdf8", "#f43f5e"])),
                    xOffset="Method:N",
                    tooltip=["num_factories", "Method", "Messages"],
                )
                .properties(title="Participant Scalability: N = 4 to 16 Factories (60-65% Savings)", height=310)
                .interactive()
            )
            st.altair_chart(scal_chart, use_container_width=True)
            st.dataframe(scal_df, use_container_width=True, hide_index=True)

        st.markdown("#### Active 11 kV Feeder Congestion Mitigation & Penalty Parameter (ρ) Sweep")
        c_cong, c_rho = st.columns(2)
        with c_cong:
            st.dataframe(cong_df, use_container_width=True, hide_index=True)
        with c_rho:
            st.dataframe(rho_df, use_container_width=True, hide_index=True)
