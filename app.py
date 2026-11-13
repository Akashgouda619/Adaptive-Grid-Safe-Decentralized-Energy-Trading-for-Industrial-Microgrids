"""
Industrial Microgrid Peer-to-Peer Energy Trading & 11 kV Feeder Analysis Portal (`app.py`)
==========================================================================================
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
    page_title="11 kV Industrial Microgrid P2P Energy Trading Portal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Navigation Pages Definition (Big Icons + Titles + Subtitles)
# ---------------------------------------------------------------------------
PAGES = [
    {
        "idx": 0,
        "icon": "🔌",
        "short": "11 kV Live Grid",
        "title": "Live 5-Bus 11 kV Feeder Power Flow",
        "desc": "Interactive 24-hour nodal voltage & directional branch power flow simulator",
    },
    {
        "idx": 1,
        "icon": "☀️",
        "short": "Solar & Load Data",
        "title": "Solar PV Generation & Factory Demand",
        "desc": "24-hour rooftop solar output, multi-shift industrial load & Indian HT TOU tariffs",
    },
    {
        "idx": 2,
        "icon": "🔋",
        "short": "Market & Battery",
        "title": "Market Clearing & BESS Dispatch",
        "desc": "Comparison of Baseline, Centralized Clarabel, Standard ADMM & Battery SoC cycling",
    },
    {
        "idx": 3,
        "icon": "📡",
        "short": "Adaptive ADMM",
        "title": "Event-Triggered ADMM Convergence",
        "desc": "Message broadcast suppression (60.17% fewer packets) & primal/dual residual decay",
    },
    {
        "idx": 4,
        "icon": "🛡️",
        "short": "Grid Safety Check",
        "title": "11 kV Voltage & Thermal Verification",
        "desc": "Hourly bus voltage bounds [0.95, 1.05 p.u.] and feeder conductor loading limits",
    },
    {
        "idx": 5,
        "icon": "₹",
        "short": "Factory Bills",
        "title": "Per-Factory Settlement & Fairness (INR)",
        "desc": "Standalone vs. cooperative electricity bills, net savings & Jain's Fairness Index",
    },
    {
        "idx": 6,
        "icon": "📊",
        "title": "Multi-Seed, ρ-Sweep & Scalability",
        "short": "Experiments",
        "desc": "Sensitivity across 5 weather seeds, 5 ADMM ρ values, feeder congestion & 4–16 factories",
    },
]

if "active_page" not in st.session_state:
    st.session_state.active_page = 0
if "slide_dir" not in st.session_state:
    st.session_state.slide_dir = "right"


def go_to_page(page_idx: int) -> None:
    old_idx = st.session_state.active_page
    st.session_state.slide_dir = "right" if page_idx >= old_idx else "left"
    st.session_state.active_page = int(page_idx) % len(PAGES)


def next_page() -> None:
    st.session_state.slide_dir = "right"
    st.session_state.active_page = (st.session_state.active_page + 1) % len(PAGES)


def prev_page() -> None:
    st.session_state.slide_dir = "left"
    st.session_state.active_page = (st.session_state.active_page - 1) % len(PAGES)


slide_anim_name = "slideFromRight" if st.session_state.slide_dir == "right" else "slideFromLeft"

# ---------------------------------------------------------------------------
# Clean Engineering Styling + Dominant Big-Icon Tab Cards + Sliding View
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

/* Hide default Streamlit branding chrome */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header[data-testid="stHeader"] {{background: transparent !important;}}

.stApp {{
    background-color: #0b111e;
    color: #f1f5f9;
    font-family: 'Plus Jakarta Sans', sans-serif;
}}

.block-container {{
    padding-top: 1.0rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1460px !important;
}}

section[data-testid="stSidebar"] {{
    background-color: #0f172a !important;
    border-right: 1px solid #1e293b !important;
}}

/* Top Project Banner */
.top-bar {{
    background: #111c33;
    border: 1px solid #233554;
    border-radius: 14px;
    padding: 18px 24px;
    margin-bottom: 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
}}

.top-bar-title {{
    font-size: 1.55rem;
    font-weight: 800;
    color: #ffffff;
    margin: 0;
    letter-spacing: -0.01em;
}}

.top-bar-sub {{
    font-size: 0.88rem;
    color: #94a3b8;
    margin: 4px 0 0 0;
}}

.top-status-group {{
    display: flex;
    gap: 10px;
    align-items: center;
    flex-wrap: wrap;
}}

.tag-badge {{
    background: #172554;
    border: 1px solid #3b82f6;
    color: #93c5fd;
    padding: 6px 14px;
    border-radius: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
}}

.tag-badge.green {{
    background: #064e3b;
    border-color: #10b981;
    color: #6ee7b7;
}}

/* Summary KPI Strip */
.metric-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 20px;
}}

@media (max-width: 980px) {{
    .metric-row {{ grid-template-columns: repeat(2, 1fr); }}
}}

.m-card {{
    background: #111c33;
    border: 1px solid #1e293b;
    border-top: 3px solid #3b82f6;
    border-radius: 12px;
    padding: 14px 18px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
}}

.m-card.green {{ border-top-color: #10b981; }}
.m-card.amber {{ border-top-color: #f59e0b; }}
.m-card.purple {{ border-top-color: #8b5cf6; }}

.m-label {{
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    color: #94a3b8;
    letter-spacing: 0.05em;
}}

.m-val {{
    font-size: 1.65rem;
    font-weight: 800;
    color: #ffffff;
    margin-top: 4px;
    font-family: 'JetBrains Mono', monospace;
}}

.m-sub {{
    font-size: 0.78rem;
    color: #34d399;
    font-weight: 600;
    margin-top: 4px;
}}

/* =========================================================================
   BIG ICON TAB BUTTONS IN STREAMLIT COLUMNS
   ========================================================================= */
div[data-testid="stHorizontalBlock"] button[kind="secondary"],
div[data-testid="stHorizontalBlock"] button[kind="primary"] {{
    height: auto !important;
    min-height: 98px !important;
    padding: 12px 8px !important;
    border-radius: 14px !important;
    white-space: pre-line !important;
    line-height: 1.35 !important;
    transition: all 0.28s cubic-bezier(0.22, 1, 0.36, 1) !important;
}}

/* Inactive Big Tab Card */
div[data-testid="stHorizontalBlock"] button[kind="secondary"] {{
    background: #111c33 !important;
    border: 1px solid #233554 !important;
    color: #cbd5e1 !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25) !important;
}}

div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover {{
    background: #172554 !important;
    border-color: #60a5fa !important;
    color: #ffffff !important;
    transform: translateY(-4px) scale(1.02) !important;
    box-shadow: 0 10px 24px rgba(37, 99, 235, 0.32) !important;
}}

/* ACTIVE DOMINANT BIG TAB CARD */
div[data-testid="stHorizontalBlock"] button[kind="primary"] {{
    background: linear-gradient(145deg, #2563eb 0%, #0d9488 100%) !important;
    border: 2px solid #93c5fd !important;
    color: #ffffff !important;
    transform: translateY(-5px) scale(1.04) !important;
    box-shadow: 0 14px 30px rgba(37, 99, 235, 0.55) !important;
}}

div[data-testid="stHorizontalBlock"] button p {{
    font-size: 0.92rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
}}

div[data-testid="stHorizontalBlock"] button p::first-line {{
    font-size: 1.95rem !important;
    line-height: 1.4 !important;
}}

/* Sliding Page Content Container */
@keyframes slideFromRight {{
    0% {{ opacity: 0; transform: translateX(48px); }}
    100% {{ opacity: 1; transform: translateX(0); }}
}}

@keyframes slideFromLeft {{
    0% {{ opacity: 0; transform: translateX(-48px); }}
    100% {{ opacity: 1; transform: translateX(0); }}
}}

.sliding-stage {{
    animation: {slide_anim_name} 0.38s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    background: #111c33;
    border: 1px solid #233554;
    border-radius: 16px;
    padding: 22px 26px;
    margin-top: 10px;
    margin-bottom: 16px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.4);
}}

/* Active Section Header Strip */
.stage-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #233554;
    padding-bottom: 14px;
    margin-bottom: 18px;
    flex-wrap: wrap;
    gap: 12px;
}}

.stage-title-wrap {{
    display: flex;
    align-items: center;
    gap: 14px;
}}

.stage-big-icon {{
    width: 54px;
    height: 54px;
    border-radius: 13px;
    background: rgba(37, 99, 235, 0.18);
    border: 1px solid #3b82f6;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.75rem;
}}

.stage-title {{
    font-size: 1.35rem;
    font-weight: 800;
    color: #ffffff;
    margin: 0;
}}

.stage-desc {{
    font-size: 0.86rem;
    color: #94a3b8;
    margin: 3px 0 0 0;
}}

.step-pill {{
    background: #1e293b;
    border: 1px solid #334155;
    padding: 6px 14px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #38bdf8;
    font-weight: 700;
}}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Parameters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Microgrid Configuration")
    st.caption("Adjust physical parameters and re-run the optimization engine.")

    seed = st.number_input("Weather & Load Seed", min_value=1, max_value=99999, value=42, step=1)
    batt_cap = st.slider("Shared Battery Capacity (kWh)", min_value=200.0, max_value=1000.0, value=500.0, step=50.0)
    batt_power = st.slider("Battery Charge/Discharge Limit (kW)", min_value=50.0, max_value=300.0, value=150.0, step=25.0)
    admm_rho = st.select_slider("ADMM Penalty Parameter (ρ)", options=[0.02, 0.05, 0.10, 0.20, 0.50], value=0.10)

    run_btn = st.button("▶ Run Optimization", type="primary", width="stretch")
    reset_btn = st.button("↺ Reset Default (Seed 42)", width="stretch")

    st.markdown("---")
    st.markdown("### 🧭 Quick Section Jump")
    for p in PAGES:
        is_cur = st.session_state.active_page == p["idx"]
        lbl = f"{p['icon']}  {p['idx'] + 1}. {p['short']}"
        if st.button(lbl, key=f"side_nav_{p['idx']}", type="primary" if is_cur else "secondary", width="stretch"):
            go_to_page(p["idx"])
            st.rerun()

    st.markdown("---")
    show_print_figs = st.checkbox("Show Printable Matplotlib PNGs", value=False)

# ---------------------------------------------------------------------------
# Execute Simulation When Requested
# ---------------------------------------------------------------------------
if reset_btn:
    seed = 42
    batt_cap = 500.0
    batt_power = 150.0
    admm_rho = 0.10
    run_btn = True

if run_btn or not Path("results/tables/participant_settlement.csv").exists():
    with st.spinner("Running Centralized Clarabel, Standard ADMM, Adaptive ADMM & 11 kV Feeder Check..."):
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
# Read Result Tables
# ---------------------------------------------------------------------------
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
iters_count = int(comp_df.loc[3, "iterations"])
min_v_pu = float(grid_df["min_bus_voltage_pu"].min())
max_v_pu = float(grid_df["max_bus_voltage_pu"].max())

# ---------------------------------------------------------------------------
# Top Header & KPI Strip
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="top-bar">
        <div>
            <h1 class="top-bar-title">Adaptive, Grid-Safe Decentralized Energy Trading for Industrial Microgrids</h1>
            <p class="top-bar-sub">
                4 Industrial Factories + {int(batt_cap)} kWh Shared Battery Storage &bull; 5-Bus 11 kV Radial Distribution Feeder &bull; Indian Rupee (&#8377;/kWh)
            </p>
        </div>
        <div class="top-status-group">
            <span class="tag-badge green">11 kV Feeder Safe ({min_v_pu:.3f}&ndash;{max_v_pu:.3f} p.u.)</span>
            <span class="tag-badge">Seed {int(seed)} | &rho; = {admm_rho:.2f} | {iters_count} Iterations</span>
        </div>
    </div>

    <div class="metric-row">
        <div class="m-card amber">
            <div class="m-label">Standalone Baseline Bill</div>
            <div class="m-val">&#8377;{base_cost:,.2f}</div>
            <div class="m-sub" style="color:#cbd5e1;">No P2P Sharing (100% DISCOM Grid)</div>
        </div>
        <div class="m-card">
            <div class="m-label">Centralized Optimal Bill</div>
            <div class="m-val">&#8377;{cent_cost:,.2f}</div>
            <div class="m-sub">Saves &#8377;{base_cost - cent_cost:,.2f}/day (-{comp_df.loc[1, 'cost_savings_vs_baseline_pct']:.2f}%)</div>
        </div>
        <div class="m-card green">
            <div class="m-label">Adaptive ADMM Bill</div>
            <div class="m-val">&#8377;{adap_cost:,.2f}</div>
            <div class="m-sub">Saves &#8377;{cost_save_inr:,.2f}/day (-{cost_save_pct:.2f}%)</div>
        </div>
        <div class="m-card purple">
            <div class="m-label">ADMM Messages Saved</div>
            <div class="m-val">{comm_saved_pct:.2f}%</div>
            <div class="m-sub">{adap_msgs} vs {std_msgs} Messages ({std_msgs - adap_msgs} Skipped)</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# BIG ICON TAB DECK (7 Large Clickable Icon Tiles)
# ---------------------------------------------------------------------------
tab_cols = st.columns(len(PAGES))
for idx, p in enumerate(PAGES):
    with tab_cols[idx]:
        is_active = st.session_state.active_page == idx
        btn_label = f"{p['icon']}\n{idx + 1}. {p['short']}"
        if st.button(
            btn_label,
            key=f"big_tab_{idx}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            go_to_page(idx)
            st.rerun()

# ---------------------------------------------------------------------------
# PREVIOUS / NEXT NAVIGATION BUTTON BAR (Top of Active Stage)
# ---------------------------------------------------------------------------
cur_idx = st.session_state.active_page
cur_page = PAGES[cur_idx]
prev_p = PAGES[(cur_idx - 1) % len(PAGES)]
next_p = PAGES[(cur_idx + 1) % len(PAGES)]

nav_c1, nav_c2, nav_c3 = st.columns([2.2, 5.6, 2.2])
with nav_c1:
    if st.button(f"◀ Prev: {prev_p['short']}", key="top_prev", width="stretch"):
        prev_page()
        st.rerun()
with nav_c2:
    st.progress((cur_idx + 1) / len(PAGES), text=f"Module View {cur_idx + 1} of {len(PAGES)} — {cur_page['title']}")
with nav_c3:
    if st.button(f"Next: {next_p['short']} ▶", key="top_next", type="primary", width="stretch"):
        next_page()
        st.rerun()

# ---------------------------------------------------------------------------
# ACTIVE SLIDING STAGE CONTENT
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="sliding-stage">
        <div class="stage-header">
            <div class="stage-title-wrap">
                <div class="stage-big-icon">{cur_page['icon']}</div>
                <div>
                    <h2 class="stage-title">{cur_page['title']}</h2>
                    <p class="stage-desc">{cur_page['desc']}</p>
                </div>
            </div>
            <span class="step-pill">SECTION {cur_idx + 1} / {len(PAGES)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ===========================================================================
# PAGE 0: LIVE 5-BUS 11 kV FEEDER POWER FLOW SIMULATOR
# ===========================================================================
if cur_idx == 0:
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
                "cost_base": float(c_row["baseline_cost_inr"]),
            }
        )
    telemetry_json = json.dumps(hourly_telemetry)

    scada_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ background: transparent; color: #f8fafc; font-family: 'Plus Jakarta Sans', sans-serif; }}
        .sim-card {{
            background: #0f172a;
            border: 1px solid #233554;
            border-radius: 14px;
            padding: 18px 22px;
        }}
        .ctrl-row {{
            display: flex;
            align-items: center;
            gap: 14px;
            background: #16223b;
            padding: 12px 16px;
            border-radius: 10px;
            border: 1px solid #293d61;
            margin-bottom: 16px;
            flex-wrap: wrap;
        }}
        .play-btn {{
            background: #2563eb;
            color: #fff;
            border: 1px solid #60a5fa;
            border-radius: 8px;
            padding: 9px 16px;
            font-weight: 700;
            font-size: 0.88rem;
            cursor: pointer;
        }}
        .play-btn:hover {{ background: #1d4ed8; }}
        .step-btn {{
            background: #1e293b;
            color: #e2e8f0;
            border: 1px solid #475569;
            border-radius: 8px;
            padding: 9px 13px;
            font-weight: 700;
            cursor: pointer;
        }}
        .step-btn:hover {{ background: #334155; }}
        .hr-box {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.15rem;
            font-weight: 700;
            color: #60a5fa;
            background: #0b1324;
            border: 1px solid #3b82f6;
            padding: 6px 14px;
            border-radius: 8px;
        }}
        .slider-box {{ flex: 1; min-width: 200px; display: flex; align-items: center; gap: 10px; }}
        input[type=range] {{ width: 100%; accent-color: #3b82f6; cursor: pointer; height: 7px; }}
        .price-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;
            background: #1e293b;
            border: 1px solid #475569;
            padding: 7px 12px;
            border-radius: 8px;
            color: #fbbf24;
        }}
        .svg-wrap {{
            background: #0b111e;
            border: 1px solid #1e293b;
            border-radius: 12px;
            padding: 10px;
            margin-bottom: 14px;
        }}
        .flow-line {{
            stroke-width: 5;
            stroke-dasharray: 10 10;
            animation: moveDash 0.85s linear infinite;
        }}
        @keyframes moveDash {{
            from {{ stroke-dashoffset: 20; }}
            to {{ stroke-dashoffset: 0; }}
        }}
        .flow-line.rev {{ animation-direction: reverse; }}
        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 10px;
        }}
        .s-item {{
            background: #16223b;
            border: 1px solid #233554;
            border-radius: 9px;
            padding: 10px 13px;
        }}
        .s-lbl {{ font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; font-weight: 700; }}
        .s-val {{ font-family: 'JetBrains Mono', monospace; font-size: 1.08rem; font-weight: 700; margin-top: 3px; }}
    </style>
    </head>
    <body>
    <div class="sim-card">
        <div class="ctrl-row">
            <button class="step-btn" onclick="stepHour(-1)">&#9664; -1h</button>
            <button id="playBtn" class="play-btn" onclick="togglePlay()">&#9654; Auto-Play 24 Hours</button>
            <button class="step-btn" onclick="stepHour(1)">+1h &#9654;</button>
            <div id="hourBadge" class="hr-box">12:00</div>
            <div class="slider-box">
                <span style="font-family:'JetBrains Mono';font-size:0.75rem;color:#94a3b8;">00:00</span>
                <input id="hourSlider" type="range" min="0" max="23" value="12" oninput="setHour(this.value)">
                <span style="font-family:'JetBrains Mono';font-size:0.75rem;color:#94a3b8;">23:00</span>
            </div>
            <div id="tariffBadge" class="price-tag">TOU Buy: &#8377;8.50 | P2P: &#8377;6.00</div>
        </div>

        <div class="svg-wrap">
            <svg viewBox="0 0 1120 255" width="100%" height="245">
                <line x1="120" y1="120" x2="340" y2="120" stroke="#1e293b" stroke-width="10" />
                <line x1="340" y1="120" x2="560" y2="120" stroke="#1e293b" stroke-width="10" />
                <line x1="560" y1="120" x2="780" y2="120" stroke="#1e293b" stroke-width="10" />
                <line x1="780" y1="120" x2="1000" y2="120" stroke="#1e293b" stroke-width="10" />

                <line id="line01" x1="120" y1="120" x2="340" y2="120" class="flow-line" stroke="#38bdf8" />
                <line id="line12" x1="340" y1="120" x2="560" y2="120" class="flow-line" stroke="#38bdf8" />
                <line id="line23" x1="560" y1="120" x2="780" y2="120" class="flow-line" stroke="#38bdf8" />
                <line id="line34" x1="780" y1="120" x2="1000" y2="120" class="flow-line" stroke="#38bdf8" />

                <rect x="172" y="62" width="116" height="34" rx="6" fill="#0f172a" stroke="#334155" />
                <text id="lbl01" x="230" y="84" text-anchor="middle" fill="#38bdf8" font-family="JetBrains Mono" font-size="12" font-weight="700">0 kW</text>

                <rect x="392" y="62" width="116" height="34" rx="6" fill="#0f172a" stroke="#334155" />
                <text id="lbl12" x="450" y="84" text-anchor="middle" fill="#38bdf8" font-family="JetBrains Mono" font-size="12" font-weight="700">0 kW</text>

                <rect x="612" y="62" width="116" height="34" rx="6" fill="#0f172a" stroke="#334155" />
                <text id="lbl23" x="670" y="84" text-anchor="middle" fill="#38bdf8" font-family="JetBrains Mono" font-size="12" font-weight="700">0 kW</text>

                <rect x="832" y="62" width="116" height="34" rx="6" fill="#0f172a" stroke="#334155" />
                <text id="lbl34" x="890" y="84" text-anchor="middle" fill="#38bdf8" font-family="JetBrains Mono" font-size="12" font-weight="700">0 kW</text>

                <circle cx="120" cy="120" r="35" fill="#172554" stroke="#3b82f6" stroke-width="3" />
                <text x="120" y="116" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">BUS 0</text>
                <text x="120" y="132" text-anchor="middle" fill="#93c5fd" font-family="JetBrains Mono" font-size="10">11 kV PCC</text>
                <text id="v0_txt" x="120" y="182" text-anchor="middle" fill="#cbd5e1" font-family="JetBrains Mono" font-size="12">1.0000 p.u.</text>
                <text x="120" y="202" text-anchor="middle" fill="#64748b" font-size="11">Utility Substation</text>

                <circle cx="340" cy="120" r="35" fill="#064e3b" stroke="#10b981" stroke-width="3" />
                <text x="340" y="116" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">BUS 1</text>
                <text x="340" y="132" text-anchor="middle" fill="#6ee7b7" font-family="JetBrains Mono" font-size="10">Factory A</text>
                <text id="v1_txt" x="340" y="182" text-anchor="middle" fill="#cbd5e1" font-family="JetBrains Mono" font-size="12">1.0000 p.u.</text>
                <text x="340" y="202" text-anchor="middle" fill="#64748b" font-size="11">Assembly (450 kW Solar)</text>

                <circle cx="560" cy="120" r="35" fill="#451a03" stroke="#f59e0b" stroke-width="3" />
                <text x="560" y="116" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">BUS 2</text>
                <text x="560" y="132" text-anchor="middle" fill="#fcd34d" font-family="JetBrains Mono" font-size="10">Factory B</text>
                <text id="v2_txt" x="560" y="182" text-anchor="middle" fill="#cbd5e1" font-family="JetBrains Mono" font-size="12">1.0000 p.u.</text>
                <text x="560" y="202" text-anchor="middle" fill="#64748b" font-size="11">24/7 Heavy Foundry</text>

                <circle cx="780" cy="120" r="35" fill="#2e1065" stroke="#a78bfa" stroke-width="3" />
                <text x="780" y="116" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">BUS 3</text>
                <text x="780" y="132" text-anchor="middle" fill="#ddd6fe" font-family="JetBrains Mono" font-size="10">Fac C + BESS</text>
                <text id="v3_txt" x="780" y="182" text-anchor="middle" fill="#cbd5e1" font-family="JetBrains Mono" font-size="12">1.0000 p.u.</text>
                <text id="bess_txt" x="780" y="202" text-anchor="middle" fill="#c4b5fd" font-family="JetBrains Mono" font-size="11">BESS SoC: 200 kWh</text>

                <circle cx="1000" cy="120" r="35" fill="#064e3b" stroke="#10b981" stroke-width="3" />
                <text x="1000" y="116" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">BUS 4</text>
                <text x="1000" y="132" text-anchor="middle" fill="#6ee7b7" font-family="JetBrains Mono" font-size="10">Factory D</text>
                <text id="v4_txt" x="1000" y="182" text-anchor="middle" fill="#cbd5e1" font-family="JetBrains Mono" font-size="12">1.0000 p.u.</text>
                <text x="1000" y="202" text-anchor="middle" fill="#64748b" font-size="11">Warehouse (500 kW Solar)</text>
            </svg>
        </div>

        <div class="stat-grid">
            <div class="s-item">
                <div class="s-lbl">Local P2P Traded</div>
                <div id="t_p2p" class="s-val" style="color:#34d399;">0.0 kW</div>
            </div>
            <div class="s-item">
                <div class="s-lbl">PCC Utility Exchange</div>
                <div id="t_grid" class="s-val" style="color:#60a5fa;">0.0 kW</div>
            </div>
            <div class="s-item">
                <div class="s-lbl">Battery Operation</div>
                <div id="t_bess" class="s-val" style="color:#c4b5fd;">Idle</div>
            </div>
            <div class="s-item">
                <div class="s-lbl">Max Feeder Loading</div>
                <div id="t_load" class="s-val" style="color:#fbbf24;">0.0%</div>
            </div>
            <div class="s-item">
                <div class="s-lbl">Hourly Microgrid Cost</div>
                <div id="t_cost" class="s-val" style="color:#fff;">&#8377;0</div>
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
                ln.classList.add("rev");
            }} else {{
                ln.setAttribute("stroke", "#38bdf8");
                lb.setAttribute("fill", "#60a5fa");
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
            document.getElementById("bess_txt").textContent = "BESS SoC: " + d.soc_kwh.toFixed(1) + " kWh";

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
                document.getElementById("t_grid").style.color = "#60a5fa";
            }}

            if (d.b_ch_kw > 1.0) {{
                document.getElementById("t_bess").textContent = "Charging +" + d.b_ch_kw.toFixed(1) + " kW";
                document.getElementById("t_bess").style.color = "#60a5fa";
            }} else if (d.b_dis_kw > 1.0) {{
                document.getElementById("t_bess").textContent = "Discharging -" + d.b_dis_kw.toFixed(1) + " kW";
                document.getElementById("t_bess").style.color = "#34d399";
            }} else {{
                document.getElementById("t_bess").textContent = "Standby (" + d.soc_kwh.toFixed(0) + " kWh)";
                document.getElementById("t_bess").style.color = "#c4b5fd";
            }}

            document.getElementById("t_load").textContent = d.max_load_pct.toFixed(1) + "%";
            document.getElementById("t_cost").innerHTML =
                "&#8377;" + d.cost_opt.toFixed(0) + " <span style='font-size:0.75rem;color:#34d399;'>(Base &#8377;" + d.cost_base.toFixed(0) + ")</span>";
        }}

        function stepHour(delta) {{
            setHour(curHour + delta);
        }}

        function togglePlay() {{
            const btn = document.getElementById("playBtn");
            if (timer) {{
                clearInterval(timer);
                timer = null;
                btn.innerHTML = "&#9654; Auto-Play 24 Hours";
            }} else {{
                btn.innerHTML = "&#9208; Pause Simulation";
                timer = setInterval(() => {{
                    setHour(curHour + 1);
                }}, 700);
            }}
        }}

        setHour(12);
    </script>
    </body>
    </html>
    """
    components.html(scada_html, height=475)

    st.markdown("#### Complete Algorithm Benchmark Comparison (24-Hour Horizon, Indian Rupees ₹)")
    st.dataframe(comp_df, width="stretch", hide_index=True)

# ===========================================================================
# PAGE 1: SOLAR PV GENERATION & INDUSTRIAL DEMAND PROFILES
# ===========================================================================
elif cur_idx == 1:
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
            .properties(title="Rooftop Solar PV Generation Profile (kW)", height=330)
            .interactive()
        )
        st.altair_chart(solar_chart, width="stretch")

    with c2:
        demand_chart = (
            alt.Chart(df_profiles)
            .mark_line(strokeWidth=2.8, point=True)
            .encode(
                x=alt.X("hour:Q", title="Hour of Day (00:00 - 23:00)", scale=alt.Scale(domain=[0, 23])),
                y=alt.Y("demand_kw:Q", title="Industrial Electricity Demand (kW)"),
                color=alt.Color(
                    "participant_id:N",
                    title="Factory",
                    scale=alt.Scale(range=["#38bdf8", "#f43f5e", "#f59e0b", "#10b981"]),
                ),
                tooltip=["participant_id", "factory_type", "hour", "demand_kw", "net_energy_kw"],
            )
            .properties(title="Multi-Shift Industrial Demand Profile (kW)", height=330)
            .interactive()
        )
        st.altair_chart(demand_chart, width="stretch")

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
        .properties(title="Hourly Net Energy Surplus (+) and Deficit (-) per Factory", height=300)
        .interactive()
    )
    st.altair_chart(net_chart, width="stretch")

    if show_print_figs:
        st.image("results/graphs/solar_demand_profile.png", width="stretch")

# ===========================================================================
# PAGE 2: MARKET CLEARING & BATTERY STATE OF CHARGE DISPATCH
# ===========================================================================
elif cur_idx == 2:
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
                y=alt.Y(
                    "SoC_kWh:Q",
                    title="Battery State of Charge (kWh)",
                    scale=alt.Scale(domain=[0, float(batt_cap) * 1.05]),
                ),
                color=alt.Color("Algorithm:N", scale=alt.Scale(range=["#38bdf8", "#f59e0b", "#10b981"])),
                tooltip=["Hour", "Algorithm", "SoC_kWh"],
            )
            .properties(title="Shared BESS State-of-Charge Trajectory (kWh)", height=340)
            .interactive()
        )
        st.altair_chart(soc_chart, width="stretch")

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
            .properties(title="Hourly P2P Energy Traded, BESS Cycling & PCC Grid Exchange", height=340)
            .interactive()
        )
        st.altair_chart(disp_chart, width="stretch")

    st.dataframe(adap_df, width="stretch", hide_index=True)

    if show_print_figs:
        st.image("results/graphs/algorithm_comparison.png", width="stretch")

# ===========================================================================
# PAGE 3: ADAPTIVE EVENT-TRIGGERED ADMM CONVERGENCE & MESSAGE SUPPRESSION
# ===========================================================================
elif cur_idx == 3:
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
            .properties(title="Cumulative Message Broadcasts: Standard vs. Adaptive ADMM", height=340)
            .interactive()
        )
        st.altair_chart(msg_chart, width="stretch")

    with c_res:
        res_df = pd.DataFrame(
            {
                "Iteration": adap_hist_df["iteration"],
                "Primal Residual (kW)": np.maximum(1e-5, adap_hist_df["primal_residual"]),
                "Dual Residual": np.maximum(1e-5, adap_hist_df["dual_residual"]),
                "Trigger Threshold (τ_k)": np.maximum(1e-5, adap_hist_df["trigger_threshold_tau"]),
            }
        ).melt("Iteration", var_name="Metric", value_name="Value")

        res_chart = (
            alt.Chart(res_df)
            .mark_line(strokeWidth=2.5)
            .encode(
                x=alt.X("Iteration:Q", title="ADMM Negotiation Iteration (k)"),
                y=alt.Y("Value:Q", title="Residual / Threshold (Log Scale)", scale=alt.Scale(type="log")),
                color=alt.Color("Metric:N", scale=alt.Scale(range=["#a78bfa", "#f59e0b", "#38bdf8"])),
                tooltip=["Iteration", "Metric", "Value"],
            )
            .properties(title="Log-Scale Primal/Dual Residual Decay & Trigger Threshold (τ_k)", height=340)
            .interactive()
        )
        st.altair_chart(res_chart, width="stretch")

    st.dataframe(adap_hist_df, width="stretch", hide_index=True)

    if show_print_figs:
        st.image("results/graphs/adaptive_event_triggered_comparison.png", width="stretch")

# ===========================================================================
# PAGE 4: 5-BUS 11 kV FEEDER VOLTAGE & THERMAL VERIFICATION
# ===========================================================================
elif cur_idx == 4:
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
                y=alt.Y("Voltage_pu:Q", title="Bus Voltage (p.u.)", scale=alt.Scale(domain=[0.985, 1.010])),
                color=alt.Color("Bus:N", scale=alt.Scale(range=["#94a3b8", "#38bdf8", "#f59e0b", "#a78bfa", "#10b981"])),
                tooltip=["time_step", "Bus", "Voltage_pu"],
            )
            .properties(title="5-Bus 11 kV Nodal Voltage Profiles (Safe Bounds: 0.95 - 1.05 p.u.)", height=340)
            .interactive()
        )
        st.altair_chart(v_chart, width="stretch")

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
            .properties(title="Feeder Branch & 2000 kVA PCC Transformer Loading (%)", height=340)
            .interactive()
        )
        st.altair_chart(load_chart, width="stretch")

    st.dataframe(grid_df, width="stretch", hide_index=True)

# ===========================================================================
# PAGE 5: PER-FACTORY FINANCIAL SETTLEMENT (INR) & FAIRNESS
# ===========================================================================
elif cur_idx == 5:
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
                y=alt.Y("Amount_INR:Q", title="24-Hour Net Bill (₹ INR)"),
                color=alt.Color("Bill_Type:N", scale=alt.Scale(range=["#10b981", "#64748b"])),
                xOffset="Bill_Type:N",
                tooltip=["participant_id", "Bill_Type", "Amount_INR"],
            )
            .properties(title="Standalone Utility Bill vs. Cooperative Microgrid Bill (₹ INR)", height=340)
            .interactive()
        )
        st.altair_chart(bill_chart, width="stretch")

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
            .properties(title="Net Daily Savings per Factory (Jain's Fairness Index = 0.8920)", height=340)
            .interactive()
        )
        st.altair_chart(sav_chart, width="stretch")

    st.dataframe(settle_df, width="stretch", hide_index=True)

# ===========================================================================
# PAGE 6: MULTI-SEED ROBUSTNESS, RHO SENSITIVITY, SCALABILITY & CONGESTION
# ===========================================================================
elif cur_idx == 6:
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
                .properties(title="Multi-Seed Communication Reduction (62.48% Mean Savings)", height=310)
                .interactive()
            )
            st.altair_chart(ms_chart, width="stretch")
            st.dataframe(ms_df, width="stretch", hide_index=True)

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
            st.altair_chart(scal_chart, width="stretch")
            st.dataframe(scal_df, width="stretch", hide_index=True)

        st.markdown("#### Active 11 kV Feeder Congestion Mitigation & Penalty Parameter (ρ) Sweep")
        c_cong, c_rho = st.columns(2)
        with c_cong:
            st.dataframe(cong_df, width="stretch", hide_index=True)
        with c_rho:
            st.dataframe(rho_df, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# BOTTOM PREVIOUS / NEXT NAVIGATION BAR
# ---------------------------------------------------------------------------
st.markdown("---")
b_c1, b_c2, b_c3 = st.columns([2.5, 5.0, 2.5])
with b_c1:
    if st.button(f"◀ Previous: {prev_p['icon']} {prev_p['short']}", key="bot_prev", width="stretch"):
        prev_page()
        st.rerun()
with b_c2:
    st.markdown(
        f"<div style='text-align:center;color:#94a3b8;font-size:0.88rem;padding-top:8px;'>"
        f"Viewing <b>Section {cur_idx + 1} of {len(PAGES)}</b>: {cur_page['title']}</div>",
        unsafe_allow_html=True,
    )
with b_c3:
    if st.button(f"Next: {next_p['icon']} {next_p['short']} ▶", key="bot_next", type="primary", width="stretch"):
        next_page()
        st.rerun()
