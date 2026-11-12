"""
Interactive Streamlit Dashboard (`app.py`)
==========================================
Run with:
    streamlit run app.py
"""

from pathlib import Path
import pandas as pd
import streamlit as st

from src.data_generator import generate_energy_profiles, plot_energy_profiles
from src.agents import simulate_agents_over_horizon
from src.centralized_optimizer import MicrogridParameters
from src.evaluation import evaluate_and_compare_algorithms
from src.experiments_and_settlement import compute_participant_settlement

st.set_page_config(
    page_title="Industrial Microgrid Energy Trading (INR ₹)",
    layout="wide",
)

st.title("⚡ Adaptive, Grid-Safe Decentralized Energy Trading for Industrial Microgrids")
st.markdown(
    "**Interactive Simulation & Optimization Benchmark (Currency: Indian Rupees ₹ INR)** — "
    "Centralized Convex Optimization vs. Standard ADMM vs. Adaptive Event-Triggered ADMM + 5-Bus 11 kV Grid Validator + Per-Factory Settlement."
)

with st.sidebar:
    st.header("Simulation Parameters")
    seed = st.number_input("Random Seed", min_value=1, max_value=99999, value=42, step=1)
    batt_cap = st.slider("Battery Capacity (kWh)", min_value=200.0, max_value=1000.0, value=500.0, step=50.0)
    batt_power = st.slider("Battery Charge/Discharge Limit (kW)", min_value=50.0, max_value=300.0, value=150.0, step=25.0)
    admm_rho = st.select_slider("ADMM Penalty Parameter (ρ)", options=[0.02, 0.05, 0.10, 0.20, 0.50], value=0.10)
    run_btn = st.button("🚀 Run Full Microgrid Simulation", type="primary")

if run_btn or not Path("results/tables/participant_settlement.csv").exists():
    with st.spinner("Running Synthetic Data Generator, Centralized CLARABEL, Standard ADMM, Adaptive ADMM, Grid Validator & Settlement..."):
        df_prof = generate_energy_profiles(num_intervals=24, seed=int(seed), output_csv_path="data/generated/energy_profiles.csv")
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

comp_df = pd.read_csv("results/tables/algorithm_comparison.csv")
grid_df = pd.read_csv("results/tables/grid_feasibility_results.csv")
settle_df = pd.read_csv("results/tables/participant_settlement.csv")

col1, col2, col3, col4 = st.columns(4)
base_cost = comp_df.loc[0, "total_trading_cost_inr"]
cent_cost = comp_df.loc[1, "total_trading_cost_inr"]
adap_cost = comp_df.loc[3, "total_trading_cost_inr"]
comm_saved = comp_df.loc[3, "communication_savings_vs_std_admm_pct"]

col1.metric("Baseline 24h Cost (₹)", f"₹{base_cost:,.2f}")
col2.metric("Centralized Optimal Cost (₹)", f"₹{cent_cost:,.2f}", f"-{comp_df.loc[1, 'cost_savings_vs_baseline_pct']:.2f}%")
col3.metric("Adaptive ADMM Cost (₹)", f"₹{adap_cost:,.2f}", f"-{comp_df.loc[3, 'cost_savings_vs_baseline_pct']:.2f}%")
col4.metric("ADMM Messages Saved (%)", f"{comm_saved:.2f}%", f"{int(comp_df.loc[3, 'messages_exchanged'])} vs {int(comp_df.loc[2, 'messages_exchanged'])} msgs")

st.subheader("📊 1. Algorithm Performance & Communication Comparison Table (INR ₹)")
st.dataframe(comp_df, use_container_width=True)

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🌞 Solar & Demand Profiles",
    "⚖️ Cost & Dispatch Comparison",
    "📡 Adaptive Event-Triggered ADMM",
    "🔌 5-Bus 11 kV Grid Feasibility",
    "💰 Per-Factory Settlement & Fairness",
    "🧪 Multi-Seed & Rho Sensitivity",
    "📈 Scalability & Congestion Control",
])

with tab1:
    st.image("results/graphs/solar_demand_profile.png", caption="24-Hour Synthetic Solar Generation, Industrial Demand, and Net Surplus/Deficit")

with tab2:
    st.image("results/graphs/algorithm_comparison.png", caption="Total 24h Cost (₹ INR), PCC Net Grid Exchange, and Battery SoC Trajectory")

with tab3:
    st.image("results/graphs/adaptive_event_triggered_comparison.png", caption="Adaptive Event-Triggered ADMM Message Reduction & Residual Decay")
    st.image("results/graphs/admm_convergence.png", caption="Standard ADMM Convergence Trajectory")

with tab4:
    st.image("results/graphs/grid_feasibility_profile.png", caption="5-Bus 11 kV Radial Distribution Network Nodal Voltages & Thermal Loading")
    st.dataframe(grid_df, use_container_width=True)

with tab5:
    st.image("results/graphs/participant_settlement_chart.png", caption="Per-Factory 24h Standalone vs. Cooperative Bill and Net Monetary Savings (₹ INR)")
    st.dataframe(settle_df, use_container_width=True)

with tab6:
    if Path("results/graphs/research_experiments_summary.png").exists():
        st.image("results/graphs/research_experiments_summary.png", caption="Multi-Seed Stochastic Robustness & Penalty Parameter (ρ) Sensitivity")
    if Path("results/tables/multi_seed_experiments.csv").exists():
        st.markdown("**Multi-Seed Robustness Table (5 Independent Seeds):**")
        st.dataframe(pd.read_csv("results/tables/multi_seed_experiments.csv"), use_container_width=True)
    if Path("results/tables/rho_sensitivity_experiments.csv").exists():
        st.markdown("**Penalty Parameter (ρ) Sensitivity Table:**")
        st.dataframe(pd.read_csv("results/tables/rho_sensitivity_experiments.csv"), use_container_width=True)

with tab7:
    if Path("results/graphs/scalability_and_congestion.png").exists():
        st.image("results/graphs/scalability_and_congestion.png", caption="Active 11 kV Feeder Congestion Mitigation & Participant Scalability (N = 4 to 16 Factories)")
    if Path("results/tables/feeder_congestion_study.csv").exists():
        st.markdown("**Active 11 kV Feeder Congestion Mitigation Study:**")
        st.dataframe(pd.read_csv("results/tables/feeder_congestion_study.csv"), use_container_width=True)
    if Path("results/tables/scalability_study.csv").exists():
        st.markdown("**Participant Scalability Study (N = 4, 8, 12, 16 Factories):**")
        st.dataframe(pd.read_csv("results/tables/scalability_study.csv"), use_container_width=True)
