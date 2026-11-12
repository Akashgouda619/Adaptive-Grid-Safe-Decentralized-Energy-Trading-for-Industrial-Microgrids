"""
Main Execution Script (`main.py`)
=================================
Executes the complete end-to-end simulation pipeline for:
"Adaptive, Grid-Safe Decentralized Energy Trading for Industrial Microgrids"
All monetary tariffs and costs are modeled in Indian Rupees (INR, ₹).

Steps executed:
1. Generate synthetic industrial solar, demand, and Indian TOU price profiles (Module 1).
2. Instantiate and simulate industrial buyers, sellers, and BESS agents (Module 2).
3. Run centralized convex energy market optimization via CVXPY + CLARABEL (Module 3).
4. Run standard Exchange ADMM distributed optimization across autonomous agents (Module 4).
5. Run Adaptive Event-Triggered ADMM distributed optimization (Module 6).
6. Validate electrical grid feasibility on a 5-bus 11 kV radial distribution network (Module 7).
7. Compare all algorithms and save all CSV tables and PNG charts (Module 5).
"""

from pathlib import Path

from src.data_generator import generate_energy_profiles, plot_energy_profiles
from src.agents import simulate_agents_over_horizon
from src.centralized_optimizer import MicrogridParameters
from src.evaluation import evaluate_and_compare_algorithms


def main() -> None:
    print("=" * 92)
    print("  ADAPTIVE, GRID-SAFE DECENTRALIZED ENERGY TRADING FOR INDUSTRIAL MICROGRIDS")
    print("  Complete End-to-End Simulation Pipeline (Modules 1 - 7 | Currency: Indian Rupee ₹ INR)")
    print("=" * 92)

    # 1. Module 1: Generate Synthetic Energy Data & Profile Graphs
    print("\n[1/7] Generating synthetic energy profiles (4 industrial factories, 24h, INR ₹/kWh)...")
    df_profiles = generate_energy_profiles(
        num_intervals=24,
        seed=42,
        output_csv_path="data/generated/energy_profiles.csv",
    )
    graph_paths = plot_energy_profiles(df_profiles, output_dir="results/graphs")
    print(f"      -> Saved dataset: data/generated/energy_profiles.csv ({len(df_profiles)} rows)")
    print(f"      -> Saved graph  : {graph_paths['combined']}")

    # 2. Module 2: Create & Simulate Industrial Energy Agents
    print("\n[2/7] Simulating industrial Buyer, Seller, and Battery (BESS) agents...")
    agent_df = simulate_agents_over_horizon(
        df_profiles,
        output_csv_path="results/tables/agent_results.csv",
    )
    print(f"      -> Saved table  : results/tables/agent_results.csv ({len(agent_df)} rows)")

    # 3-7. Modules 3, 4, 5, 6 & 7
    print("\n[3/7] Solving Centralized Convex Market Optimization (CLARABEL, INR ₹)...")
    print("[4/7] Solving Standard Exchange ADMM Distributed Optimization (rho = 0.10)...")
    print("[5/7] Solving Adaptive Event-Triggered ADMM Distributed Optimization (Module 6)...")
    print("[6/7] Validating 5-Bus 11 kV Distribution Grid Voltage & Thermal Feasibility (Module 7)...")
    print("[7/7] Evaluating and comparing all algorithms...")

    params = MicrogridParameters()
    eval_res = evaluate_and_compare_algorithms(
        df=df_profiles,
        params=params,
        admm_rho=0.10,
        admm_max_iters=150,
        admm_abs_tol=1e-3,
        admm_rel_tol=1e-4,
        comparison_csv_path="results/tables/algorithm_comparison.csv",
        comparison_graph_path="results/graphs/algorithm_comparison.png",
        convergence_graph_path="results/graphs/admm_convergence.png",
        adaptive_graph_path="results/graphs/adaptive_event_triggered_comparison.png",
        grid_csv_path="results/tables/grid_feasibility_results.csv",
        grid_graph_path="results/graphs/grid_feasibility_profile.png",
    )

    comp_df = eval_res["comparison_df"]
    diffs = eval_res["allocation_differences"]
    adap_comm = eval_res["adaptive_admm"]["agent_communication_summary"]
    grid_val = eval_res["grid_validation"]

    print("\n" + "=" * 92)
    print("  EXECUTIVE SUMMARY: ALGORITHM COMPARISON (24-HOUR HORIZON, INDIAN RUPEES ₹)")
    print("=" * 92)
    print(
        comp_df[
            [
                "algorithm",
                "total_trading_cost_inr",
                "cost_savings_vs_baseline_inr",
                "cost_savings_vs_baseline_pct",
                "computation_time_sec",
                "iterations",
                "messages_exchanged",
                "communication_savings_vs_std_admm_pct",
                "grid_safe",
            ]
        ].to_string(index=False)
    )

    print("\n" + "-" * 92)
    print("  MODULE 6: PER-AGENT EVENT-TRIGGERED COMMUNICATION BREAKDOWN")
    print("-" * 92)
    for ag, st in adap_comm.items():
        print(
            f"  {ag:<24}: Broadcasts Sent = {st['broadcasts_sent']:<3} | "
            f"Suppressed = {st['broadcasts_skipped']:<3} | "
            f"Comm Saved = {st['saving_pct']:.1f}%"
        )

    print("\n" + "-" * 92)
    print("  MODULE 7: 5-BUS 11 kV RADIAL DISTRIBUTION GRID FEASIBILITY SUMMARY")
    print("-" * 92)
    print(f"  All 24 Intervals Grid-Safe       : {grid_val['all_intervals_grid_safe']}")
    print(f"  Nodal Voltage Range (Safe: 0.95-1.05): [{grid_val['min_voltage_pu']:.5f}, {grid_val['max_voltage_pu']:.5f}] p.u.")
    print(f"  Peak Feeder Branch Thermal Load  : {grid_val['peak_line_loading_pct']:.2f}% (Limit: 100%)")
    print(f"  Peak PCC Transformer Load        : {grid_val['peak_pcc_loading_pct']:.2f}% (Limit: 100%)")
    print(f"  Estimated 24h Distribution Losses: {grid_val['total_network_losses_kwh']:.2f} kWh")

    print("\n" + "-" * 92)
    print("  ALLOCATION DIFFERENCES & OPTIMALITY GAPS")
    print("-" * 92)
    for k, v in diffs.items():
        print(f"  {k:<35}: {v}")

    print("\n" + "-" * 92)
    print("  GENERATED DELIVERABLES VERIFICATION")
    print("-" * 92)
    deliverables = [
        "data/generated/energy_profiles.csv",
        "results/tables/agent_results.csv",
        "results/tables/centralized_results.csv",
        "results/tables/admm_results.csv",
        "results/tables/adaptive_admm_results.csv",
        "results/tables/adaptive_admm_history.csv",
        "results/tables/grid_feasibility_results.csv",
        "results/tables/algorithm_comparison.csv",
        "results/graphs/solar_demand_profile.png",
        "results/graphs/admm_convergence.png",
        "results/graphs/algorithm_comparison.png",
        "results/graphs/adaptive_event_triggered_comparison.png",
        "results/graphs/grid_feasibility_profile.png",
    ]
    for d_path in deliverables:
        p = Path(d_path)
        status = f"OK ({p.stat().st_size:,} bytes)" if p.exists() else "MISSING"
        print(f"  [x] {d_path:<52} -> {status}")
    print("=" * 92)


if __name__ == "__main__":
    main()
