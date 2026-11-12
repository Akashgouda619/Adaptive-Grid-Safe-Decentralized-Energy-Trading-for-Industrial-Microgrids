"""
Main Execution Script (`main.py`)
=================================
Executes the complete end-to-end simulation pipeline for:
"Adaptive, Grid-Safe Decentralized Energy Trading for Industrial Microgrids"

Steps executed:
1. Generate synthetic industrial solar, demand, and TOU price profiles (Module 1).
2. Instantiate and simulate industrial buyers, sellers, and BESS agents (Module 2).
3. Run centralized convex energy market optimization via CVXPY + CLARABEL (Module 3).
4. Run standard Exchange ADMM distributed optimization across autonomous agents (Module 4).
5. Compare centralized optimization and standard ADMM on identical input data (Module 5).
6. Save all required CSV tables and PNG charts under `data/generated/` and `results/`.
7. Display a structured executive summary of all technical results.
"""

from pathlib import Path
import pandas as pd

from src.data_generator import generate_energy_profiles, plot_energy_profiles
from src.agents import simulate_agents_over_horizon
from src.centralized_optimizer import MicrogridParameters
from src.evaluation import evaluate_and_compare_algorithms


def main() -> None:
    print("=" * 80)
    print("  ADAPTIVE, GRID-SAFE DECENTRALIZED ENERGY TRADING FOR INDUSTRIAL MICROGRIDS")
    print("  End-to-End Prototype Simulation (Modules 1 - 5)")
    print("=" * 80)

    # 1. Module 1: Generate Synthetic Energy Data & Profile Graphs
    print("\n[1/5] Generating synthetic energy profiles (4 industrial factories, 24 hours)...")
    df_profiles = generate_energy_profiles(
        num_intervals=24,
        seed=42,
        output_csv_path="data/generated/energy_profiles.csv",
    )
    graph_paths = plot_energy_profiles(df_profiles, output_dir="results/graphs")
    print(f"      -> Saved dataset: data/generated/energy_profiles.csv ({len(df_profiles)} rows)")
    print(f"      -> Saved graph  : {graph_paths['combined']}")

    # 2. Module 2: Create & Simulate Industrial Energy Agents
    print("\n[2/5] Simulating industrial Buyer, Seller, and Battery (BESS) agents...")
    agent_df = simulate_agents_over_horizon(
        df_profiles,
        output_csv_path="results/tables/agent_results.csv",
    )
    print(f"      -> Saved table  : results/tables/agent_results.csv ({len(agent_df)} rows)")

    # 3-5. Modules 3, 4 & 5: Centralized Optimization, Standard ADMM & Performance Comparison
    print("\n[3/5] Solving Centralized Convex Market Optimization (CLARABEL)...")
    print("[4/5] Solving Standard Exchange ADMM Distributed Optimization (rho = 0.002)...")
    print("[5/5] Evaluating and comparing Centralized vs. Standard ADMM...")

    params = MicrogridParameters()
    eval_res = evaluate_and_compare_algorithms(
        df=df_profiles,
        params=params,
        admm_rho=0.002,
        admm_max_iters=150,
        admm_abs_tol=1e-3,
        admm_rel_tol=1e-4,
        comparison_csv_path="results/tables/algorithm_comparison.csv",
        comparison_graph_path="results/graphs/algorithm_comparison.png",
        convergence_graph_path="results/graphs/admm_convergence.png",
    )

    comp_df = eval_res["comparison_df"]
    diffs = eval_res["allocation_differences"]

    print("\n" + "=" * 80)
    print("  EXECUTIVE SUMMARY: ALGORITHM COMPARISON (24-HOUR HORIZON)")
    print("=" * 80)
    print(
        comp_df[
            [
                "algorithm",
                "total_trading_cost_usd",
                "cost_savings_vs_baseline_usd",
                "cost_savings_vs_baseline_pct",
                "computation_time_sec",
                "iterations",
                "messages_exchanged",
                "primal_residual_kw",
                "dual_residual",
            ]
        ].to_string(index=False)
    )

    print("\n" + "-" * 80)
    print("  ALLOCATION DIFFERENCES (STANDARD ADMM vs. CENTRALIZED OPTIMUM)")
    print("-" * 80)
    for k, v in diffs.items():
        print(f"  {k:<35}: {v}")

    print("\n" + "-" * 80)
    print("  GENERATED DELIVERABLES VERIFICATION")
    print("-" * 80)
    deliverables = [
        "data/generated/energy_profiles.csv",
        "results/tables/agent_results.csv",
        "results/tables/centralized_results.csv",
        "results/tables/admm_results.csv",
        "results/tables/algorithm_comparison.csv",
        "results/graphs/solar_demand_profile.png",
        "results/graphs/admm_convergence.png",
        "results/graphs/algorithm_comparison.png",
    ]
    for d_path in deliverables:
        p = Path(d_path)
        status = f"OK ({p.stat().st_size:,} bytes)" if p.exists() else "MISSING"
        print(f"  [x] {d_path:<42} -> {status}")
    print("=" * 80)


if __name__ == "__main__":
    main()

