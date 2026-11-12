"""
Module 5: Preliminary Performance Comparison
============================================
Compares the Uncoordinated Baseline, Centralized Convex Market Optimization,
and Standard Exchange ADMM Distributed Optimization using identical synthetic
microgrid input data.

Calculates:
- Total trading cost ($).
- Regularized objective value.
- Computation time (s).
- Number of iterations / coordination rounds and messages exchanged.
- Final primal and dual residuals.
- Energy allocation differences (MAE and Max absolute differences across P2P,
  Battery SoC, Grid Import, and Grid Export schedules).

Generates:
- Algorithm comparison summary CSV (`results/tables/algorithm_comparison.csv`).
- Objective and schedule comparison chart (`results/graphs/algorithm_comparison.png`).
- ADMM convergence chart (`results/graphs/admm_convergence.png`).
"""

from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.centralized_optimizer import (
    MicrogridParameters,
    compute_baseline_allocation,
    solve_centralized_market,
)
from src.admm_optimizer import plot_admm_convergence, solve_admm_market


def evaluate_and_compare_algorithms(
    df: pd.DataFrame,
    params: Optional[MicrogridParameters] = None,
    admm_rho: float = 0.002,
    admm_max_iters: int = 150,
    admm_abs_tol: float = 1e-3,
    admm_rel_tol: float = 1e-4,
    comparison_csv_path: Optional[str] = "results/tables/algorithm_comparison.csv",
    comparison_graph_path: Optional[str] = "results/graphs/algorithm_comparison.png",
    convergence_graph_path: Optional[str] = "results/graphs/admm_convergence.png",
) -> Dict:
    """
    Execute Centralized Optimization and Standard ADMM on identical input data `df`,
    compute quantitative comparison metrics, save CSV tables, and generate charts.
    """
    if params is None:
        params = MicrogridParameters()

    baseline_res = compute_baseline_allocation(df, params=params)
    cent_res = solve_centralized_market(
        df,
        params=params,
        output_csv_path="results/tables/centralized_results.csv",
    )
    admm_res = solve_admm_market(
        df,
        params=params,
        rho=admm_rho,
        max_iters=admm_max_iters,
        abs_tol=admm_abs_tol,
        rel_tol=admm_rel_tol,
        output_schedule_csv="results/tables/admm_results.csv",
        output_history_csv="results/tables/admm_convergence_history.csv",
        output_graph_path=convergence_graph_path,
    )

    c_df = cent_res["results_df"]
    a_df = admm_res["schedule_df"]

    # Allocation difference metrics between Centralized and ADMM schedules
    seller_mae_kw = float(np.mean(np.abs(c_df["seller_supply_kw"] - a_df["seller_supply_kw"])))
    p2p_mae_kw = float(np.mean(np.abs(c_df["p2p_traded_kw"] - a_df["p2p_traded_kw"])))
    grid_imp_mae_kw = float(np.mean(np.abs(c_df["grid_import_kw"] - a_df["grid_import_kw"])))
    grid_exp_mae_kw = float(np.mean(np.abs(c_df["grid_export_kw"] - a_df["grid_export_kw"])))
    batt_soc_mae_kwh = float(np.mean(np.abs(c_df["battery_soc_kwh"] - a_df["battery_soc_kwh"])))
    max_power_diff_kw = float(
        np.max(
            np.abs(
                (c_df["grid_import_kw"] - c_df["grid_export_kw"])
                - (a_df["grid_import_kw"] - a_df["grid_export_kw"])
            )
        )
    )

    cost_gap_usd = float(admm_res["economic_cost_usd"] - cent_res["economic_cost_usd"])
    cost_gap_pct = float(cost_gap_usd / abs(cent_res["economic_cost_usd"]) * 100.0)

    comparison_rows = [
        {
            "algorithm": "Uncoordinated_Baseline",
            "total_trading_cost_usd": round(baseline_res["total_baseline_cost_usd"], 4),
            "regularized_objective": None,
            "cost_savings_vs_baseline_usd": 0.0,
            "cost_savings_vs_baseline_pct": 0.0,
            "computation_time_sec": 0.001,
            "iterations": 1,
            "messages_exchanged": 0,
            "primal_residual_kw": 0.0,
            "dual_residual": 0.0,
            "total_p2p_traded_kwh": 0.0,
            "total_grid_import_kwh": round(float(baseline_res["schedule_df"]["baseline_grid_import_kw"].sum()), 2),
            "total_grid_export_kwh": round(float(baseline_res["schedule_df"]["baseline_grid_export_kw"].sum()), 2),
            "grid_import_mae_vs_centralized_kw": None,
            "battery_soc_mae_vs_centralized_kwh": None,
        },
        {
            "algorithm": "Centralized_Convex_Clarabel",
            "total_trading_cost_usd": round(cent_res["economic_cost_usd"], 4),
            "regularized_objective": round(cent_res["objective_value"], 4),
            "cost_savings_vs_baseline_usd": round(cent_res["cost_savings_usd"], 4),
            "cost_savings_vs_baseline_pct": round(cent_res["cost_savings_pct"], 2),
            "computation_time_sec": round(cent_res["solve_time_sec"], 5),
            "iterations": 1,
            "messages_exchanged": 12,
            "primal_residual_kw": round(float(np.linalg.norm(c_df["power_balance_residual_kw"])), 6),
            "dual_residual": 0.0,
            "total_p2p_traded_kwh": round(float(c_df["p2p_traded_kw"].sum()), 2),
            "total_grid_import_kwh": round(float(c_df["grid_import_kw"].sum()), 2),
            "total_grid_export_kwh": round(float(c_df["grid_export_kw"].sum()), 2),
            "grid_import_mae_vs_centralized_kw": 0.0,
            "battery_soc_mae_vs_centralized_kwh": 0.0,
        },
        {
            "algorithm": f"Standard_ADMM (rho={admm_rho})",
            "total_trading_cost_usd": round(admm_res["economic_cost_usd"], 4),
            "regularized_objective": round(admm_res["objective_value"], 4),
            "cost_savings_vs_baseline_usd": round(
                baseline_res["total_baseline_cost_usd"] - admm_res["economic_cost_usd"], 4
            ),
            "cost_savings_vs_baseline_pct": round(
                (baseline_res["total_baseline_cost_usd"] - admm_res["economic_cost_usd"])
                / baseline_res["total_baseline_cost_usd"]
                * 100.0,
                2,
            ),
            "computation_time_sec": round(admm_res["solve_time_sec"], 5),
            "iterations": int(admm_res["iterations"]),
            "messages_exchanged": int(admm_res["messages_exchanged"]),
            "primal_residual_kw": round(admm_res["final_primal_residual"], 6),
            "dual_residual": round(admm_res["final_dual_residual"], 6),
            "total_p2p_traded_kwh": round(float(a_df["p2p_traded_kw"].sum()), 2),
            "total_grid_import_kwh": round(float(a_df["grid_import_kw"].sum()), 2),
            "total_grid_export_kwh": round(float(a_df["grid_export_kw"].sum()), 2),
            "grid_import_mae_vs_centralized_kw": round(grid_imp_mae_kw, 4),
            "battery_soc_mae_vs_centralized_kwh": round(batt_soc_mae_kwh, 4),
        },
    ]

    comparison_df = pd.DataFrame(comparison_rows)

    if comparison_csv_path:
        out_csv = Path(comparison_csv_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(out_csv, index=False)

    if comparison_graph_path:
        plot_algorithm_comparison(
            comparison_df=comparison_df,
            cent_df=c_df,
            admm_df=a_df,
            output_path=comparison_graph_path,
        )

    return {
        "comparison_df": comparison_df,
        "centralized": cent_res,
        "admm": admm_res,
        "baseline": baseline_res,
        "allocation_differences": {
            "cost_gap_usd": round(cost_gap_usd, 4),
            "cost_gap_pct": round(cost_gap_pct, 4),
            "seller_supply_mae_kw": round(seller_mae_kw, 4),
            "p2p_traded_mae_kw": round(p2p_mae_kw, 4),
            "grid_import_mae_kw": round(grid_imp_mae_kw, 4),
            "grid_export_mae_kw": round(grid_exp_mae_kw, 4),
            "battery_soc_mae_kwh": round(batt_soc_mae_kwh, 4),
            "max_net_grid_power_diff_kw": round(max_power_diff_kw, 4),
        },
    }


def plot_algorithm_comparison(
    comparison_df: pd.DataFrame,
    cent_df: pd.DataFrame,
    admm_df: pd.DataFrame,
    output_path: str = "results/graphs/algorithm_comparison.png",
) -> str:
    """
    Generate Deliverable #7 (`results/graphs/algorithm_comparison.png`):
    A 3-panel comparison chart showing:
      1. Total 24-Hour Microgrid Net Trading Cost ($) across Baseline, Centralized, and Standard ADMM.
      2. Hourly Net Grid Import / Export Schedule: Centralized vs. Standard ADMM.
      3. Hourly Battery State of Charge (SoC) Trajectory: Centralized vs. Standard ADMM.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # Panel 1: Bar chart of Total Net Trading Cost
    alg_labels = ["Uncoordinated\nBaseline", "Centralized\nOptimization", "Standard\nADMM"]
    costs = comparison_df["total_trading_cost_usd"].values
    bar_colors = ["#7f7f7f", "#1f77b4", "#2ca02c"]
    bars = axes[0].bar(alg_labels, costs, color=bar_colors, width=0.55, edgecolor="black")
    axes[0].set_title("1. Total 24h Trading Cost Comparison", fontweight="bold")
    axes[0].set_ylabel("Total Net Trading Cost ($)")
    axes[0].set_ylim(0, max(costs) * 1.18)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    for bar, c_val in zip(bars, costs):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 25.0,
            f"${c_val:,.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    # Panel 2: Hourly Net PCC Grid Exchange (Import - Export)
    hours = cent_df["time_step"]
    cent_net_grid = cent_df["grid_import_kw"] - cent_df["grid_export_kw"]
    admm_net_grid = admm_df["grid_import_kw"] - admm_df["grid_export_kw"]
    axes[1].plot(hours, cent_net_grid, marker="o", linewidth=2.2, color="#1f77b4", label="Centralized Net Grid (kW)")
    axes[1].plot(hours, admm_net_grid, marker="x", linestyle="--", linewidth=1.8, color="#d62728", label="Standard ADMM Net Grid (kW)")
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_title("2. PCC Net Grid Import (+) / Export (-)", fontweight="bold")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("Net Grid Power (kW)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8.5)

    # Panel 3: Battery State of Charge (SoC) Trajectory
    axes[2].plot(hours, cent_df["battery_soc_kwh"], marker="s", linewidth=2.2, color="#1f77b4", label="Centralized Battery SoC")
    axes[2].plot(hours, admm_df["battery_soc_kwh"], marker="^", linestyle="--", linewidth=1.8, color="#2ca02c", label="Standard ADMM Battery SoC")
    axes[2].set_title("3. Battery State of Charge (SoC) Trajectory", fontweight="bold")
    axes[2].set_xlabel("Hour of Day")
    axes[2].set_ylabel("State of Charge (kWh)")
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return str(out_p)


if __name__ == "__main__":
    df_profiles = pd.read_csv("data/generated/energy_profiles.csv")
    eval_res = evaluate_and_compare_algorithms(df_profiles)

    print("=== MODULE 5: PRELIMINARY PERFORMANCE COMPARISON ===")
    print(eval_res["comparison_df"].to_string(index=False))
    print("\n=== ENERGY ALLOCATION DIFFERENCES (ADMM vs. CENTRALIZED) ===")
    for k, v in eval_res["allocation_differences"].items():
        print(f"  {k:<32}: {v}")
    print("\nSaved Comparison CSV   : results/tables/algorithm_comparison.csv")
    print("Saved Comparison Graph : results/graphs/algorithm_comparison.png")
    print("Saved Convergence Graph: results/graphs/admm_convergence.png")

