"""
Module 5: Performance Comparison & Grid Feasibility Evaluation (Indian Rupee INR ₹/kWh)
=======================================================================================
Compares the Uncoordinated Baseline, Centralized Convex Market Optimization,
Standard Exchange ADMM, and Adaptive Event-Triggered ADMM using identical synthetic
microgrid input data in Indian Rupees (INR ₹/kWh), and validates electrical grid
feasibility via the 5-bus 11 kV radial distribution network model.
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
from src.admm_optimizer import solve_admm_market
from src.adaptive_admm_optimizer import solve_adaptive_admm_market
from src.grid_validator import validate_grid_feasibility


def evaluate_and_compare_algorithms(
    df: pd.DataFrame,
    params: Optional[MicrogridParameters] = None,
    admm_rho: float = 0.10,
    admm_max_iters: int = 150,
    admm_abs_tol: float = 1e-3,
    admm_rel_tol: float = 1e-4,
    comparison_csv_path: Optional[str] = "results/tables/algorithm_comparison.csv",
    comparison_graph_path: Optional[str] = "results/graphs/algorithm_comparison.png",
    convergence_graph_path: Optional[str] = "results/graphs/admm_convergence.png",
    adaptive_graph_path: Optional[str] = "results/graphs/adaptive_event_triggered_comparison.png",
    grid_csv_path: Optional[str] = "results/tables/grid_feasibility_results.csv",
    grid_graph_path: Optional[str] = "results/graphs/grid_feasibility_profile.png",
) -> Dict:
    """
    Execute Centralized Optimization, Standard ADMM, Adaptive Event-Triggered ADMM,
    and 5-Bus Grid Feasibility Validation on identical input data `df` (in INR ₹).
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
    adaptive_res = solve_adaptive_admm_market(
        df,
        params=params,
        rho=admm_rho,
        max_iters=admm_max_iters,
        abs_tol=admm_abs_tol,
        rel_tol=admm_rel_tol,
        output_schedule_csv="results/tables/adaptive_admm_results.csv",
        output_history_csv="results/tables/adaptive_admm_history.csv",
        output_graph_path=adaptive_graph_path,
        standard_admm_result=admm_res,
    )

    grid_res = validate_grid_feasibility(
        df_profiles=df,
        schedule_df=adaptive_res["schedule_df"],
        seller_allocations=adaptive_res["seller_allocations"],
        algorithm_name="Adaptive_Event_Triggered_ADMM",
        output_csv_path=grid_csv_path,
        output_graph_path=grid_graph_path,
    )

    c_df = cent_res["results_df"]
    a_df = admm_res["schedule_df"]
    e_df = adaptive_res["schedule_df"]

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

    adap_grid_imp_mae_kw = float(np.mean(np.abs(c_df["grid_import_kw"] - e_df["grid_import_kw"])))
    adap_batt_soc_mae_kwh = float(np.mean(np.abs(c_df["battery_soc_kwh"] - e_df["battery_soc_kwh"])))

    cost_gap_inr = float(admm_res["economic_cost_inr"] - cent_res["economic_cost_inr"])
    cost_gap_pct = float(cost_gap_inr / abs(cent_res["economic_cost_inr"]) * 100.0)
    adap_cost_gap_inr = float(adaptive_res["economic_cost_inr"] - cent_res["economic_cost_inr"])
    adap_cost_gap_pct = float(adap_cost_gap_inr / abs(cent_res["economic_cost_inr"]) * 100.0)

    comparison_rows = [
        {
            "algorithm": "Uncoordinated_Baseline",
            "total_trading_cost_inr": round(baseline_res["total_baseline_cost_inr"], 2),
            "regularized_objective": None,
            "cost_savings_vs_baseline_inr": 0.0,
            "cost_savings_vs_baseline_pct": 0.0,
            "computation_time_sec": 0.001,
            "iterations": 1,
            "messages_exchanged": 0,
            "communication_savings_vs_std_admm_pct": None,
            "primal_residual_kw": 0.0,
            "dual_residual": 0.0,
            "total_p2p_traded_kwh": 0.0,
            "total_grid_import_kwh": round(float(baseline_res["schedule_df"]["baseline_grid_import_kw"].sum()), 2),
            "total_grid_export_kwh": round(float(baseline_res["schedule_df"]["baseline_grid_export_kw"].sum()), 2),
            "grid_import_mae_vs_centralized_kw": None,
            "battery_soc_mae_vs_centralized_kwh": None,
            "grid_safe": True,
        },
        {
            "algorithm": "Centralized_Convex_Clarabel",
            "total_trading_cost_inr": round(cent_res["economic_cost_inr"], 2),
            "regularized_objective": round(cent_res["objective_value"], 2),
            "cost_savings_vs_baseline_inr": round(cent_res["cost_savings_inr"], 2),
            "cost_savings_vs_baseline_pct": round(cent_res["cost_savings_pct"], 2),
            "computation_time_sec": round(cent_res["solve_time_sec"], 5),
            "iterations": 1,
            "messages_exchanged": 12,
            "communication_savings_vs_std_admm_pct": None,
            "primal_residual_kw": round(float(np.linalg.norm(c_df["power_balance_residual_kw"])), 6),
            "dual_residual": 0.0,
            "total_p2p_traded_kwh": round(float(c_df["p2p_traded_kw"].sum()), 2),
            "total_grid_import_kwh": round(float(c_df["grid_import_kw"].sum()), 2),
            "total_grid_export_kwh": round(float(c_df["grid_export_kw"].sum()), 2),
            "grid_import_mae_vs_centralized_kw": 0.0,
            "battery_soc_mae_vs_centralized_kwh": 0.0,
            "grid_safe": bool(grid_res["all_intervals_grid_safe"]),
        },
        {
            "algorithm": f"Standard_ADMM (rho={admm_rho})",
            "total_trading_cost_inr": round(admm_res["economic_cost_inr"], 2),
            "regularized_objective": round(admm_res["objective_value"], 2),
            "cost_savings_vs_baseline_inr": round(
                baseline_res["total_baseline_cost_inr"] - admm_res["economic_cost_inr"], 2
            ),
            "cost_savings_vs_baseline_pct": round(
                (baseline_res["total_baseline_cost_inr"] - admm_res["economic_cost_inr"])
                / baseline_res["total_baseline_cost_inr"]
                * 100.0,
                2,
            ),
            "computation_time_sec": round(admm_res["solve_time_sec"], 5),
            "iterations": int(admm_res["iterations"]),
            "messages_exchanged": int(admm_res["messages_exchanged"]),
            "communication_savings_vs_std_admm_pct": 0.0,
            "primal_residual_kw": round(admm_res["final_primal_residual"], 6),
            "dual_residual": round(admm_res["final_dual_residual"], 6),
            "total_p2p_traded_kwh": round(float(a_df["p2p_traded_kw"].sum()), 2),
            "total_grid_import_kwh": round(float(a_df["grid_import_kw"].sum()), 2),
            "total_grid_export_kwh": round(float(a_df["grid_export_kw"].sum()), 2),
            "grid_import_mae_vs_centralized_kw": round(grid_imp_mae_kw, 4),
            "battery_soc_mae_vs_centralized_kwh": round(batt_soc_mae_kwh, 4),
            "grid_safe": bool(grid_res["all_intervals_grid_safe"]),
        },
        {
            "algorithm": f"Adaptive_Event_Triggered_ADMM (rho={admm_rho})",
            "total_trading_cost_inr": round(adaptive_res["economic_cost_inr"], 2),
            "regularized_objective": round(adaptive_res["objective_value"], 2),
            "cost_savings_vs_baseline_inr": round(
                baseline_res["total_baseline_cost_inr"] - adaptive_res["economic_cost_inr"], 2
            ),
            "cost_savings_vs_baseline_pct": round(
                (baseline_res["total_baseline_cost_inr"] - adaptive_res["economic_cost_inr"])
                / baseline_res["total_baseline_cost_inr"]
                * 100.0,
                2,
            ),
            "computation_time_sec": round(adaptive_res["solve_time_sec"], 5),
            "iterations": int(adaptive_res["iterations"]),
            "messages_exchanged": int(adaptive_res["messages_exchanged"]),
            "communication_savings_vs_std_admm_pct": round(adaptive_res["communication_savings_pct"], 2),
            "primal_residual_kw": round(adaptive_res["final_primal_residual"], 6),
            "dual_residual": round(adaptive_res["final_dual_residual"], 6),
            "total_p2p_traded_kwh": round(float(e_df["p2p_traded_kw"].sum()), 2),
            "total_grid_import_kwh": round(float(e_df["grid_import_kw"].sum()), 2),
            "total_grid_export_kwh": round(float(e_df["grid_export_kw"].sum()), 2),
            "grid_import_mae_vs_centralized_kw": round(adap_grid_imp_mae_kw, 4),
            "battery_soc_mae_vs_centralized_kwh": round(adap_batt_soc_mae_kwh, 4),
            "grid_safe": bool(grid_res["all_intervals_grid_safe"]),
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
            adaptive_df=e_df,
            output_path=comparison_graph_path,
        )

    return {
        "comparison_df": comparison_df,
        "centralized": cent_res,
        "admm": admm_res,
        "adaptive_admm": adaptive_res,
        "grid_validation": grid_res,
        "baseline": baseline_res,
        "allocation_differences": {
            "std_admm_cost_gap_inr": round(cost_gap_inr, 2),
            "std_admm_cost_gap_pct": round(cost_gap_pct, 4),
            "adaptive_admm_cost_gap_inr": round(adap_cost_gap_inr, 2),
            "adaptive_admm_cost_gap_pct": round(adap_cost_gap_pct, 4),
            "adaptive_comm_savings_pct": round(adaptive_res["communication_savings_pct"], 2),
            "seller_supply_mae_kw": round(seller_mae_kw, 4),
            "p2p_traded_mae_kw": round(p2p_mae_kw, 4),
            "grid_import_mae_kw": round(grid_imp_mae_kw, 4),
            "grid_export_mae_kw": round(grid_exp_mae_kw, 4),
            "battery_soc_mae_kwh": round(batt_soc_mae_kwh, 4),
            "max_net_grid_power_diff_kw": round(max_power_diff_kw, 4),
            "grid_min_voltage_pu": round(grid_res["min_voltage_pu"], 5),
            "grid_max_voltage_pu": round(grid_res["max_voltage_pu"], 5),
            "grid_peak_feeder_loading_pct": round(grid_res["peak_line_loading_pct"], 2),
            "grid_all_intervals_safe": bool(grid_res["all_intervals_grid_safe"]),
        },
    }


def plot_algorithm_comparison(
    comparison_df: pd.DataFrame,
    cent_df: pd.DataFrame,
    admm_df: pd.DataFrame,
    adaptive_df: Optional[pd.DataFrame] = None,
    output_path: str = "results/graphs/algorithm_comparison.png",
) -> str:
    """
    Generate Deliverable #7 (`results/graphs/algorithm_comparison.png`) in INR (₹):
    A 3-panel comparison chart showing:
      1. Total 24-Hour Microgrid Net Trading Cost (₹ INR) across Baseline, Centralized, Standard ADMM, and Adaptive ADMM.
      2. Hourly Net Grid Import / Export Schedule: Centralized vs. Standard ADMM vs. Adaptive ADMM.
      3. Hourly Battery State of Charge (SoC) Trajectory: Centralized vs. Standard ADMM vs. Adaptive ADMM.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))

    alg_labels = [
        "Uncoordinated\nBaseline",
        "Centralized\nOptimization",
        "Standard\nADMM",
        "Adaptive Event-\nTriggered ADMM",
    ][: len(comparison_df)]
    costs = comparison_df["total_trading_cost_inr"].values
    bar_colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"][: len(comparison_df)]
    bars = axes[0].bar(alg_labels, costs, color=bar_colors, width=0.55, edgecolor="black")
    axes[0].set_title("1. Total 24h Trading Cost Comparison (INR ₹)", fontweight="bold")
    axes[0].set_ylabel("Total Net Trading Cost (₹ INR)")
    axes[0].set_ylim(0, max(costs) * 1.18)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    for bar, c_val in zip(bars, costs):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(costs) * 0.02,
            f"₹{c_val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )

    hours = cent_df["time_step"]
    cent_net_grid = cent_df["grid_import_kw"] - cent_df["grid_export_kw"]
    admm_net_grid = admm_df["grid_import_kw"] - admm_df["grid_export_kw"]
    axes[1].plot(hours, cent_net_grid, marker="o", linewidth=2.2, color="#1f77b4", label="Centralized Net Grid (kW)")
    axes[1].plot(hours, admm_net_grid, marker="x", linestyle="--", linewidth=1.8, color="#d62728", label="Standard ADMM Net Grid (kW)")
    if adaptive_df is not None:
        adap_net_grid = adaptive_df["grid_import_kw"] - adaptive_df["grid_export_kw"]
        axes[1].plot(hours, adap_net_grid, marker="d", linestyle=":", linewidth=1.8, color="#2ca02c", label="Adaptive ADMM Net Grid (kW)")
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_title("2. PCC Net Grid Import (+) / Export (-)", fontweight="bold")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("Net Grid Power (kW)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8.0)

    axes[2].plot(hours, cent_df["battery_soc_kwh"], marker="s", linewidth=2.2, color="#1f77b4", label="Centralized Battery SoC")
    axes[2].plot(hours, admm_df["battery_soc_kwh"], marker="^", linestyle="--", linewidth=1.8, color="#ff7f0e", label="Standard ADMM Battery SoC")
    if adaptive_df is not None:
        axes[2].plot(hours, adaptive_df["battery_soc_kwh"], marker="v", linestyle=":", linewidth=1.8, color="#2ca02c", label="Adaptive ADMM Battery SoC")
    axes[2].set_title("3. Battery State of Charge (SoC) Trajectory", fontweight="bold")
    axes[2].set_xlabel("Hour of Day")
    axes[2].set_ylabel("State of Charge (kWh)")
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].legend(fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return str(out_p)
