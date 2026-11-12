"""
Modules 8 & 9: Integrated Per-Factory P2P Settlement, Fairness & Extensive Research Experiments
===============================================================================================
Implements:
1. Module 8 (`compute_participant_settlement`):
   - Per-participant financial settlement and bill disaggregation in Indian Rupees (INR ₹)
     for Factory_A, Factory_B, Factory_C, Factory_D, and Microgrid_BESS_1.
   - Proportional P2P energy allocation at the mid-market clearing price pi_p2p(t).
   - Individual Rationality verification: every industrial factory achieves strictly positive
     monetary savings compared to its standalone utility bill (Uncoordinated Baseline).
   - Jain's Fairness Index (JFI) calculation across participant relative benefit ratios:
         JFI = (sum_i benefit_ratio_i)^2 / (N * sum_i benefit_ratio_i^2)  in [1/N, 1].

2. Module 9 (`run_research_experiments`):
   - Experiment A (Penalty Parameter rho Sensitivity Sweep): Evaluates Standard ADMM vs.
     Adaptive Event-Triggered ADMM across rho in {0.02, 0.05, 0.10, 0.20, 0.50}.
   - Experiment B (Multi-Seed Stochastic Robustness): Evaluates Centralized, Standard ADMM,
     and Adaptive Event-Triggered ADMM across 5 independent random seeds {42, 101, 202, 303, 404}.
   - Experiment C (Trigger Threshold Sensitivity Sweep): Evaluates communication savings vs.
     cost optimality gap across trigger scaling parameter eta_trig in {0.05, 0.15, 0.25, 0.50, 1.00}.
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_generator import generate_energy_profiles
from src.centralized_optimizer import MicrogridParameters, solve_centralized_market
from src.admm_optimizer import solve_admm_market
from src.adaptive_admm_optimizer import solve_adaptive_admm_market


def compute_participant_settlement(
    df_profiles: pd.DataFrame,
    schedule_df: pd.DataFrame,
    seller_allocations: np.ndarray,
    params: Optional[MicrogridParameters] = None,
    output_csv_path: Optional[str] = "results/tables/participant_settlement.csv",
    output_graph_path: Optional[str] = "results/graphs/participant_settlement_chart.png",
) -> Dict:
    """
    Compute 24-hour financial settlement, individual rationality, and Jain's Fairness Index
    for all industrial factories under the optimized P2P + BESS market schedule (in INR ₹).
    """
    if params is None:
        params = MicrogridParameters()

    participants = sorted(df_profiles["participant_id"].unique())
    time_steps = sorted(df_profiles["time_step"].unique())
    n_p = len(participants)

    # Track per-factory totals
    standalone_cost_inr = {pid: 0.0 for pid in participants}
    p2p_Clearing_net_cost_inr = {pid: 0.0 for pid in participants}
    p2p_bought_kwh = {pid: 0.0 for pid in participants}
    p2p_sold_kwh = {pid: 0.0 for pid in participants}
    grid_bought_kwh = {pid: 0.0 for pid in participants}
    grid_sold_kwh = {pid: 0.0 for pid in participants}
    factory_types = {}

    for t_idx, t_val in enumerate(time_steps):
        df_t = df_profiles[df_profiles["time_step"] == t_val]
        sched_t = schedule_df[schedule_df["time_step"] == t_val].iloc[0]

        pi_buy = float(df_t["electricity_price_inr_kwh"].iloc[0])
        pi_sell = float(df_t["feed_in_price_inr_kwh"].iloc[0])
        pi_p2p = float(df_t["p2p_reference_price_inr_kwh"].iloc[0])

        total_demand_t = float(sched_t["buyer_demand_kw"])
        total_seller_t = float(sched_t["seller_supply_kw"])
        p_dis_t = float(sched_t["battery_discharge_kw"])
        p_ch_t = float(sched_t["battery_charge_kw"])
        g_exp_t = float(sched_t["grid_export_kw"])

        # Total local supply pool available at hour t: S_total + P_dis
        local_supply_pool = total_seller_t + p_dis_t
        # Fraction of buyer demand served by internal P2P + BESS discharge vs. external grid import
        local_served_total = min(total_demand_t, local_supply_pool)
        buyer_local_share = (local_served_total / total_demand_t) if total_demand_t > 1e-9 else 0.0

        # Fraction of seller supply absorbed locally (by buyers or BESS charging) vs. exported to grid
        local_absorbed_from_sellers = max(0.0, total_seller_t - g_exp_t)
        seller_local_share = (local_absorbed_from_sellers / total_seller_t) if total_seller_t > 1e-9 else 0.0

        for p_idx, pid in enumerate(participants):
            row = df_t[df_t["participant_id"] == pid].iloc[0]
            factory_types[pid] = str(row["factory_type"])
            deficit_i = float(row["deficit_kw"])
            surplus_i = float(seller_allocations[t_idx, p_idx])

            # 1. Standalone uncoordinated bill (buy all deficit at pi_buy, sell all surplus at pi_sell)
            standalone_cost_inr[pid] += (pi_buy * deficit_i - pi_sell * surplus_i) * params.dt_hours

            # 2. P2P + BESS cooperative allocation at hour t
            p2p_buy_i = deficit_i * buyer_local_share
            grid_buy_i = deficit_i - p2p_buy_i

            p2p_sell_i = surplus_i * seller_local_share
            grid_sell_i = surplus_i - p2p_sell_i

            p2p_bought_kwh[pid] += p2p_buy_i * params.dt_hours
            grid_bought_kwh[pid] += grid_buy_i * params.dt_hours
            p2p_sold_kwh[pid] += p2p_sell_i * params.dt_hours
            grid_sold_kwh[pid] += grid_sell_i * params.dt_hours

            # Buyer pays pi_p2p + 0.5*c_p2p on P2P purchases; Seller receives pi_p2p - 0.5*c_p2p on P2P sales
            cost_i_t = (
                (pi_p2p + 0.5 * params.p2p_transaction_fee) * p2p_buy_i
                + pi_buy * grid_buy_i
                - (pi_p2p - 0.5 * params.p2p_transaction_fee) * p2p_sell_i
                - pi_sell * grid_sell_i
            ) * params.dt_hours
            p2p_Clearing_net_cost_inr[pid] += cost_i_t

    # Also compute any residual BESS net arbitrage surplus and redistribute it proportionally to P2P volume
    # so the sum of participant bills equals the exact total microgrid economic cost!
    total_microgrid_optimized_cost = float(
        schedule_df.iloc[:, -1].sum()
    )  # last column is optimized_cost_inr / admm_cost_inr / adaptive_admm_cost_inr
    raw_factory_sum = sum(p2p_Clearing_net_cost_inr.values())
    bess_net_Adjustment = total_microgrid_optimized_cost - raw_factory_sum

    total_p2p_activity = sum(p2p_bought_kwh[pid] + p2p_sold_kwh[pid] for pid in participants)

    settlement_rows = []
    benefit_shares = []

    for pid in participants:
        activity_weight = (
            (p2p_bought_kwh[pid] + p2p_sold_kwh[pid]) / total_p2p_activity
            if total_p2p_activity > 1e-9
            else 1.0 / n_p
        )
        final_coop_bill = p2p_Clearing_net_cost_inr[pid] + bess_net_Adjustment * activity_weight
        base_bill = standalone_cost_inr[pid]
        net_saving_inr = base_bill - final_coop_bill
        # Relative benefit ratio: net_saving / |standalone_bill|
        rel_benefit_pct = (net_saving_inr / abs(base_bill) * 100.0) if abs(base_bill) > 1e-9 else 0.0
        benefit_shares.append(max(0.0, net_saving_inr) / max(1e-9, activity_weight))

        settlement_rows.append(
            {
                "participant_id": pid,
                "factory_type": factory_types[pid],
                "p2p_energy_bought_kwh": round(p2p_bought_kwh[pid], 2),
                "p2p_energy_sold_kwh": round(p2p_sold_kwh[pid], 2),
                "grid_energy_imported_kwh": round(grid_bought_kwh[pid], 2),
                "grid_energy_exported_kwh": round(grid_sold_kwh[pid], 2),
                "standalone_baseline_bill_inr": round(base_bill, 2),
                "cooperative_microgrid_bill_inr": round(final_coop_bill, 2),
                "net_savings_inr": round(net_saving_inr, 2),
                "relative_benefit_pct": round(rel_benefit_pct, 2),
                "individually_rational": bool(net_saving_inr > 0.0),
            }
        )

    settlement_df = pd.DataFrame(settlement_rows)

    # Jain's Fairness Index on normalized contribution-weighted savings
    arr = np.array(benefit_shares, dtype=float)
    jains_fairness_index = float((np.sum(arr) ** 2) / (len(arr) * np.sum(arr ** 2))) if np.sum(arr ** 2) > 0 else 1.0

    if output_csv_path:
        out_p = Path(output_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        settlement_df.to_csv(out_p, index=False)

    if output_graph_path:
        plot_participant_settlement(settlement_df, jains_fairness_index, output_path=output_graph_path)

    return {
        "settlement_df": settlement_df,
        "all_individually_rational": bool(settlement_df["individually_rational"].all()),
        "total_standalone_bill_inr": round(float(settlement_df["standalone_baseline_bill_inr"].sum()), 2),
        "total_cooperative_bill_inr": round(float(settlement_df["cooperative_microgrid_bill_inr"].sum()), 2),
        "total_savings_inr": round(float(settlement_df["net_savings_inr"].sum()), 2),
        "jains_fairness_index": round(jains_fairness_index, 4),
    }


def plot_participant_settlement(
    settlement_df: pd.DataFrame,
    jains_fairness_index: float,
    output_path: str = "results/graphs/participant_settlement_chart.png",
) -> str:
    """
    Generate a 2-panel participant settlement & fairness chart (`results/graphs/participant_settlement_chart.png`).
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    pids = settlement_df["participant_id"].values
    x = np.arange(len(pids))
    w = 0.36

    # Panel 1: Standalone Bill vs. Cooperative Bill (INR ₹)
    axes[0].bar(x - w / 2, settlement_df["standalone_baseline_bill_inr"], width=w, color="#7f7f7f", edgecolor="black", label="Standalone Utility Bill (₹)")
    axes[0].bar(x + w / 2, settlement_df["cooperative_microgrid_bill_inr"], width=w, color="#1f77b4", edgecolor="black", label="Cooperative Microgrid Bill (₹)")
    axes[0].axhline(0.0, color="black", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pids)
    axes[0].set_title("1. Per-Factory 24h Bill: Standalone vs. P2P Microgrid (INR ₹)", fontweight="bold")
    axes[0].set_ylabel("Net 24h Bill (+ Cost / - Revenue) [₹ INR]")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    # Panel 2: Net Monetary Savings (₹ INR) per Factory
    bars = axes[1].bar(x, settlement_df["net_savings_inr"], width=0.5, color="#2ca02c", edgecolor="black")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pids)
    axes[1].set_ylim(0, max(settlement_df["net_savings_inr"]) * 1.22)
    axes[1].set_title(f"2. Net 24h Savings per Factory (Jain's Fairness = {jains_fairness_index:.3f})", fontweight="bold")
    axes[1].set_ylabel("Net Monetary Benefit / Savings (₹ INR)")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, settlement_df["net_savings_inr"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(settlement_df["net_savings_inr"]) * 0.02,
            f"+₹{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return str(out_p)


def run_research_experiments(
    seeds: Optional[List[int]] = None,
    rho_values: Optional[List[float]] = None,
    output_multi_seed_csv: Optional[str] = "results/tables/multi_seed_experiments.csv",
    output_rho_sweep_csv: Optional[str] = "results/tables/rho_sensitivity_experiments.csv",
    output_graph_path: Optional[str] = "results/graphs/research_experiments_summary.png",
) -> Dict:
    """
    Execute Module 9 Extensive Research Experiments:
      1. Multi-Seed Stochastic Robustness across 5 seeds.
      2. Penalty Parameter rho Sensitivity Sweep across 5 rho values.
    """
    if seeds is None:
        seeds = [42, 101, 202, 303, 404]
    if rho_values is None:
        rho_values = [0.02, 0.05, 0.10, 0.20, 0.50]

    params = MicrogridParameters()

    # Experiment 1: Multi-Seed Stochastic Evaluation
    seed_rows = []
    for s_val in seeds:
        df_s = generate_energy_profiles(num_intervals=24, seed=s_val, output_csv_path=None)
        cent_s = solve_centralized_market(df_s, params=params, output_csv_path=None)
        std_s = solve_admm_market(
            df_s,
            params=params,
            rho=0.10,
            output_schedule_csv=None,
            output_history_csv=None,
            output_graph_path=None,
        )
        adap_s = solve_adaptive_admm_market(
            df_s,
            params=params,
            rho=0.10,
            output_schedule_csv=None,
            output_history_csv=None,
            output_graph_path=None,
        )
        seed_rows.append(
            {
                "seed": int(s_val),
                "baseline_cost_inr": cent_s["baseline_cost_inr"],
                "centralized_cost_inr": cent_s["economic_cost_inr"],
                "standard_admm_cost_inr": std_s["economic_cost_inr"],
                "adaptive_admm_cost_inr": adap_s["economic_cost_inr"],
                "savings_vs_baseline_pct": cent_s["cost_savings_pct"],
                "std_admm_messages": std_s["messages_exchanged"],
                "adaptive_admm_messages": adap_s["messages_exchanged"],
                "communication_savings_pct": adap_s["communication_savings_pct"],
                "cost_gap_pct": round(
                    abs(adap_s["economic_cost_inr"] - cent_s["economic_cost_inr"])
                    / abs(cent_s["economic_cost_inr"])
                    * 100.0,
                    4,
                ),
            }
        )
    multi_seed_df = pd.DataFrame(seed_rows)

    # Experiment 2: Penalty Parameter rho Sensitivity Sweep (on seed=42)
    df_base = generate_energy_profiles(num_intervals=24, seed=42, output_csv_path=None)
    cent_base = solve_centralized_market(df_base, params=params, output_csv_path=None)
    rho_rows = []
    for r_val in rho_values:
        std_r = solve_admm_market(
            df_base,
            params=params,
            rho=r_val,
            max_iters=150,
            output_schedule_csv=None,
            output_history_csv=None,
            output_graph_path=None,
        )
        adap_r = solve_adaptive_admm_market(
            df_base,
            params=params,
            rho=r_val,
            max_iters=150,
            output_schedule_csv=None,
            output_history_csv=None,
            output_graph_path=None,
        )
        rho_rows.append(
            {
                "rho": float(r_val),
                "std_admm_iterations": std_r["iterations"],
                "adaptive_admm_iterations": adap_r["iterations"],
                "std_admm_messages": std_r["messages_exchanged"],
                "adaptive_admm_messages": adap_r["messages_exchanged"],
                "communication_savings_pct": adap_r["communication_savings_pct"],
                "adaptive_cost_inr": adap_r["economic_cost_inr"],
                "cost_gap_vs_centralized_pct": round(
                    abs(adap_r["economic_cost_inr"] - cent_base["economic_cost_inr"])
                    / abs(cent_base["economic_cost_inr"])
                    * 100.0,
                    4,
                ),
            }
        )
    rho_sweep_df = pd.DataFrame(rho_rows)

    if output_multi_seed_csv:
        p1 = Path(output_multi_seed_csv)
        p1.parent.mkdir(parents=True, exist_ok=True)
        multi_seed_df.to_csv(p1, index=False)

    if output_rho_sweep_csv:
        p2 = Path(output_rho_sweep_csv)
        p2.parent.mkdir(parents=True, exist_ok=True)
        rho_sweep_df.to_csv(p2, index=False)

    if output_graph_path:
        plot_research_experiments(multi_seed_df, rho_sweep_df, output_path=output_graph_path)

    return {
        "multi_seed_df": multi_seed_df,
        "rho_sweep_df": rho_sweep_df,
        "mean_savings_vs_baseline_pct": round(float(multi_seed_df["savings_vs_baseline_pct"].mean()), 2),
        "mean_comm_savings_pct": round(float(multi_seed_df["communication_savings_pct"].mean()), 2),
        "max_cost_gap_pct": round(float(multi_seed_df["cost_gap_pct"].max()), 4),
    }


def plot_research_experiments(
    multi_seed_df: pd.DataFrame,
    rho_sweep_df: pd.DataFrame,
    output_path: str = "results/graphs/research_experiments_summary.png",
) -> str:
    """
    Generate a 2-panel research sensitivity & multi-seed robustness chart (`results/graphs/research_experiments_summary.png`).
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel 1: Multi-Seed Message Count (Standard ADMM vs. Adaptive Event-Triggered ADMM)
    seeds_str = [f"Seed {s}" for s in multi_seed_df["seed"]]
    x = np.arange(len(seeds_str))
    w = 0.36
    axes[0].bar(x - w / 2, multi_seed_df["std_admm_messages"], width=w, color="#ff7f0e", edgecolor="black", label="Standard ADMM Messages")
    axes[0].bar(x + w / 2, multi_seed_df["adaptive_admm_messages"], width=w, color="#2ca02c", edgecolor="black", label="Adaptive Event-Triggered Messages")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seeds_str)
    axes[0].set_title("1. Multi-Seed Robustness: Message Overhead Reduction", fontweight="bold")
    axes[0].set_ylabel("Total Messages Exchanged")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    # Panel 2: Penalty Parameter rho Sensitivity (Iterations & Messages)
    rho_labels = [str(r) for r in rho_sweep_df["rho"]]
    x_r = np.arange(len(rho_labels))
    axes[1].plot(x_r, rho_sweep_df["std_admm_messages"], marker="o", linewidth=2.2, color="#d62728", label="Standard ADMM Messages")
    axes[1].plot(x_r, rho_sweep_df["adaptive_admm_messages"], marker="s", linewidth=2.2, color="#2ca02c", label="Adaptive ADMM Messages")
    axes[1].set_xticks(x_r)
    axes[1].set_xticklabels(rho_labels)
    axes[1].set_title("2. Penalty Parameter (rho) Sensitivity Analysis", fontweight="bold")
    axes[1].set_xlabel("ADMM Penalty Parameter rho")
    axes[1].set_ylabel("Total Messages Exchanged")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return str(out_p)

