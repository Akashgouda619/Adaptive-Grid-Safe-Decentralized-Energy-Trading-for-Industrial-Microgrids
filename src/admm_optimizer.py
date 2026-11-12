"""
Module 4: Standard ADMM Distributed Optimization (Indian Rupee INR ₹/kWh)
=========================================================================
Implements the Standard Sharing / Exchange Alternating Direction Method of
Multipliers (ADMM) (Boyd et al., 2011, Section 7.3) for the exact multi-period
industrial microgrid energy trading problem solved centrally in Module 3.
"""

import time
from pathlib import Path
from typing import Dict, List, Optional
import cvxpy as cp
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.centralized_optimizer import MicrogridParameters


def solve_admm_market(
    df: pd.DataFrame,
    params: Optional[MicrogridParameters] = None,
    rho: float = 0.10,
    max_iters: int = 150,
    abs_tol: float = 1e-3,
    rel_tol: float = 1e-4,
    output_schedule_csv: Optional[str] = "results/tables/admm_results.csv",
    output_history_csv: Optional[str] = "results/tables/admm_convergence_history.csv",
    output_graph_path: Optional[str] = "results/graphs/admm_convergence.png",
) -> Dict:
    """
    Execute Standard Exchange ADMM for the multi-period microgrid energy trading problem (INR ₹).
    """
    if params is None:
        params = MicrogridParameters()
    if rho <= 0:
        raise ValueError("Penalty parameter rho must be strictly positive.")
    if max_iters <= 0:
        raise ValueError("max_iters must be positive.")

    t_start = time.perf_counter()

    participants = sorted(df["participant_id"].unique())
    time_steps = sorted(df["time_step"].unique())
    n_t = len(time_steps)
    n_p = len(participants)
    m_agents = n_p + 2  # N_p factories + 1 BESS + 1 PCC Coordinator

    demand_mat = np.zeros((n_t, n_p))
    surplus_mat = np.zeros((n_t, n_p))
    pi_buy_vec = np.zeros(n_t)
    pi_sell_vec = np.zeros(n_t)
    pi_p2p_vec = np.zeros(n_t)

    for t_idx, t_val in enumerate(time_steps):
        df_t = df[df["time_step"] == t_val]
        pi_buy_vec[t_idx] = float(df_t["electricity_price_inr_kwh"].iloc[0])
        pi_sell_vec[t_idx] = float(df_t["feed_in_price_inr_kwh"].iloc[0])
        pi_p2p_vec[t_idx] = float(df_t["p2p_reference_price_inr_kwh"].iloc[0])
        for p_idx, pid in enumerate(participants):
            row = df_t[df_t["participant_id"] == pid].iloc[0]
            demand_mat[t_idx, p_idx] = float(row["deficit_kw"])
            surplus_mat[t_idx, p_idx] = float(row["surplus_kw"])

    total_buyer_demand_t = np.sum(demand_mat, axis=1)

    target_batt_param = cp.Parameter(n_t, name="target_batt")
    p_ch_var = cp.Variable(n_t, nonneg=True)
    p_dis_var = cp.Variable(n_t, nonneg=True)
    soc_var = cp.Variable(n_t + 1)
    x_batt_expr = p_dis_var - p_ch_var

    batt_constraints = [
        soc_var[0] == params.battery_init_soc_kwh,
        soc_var >= params.battery_min_soc_kwh,
        soc_var <= params.battery_capacity_kwh,
        soc_var[n_t] >= params.battery_terminal_min_soc_kwh,
        p_ch_var <= params.battery_charge_limit_kw,
        p_dis_var <= params.battery_discharge_limit_kw,
    ]
    for t in range(n_t):
        batt_constraints.append(
            soc_var[t + 1]
            == soc_var[t]
            + (
                params.battery_charge_eff * p_ch_var[t]
                - (1.0 / params.battery_discharge_eff) * p_dis_var[t]
            )
            * params.dt_hours
        )

    batt_obj = (
        params.battery_degradation_cost * cp.sum(p_ch_var + p_dis_var) * params.dt_hours
        + params.p2p_transaction_fee * cp.sum(p_dis_var) * params.dt_hours
        + 0.5 * params.regularization_weight * (cp.sum_squares(p_ch_var) + cp.sum_squares(p_dis_var))
        + 0.5 * rho * cp.sum_squares(x_batt_expr - target_batt_param)
    )
    batt_prob = cp.Problem(cp.Minimize(batt_obj), batt_constraints)

    target_pcc_param = cp.Parameter(n_t, name="target_pcc")
    g_imp_var = cp.Variable(n_t, nonneg=True)
    g_exp_var = cp.Variable(n_t, nonneg=True)
    x_pcc_expr = g_imp_var - g_exp_var

    pcc_constraints = [
        g_imp_var <= params.pcc_max_kw,
        g_exp_var <= params.pcc_max_kw,
    ]
    pcc_obj = (
        cp.sum(cp.multiply(pi_buy_vec, g_imp_var)) * params.dt_hours
        + cp.sum(cp.multiply(-pi_sell_vec - params.p2p_transaction_fee, g_exp_var)) * params.dt_hours
        + 0.5 * params.regularization_weight * (cp.sum_squares(g_imp_var) + cp.sum_squares(g_exp_var))
        + 0.5 * rho * cp.sum_squares(x_pcc_expr - target_pcc_param)
    )
    pcc_prob = cp.Problem(cp.Minimize(pcc_obj), pcc_constraints)

    x_agents = np.zeros((m_agents, n_t))
    for p_idx in range(n_p):
        x_agents[p_idx, :] = surplus_mat[:, p_idx] - demand_mat[:, p_idx]
    x_agents[n_p, :] = 0.0
    x_agents[n_p + 1, :] = -np.sum(x_agents[:n_p, :], axis=0)

    x_bar = np.mean(x_agents, axis=0)
    z_agents = x_agents - x_bar[None, :]
    u_dual = np.zeros(n_t)

    s_alloc = surplus_mat.copy()
    p_ch_val = np.zeros(n_t)
    p_dis_val = np.zeros(n_t)
    soc_val = np.full(n_t + 1, params.battery_init_soc_kwh)
    g_imp_val = np.zeros(n_t)
    g_exp_val = np.zeros(n_t)

    history_records: List[Dict] = []
    converged = False
    iters_run = 0

    for k in range(1, max_iters + 1):
        iters_run = k
        z_prev = z_agents.copy()
        targets = z_agents - u_dual[None, :]

        for p_idx in range(n_p):
            target_p = targets[p_idx, :]
            s_opt = (
                rho * (demand_mat[:, p_idx] + target_p)
                - params.p2p_transaction_fee * params.dt_hours
            ) / (params.regularization_weight + rho)
            s_opt = np.clip(s_opt, 0.0, surplus_mat[:, p_idx])
            s_alloc[:, p_idx] = s_opt
            x_agents[p_idx, :] = s_opt - demand_mat[:, p_idx]

        target_batt_param.value = targets[n_p, :]
        batt_prob.solve(solver=cp.CLARABEL)
        p_ch_val = np.maximum(0.0, p_ch_var.value)
        p_dis_val = np.maximum(0.0, p_dis_var.value)
        soc_val = soc_var.value.copy()
        x_agents[n_p, :] = p_dis_val - p_ch_val

        target_pcc_param.value = targets[n_p + 1, :]
        pcc_prob.solve(solver=cp.CLARABEL)
        g_imp_val = np.maximum(0.0, g_imp_var.value)
        g_exp_val = np.maximum(0.0, g_exp_var.value)
        x_agents[n_p + 1, :] = g_imp_val - g_exp_val

        x_bar = np.mean(x_agents, axis=0)
        z_agents = x_agents - x_bar[None, :]
        u_dual = u_dual + x_bar

        primal_res_mat = x_agents - z_agents
        primal_res_norm = float(np.linalg.norm(primal_res_mat))

        dual_res_mat = -rho * (z_agents - z_prev)
        dual_res_norm = float(np.linalg.norm(dual_res_mat))

        nx_sqrt = np.sqrt(m_agents * n_t)
        norm_x = float(np.linalg.norm(x_agents))
        norm_z = float(np.linalg.norm(z_agents))
        norm_y = float(rho * np.sqrt(m_agents) * np.linalg.norm(u_dual))

        eps_pri = float(nx_sqrt * abs_tol + rel_tol * max(norm_x, norm_z))
        eps_dual = float(nx_sqrt * abs_tol + rel_tol * norm_y)

        p2p_val = np.maximum(0.0, np.sum(s_alloc, axis=1) + p_dis_val - g_exp_val)
        grid_cost = float(np.sum(pi_buy_vec * g_imp_val - pi_sell_vec * g_exp_val) * params.dt_hours)
        p2p_fee = float(params.p2p_transaction_fee * np.sum(p2p_val) * params.dt_hours)
        deg_cost = float(params.battery_degradation_cost * np.sum(p_ch_val + p_dis_val) * params.dt_hours)
        econ_cost = grid_cost + p2p_fee + deg_cost

        reg_term = float(
            0.5
            * params.regularization_weight
            * (
                np.sum(s_alloc**2)
                + np.sum(p_ch_val**2)
                + np.sum(p_dis_val**2)
                + np.sum(g_imp_val**2)
                + np.sum(g_exp_val**2)
            )
        )
        obj_val = econ_cost + reg_term
        elapsed = time.perf_counter() - t_start

        history_records.append(
            {
                "iteration": int(k),
                "objective_value": round(obj_val, 4),
                "economic_cost_inr": round(econ_cost, 4),
                "primal_residual": round(primal_res_norm, 6),
                "dual_residual": round(dual_res_norm, 6),
                "eps_pri": round(eps_pri, 6),
                "eps_dual": round(eps_dual, 6),
                "cumulative_time_sec": round(elapsed, 5),
                "coordination_rounds": int(k),
                "messages_exchanged": int(k * 2 * m_agents),
            }
        )

        if primal_res_norm <= eps_pri and dual_res_norm <= eps_dual:
            converged = True
            break

    total_time = time.perf_counter() - t_start
    history_df = pd.DataFrame(history_records)

    p2p_final = np.maximum(0.0, np.sum(s_alloc, axis=1) + p_dis_val - g_exp_val)
    schedule_records = []
    for t in range(n_t):
        step_grid_cost = (pi_buy_vec[t] * g_imp_val[t] - pi_sell_vec[t] * g_exp_val[t]) * params.dt_hours
        step_p2p_fee = params.p2p_transaction_fee * p2p_final[t] * params.dt_hours
        step_deg_cost = params.battery_degradation_cost * (p_ch_val[t] + p_dis_val[t]) * params.dt_hours
        step_econ_cost = step_grid_cost + step_p2p_fee + step_deg_cost

        balance_res = (
            (np.sum(s_alloc[t, :]) + p_dis_val[t] + g_imp_val[t])
            - (total_buyer_demand_t[t] + p_ch_val[t] + g_exp_val[t])
        )
        schedule_records.append(
            {
                "time_step": int(time_steps[t]),
                "buyer_demand_kw": round(float(total_buyer_demand_t[t]), 4),
                "seller_supply_kw": round(float(np.sum(s_alloc[t, :])), 4),
                "p2p_traded_kw": round(float(p2p_final[t]), 4),
                "battery_charge_kw": round(float(p_ch_val[t]), 4),
                "battery_discharge_kw": round(float(p_dis_val[t]), 4),
                "battery_soc_kwh": round(float(soc_val[t + 1]), 4),
                "grid_import_kw": round(float(g_imp_val[t]), 4),
                "grid_export_kw": round(float(g_exp_val[t]), 4),
                "power_balance_residual_kw": round(float(balance_res), 6),
                "admm_shadow_price_inr_kwh": round(float(rho * u_dual[t]), 4),
                "admm_cost_inr": round(float(step_econ_cost), 4),
            }
        )

    schedule_df = pd.DataFrame(schedule_records)

    if output_schedule_csv:
        p_sched = Path(output_schedule_csv)
        p_sched.parent.mkdir(parents=True, exist_ok=True)
        schedule_df.to_csv(p_sched, index=False)

    if output_history_csv:
        p_hist = Path(output_history_csv)
        p_hist.parent.mkdir(parents=True, exist_ok=True)
        history_df.to_csv(p_hist, index=False)

    if output_graph_path:
        plot_admm_convergence(history_df, rho=rho, output_path=output_graph_path)

    return {
        "converged": converged,
        "iterations": iters_run,
        "coordination_rounds": iters_run,
        "messages_exchanged": iters_run * 2 * m_agents,
        "rho": rho,
        "objective_value": float(history_df["objective_value"].iloc[-1]),
        "economic_cost_inr": float(history_df["economic_cost_inr"].iloc[-1]),
        "final_primal_residual": float(history_df["primal_residual"].iloc[-1]),
        "final_dual_residual": float(history_df["dual_residual"].iloc[-1]),
        "solve_time_sec": round(float(total_time), 5),
        "schedule_df": schedule_df,
        "history_df": history_df,
        "seller_allocations": s_alloc,
    }


def plot_admm_convergence(
    history_df: pd.DataFrame,
    rho: float,
    output_path: str = "results/graphs/admm_convergence.png",
) -> str:
    """
    Generate the two-panel ADMM convergence figure (`results/graphs/admm_convergence.png`):
      Panel 1: Primal and Dual Residuals vs. Iteration (log scale) with stopping thresholds.
      Panel 2: Objective / Total Economic Cost (INR ₹) trajectory vs. Iteration.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    iters = history_df["iteration"]
    axes[0].semilogy(iters, np.maximum(1e-8, history_df["primal_residual"]), label="Primal Residual ||r^k||_2", linewidth=2, color="#1f77b4")
    axes[0].semilogy(iters, np.maximum(1e-8, history_df["dual_residual"]), label="Dual Residual ||s^k||_2", linewidth=2, color="#d62728")
    axes[0].semilogy(iters, history_df["eps_pri"], linestyle="--", color="#1f77b4", alpha=0.7, label="Primal Tolerance eps_pri")
    axes[0].semilogy(iters, history_df["eps_dual"], linestyle="--", color="#d62728", alpha=0.7, label="Dual Tolerance eps_dual")
    axes[0].set_title(f"ADMM Residuals Convergence (rho = {rho})")
    axes[0].set_xlabel("Coordination Iteration k")
    axes[0].set_ylabel("Residual L2 Norm (log scale)")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(iters, history_df["economic_cost_inr"], linewidth=2.2, color="#2ca02c", label="ADMM Economic Cost (₹)")
    axes[1].axhline(history_df["economic_cost_inr"].iloc[-1], color="black", linestyle=":", label=f"Converged Cost (₹{history_df['economic_cost_inr'].iloc[-1]:,.2f})")
    axes[1].set_title("ADMM Total Microgrid Trading Cost vs. Iteration (INR ₹)")
    axes[1].set_xlabel("Coordination Iteration k")
    axes[1].set_ylabel("Total Net Trading Cost (₹ INR)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return str(out_p)


if __name__ == "__main__":
    df_profiles = pd.read_csv("data/generated/energy_profiles.csv")
    admm_res = solve_admm_market(df_profiles)
    print("=== MODULE 4: STANDARD ADMM DISTRIBUTED OPTIMIZATION (INR ₹) ===")
    print(f"Converged           : {admm_res['converged']}")
    print(f"Iterations (Rounds) : {admm_res['iterations']}")
    print(f"Messages Exchanged  : {admm_res['messages_exchanged']}")
    print(f"Penalty rho         : {admm_res['rho']}")
    print(f"Solve Time          : {admm_res['solve_time_sec']:.4f} s")
    print(f"Final Primal Resid  : {admm_res['final_primal_residual']:.6f} kW")
    print(f"Final Dual Resid    : {admm_res['final_dual_residual']:.6f}")
    print(f"Objective Value     : {admm_res['objective_value']:.4f}")
    print(f"ADMM Economic Cost  : ₹{admm_res['economic_cost_inr']:,.2f}")
