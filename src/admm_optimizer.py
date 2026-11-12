"""
Module 4: Standard ADMM Distributed Optimization
================================================
Implements the Standard Sharing / Exchange Alternating Direction Method of
Multipliers (ADMM) (Boyd et al., 2011, Section 7.3) for the exact multi-period
industrial microgrid energy trading problem solved centrally in Module 3.

Mathematical Formulation of Standard Exchange ADMM
--------------------------------------------------
We decompose the centralized problem across M = N_p + 2 autonomous agents over
horizon T = {0, ..., N_t - 1}:
  - Agents m = 0 .. N_p - 1 : Industrial Factory Prosumers (Buyers & Solar Sellers)
  - Agent  m = N_p          : Industrial Battery Energy Storage System (BESS)
  - Agent  m = N_p + 1      : PCC Microgrid Coordinator (External Grid Import/Export & P2P Clearing)

1. Local Variables (x_m in R^{N_t}):
   Each agent m controls its local net power injection vector x_m(t) into the microgrid bus:
   - Factory Prosumer i (m = i):
       x_i(t) = s_{i,t} - b_{i,t},   where b_{i,t} = D_{i,t} (fixed demand) and 0 <= s_{i,t} <= S_{i,t}
       Local cost: f_i(x_i) = (alpha_reg / 2) * ||s_i||_2^2
   - Battery Agent (m = BESS):
       x_batt(t) = P_dis(t) - P_ch(t),  subject to SoC dynamics E(t+1) = E(t) + eta_ch P_ch(t) - P_dis(t)/eta_dis,
       E_min <= E(t) <= E_max, 0 <= P_ch <= P_ch_max, 0 <= P_dis <= P_dis_max.
       Local cost: f_batt(x_batt) = c_deg * sum_t (P_ch(t) + P_dis(t)) + (alpha_reg / 2) * (||P_ch||_2^2 + ||P_dis||_2^2)
   - PCC Coordinator Agent (m = PCC):
       x_pcc(t) = G_imp(t) - G_exp(t),  subject to 0 <= G_imp, G_exp <= G_pcc_max,
       and P2P internal volume p_p2p(t) = sum_i b_{i,t} + P_ch(t) + G_exp(t) - G_imp(t).
       Local cost: f_pcc(x_pcc) = sum_t [ pi_buy(t) G_imp(t) - pi_sell(t) G_exp(t) + c_p2p p_p2p(t) ]
                                  + (alpha_reg / 2) * (||G_imp||_2^2 + ||G_exp||_2^2)

2. Global Power Balance & Consensus Variables (z_m in R^{N_t}):
   Microgrid power balance at every hour t requires that the sum of all net power injections equals zero:
       sum_{m=1}^{M} x_m(t) = 0   for all t in T.
   Introducing auxiliary consensus copies z_m(t) such that x_m = z_m and sum_{m=1}^{M} z_m = 0,
   the optimal z-update is the projection onto the zero-sum hyperplane:
       z_m^{k+1}(t) = x_m^{k+1}(t) - x_bar^{k+1}(t),
   where x_bar^{k+1}(t) = (1 / M) * sum_{m=1}^{M} x_m^{k+1}(t) is the average power imbalance.

3. Dual Variables (u_m in R^{N_t}, or scaled dual variable u(t) = lambda(t) / rho):
   By consensus symmetry, all agents share a common scaled dual price vector u^k in R^{N_t}:
       u^{k+1}(t) = u^k(t) + x_bar^{k+1}(t)
   The shadow price (locational marginal price of microgrid power balance) is lambda^k(t) = rho * u^k(t).

4. Penalty Parameter (rho > 0):
   Controls the quadratic augmented Lagrangian penalty (rho / 2) * ||x_m - z_m^k + u^k||_2^2.

5. ADMM Iteration Steps (Iteration k -> k + 1):
   - Step 1 (Parallel Local x_m-updates):
     For each agent m = 1..M in parallel, given target profile target_m^k = x_m^k - x_bar^k - u^k:
       x_m^{k+1} = argmin_{x_m in X_m}  f_m(x_m) + (rho / 2) * ||x_m - target_m^k||_2^2
   - Step 2 (Global Consensus Averaging / z-update):
       x_bar^{k+1} = (1 / M) * sum_{m=1}^{M} x_m^{k+1}
       z_m^{k+1}   = x_m^{k+1} - x_bar^{k+1}
   - Step 3 (Dual Price Update):
       u^{k+1} = u^k + x_bar^{k+1}

6. Primal and Dual Residuals & Stopping Criteria (Boyd et al., 2011):
   - Primal residual vector: r^{k+1}(t) = sum_{m=1}^{M} x_m^{k+1}(t) = M * x_bar^{k+1}(t)  (total power imbalance)
     Primal residual norm:   ||r^{k+1}||_2 = sqrt( sum_{m=1}^{M} ||x_m^{k+1} - z_m^{k+1}||_2^2 ) = sqrt(M) * ||x_bar^{k+1}||_2
   - Dual residual norm:     ||s^{k+1}||_2 = rho * sqrt( sum_{m=1}^{M} ||z_m^{k+1} - z_m^k||_2^2 )
   - Convergence Criterion:
       ||r^{k+1}||_2 <= eps_pri   AND   ||s^{k+1}||_2 <= eps_dual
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
    rho: float = 0.002,
    max_iters: int = 150,
    abs_tol: float = 1e-3,
    rel_tol: float = 1e-4,
    output_schedule_csv: Optional[str] = "results/tables/admm_results.csv",
    output_history_csv: Optional[str] = "results/tables/admm_convergence_history.csv",
    output_graph_path: Optional[str] = "results/graphs/admm_convergence.png",
) -> Dict:
    """
    Execute Standard Exchange ADMM for the multi-period microgrid energy trading problem.

    Tracks per iteration:
        - iteration (int)
        - objective_value (float)
        - economic_cost_usd (float)
        - primal_residual (float)
        - dual_residual (float)
        - eps_pri (float)
        - eps_dual (float)
        - cumulative_time_sec (float)
        - coordination_rounds (int)
        - messages_exchanged (int)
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
        pi_buy_vec[t_idx] = float(df_t["electricity_price_usd_kwh"].iloc[0])
        pi_sell_vec[t_idx] = float(df_t["feed_in_price_usd_kwh"].iloc[0])
        pi_p2p_vec[t_idx] = float(df_t["p2p_reference_price_usd_kwh"].iloc[0])
        for p_idx, pid in enumerate(participants):
            row = df_t[df_t["participant_id"] == pid].iloc[0]
            demand_mat[t_idx, p_idx] = float(row["deficit_kw"])
            surplus_mat[t_idx, p_idx] = float(row["surplus_kw"])

    total_buyer_demand_t = np.sum(demand_mat, axis=1)

    # Pre-build parameterized CVXPY subproblems for BESS (m = n_p) and PCC (m = n_p + 1)
    # Note: Factory prosumer subproblems (m = 0..n_p-1) have an exact analytical closed-form projection
    # because they are separable box-constrained quadratic programs!
    # Specifically, for factory i:
    #   min_{0 <= s_i <= S_i}  0.5 * alpha_reg * ||s_i||_2^2 + 0.5 * rho * ||(s_i - D_i) - target_i||_2^2
    #   => s_i* = clip( (rho * (D_i + target_i)) / (alpha_reg + rho), 0, S_i )

    # BESS Subproblem (CVXPY Parameterized QP)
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

    # Note: When the BESS charges (p_ch_var) or discharges (p_dis_var), internal microgrid P2P
    # flow changes accordingly. Under the centralized objective where p_p2p = D_total + P_ch - G_imp + G_exp,
    # P_ch carries marginal P2P wheeling fee +c_p2p when matched locally, so we include the exact
    # linear cost weights matching Module 3.
    batt_obj = (
        params.battery_degradation_cost * cp.sum(p_ch_var + p_dis_var) * params.dt_hours
        + params.p2p_transaction_fee * cp.sum(p_dis_var) * params.dt_hours
        + 0.5 * params.regularization_weight * (cp.sum_squares(p_ch_var) + cp.sum_squares(p_dis_var))
        + 0.5 * rho * cp.sum_squares(x_batt_expr - target_batt_param)
    )
    batt_prob = cp.Problem(cp.Minimize(batt_obj), batt_constraints)

    # PCC Coordinator Subproblem (Analytical closed-form separable projection per hour t, or CVXPY)
    # At hour t, PCC controls G_imp(t) >= 0 and G_exp(t) >= 0, with x_pcc(t) = G_imp(t) - G_exp(t).
    # In the centralized model, p_p2p(t) = sum_i s_{i,t} + P_dis(t) - G_exp(t).
    # Thus G_imp(t) has effective marginal cost pi_buy(t), and G_exp(t) has effective
    # marginal cost (-pi_sell(t) - c_p2p).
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

    # Initialize local variables x_m (shape: m_agents x n_t), consensus z_m, and scaled dual u
    x_agents = np.zeros((m_agents, n_t))
    # Warm-start x_agents with uncoordinated net injections
    for p_idx in range(n_p):
        x_agents[p_idx, :] = surplus_mat[:, p_idx] - demand_mat[:, p_idx]
    x_agents[n_p, :] = 0.0  # BESS idle initially
    x_agents[n_p + 1, :] = -np.sum(x_agents[:n_p, :], axis=0)  # PCC balances initial net load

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

        # Target profile for each agent m: target_m = z_m^k - u^k
        targets = z_agents - u_dual[None, :]

        # 1. Parallel Factory Prosumer Updates (m = 0 .. n_p - 1)
        # Note: From the centralized objective, p_p2p(t) = max(D_total(t) + P_ch(t) - G_imp(t),
        #       sum_i s_{i,t} + P_dis(t) - G_exp(t)). Whenever factory i supplies s_{i,t} <= S_{i,t}
        #       and the PCC marginal price is > 0, s_{i,t} is always at its upper bound S_{i,t}
        #       unless regularizer + dual price makes it negative.
        for p_idx in range(n_p):
            target_p = targets[p_idx, :]
            s_opt = (
                rho * (demand_mat[:, p_idx] + target_p)
                - params.p2p_transaction_fee * params.dt_hours
            ) / (params.regularization_weight + rho)
            s_opt = np.clip(s_opt, 0.0, surplus_mat[:, p_idx])
            s_alloc[:, p_idx] = s_opt
            x_agents[p_idx, :] = s_opt - demand_mat[:, p_idx]

        # 2. Battery Agent Update (m = n_p)
        target_batt_param.value = targets[n_p, :]
        batt_prob.solve(solver=cp.CLARABEL)
        p_ch_val = np.maximum(0.0, p_ch_var.value)
        p_dis_val = np.maximum(0.0, p_dis_var.value)
        soc_val = soc_var.value.copy()
        x_agents[n_p, :] = p_dis_val - p_ch_val

        # 3. PCC Coordinator Update (m = n_p + 1)
        target_pcc_param.value = targets[n_p + 1, :]
        pcc_prob.solve(solver=cp.CLARABEL)
        g_imp_val = np.maximum(0.0, g_imp_var.value)
        g_exp_val = np.maximum(0.0, g_exp_var.value)
        x_agents[n_p + 1, :] = g_imp_val - g_exp_val

        # 4. Global Consensus Update (z-update)
        x_bar = np.mean(x_agents, axis=0)
        z_agents = x_agents - x_bar[None, :]

        # 5. Dual Variable Update (u-update)
        u_dual = u_dual + x_bar

        # 6. Residual & Objective Evaluation
        # Primal residual: r_m = x_m - z_m = x_bar  => ||r||_2 = sqrt( sum_m ||x_m - z_m||_2^2 )
        primal_res_mat = x_agents - z_agents
        primal_res_norm = float(np.linalg.norm(primal_res_mat))

        # Dual residual: s_m = -rho * (z_m^{k+1} - z_m^k) => ||s||_2 = rho * ||z^{k+1} - z^k||_F
        dual_res_mat = -rho * (z_agents - z_prev)
        dual_res_norm = float(np.linalg.norm(dual_res_mat))

        # Stopping tolerances (Boyd et al., 2011, Section 3.3.1)
        nx_sqrt = np.sqrt(m_agents * n_t)
        norm_x = float(np.linalg.norm(x_agents))
        norm_z = float(np.linalg.norm(z_agents))
        norm_y = float(rho * np.sqrt(m_agents) * np.linalg.norm(u_dual))

        eps_pri = float(nx_sqrt * abs_tol + rel_tol * max(norm_x, norm_z))
        eps_dual = float(nx_sqrt * abs_tol + rel_tol * norm_y)

        # Evaluate economic cost and regularized objective at current iterate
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
                "economic_cost_usd": round(econ_cost, 4),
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

    # Build final schedule DataFrame (Deliverable #4: results/tables/admm_results.csv)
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
                "admm_shadow_price_usd_kwh": round(float(rho * u_dual[t]), 4),
                "admm_cost_usd": round(float(step_econ_cost), 4),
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
        "economic_cost_usd": float(history_df["economic_cost_usd"].iloc[-1]),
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
    Generate the two-panel ADMM convergence figure (`results/graphs/admm_convergence.png` — Deliverable #6):
      Panel 1: Primal and Dual Residuals vs. Iteration (log scale) with stopping thresholds.
      Panel 2: Objective / Total Economic Cost trajectory vs. Iteration.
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

    axes[1].plot(iters, history_df["economic_cost_usd"], linewidth=2.2, color="#2ca02c", label="ADMM Economic Cost ($)")
    axes[1].axhline(history_df["economic_cost_usd"].iloc[-1], color="black", linestyle=":", label=f"Converged Cost (${history_df['economic_cost_usd'].iloc[-1]:.2f})")
    axes[1].set_title("ADMM Total Microgrid Trading Cost vs. Iteration")
    axes[1].set_xlabel("Coordination Iteration k")
    axes[1].set_ylabel("Total Net Trading Cost ($)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return str(out_p)


if __name__ == "__main__":
    df_profiles = pd.read_csv("data/generated/energy_profiles.csv")
    admm_res = solve_admm_market(
        df_profiles,
        rho=0.002,
        max_iters=150,
        abs_tol=1e-3,
        rel_tol=1e-4,
        output_schedule_csv="results/tables/admm_results.csv",
        output_history_csv="results/tables/admm_convergence_history.csv",
        output_graph_path="results/graphs/admm_convergence.png",
    )
    print("=== MODULE 4: STANDARD ADMM DISTRIBUTED OPTIMIZATION ===")
    print(f"Converged           : {admm_res['converged']}")
    print(f"Iterations (Rounds) : {admm_res['iterations']}")
    print(f"Messages Exchanged  : {admm_res['messages_exchanged']}")
    print(f"Penalty rho         : {admm_res['rho']}")
    print(f"Solve Time          : {admm_res['solve_time_sec']:.4f} s")
    print(f"Final Primal Resid  : {admm_res['final_primal_residual']:.6f} kW")
    print(f"Final Dual Resid    : {admm_res['final_dual_residual']:.6f}")
    print(f"Objective Value     : {admm_res['objective_value']:.4f}")
    print(f"ADMM Economic Cost  : ${admm_res['economic_cost_usd']:.2f}")
    print("\nSaved Schedule CSV  : results/tables/admm_results.csv")
    print("Saved History CSV   : results/tables/admm_convergence_history.csv")
    print("Saved Graph         : results/graphs/admm_convergence.png")
