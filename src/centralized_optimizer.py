"""
Module 3: Centralized Energy Market Optimization (Indian Rupee INR ₹/kWh)
=========================================================================
Formulates and solves the multi-period centralized convex optimization problem
for an industrial microgrid with buyers, solar PV sellers, a Battery Energy
Storage System (BESS), and a utility grid Point of Common Coupling (PCC).

Pricing & Economic Assumptions (Indian Industrial Tariff in INR ₹/kWh):
  1. Utility Grid Import Tariff: pi_buy(t) [₹/kWh] (Time-of-Use tariff: ₹6.00 off-peak, ₹8.50 daytime, ₹11.50 peak)
  2. Utility Grid Feed-in Tariff: pi_sell(t) [₹/kWh], with pi_sell(t) < pi_buy(t)
  3. Internal P2P Clearing Price: pi_p2p(t) = 0.5 * (pi_buy(t) + pi_sell(t)) [₹/kWh]
     Internal P2P wheeling/transaction fee: c_p2p = ₹0.10/kWh.
  4. Battery Degradation Cost: c_deg = ₹0.50/kWh applied to charging and discharging throughput.
  5. Strict Convexity Regularization: alpha_reg = 5e-3 so the primal problem is strictly convex
     and admits a unique optimal allocation matching the distributed ADMM formulations.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
import cvxpy as cp
import numpy as np
import pandas as pd


@dataclass
class MicrogridParameters:
    """Physical and economic parameters for the microgrid optimization model (INR ₹)."""
    battery_capacity_kwh: float = 500.0
    battery_min_soc_kwh: float = 50.0
    battery_init_soc_kwh: float = 200.0
    battery_terminal_min_soc_kwh: float = 200.0
    battery_charge_limit_kw: float = 150.0
    battery_discharge_limit_kw: float = 150.0
    battery_charge_eff: float = 0.95
    battery_discharge_eff: float = 0.95
    battery_degradation_cost: float = 0.50  # ₹0.50/kWh
    p2p_transaction_fee: float = 0.10       # ₹0.10/kWh
    regularization_weight: float = 5e-3     # Scaled for INR objective
    pcc_max_kw: float = 2000.0
    dt_hours: float = 1.0


def compute_baseline_allocation(
    df: pd.DataFrame,
    params: Optional[MicrogridParameters] = None,
) -> Dict:
    """
    Compute a simple non-cooperative baseline allocation in INR (₹) where:
    - No internal P2P trading or battery arbitrage takes place.
    - Every factory with a deficit buys 100% of its deficit from the utility grid at pi_buy(t).
    - Every factory with a solar surplus exports 100% of its surplus to the utility grid at pi_sell(t).
    """
    if params is None:
        params = MicrogridParameters()

    records = []
    total_cost = 0.0

    for t_step, df_t in df.groupby("time_step"):
        demand_t = float(df_t["deficit_kw"].sum())
        surplus_t = float(df_t["surplus_kw"].sum())
        pi_buy = float(df_t["electricity_price_inr_kwh"].iloc[0])
        pi_sell = float(df_t["feed_in_price_inr_kwh"].iloc[0])

        cost_t = (pi_buy * demand_t - pi_sell * surplus_t) * params.dt_hours
        total_cost += cost_t

        records.append(
            {
                "time_step": int(t_step),
                "baseline_grid_import_kw": round(demand_t, 4),
                "baseline_grid_export_kw": round(surplus_t, 4),
                "baseline_cost_inr": round(cost_t, 4),
            }
        )

    return {
        "total_baseline_cost_inr": round(total_cost, 4),
        "schedule_df": pd.DataFrame(records),
    }


def solve_centralized_market(
    df: pd.DataFrame,
    params: Optional[MicrogridParameters] = None,
    buyer_max_purchase_override: Optional[float] = None,
    seller_max_supply_override: Optional[float] = None,
    output_csv_path: Optional[str] = "results/tables/centralized_results.csv",
) -> Dict:
    """
    Build and solve the centralized multi-period convex optimization problem using CVXPY + CLARABEL.
    All monetary values are in Indian Rupees (INR, ₹).
    """
    if params is None:
        params = MicrogridParameters()

    t0 = time.perf_counter()

    participants = sorted(df["participant_id"].unique())
    time_steps = sorted(df["time_step"].unique())
    n_t = len(time_steps)
    n_p = len(participants)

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

    if buyer_max_purchase_override is not None:
        buyer_max_mat = np.full((n_t, n_p), float(buyer_max_purchase_override))
    else:
        buyer_max_mat = demand_mat * 1.25 + 10.0

    if seller_max_supply_override is not None:
        seller_max_mat = np.minimum(surplus_mat, float(seller_max_supply_override))
    else:
        seller_max_mat = surplus_mat.copy()

    # CVXPY Decision Variables
    b = cp.Variable((n_t, n_p), nonneg=True, name="buyer_procurement")
    s = cp.Variable((n_t, n_p), nonneg=True, name="seller_supply")
    p_p2p = cp.Variable(n_t, nonneg=True, name="p2p_traded")
    g_imp = cp.Variable(n_t, nonneg=True, name="grid_import")
    g_exp = cp.Variable(n_t, nonneg=True, name="grid_export")
    p_ch = cp.Variable(n_t, nonneg=True, name="battery_charge")
    p_dis = cp.Variable(n_t, nonneg=True, name="battery_discharge")
    soc = cp.Variable(n_t + 1, name="battery_soc")

    constraints = []
    constraints.append(b == demand_mat)
    constraints.append(b <= buyer_max_mat)
    constraints.append(s <= seller_max_mat)

    constraints.append(soc[0] == params.battery_init_soc_kwh)
    constraints.append(soc >= params.battery_min_soc_kwh)
    constraints.append(soc <= params.battery_capacity_kwh)
    constraints.append(soc[n_t] >= params.battery_terminal_min_soc_kwh)
    constraints.append(p_ch <= params.battery_charge_limit_kw)
    constraints.append(p_dis <= params.battery_discharge_limit_kw)

    constraints.append(g_imp <= params.pcc_max_kw)
    constraints.append(g_exp <= params.pcc_max_kw)

    for t in range(n_t):
        constraints.append(
            soc[t + 1]
            == soc[t]
            + (
                params.battery_charge_eff * p_ch[t]
                - (1.0 / params.battery_discharge_eff) * p_dis[t]
            )
            * params.dt_hours
        )
        constraints.append(
            cp.sum(s[t, :]) + p_dis[t] + g_imp[t] == cp.sum(b[t, :]) + p_ch[t] + g_exp[t]
        )
        constraints.append(p_p2p[t] <= cp.sum(s[t, :]) + p_dis[t])
        constraints.append(p_p2p[t] <= cp.sum(b[t, :]) + p_ch[t])
        constraints.append(p_p2p[t] >= cp.sum(s[t, :]) + p_dis[t] - g_exp[t])

    grid_cost_expr = cp.sum(cp.multiply(pi_buy_vec, g_imp) - cp.multiply(pi_sell_vec, g_exp)) * params.dt_hours
    p2p_fee_expr = params.p2p_transaction_fee * cp.sum(p_p2p) * params.dt_hours
    deg_cost_expr = params.battery_degradation_cost * cp.sum(p_ch + p_dis) * params.dt_hours
    reg_expr = 0.5 * params.regularization_weight * (
        cp.sum_squares(s)
        + cp.sum_squares(p_ch)
        + cp.sum_squares(p_dis)
        + cp.sum_squares(g_imp)
        + cp.sum_squares(g_exp)
    )

    total_objective = grid_cost_expr + p2p_fee_expr + deg_cost_expr + reg_expr
    problem = cp.Problem(cp.Minimize(total_objective), constraints)

    problem.solve(solver=cp.CLARABEL)
    solve_time = time.perf_counter() - t0

    if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        return {
            "status": problem.status,
            "objective_value": None,
            "economic_cost_inr": None,
            "solve_time_sec": solve_time,
            "results_df": pd.DataFrame(),
        }

    b_val = np.maximum(0.0, b.value)
    s_val = np.maximum(0.0, s.value)
    p2p_val = np.maximum(0.0, p_p2p.value)
    g_imp_val = np.maximum(0.0, g_imp.value)
    g_exp_val = np.maximum(0.0, g_exp.value)
    p_ch_val = np.maximum(0.0, p_ch.value)
    p_dis_val = np.maximum(0.0, p_dis.value)
    soc_val = soc.value

    baseline_info = compute_baseline_allocation(df, params=params)
    baseline_df = baseline_info["schedule_df"]

    records = []
    total_economic_cost = 0.0

    for t in range(n_t):
        step_grid_cost = (pi_buy_vec[t] * g_imp_val[t] - pi_sell_vec[t] * g_exp_val[t]) * params.dt_hours
        step_p2p_fee = params.p2p_transaction_fee * p2p_val[t] * params.dt_hours
        step_deg_cost = params.battery_degradation_cost * (p_ch_val[t] + p_dis_val[t]) * params.dt_hours
        step_econ_cost = step_grid_cost + step_p2p_fee + step_deg_cost
        total_economic_cost += step_econ_cost

        balance_residual = (
            (np.sum(s_val[t, :]) + p_dis_val[t] + g_imp_val[t])
            - (np.sum(b_val[t, :]) + p_ch_val[t] + g_exp_val[t])
        )

        records.append(
            {
                "time_step": int(time_steps[t]),
                "buyer_demand_kw": round(float(np.sum(b_val[t, :])), 4),
                "seller_supply_kw": round(float(np.sum(s_val[t, :])), 4),
                "p2p_traded_kw": round(float(p2p_val[t]), 4),
                "battery_charge_kw": round(float(p_ch_val[t]), 4),
                "battery_discharge_kw": round(float(p_dis_val[t]), 4),
                "battery_soc_kwh": round(float(soc_val[t + 1]), 4),
                "grid_import_kw": round(float(g_imp_val[t]), 4),
                "grid_export_kw": round(float(g_exp_val[t]), 4),
                "power_balance_residual_kw": round(float(balance_residual), 6),
                "grid_buy_price_inr_kwh": round(float(pi_buy_vec[t]), 4),
                "grid_sell_price_inr_kwh": round(float(pi_sell_vec[t]), 4),
                "p2p_clearing_price_inr_kwh": round(float(pi_p2p_vec[t]), 4),
                "optimized_cost_inr": round(float(step_econ_cost), 4),
                "baseline_cost_inr": round(float(baseline_df.loc[t, "baseline_cost_inr"]), 4),
            }
        )

    res_df = pd.DataFrame(records)
    if output_csv_path:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(out_path, index=False)

    baseline_total = baseline_info["total_baseline_cost_inr"]
    savings_inr = baseline_total - total_economic_cost
    savings_pct = (savings_inr / abs(baseline_total) * 100.0) if abs(baseline_total) > 1e-9 else 0.0

    return {
        "status": problem.status,
        "objective_value": float(problem.value),
        "economic_cost_inr": round(float(total_economic_cost), 4),
        "baseline_cost_inr": round(float(baseline_total), 4),
        "cost_savings_inr": round(float(savings_inr), 4),
        "cost_savings_pct": round(float(savings_pct), 2),
        "solve_time_sec": round(float(solve_time), 5),
        "results_df": res_df,
        "seller_allocations": s_val,
        "buyer_allocations": b_val,
        "battery_soc_trajectory": soc_val,
    }


if __name__ == "__main__":
    df_profiles = pd.read_csv("data/generated/energy_profiles.csv")
    result = solve_centralized_market(
        df_profiles,
        output_csv_path="results/tables/centralized_results.csv",
    )
    print("=== MODULE 3: CENTRALIZED ENERGY MARKET OPTIMIZATION (INR ₹) ===")
    print(f"Solver Status       : {result['status']}")
    print(f"Solve Time          : {result['solve_time_sec']:.4f} s")
    print(f"Objective Value     : {result['objective_value']:.4f}")
    print(f"Baseline Total Cost : ₹{result['baseline_cost_inr']:,.2f}")
    print(f"Optimized Net Cost  : ₹{result['economic_cost_inr']:,.2f}")
    print(f"Total Cost Savings  : ₹{result['cost_savings_inr']:,.2f} ({result['cost_savings_pct']:.2f}%)")
    print("\nSaved CSV: results/tables/centralized_results.csv")
