"""
Module 3: Centralized Energy Market Optimization
================================================
Formulates and solves the multi-period centralized convex optimization problem
for an industrial microgrid with buyers, solar PV sellers, a Battery Energy
Storage System (BESS), and a utility grid Point of Common Coupling (PCC).

Mathematical Formulation
------------------------
Let T = {0, ..., N_t - 1} be the set of time intervals (step duration dt = 1 h),
and I = {0, ..., N_p - 1} be the set of industrial participants.
At each interval t in T and participant i in I:
  - D_{i,t} >= 0 : Net deficit demand of participant i (kW)
  - S_{i,t} >= 0 : Available net solar surplus of participant i (kW)
  - B_max_{i,t} >= D_{i,t} : Buyer maximum purchase limit (kW)
  - S_max_{i,t} >= 0 : Seller physical export limit (kW)

Decision Variables (for each t in T):
  - b_{i,t} >= 0 : Total energy procured by buyer i (P2P + grid + battery) [kW]
  - s_{i,t} >= 0 : Total surplus energy supplied/sold by seller i [kW]
  - p_p2p_{t} >= 0 : Internal P2P energy traded directly inside the microgrid [kW]
  - G_imp_{t} >= 0 : External utility grid import at PCC [kW]
  - G_exp_{t} >= 0 : External utility grid export at PCC [kW]
  - P_ch_{t} >= 0 : Battery charging power [kW]
  - P_dis_{t} >= 0 : Battery discharging power [kW]
  - E_{t} : Battery State of Charge (SoC) at start of interval t [kWh], for t = 0..N_t

Pricing & Economic Assumptions:
  1. Utility Grid Import Tariff: pi_buy(t) [$/kWh] (Time-of-Use tariff)
  2. Utility Grid Feed-in Tariff: pi_sell(t) [$/kWh], with pi_sell(t) < pi_buy(t)
  3. Internal P2P Clearing Price: pi_p2p(t) = 0.5 * (pi_buy(t) + pi_sell(t)) [$/kWh]
     Note: In a welfare-maximizing / total-microgrid-cost-minimizing pool, internal P2P
     payments pi_p2p(t) * p_p2p(t) paid by buyers to sellers cancel out across the
     coalition, except for a small P2P network wheeling/transaction fee c_p2p ($0.002/kWh).
     We also include a small quadratic regularization term (alpha_reg * ||u||_2^2) so
     the primal problem is strictly convex and admits a unique optimal allocation that
     matches the distributed ADMM consensus formulation in Module 4.
  4. Battery Degradation Cost: c_deg ($0.01/kWh) applied to charging and discharging throughput.

Objective Function:
  Minimize  sum_{t in T} dt * [
      pi_buy(t) * G_imp_{t}
    - pi_sell(t) * G_exp_{t}
    + c_p2p * p_p2p_{t}
    + c_deg * (P_ch_{t} + P_dis_{t})
    + (alpha_reg / 2) * (sum_i s_{i,t}^2 + P_ch_{t}^2 + P_dis_{t}^2 + G_imp_{t}^2 + G_exp_{t}^2)
  ]

Subject to Constraints (for all t in T):
  1. Buyer Demand Satisfaction & Purchase Limits:
       b_{i,t} == D_{i,t},   0 <= b_{i,t} <= B_max_{i,t}   for all i
  2. Seller Supply Limits:
       0 <= s_{i,t} <= min(S_{i,t}, S_max_{i,t})           for all i
  3. Internal P2P Trade Bounds:
       0 <= p_p2p_{t} <= sum_i b_{i,t} + P_ch_{t}
       0 <= p_p2p_{t} <= sum_i s_{i,t} + P_dis_{t}
  4. Microgrid Power Balance at PCC:
       sum_i s_{i,t} + P_dis_{t} + G_imp_{t} == sum_i b_{i,t} + P_ch_{t} + G_exp_{t}
  5. Battery Operating & SoC Dynamics Limits:
       E_{0} == E_init
       E_{t+1} == E_{t} + (eta_ch * P_ch_{t} - (1 / eta_dis) * P_dis_{t}) * dt
       E_min <= E_{t} <= E_max
       0 <= P_ch_{t} <= P_ch_max
       0 <= P_dis_{t} <= P_dis_max
       E_{N_t} >= E_terminal_min  (prevents artificial end-of-horizon complete depletion)
  6. PCC Feeder Capacity Limit:
       0 <= G_imp_{t} <= G_pcc_max
       0 <= G_exp_{t} <= G_pcc_max
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import cvxpy as cp
import numpy as np
import pandas as pd


@dataclass
class MicrogridParameters:
    """Physical and economic parameters for the microgrid optimization model."""
    battery_capacity_kwh: float = 500.0
    battery_min_soc_kwh: float = 50.0
    battery_init_soc_kwh: float = 200.0
    battery_terminal_min_soc_kwh: float = 200.0
    battery_charge_limit_kw: float = 150.0
    battery_discharge_limit_kw: float = 150.0
    battery_charge_eff: float = 0.95
    battery_discharge_eff: float = 0.95
    battery_degradation_cost: float = 0.01
    p2p_transaction_fee: float = 0.002
    regularization_weight: float = 1e-4
    pcc_max_kw: float = 2000.0
    dt_hours: float = 1.0


def compute_baseline_allocation(
    df: pd.DataFrame,
    params: Optional[MicrogridParameters] = None,
) -> Dict:
    """
    Compute a simple non-cooperative baseline allocation where:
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
        pi_buy = float(df_t["electricity_price_usd_kwh"].iloc[0])
        pi_sell = float(df_t["feed_in_price_usd_kwh"].iloc[0])

        cost_t = (pi_buy * demand_t - pi_sell * surplus_t) * params.dt_hours
        total_cost += cost_t

        records.append(
            {
                "time_step": int(t_step),
                "baseline_grid_import_kw": round(demand_t, 4),
                "baseline_grid_export_kw": round(surplus_t, 4),
                "baseline_cost_usd": round(cost_t, 4),
            }
        )

    return {
        "total_baseline_cost_usd": round(total_cost, 4),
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

    Returns a dictionary containing:
        - status: Solver status string ('optimal', 'infeasible', etc.)
        - objective_value: Optimal objective value (including regularization)
        - economic_cost_usd: Pure economic net cost (Grid Import Cost - Grid Export Revenue + Fees + Degradation)
        - baseline_cost_usd: Uncoordinated utility-only baseline cost
        - cost_savings_usd: Savings achieved over baseline ($)
        - cost_savings_pct: Percentage savings achieved over baseline (%)
        - solve_time_sec: Wall-clock computation time (s)
        - results_df: Time-series DataFrame of optimal allocations
        - seller_allocations: 2D array (T x N_p) of optimal seller supplies
        - buyer_allocations: 2D array (T x N_p) of optimal buyer purchases
    """
    if params is None:
        params = MicrogridParameters()

    t0 = time.perf_counter()

    participants = sorted(df["participant_id"].unique())
    time_steps = sorted(df["time_step"].unique())
    n_t = len(time_steps)
    n_p = len(participants)

    # Extract matrices of shape (n_t, n_p)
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

    # 1. Buyer demand satisfaction & maximum purchase limits
    constraints.append(b == demand_mat)
    constraints.append(b <= buyer_max_mat)

    # 2. Seller supply limits
    constraints.append(s <= seller_max_mat)

    # 3. Battery initial and terminal SoC, capacity bounds, and power limits
    constraints.append(soc[0] == params.battery_init_soc_kwh)
    constraints.append(soc >= params.battery_min_soc_kwh)
    constraints.append(soc <= params.battery_capacity_kwh)
    constraints.append(soc[n_t] >= params.battery_terminal_min_soc_kwh)
    constraints.append(p_ch <= params.battery_charge_limit_kw)
    constraints.append(p_dis <= params.battery_discharge_limit_kw)

    # 4. PCC grid import/export capacity limits
    constraints.append(g_imp <= params.pcc_max_kw)
    constraints.append(g_exp <= params.pcc_max_kw)

    # 5. Time-coupled SoC dynamics, energy balance, and internal P2P bounds
    for t in range(n_t):
        # Battery state transition
        constraints.append(
            soc[t + 1]
            == soc[t]
            + (
                params.battery_charge_eff * p_ch[t]
                - (1.0 / params.battery_discharge_eff) * p_dis[t]
            )
            * params.dt_hours
        )
        # Microgrid power balance at PCC
        constraints.append(
            cp.sum(s[t, :]) + p_dis[t] + g_imp[t] == cp.sum(b[t, :]) + p_ch[t] + g_exp[t]
        )
        # Internal P2P trade is bounded by local supply and local demand
        constraints.append(p_p2p[t] <= cp.sum(s[t, :]) + p_dis[t])
        constraints.append(p_p2p[t] <= cp.sum(b[t, :]) + p_ch[t])
        # Direct local supply not exported to the external grid is matched locally as P2P
        constraints.append(p_p2p[t] >= cp.sum(s[t, :]) + p_dis[t] - g_exp[t])

    # Objective Function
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
            "economic_cost_usd": None,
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
                "grid_buy_price_usd_kwh": round(float(pi_buy_vec[t]), 4),
                "grid_sell_price_usd_kwh": round(float(pi_sell_vec[t]), 4),
                "p2p_clearing_price_usd_kwh": round(float(pi_p2p_vec[t]), 4),
                "optimized_cost_usd": round(float(step_econ_cost), 4),
                "baseline_cost_usd": round(float(baseline_df.loc[t, "baseline_cost_usd"]), 4),
            }
        )

    res_df = pd.DataFrame(records)
    if output_csv_path:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(out_path, index=False)

    baseline_total = baseline_info["total_baseline_cost_usd"]
    savings_usd = baseline_total - total_economic_cost
    savings_pct = (savings_usd / abs(baseline_total) * 100.0) if abs(baseline_total) > 1e-9 else 0.0

    return {
        "status": problem.status,
        "objective_value": float(problem.value),
        "economic_cost_usd": round(float(total_economic_cost), 4),
        "baseline_cost_usd": round(float(baseline_total), 4),
        "cost_savings_usd": round(float(savings_usd), 4),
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
    print("=== MODULE 3: CENTRALIZED ENERGY MARKET OPTIMIZATION ===")
    print(f"Solver Status       : {result['status']}")
    print(f"Solve Time          : {result['solve_time_sec']:.4f} s")
    print(f"Objective Value     : {result['objective_value']:.4f}")
    print(f"Baseline Total Cost : ${result['baseline_cost_usd']:.2f}")
    print(f"Optimized Net Cost  : ${result['economic_cost_usd']:.2f}")
    print(f"Total Cost Savings  : ${result['cost_savings_usd']:.2f} ({result['cost_savings_pct']:.2f}%)")
    print("\nFirst 12 Hourly Dispatch Intervals:")
    print(result["results_df"].head(12).to_string(index=False))
    print("\nSaved CSV: results/tables/centralized_results.csv")

