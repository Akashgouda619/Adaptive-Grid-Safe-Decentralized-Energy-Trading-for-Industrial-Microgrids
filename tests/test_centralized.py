"""
Unit Tests for Module 3: Centralized Energy Market Optimization
===============================================================
Tests required by specification:
1. Energy balance across all time intervals.
2. Buyer purchase limits.
3. Seller supply limits.
4. Battery constraints (SoC bounds, charging/discharging power bounds, state dynamics).
5. Infeasible scenarios (e.g., buyer max purchase limit lower than required demand, or PCC limit = 0 with deficit).
6. Solver status ('optimal').
7. Objective value and comparison against baseline allocation.
"""

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_energy_profiles
from src.centralized_optimizer import (
    MicrogridParameters,
    compute_baseline_allocation,
    solve_centralized_market,
)


@pytest.fixture(scope="module")
def sample_df():
    return generate_energy_profiles(num_intervals=24, seed=42, output_csv_path=None)


def test_solver_status_and_objective_value(sample_df, tmp_path):
    csv_out = tmp_path / "centralized_results.csv"
    res = solve_centralized_market(sample_df, output_csv_path=str(csv_out))

    assert res["status"] == "optimal"
    assert res["objective_value"] is not None and np.isfinite(res["objective_value"])
    assert res["economic_cost_inr"] is not None and np.isfinite(res["economic_cost_inr"])
    assert csv_out.exists()

    # Optimized microgrid with P2P + battery arbitrage must achieve strictly lower cost than uncoordinated baseline
    assert res["economic_cost_inr"] < res["baseline_cost_inr"]
    assert res["cost_savings_inr"] > 0.0


def test_energy_balance(sample_df):
    res = solve_centralized_market(sample_df, output_csv_path=None)
    df_res = res["results_df"]

    # Power balance at PCC: seller_supply + battery_discharge + grid_import == buyer_demand + battery_charge + grid_export
    lhs = df_res["seller_supply_kw"] + df_res["battery_discharge_kw"] + df_res["grid_import_kw"]
    rhs = df_res["buyer_demand_kw"] + df_res["battery_charge_kw"] + df_res["grid_export_kw"]

    np.testing.assert_allclose(lhs.values, rhs.values, atol=1e-3)
    np.testing.assert_allclose(df_res["power_balance_residual_kw"].values, 0.0, atol=1e-3)


def test_buyer_purchase_limits(sample_df):
    res = solve_centralized_market(sample_df, buyer_max_purchase_override=600.0, output_csv_path=None)
    assert res["status"] == "optimal"
    b_alloc = res["buyer_allocations"]

    assert (b_alloc >= -1e-6).all()
    assert (b_alloc <= 600.0 + 1e-4).all()


def test_seller_supply_limits(sample_df):
    # Restrict every seller to at most 80 kW per interval
    res = solve_centralized_market(sample_df, seller_max_supply_override=80.0, output_csv_path=None)
    assert res["status"] == "optimal"
    s_alloc = res["seller_allocations"]

    assert (s_alloc >= -1e-6).all()
    assert (s_alloc <= 80.0 + 1e-4).all()


def test_battery_constraints(sample_df):
    params = MicrogridParameters(
        battery_capacity_kwh=500.0,
        battery_min_soc_kwh=50.0,
        battery_init_soc_kwh=200.0,
        battery_terminal_min_soc_kwh=200.0,
        battery_charge_limit_kw=150.0,
        battery_discharge_limit_kw=150.0,
        battery_charge_eff=0.95,
        battery_discharge_eff=0.95,
    )
    res = solve_centralized_market(sample_df, params=params, output_csv_path=None)
    df_res = res["results_df"]
    soc_traj = res["battery_soc_trajectory"]

    # Check initial and terminal SoC
    assert np.isclose(soc_traj[0], 200.0, atol=1e-4)
    assert soc_traj[-1] >= 200.0 - 1e-4

    # Check SoC bounds across entire trajectory
    assert (soc_traj >= params.battery_min_soc_kwh - 1e-4).all()
    assert (soc_traj <= params.battery_capacity_kwh + 1e-4).all()

    # Check charging and discharging power bounds
    assert (df_res["battery_charge_kw"] >= -1e-5).all()
    assert (df_res["battery_charge_kw"] <= params.battery_charge_limit_kw + 1e-4).all()
    assert (df_res["battery_discharge_kw"] >= -1e-5).all()
    assert (df_res["battery_discharge_kw"] <= params.battery_discharge_limit_kw + 1e-4).all()

    # Verify exact SoC state transition equation at every step
    for t in range(len(df_res)):
        expected_next_soc = (
            soc_traj[t]
            + params.battery_charge_eff * df_res.loc[t, "battery_charge_kw"]
            - (1.0 / params.battery_discharge_eff) * df_res.loc[t, "battery_discharge_kw"]
        )
        assert np.isclose(soc_traj[t + 1], expected_next_soc, atol=1e-3)


def test_infeasible_scenarios(sample_df):
    # Scenario A: Buyer maximum purchase limit (10 kW) is strictly less than required deficit (>300 kW)
    res_infeasible_buyer = solve_centralized_market(
        sample_df,
        buyer_max_purchase_override=10.0,
        output_csv_path=None,
    )
    assert res_infeasible_buyer["status"] in ["infeasible", "infeasible_inaccurate"]
    assert res_infeasible_buyer["objective_value"] is None

    # Scenario B: Zero PCC grid import capacity when microgrid has net night-time deficit exceeding battery capacity
    params_zero_pcc = MicrogridParameters(pcc_max_kw=0.0)
    res_infeasible_pcc = solve_centralized_market(
        sample_df,
        params=params_zero_pcc,
        output_csv_path=None,
    )
    assert res_infeasible_pcc["status"] in ["infeasible", "infeasible_inaccurate"]

