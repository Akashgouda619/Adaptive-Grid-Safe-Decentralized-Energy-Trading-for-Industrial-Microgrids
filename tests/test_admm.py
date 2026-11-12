"""
Unit Tests for Module 4: Standard ADMM Distributed Optimization
===============================================================
Tests required by specification:
1. Test on a small numerical example.
2. Compare the result with centralized optimization (verify objective, cost, and allocations match).
3. Check convergence behaviour (residuals decrease and converge within max_iters).
4. Verify residual calculations (primal and dual residual mathematical formulas).
5. Test stopping criteria (early termination when tolerances are met vs. hitting max_iters when tolerances are ultra-tight).
6. Test different rho values (e.g., rho = 0.001, 0.002, 0.005, and invalid rho <= 0).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_energy_profiles
from src.centralized_optimizer import MicrogridParameters, solve_centralized_market
from src.admm_optimizer import solve_admm_market


@pytest.fixture(scope="module")
def small_df():
    """Small 6-hour numerical example with 3 industrial participants."""
    specs = [
        {
            "participant_id": "Small_Factory_1",
            "factory_type": "Solar_Rich_Assembly",
            "solar_capacity_kw": 300.0,
            "base_demand_kw": 50.0,
            "peak_demand_kw": 120.0,
            "shift_start": 8.0,
            "shift_end": 17.0,
        },
        {
            "participant_id": "Small_Factory_2",
            "factory_type": "Heavy_Foundry_24_7",
            "solar_capacity_kw": 80.0,
            "base_demand_kw": 180.0,
            "peak_demand_kw": 240.0,
            "shift_start": 6.0,
            "shift_end": 22.0,
        },
        {
            "participant_id": "Small_Factory_3",
            "factory_type": "Eco_Warehouse_SolarHub",
            "solar_capacity_kw": 250.0,
            "base_demand_kw": 40.0,
            "peak_demand_kw": 90.0,
            "shift_start": 7.0,
            "shift_end": 18.0,
        },
    ]
    df_24 = generate_energy_profiles(num_intervals=24, seed=101, factory_specs=specs, output_csv_path=None)
    # Slice daytime window hours 9..14 (6 intervals) and re-index time_step 0..5
    df_small = df_24[df_24["time_step"].between(9, 14)].copy()
    df_small["time_step"] = df_small["time_step"] - 9
    return df_small.reset_index(drop=True)


@pytest.fixture(scope="module")
def full_df():
    return generate_energy_profiles(num_intervals=24, seed=42, output_csv_path=None)


def test_small_numerical_example(small_df, tmp_path):
    sched_csv = tmp_path / "admm_small.csv"
    hist_csv = tmp_path / "admm_hist.csv"
    graph_png = tmp_path / "admm_conv.png"

    res = solve_admm_market(
        small_df,
        rho=0.002,
        max_iters=120,
        abs_tol=1e-3,
        rel_tol=1e-4,
        output_schedule_csv=str(sched_csv),
        output_history_csv=str(hist_csv),
        output_graph_path=str(graph_png),
    )

    assert res["converged"] is True
    assert len(res["schedule_df"]) == 6
    assert sched_csv.exists()
    assert hist_csv.exists()
    assert graph_png.exists()


def test_compare_with_centralized_optimization(full_df):
    params = MicrogridParameters()
    cent_res = solve_centralized_market(full_df, params=params, output_csv_path=None)
    admm_res = solve_admm_market(
        full_df,
        params=params,
        rho=0.002,
        max_iters=150,
        abs_tol=1e-3,
        rel_tol=1e-4,
        output_schedule_csv=None,
        output_history_csv=None,
        output_graph_path=None,
    )

    assert cent_res["status"] == "optimal"
    assert admm_res["converged"] is True

    # Verify objective value and economic cost match within < 0.1% relative tolerance
    rel_obj_diff = abs(admm_res["objective_value"] - cent_res["objective_value"]) / abs(cent_res["objective_value"])
    rel_cost_diff = abs(admm_res["economic_cost_usd"] - cent_res["economic_cost_usd"]) / abs(cent_res["economic_cost_usd"])

    assert rel_obj_diff < 1e-3, f"ADMM objective ({admm_res['objective_value']}) differs from Centralized ({cent_res['objective_value']})"
    assert rel_cost_diff < 1e-3, f"ADMM cost ({admm_res['economic_cost_usd']}) differs from Centralized ({cent_res['economic_cost_usd']})"


def test_convergence_behaviour(full_df):
    res = solve_admm_market(
        full_df,
        rho=0.002,
        max_iters=150,
        abs_tol=1e-3,
        rel_tol=1e-4,
        output_schedule_csv=None,
        output_history_csv=None,
        output_graph_path=None,
    )
    hist = res["history_df"]

    # Initial primal/dual residuals must be significantly higher than final converged residuals
    assert hist["primal_residual"].iloc[-1] < hist["primal_residual"].iloc[0] * 0.05
    assert hist["dual_residual"].iloc[-1] < hist["dual_residual"].iloc[0] * 0.05
    assert hist["primal_residual"].iloc[-1] <= hist["eps_pri"].iloc[-1]
    assert hist["dual_residual"].iloc[-1] <= hist["eps_dual"].iloc[-1]


def test_verify_residual_calculations(small_df):
    res = solve_admm_market(
        small_df,
        rho=0.002,
        max_iters=50,
        abs_tol=1e-3,
        rel_tol=1e-4,
        output_schedule_csv=None,
        output_history_csv=None,
        output_graph_path=None,
    )
    sched = res["schedule_df"]
    hist = res["history_df"]

    # In Exchange ADMM with M = N_p + 2 = 5 agents, x_m - z_m = x_bar = (1/M) * power_balance_residual.
    # Therefore ||r||_2 = sqrt(M * ||x_bar||_2^2) = (1 / sqrt(M)) * ||power_balance_residual||_2.
    m_agents = 5
    power_imb_vec = sched["power_balance_residual_kw"].values
    expected_final_primal_res = np.linalg.norm(power_imb_vec) / np.sqrt(m_agents)

    assert np.isclose(res["final_primal_residual"], expected_final_primal_res, atol=1e-4)
    assert (hist["primal_residual"] >= 0.0).all()
    assert (hist["dual_residual"] >= 0.0).all()


def test_stopping_criteria(small_df):
    # Case 1: Standard tolerances -> stops early (< 100 iterations) with converged=True
    res_early = solve_admm_market(
        small_df,
        rho=0.002,
        max_iters=100,
        abs_tol=1e-2,
        rel_tol=1e-3,
        output_schedule_csv=None,
        output_history_csv=None,
        output_graph_path=None,
    )
    assert res_early["converged"] is True
    assert res_early["iterations"] < 100

    # Case 2: Very small max_iters (3 iterations) and strict tolerances -> stops at max_iters with converged=False
    res_unconverged = solve_admm_market(
        small_df,
        rho=0.002,
        max_iters=3,
        abs_tol=1e-12,
        rel_tol=1e-12,
        output_schedule_csv=None,
        output_history_csv=None,
        output_graph_path=None,
    )
    assert res_unconverged["converged"] is False
    assert res_unconverged["iterations"] == 3


def test_different_rho_values(small_df):
    # Invalid non-positive rho must raise ValueError
    with pytest.raises(ValueError, match="rho must be strictly positive"):
        solve_admm_market(small_df, rho=0.0, output_schedule_csv=None, output_history_csv=None, output_graph_path=None)

    costs = []
    for rho_val in [0.001, 0.002, 0.005]:
        res = solve_admm_market(
            small_df,
            rho=rho_val,
            max_iters=150,
            abs_tol=1e-3,
            rel_tol=1e-4,
            output_schedule_csv=None,
            output_history_csv=None,
            output_graph_path=None,
        )
        assert res["converged"] is True
        costs.append(res["economic_cost_usd"])

    # All tested rho values converge to the same optimal cost within $0.50
    assert max(costs) - min(costs) < 0.50

