"""
Unit Tests for Module 6 & 7: Adaptive Event-Triggered ADMM & 5-Bus Grid Validator (INR ₹)
=========================================================================================
"""

import pytest

from src.data_generator import generate_energy_profiles
from src.centralized_optimizer import MicrogridParameters, solve_centralized_market
from src.admm_optimizer import solve_admm_market
from src.adaptive_admm_optimizer import solve_adaptive_admm_market
from src.grid_validator import validate_grid_feasibility


@pytest.fixture(scope="module")
def full_df():
    return generate_energy_profiles(num_intervals=24, seed=42, output_csv_path=None)


def test_event_triggered_convergence_and_message_savings(full_df, tmp_path):
    sched_csv = tmp_path / "adaptive_sched.csv"
    hist_csv = tmp_path / "adaptive_hist.csv"
    graph_png = tmp_path / "adaptive_comp.png"

    res = solve_adaptive_admm_market(
        full_df,
        rho=0.10,
        max_iters=150,
        abs_tol=1e-3,
        rel_tol=1e-4,
        output_schedule_csv=str(sched_csv),
        output_history_csv=str(hist_csv),
        output_graph_path=str(graph_png),
    )

    assert res["converged"] is True
    assert res["communication_savings_pct"] > 40.0
    assert res["messages_exchanged"] < res["full_sync_messages_equivalent"]
    assert sched_csv.exists()
    assert hist_csv.exists()
    assert graph_png.exists()


def test_optimality_preservation_vs_centralized_and_standard_admm(full_df):
    params = MicrogridParameters()
    cent_res = solve_centralized_market(full_df, params=params, output_csv_path=None)
    std_res = solve_admm_market(
        full_df,
        params=params,
        rho=0.10,
        output_schedule_csv=None,
        output_history_csv=None,
        output_graph_path=None,
    )
    adap_res = solve_adaptive_admm_market(
        full_df,
        params=params,
        rho=0.10,
        output_schedule_csv=None,
        output_history_csv=None,
        output_graph_path=None,
    )

    rel_cost_vs_cent = abs(adap_res["economic_cost_inr"] - cent_res["economic_cost_inr"]) / abs(cent_res["economic_cost_inr"])
    rel_cost_vs_std = abs(adap_res["economic_cost_inr"] - std_res["economic_cost_inr"]) / abs(std_res["economic_cost_inr"])

    assert rel_cost_vs_cent < 1e-3
    assert rel_cost_vs_std < 1e-3
    assert adap_res["messages_exchanged"] < std_res["messages_exchanged"]


def test_threshold_decay_and_bounds(full_df):
    res = solve_adaptive_admm_market(
        full_df,
        rho=0.10,
        tau_min=1e-5,
        tau_max=50.0,
        output_schedule_csv=None,
        output_history_csv=None,
        output_graph_path=None,
    )
    hist = res["history_df"]
    taus = hist["trigger_threshold_tau"].iloc[1:].values

    assert (taus >= 1e-5 - 1e-9).all()
    assert (taus <= 50.0 + 1e-9).all()
    assert taus[-1] < taus[0] * 0.05


def test_invalid_parameters(full_df):
    with pytest.raises(ValueError, match="rho must be strictly positive"):
        solve_adaptive_admm_market(full_df, rho=-0.01, output_schedule_csv=None, output_history_csv=None, output_graph_path=None)

    with pytest.raises(ValueError, match="decay_rate must lie strictly in"):
        solve_adaptive_admm_market(full_df, decay_rate=1.05, output_schedule_csv=None, output_history_csv=None, output_graph_path=None)

    with pytest.raises(ValueError, match="non-negative"):
        solve_adaptive_admm_market(full_df, tau_0=-1.0, output_schedule_csv=None, output_history_csv=None, output_graph_path=None)


def test_grid_feasibility_validator(full_df, tmp_path):
    adap_res = solve_adaptive_admm_market(
        full_df,
        rho=0.10,
        output_schedule_csv=None,
        output_history_csv=None,
        output_graph_path=None,
    )
    grid_csv = tmp_path / "grid.csv"
    grid_png = tmp_path / "grid.png"

    grid_res = validate_grid_feasibility(
        df_profiles=full_df,
        schedule_df=adap_res["schedule_df"],
        seller_allocations=adap_res["seller_allocations"],
        output_csv_path=str(grid_csv),
        output_graph_path=str(grid_png),
    )

    assert grid_res["all_intervals_grid_safe"] is True
    assert grid_res["all_voltages_within_limits"] is True
    assert grid_res["all_lines_within_thermal_limits"] is True
    assert 0.95 <= grid_res["min_voltage_pu"] <= grid_res["max_voltage_pu"] <= 1.05
    assert grid_res["peak_line_loading_pct"] <= 100.0
    assert grid_csv.exists()
    assert grid_png.exists()
