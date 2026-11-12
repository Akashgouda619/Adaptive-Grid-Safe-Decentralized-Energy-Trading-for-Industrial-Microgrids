"""
Unit Tests for Modules 8 & 9: Participant Settlement, Fairness & Research Experiments
=====================================================================================
Tests:
1. Participant settlement & Individual Rationality: Every factory saves money (net_savings_inr > 0)
   under cooperative P2P + BESS trading compared to standalone utility billing.
2. Exact budget balance: Sum of cooperative participant bills equals the total microgrid economic cost.
3. Jain's Fairness Index: Lies strictly within (0, 1].
4. Multi-seed robustness & rho sensitivity sweep execution and output verification.
"""

import numpy as np
import pytest

from src.data_generator import generate_energy_profiles
from src.centralized_optimizer import MicrogridParameters
from src.adaptive_admm_optimizer import solve_adaptive_admm_market
from src.experiments_and_settlement import (
    compute_participant_settlement,
    run_research_experiments,
)


@pytest.fixture(scope="module")
def sample_df():
    return generate_energy_profiles(num_intervals=24, seed=42, output_csv_path=None)


def test_participant_settlement_and_fairness(sample_df, tmp_path):
    params = MicrogridParameters()
    adap_res = solve_adaptive_admm_market(
        sample_df,
        params=params,
        rho=0.10,
        output_schedule_csv=None,
        output_history_csv=None,
        output_graph_path=None,
    )

    csv_out = tmp_path / "settlement.csv"
    png_out = tmp_path / "settlement.png"

    settle_res = compute_participant_settlement(
        df_profiles=sample_df,
        schedule_df=adap_res["schedule_df"],
        seller_allocations=adap_res["seller_allocations"],
        params=params,
        output_csv_path=str(csv_out),
        output_graph_path=str(png_out),
    )

    s_df = settle_res["settlement_df"]
    assert len(s_df) == 4
    assert settle_res["all_individually_rational"] is True
    assert (s_df["net_savings_inr"] > 0.0).all()
    assert 0.25 <= settle_res["jains_fairness_index"] <= 1.0001

    # Budget balance: total cooperative bills equal Adaptive ADMM total economic cost
    assert np.isclose(settle_res["total_cooperative_bill_inr"], adap_res["economic_cost_inr"], atol=0.10)
    assert csv_out.exists()
    assert png_out.exists()


def test_research_experiments_execution(tmp_path):
    seed_csv = tmp_path / "seeds.csv"
    rho_csv = tmp_path / "rho.csv"
    exp_png = tmp_path / "exp.png"

    exp_res = run_research_experiments(
        seeds=[42, 101],
        rho_values=[0.05, 0.10],
        output_multi_seed_csv=str(seed_csv),
        output_rho_sweep_csv=str(rho_csv),
        output_graph_path=str(exp_png),
    )

    assert len(exp_res["multi_seed_df"]) == 2
    assert len(exp_res["rho_sweep_df"]) == 2
    assert exp_res["mean_savings_vs_baseline_pct"] > 10.0
    assert exp_res["mean_comm_savings_pct"] > 40.0
    assert exp_res["max_cost_gap_pct"] < 0.2
    assert seed_csv.exists()
    assert rho_csv.exists()
    assert exp_png.exists()

