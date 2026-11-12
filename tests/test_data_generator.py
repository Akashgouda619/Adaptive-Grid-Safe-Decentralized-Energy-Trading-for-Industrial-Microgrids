"""
Unit Tests for Module 1: Synthetic Energy Data Generator
========================================================
Tests:
1. Correct number of records (participants x time intervals).
2. No unexpected missing values (NaN / null checks).
3. Reproducibility with identical random seeds (and variation with different seeds).
4. Non-negative solar generation, demand, surplus, deficit, and valid electricity prices.
5. Exact mathematical consistency of net surplus and deficit calculations.
6. Suitable time-series behaviour (zero night solar, positive midday peak, daytime shift demand > night base).
7. CSV and graph file generation verification.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data_generator import (
    DEFAULT_FACTORY_SPECS,
    generate_energy_profiles,
    plot_energy_profiles,
)


def test_correct_number_of_records(tmp_path):
    csv_file = tmp_path / "energy_profiles.csv"
    df = generate_energy_profiles(num_intervals=24, seed=42, output_csv_path=str(csv_file))

    num_participants = len(DEFAULT_FACTORY_SPECS)
    assert num_participants >= 3, "Must generate at least 3 industrial participants"
    assert len(df) == 24 * num_participants
    assert df["participant_id"].nunique() == num_participants
    assert df["time_step"].nunique() == 24
    assert csv_file.exists()


def test_no_missing_values():
    df = generate_energy_profiles(num_intervals=24, seed=42, output_csv_path=None)
    assert not df.isna().any().any(), "DataFrame contains unexpected NaN/missing values"


def test_reproducibility_with_identical_seeds():
    df1 = generate_energy_profiles(num_intervals=24, seed=12345, output_csv_path=None)
    df2 = generate_energy_profiles(num_intervals=24, seed=12345, output_csv_path=None)
    df_diff = generate_energy_profiles(num_intervals=24, seed=99999, output_csv_path=None)

    pd.testing.assert_frame_equal(df1, df2)
    assert not np.allclose(df1["solar_kw"].values, df_diff["solar_kw"].values)


def test_non_negative_solar_and_demand():
    df = generate_energy_profiles(num_intervals=48, seed=7, output_csv_path=None)

    assert (df["solar_kw"] >= 0.0).all(), "Solar generation must be non-negative"
    assert (df["demand_kw"] >= 0.0).all(), "Industrial demand must be non-negative"
    assert (df["surplus_kw"] >= 0.0).all(), "Surplus must be non-negative"
    assert (df["deficit_kw"] >= 0.0).all(), "Deficit must be non-negative"
    assert (df["electricity_price_inr_kwh"] > 0.0).all(), "Electricity price must be positive"
    assert (df["electricity_price_inr_kwh"] > df["feed_in_price_inr_kwh"]).all()


def test_surplus_and_deficit_calculations():
    df = generate_energy_profiles(num_intervals=24, seed=42, output_csv_path=None)

    expected_net = np.round(df["solar_kw"] - df["demand_kw"], 3)
    expected_surplus = np.round(np.maximum(0.0, expected_net), 3)
    expected_deficit = np.round(np.maximum(0.0, -expected_net), 3)

    np.testing.assert_allclose(df["net_energy_kw"].values, expected_net, atol=1e-3)
    np.testing.assert_allclose(df["surplus_kw"].values, expected_surplus, atol=1e-3)
    np.testing.assert_allclose(df["deficit_kw"].values, expected_deficit, atol=1e-3)

    # Mutual exclusivity: at any interval, a factory cannot simultaneously have >0 surplus and >0 deficit
    simultaneous = (df["surplus_kw"] > 0.0) & (df["deficit_kw"] > 0.0)
    assert not simultaneous.any()


def test_suitable_time_series_behaviour():
    df = generate_energy_profiles(num_intervals=24, seed=42, output_csv_path=None)

    # Night hours (0, 1, 2, 3, 4, 5, 20, 21, 22, 23) should have 0 solar generation
    night_df = df[df["hour"].isin([0, 1, 2, 3, 4, 5, 20, 21, 22, 23])]
    assert (night_df["solar_kw"] == 0.0).all(), "Solar generation must be zero during night hours"

    # Midday hours (11, 12, 13) should have substantial positive solar generation
    midday_df = df[df["hour"].isin([11, 12, 13])]
    assert (midday_df["solar_kw"] > 50.0).all(), "Solar generation must peak during midday hours"

    # Daytime average industrial demand should exceed midnight off-shift average demand
    day_demand = df[df["hour"].between(9, 16)]["demand_kw"].mean()
    night_demand = df[df["hour"].isin([0, 1, 2, 3])]["demand_kw"].mean()
    assert day_demand > night_demand, "Daytime industrial shift demand should exceed night base load"


def test_plot_generation(tmp_path):
    df = generate_energy_profiles(num_intervals=24, seed=42, output_csv_path=None)
    paths = plot_energy_profiles(df, output_dir=str(tmp_path))

    for key in ["combined", "solar", "demand", "net"]:
        assert key in paths
        p = Path(paths[key])
        assert p.exists() and p.stat().st_size > 1000

