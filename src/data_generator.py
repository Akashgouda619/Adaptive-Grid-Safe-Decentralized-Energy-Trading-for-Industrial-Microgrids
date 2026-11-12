"""
Module 1: Synthetic Energy Data Generator
=========================================
Generates realistic, reproducible synthetic time-series profiles for industrial
microgrid participants, including:
- Rooftop / ground-mount solar PV generation (kW) with daytime bell-curve peaks
  and cloud-transmittance fluctuations.
- Distinct industrial demand profiles (kW) across multiple factory operating types.
- Net energy surplus and deficit calculations (kW).
- Time-of-Use (TOU) utility grid tariff and feed-in prices ($/kWh).
- Visualization of solar generation, industrial demand, and net surplus/deficit.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_FACTORY_SPECS: List[Dict] = [
    {
        "participant_id": "Factory_A",
        "factory_type": "Solar_Rich_Assembly",
        "solar_capacity_kw": 450.0,
        "base_demand_kw": 70.0,
        "peak_demand_kw": 190.0,
        "shift_start": 8.0,
        "shift_end": 17.0,
    },
    {
        "participant_id": "Factory_B",
        "factory_type": "Heavy_Foundry_24_7",
        "solar_capacity_kw": 120.0,
        "base_demand_kw": 260.0,
        "peak_demand_kw": 380.0,
        "shift_start": 6.0,
        "shift_end": 22.0,
    },
    {
        "participant_id": "Factory_C",
        "factory_type": "Chemical_Processing_TwoShift",
        "solar_capacity_kw": 240.0,
        "base_demand_kw": 130.0,
        "peak_demand_kw": 290.0,
        "shift_start": 6.0,
        "shift_end": 20.0,
    },
    {
        "participant_id": "Factory_D",
        "factory_type": "Eco_Warehouse_SolarHub",
        "solar_capacity_kw": 500.0,
        "base_demand_kw": 55.0,
        "peak_demand_kw": 115.0,
        "shift_start": 7.0,
        "shift_end": 18.0,
    },
]


def generate_solar_profile(
    hours: np.ndarray,
    capacity_kw: float,
    rng: np.random.Generator,
    sunrise: float = 6.0,
    sunset: float = 18.5,
    noise_std: float = 0.07,
) -> np.ndarray:
    """
    Generate synthetic solar PV generation (kW) over a given array of hours (0..23).

    Mathematical Formulation:
        S_i(t) = max(0, C_pv * sin(pi * (t - t_rise) / (t_set - t_rise)) * (1 + eps_t))
        for t in (t_rise, t_set), and 0 otherwise.
    """
    if capacity_kw < 0:
        raise ValueError("Solar capacity must be non-negative.")

    solar = np.zeros_like(hours, dtype=float)
    daylight_mask = (hours > sunrise) & (hours < sunset)

    if np.any(daylight_mask):
        phase = np.pi * (hours[daylight_mask] - sunrise) / (sunset - sunrise)
        clear_sky = capacity_kw * (np.sin(phase) ** 1.15)
        transmittance_factor = 1.0 + rng.normal(0.0, noise_std, size= np.sum(daylight_mask))
        transmittance_factor = np.clip(transmittance_factor, 0.55, 1.05)
        solar[daylight_mask] = np.clip(clear_sky * transmittance_factor, 0.0, capacity_kw)

    return np.round(np.maximum(0.0, solar), 3)


def generate_demand_profile(
    hours: np.ndarray,
    factory_type: str,
    base_demand_kw: float,
    peak_demand_kw: float,
    shift_start: float,
    shift_end: float,
    rng: np.random.Generator,
    noise_std: float = 0.05,
) -> np.ndarray:
    """
    Generate synthetic industrial electricity demand (kW) based on factory shift patterns.
    """
    if base_demand_kw < 0 or peak_demand_kw < base_demand_kw:
        raise ValueError("Invalid base or peak demand parameters.")

    span = peak_demand_kw - base_demand_kw
    demand = np.full_like(hours, base_demand_kw, dtype=float)

    for idx, h in enumerate(hours):
        h_mod = h % 24.0
        if shift_start <= h_mod <= shift_end:
            if "Foundry" in factory_type:
                # High sustained thermal load with slight mid-day boost
                load_factor = 0.85 + 0.15 * np.sin(np.pi * (h_mod - shift_start) / max(1.0, shift_end - shift_start))
            elif "TwoShift" in factory_type:
                # Bimodal shift profile (morning shift + afternoon shift with shift-change dip at 13:00)
                dip = 0.20 * np.exp(-0.5 * ((h_mod - 13.0) / 1.2) ** 2)
                load_factor = 0.90 - dip
            elif "Warehouse" in factory_type:
                # Morning and late-afternoon logistics/Automated Guided Vehicle charging peaks
                morning_peak = 0.45 * np.exp(-0.5 * ((h_mod - 9.0) / 1.8) ** 2)
                evening_peak = 0.45 * np.exp(-0.5 * ((h_mod - 16.0) / 1.8) ** 2)
                load_factor = 0.40 + morning_peak + evening_peak
            else:
                # Standard daytime assembly ramp-up and plateau
                load_factor = 0.75 + 0.25 * np.sin(np.pi * (h_mod - shift_start) / max(1.0, shift_end - shift_start))
            demand[idx] = base_demand_kw + span * load_factor
        else:
            # Off-shift shoulder transition
            dist_to_shift = min(abs(h_mod - shift_start), abs(h_mod - shift_end))
            if dist_to_shift <= 1.0:
                demand[idx] = base_demand_kw + 0.25 * span

    noise = rng.normal(1.0, noise_std, size=len(hours))
    demand = demand * np.clip(noise, 0.85, 1.15)
    return np.round(np.maximum(0.0, demand), 3)


def generate_electricity_prices(
    hours: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate utility Time-of-Use (TOU) buy price, grid feed-in (sell) price,
    and reference microgrid P2P mid-market price ($/kWh).
    """
    grid_buy = np.zeros_like(hours, dtype=float)
    grid_sell = np.zeros_like(hours, dtype=float)

    for idx, h in enumerate(hours):
        h_mod = h % 24.0
        if 17.0 <= h_mod < 21.0:
            # Peak TOU period
            grid_buy[idx] = 0.24
            grid_sell[idx] = 0.09
        elif 8.0 <= h_mod < 17.0:
            # Mid-peak daytime period
            grid_buy[idx] = 0.16
            grid_sell[idx] = 0.07
        else:
            # Off-peak night period
            grid_buy[idx] = 0.10
            grid_sell[idx] = 0.05

    jitter = rng.normal(0.0, 0.003, size=len(hours))
    grid_buy = np.round(np.clip(grid_buy + jitter, 0.08, 0.30), 4)
    grid_sell = np.round(np.clip(grid_sell + 0.5 * jitter, 0.03, grid_buy - 0.02), 4)
    p2p_ref_price = np.round(0.5 * (grid_buy + grid_sell), 4)

    return grid_buy, grid_sell, p2p_ref_price


def generate_energy_profiles(
    num_intervals: int = 24,
    seed: int = 42,
    factory_specs: Optional[List[Dict]] = None,
    output_csv_path: Optional[str] = "data/generated/energy_profiles.csv",
) -> pd.DataFrame:
    """
    Generate synthetic energy profiles for all industrial microgrid participants
    over `num_intervals` hourly steps.

    Columns generated:
        - time_step (int)
        - timestamp (str)
        - hour (float)
        - participant_id (str)
        - factory_type (str)
        - solar_kw (float)
        - demand_kw (float)
        - net_energy_kw (float): solar_kw - demand_kw (+ surplus, - deficit)
        - surplus_kw (float): max(0, solar_kw - demand_kw)
        - deficit_kw (float): max(0, demand_kw - solar_kw)
        - electricity_price_usd_kwh (float): utility grid TOU buy price
        - feed_in_price_usd_kwh (float): utility grid export tariff
        - p2p_reference_price_usd_kwh (float): mid-market reference price
    """
    if num_intervals <= 0:
        raise ValueError("num_intervals must be positive.")

    specs = factory_specs if factory_specs is not None else DEFAULT_FACTORY_SPECS
    if len(specs) < 3:
        raise ValueError("At least three industrial participants are required.")

    rng = np.random.default_rng(seed)
    hours = np.arange(num_intervals, dtype=float)
    base_time = pd.Timestamp("2025-06-15 00:00:00")
    timestamps = [(base_time + pd.Timedelta(hours=float(h))).strftime("%Y-%m-%d %H:%M") for h in hours]

    grid_buy, grid_sell, p2p_price = generate_electricity_prices(hours, rng)

    records = []
    for spec in specs:
        solar = generate_solar_profile(
            hours=hours,
            capacity_kw=spec["solar_capacity_kw"],
            rng=rng,
        )
        demand = generate_demand_profile(
            hours=hours,
            factory_type=spec["factory_type"],
            base_demand_kw=spec["base_demand_kw"],
            peak_demand_kw=spec["peak_demand_kw"],
            shift_start=spec["shift_start"],
            shift_end=spec["shift_end"],
            rng=rng,
        )
        net_energy = np.round(solar - demand, 3)
        surplus = np.round(np.maximum(0.0, net_energy), 3)
        deficit = np.round(np.maximum(0.0, -net_energy), 3)

        for t_idx in range(num_intervals):
            records.append(
                {
                    "time_step": int(t_idx),
                    "timestamp": timestamps[t_idx],
                    "hour": float(hours[t_idx] % 24),
                    "participant_id": spec["participant_id"],
                    "factory_type": spec["factory_type"],
                    "solar_kw": float(solar[t_idx]),
                    "demand_kw": float(demand[t_idx]),
                    "net_energy_kw": float(net_energy[t_idx]),
                    "surplus_kw": float(surplus[t_idx]),
                    "deficit_kw": float(deficit[t_idx]),
                    "electricity_price_usd_kwh": float(grid_buy[t_idx]),
                    "feed_in_price_usd_kwh": float(grid_sell[t_idx]),
                    "p2p_reference_price_usd_kwh": float(p2p_price[t_idx]),
                }
            )

    df = pd.DataFrame(records)

    if output_csv_path:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


def plot_energy_profiles(
    df: pd.DataFrame,
    output_dir: str = "results/graphs",
) -> Dict[str, str]:
    """
    Create and save the required energy profile visualizations:
    1. Combined 3-panel overview (`solar_demand_profile.png`) — Final Deliverable #5
    2. Individual charts (`solar_generation.png`, `industrial_demand.png`, `net_surplus_deficit.png`)
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    participants = df["participant_id"].unique()
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]

    # 1. Combined 3-panel figure (Deliverable #5: results/graphs/solar_demand_profile.png)
    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True)

    for idx, pid in enumerate(participants):
        sub = df[df["participant_id"] == pid].sort_values("time_step")
        c = colors[idx % len(colors)]
        label = f"{pid} ({sub['factory_type'].iloc[0]})"

        axes[0].plot(sub["time_step"], sub["solar_kw"], marker="o", markersize=3.5, linewidth=2, color=c, label=label)
        axes[1].plot(sub["time_step"], sub["demand_kw"], marker="s", markersize=3.5, linewidth=2, color=c, label=label)
        axes[2].plot(sub["time_step"], sub["net_energy_kw"], marker="^", markersize=3.5, linewidth=2, color=c, label=label)

    axes[0].set_title("1. Synthetic Industrial Solar PV Generation vs. Time", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Solar Generation (kW)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper right", fontsize=8.5)

    axes[1].set_title("2. Synthetic Industrial Electricity Demand vs. Time", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Industrial Demand (kW)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper right", fontsize=8.5)

    axes[2].axhline(0.0, color="black", linewidth=1.2, linestyle="-")
    agg_net = df.groupby("time_step")["net_energy_kw"].sum()
    axes[2].fill_between(
        agg_net.index,
        0,
        agg_net.values,
        where=(agg_net.values >= 0),
        color="#2ca02c",
        alpha=0.18,
        label="Microgrid Aggregate Surplus",
    )
    axes[2].fill_between(
        agg_net.index,
        0,
        agg_net.values,
        where=(agg_net.values < 0),
        color="#d62728",
        alpha=0.18,
        label="Microgrid Aggregate Deficit",
    )
    axes[2].set_title("3. Net Energy Surplus (+) and Deficit (-) vs. Time", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Time Interval (Hour of Day)")
    axes[2].set_ylabel("Net Power (kW)")
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    combined_path = out_dir / "solar_demand_profile.png"
    fig.savefig(combined_path, dpi=180)
    plt.close(fig)

    # 2. Separate individual plots for clarity
    saved_paths = {"combined": str(combined_path)}

    # Plot A: Solar Generation
    fig_s, ax_s = plt.subplots(figsize=(9, 4.5))
    for idx, pid in enumerate(participants):
        sub = df[df["participant_id"] == pid].sort_values("time_step")
        ax_s.plot(sub["time_step"], sub["solar_kw"], marker="o", linewidth=2, color=colors[idx % len(colors)], label=pid)
    ax_s.set_title("Industrial Microgrid Solar PV Generation Profile")
    ax_s.set_xlabel("Hour of Day")
    ax_s.set_ylabel("Solar Generation (kW)")
    ax_s.grid(True, linestyle="--", alpha=0.5)
    ax_s.legend()
    fig_s.tight_layout()
    solar_path = out_dir / "solar_generation.png"
    fig_s.savefig(solar_path, dpi=160)
    plt.close(fig_s)
    saved_paths["solar"] = str(solar_path)

    # Plot B: Industrial Demand
    fig_d, ax_d = plt.subplots(figsize=(9, 4.5))
    for idx, pid in enumerate(participants):
        sub = df[df["participant_id"] == pid].sort_values("time_step")
        ax_d.plot(sub["time_step"], sub["demand_kw"], marker="s", linewidth=2, color=colors[idx % len(colors)], label=pid)
    ax_d.set_title("Industrial Microgrid Electricity Demand Profile")
    ax_d.set_xlabel("Hour of Day")
    ax_d.set_ylabel("Demand (kW)")
    ax_d.grid(True, linestyle="--", alpha=0.5)
    ax_d.legend()
    fig_d.tight_layout()
    demand_path = out_dir / "industrial_demand.png"
    fig_d.savefig(demand_path, dpi=160)
    plt.close(fig_d)
    saved_paths["demand"] = str(demand_path)

    # Plot C: Net Surplus and Deficit
    fig_n, ax_n = plt.subplots(figsize=(9, 4.5))
    for idx, pid in enumerate(participants):
        sub = df[df["participant_id"] == pid].sort_values("time_step")
        ax_n.plot(sub["time_step"], sub["net_energy_kw"], marker="^", linewidth=2, color=colors[idx % len(colors)], label=pid)
    ax_n.axhline(0.0, color="black", linewidth=1.2)
    ax_n.set_title("Industrial Microgrid Net Energy Surplus (+) and Deficit (-)")
    ax_n.set_xlabel("Hour of Day")
    ax_n.set_ylabel("Net Power (kW)")
    ax_n.grid(True, linestyle="--", alpha=0.5)
    ax_n.legend()
    fig_n.tight_layout()
    net_path = out_dir / "net_surplus_deficit.png"
    fig_n.savefig(net_path, dpi=160)
    plt.close(fig_n)
    saved_paths["net"] = str(net_path)

    return saved_paths


if __name__ == "__main__":
    df_profiles = generate_energy_profiles(
        num_intervals=24,
        seed=42,
        output_csv_path="data/generated/energy_profiles.csv",
    )
    paths = plot_energy_profiles(df_profiles, output_dir="results/graphs")

    summary = (
        df_profiles.groupby(["participant_id", "factory_type"])
        .agg(
            total_solar_kwh=("solar_kw", "sum"),
            total_demand_kwh=("demand_kw", "sum"),
            total_surplus_kwh=("surplus_kw", "sum"),
            total_deficit_kwh=("deficit_kw", "sum"),
            peak_solar_kw=("solar_kw", "max"),
            peak_demand_kw=("demand_kw", "max"),
        )
        .round(2)
    )
    print("=== MODULE 1: SYNTHETIC ENERGY DATA SUMMARY (24 HOURS) ===")
    print(summary.to_string())
    print("\nSaved CSV: data/generated/energy_profiles.csv")
    print("Saved Graphs:", paths)
