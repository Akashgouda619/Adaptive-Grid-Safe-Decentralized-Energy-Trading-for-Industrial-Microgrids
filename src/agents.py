"""
Module 2: Industrial Energy Agents
==================================
Implements object-oriented models for the three core microgrid participant types:
1. BuyerAgent: Industrial participant with net electricity deficit seeking P2P or grid supply.
2. SellerAgent: Industrial participant with net solar PV surplus offering P2P or grid export.
3. BatteryAgent: Industrial Battery Energy Storage System (BESS) with state-of-charge (SoC)
   dynamics, charging/discharging power limits, capacity bounds, and round-trip efficiencies.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class BuyerAgent:
    """
    Industrial Electricity Buyer Agent.

    Attributes:
        agent_id: Unique identifier for the buyer (e.g., 'Factory_B').
        demand_kw: Net electricity deficit required at the current interval (kW / kWh per 1h step).
        max_purchase_kw: Maximum power/energy the buyer can procure via P2P market (kW).
        max_price_usd_kwh: Reservation (maximum acceptable) price ($/kWh), typically bounded by utility TOU rate.
    """
    agent_id: str
    demand_kw: float
    max_purchase_kw: float
    max_price_usd_kwh: float

    def __post_init__(self) -> None:
        if self.demand_kw < 0:
            raise ValueError(f"BuyerAgent '{self.agent_id}': demand_kw cannot be negative ({self.demand_kw}).")
        if self.max_purchase_kw < 0:
            raise ValueError(f"BuyerAgent '{self.agent_id}': max_purchase_kw cannot be negative ({self.max_purchase_kw}).")
        if self.max_purchase_kw < self.demand_kw - 1e-6:
            raise ValueError(
                f"BuyerAgent '{self.agent_id}': max_purchase_kw ({self.max_purchase_kw}) "
                f"cannot be less than required demand_kw ({self.demand_kw})."
            )
        if self.max_price_usd_kwh <= 0:
            raise ValueError(f"BuyerAgent '{self.agent_id}': max_price_usd_kwh must be positive ({self.max_price_usd_kwh}).")

    def max_feasible_p2p_purchase(self, available_supply_kw: float) -> float:
        """
        Compute feasible P2P purchase given available microgrid supply (kW)
        and compute any residual unserved demand that must be met by the main grid.
        """
        if available_supply_kw < 0:
            raise ValueError("available_supply_kw cannot be negative.")
        return float(min(self.demand_kw, self.max_purchase_kw, available_supply_kw))

    def evaluate_procurement_cost(
        self,
        p2p_purchased_kw: float,
        p2p_price_usd_kwh: float,
        grid_price_usd_kwh: float,
        dt_hours: float = 1.0,
    ) -> Dict[str, float]:
        """
        Validate a procurement allocation and calculate P2P + residual utility grid cost.
        """
        if p2p_purchased_kw < -1e-6:
            raise ValueError("Purchased quantity cannot be negative.")
        if p2p_purchased_kw > self.max_purchase_kw + 1e-6:
            raise ValueError(f"Purchased quantity ({p2p_purchased_kw}) exceeds max_purchase_kw ({self.max_purchase_kw}).")
        if p2p_price_usd_kwh > self.max_price_usd_kwh + 1e-6 and p2p_purchased_kw > 1e-6:
            raise ValueError(
                f"P2P price ({p2p_price_usd_kwh}) exceeds buyer's max acceptable price ({self.max_price_usd_kwh})."
            )

        p2p_kw = max(0.0, min(p2p_purchased_kw, self.demand_kw))
        grid_deficit_kw = max(0.0, self.demand_kw - p2p_kw)
        p2p_cost = p2p_kw * p2p_price_usd_kwh * dt_hours
        grid_cost = grid_deficit_kw * grid_price_usd_kwh * dt_hours

        return {
            "p2p_purchased_kw": round(p2p_kw, 4),
            "grid_import_kw": round(grid_deficit_kw, 4),
            "p2p_cost_usd": round(p2p_cost, 4),
            "grid_cost_usd": round(grid_cost, 4),
            "total_cost_usd": round(p2p_cost + grid_cost, 4),
        }


@dataclass
class SellerAgent:
    """
    Industrial Electricity Seller Agent with surplus solar PV generation.

    Attributes:
        agent_id: Unique identifier for the seller (e.g., 'Factory_A').
        available_surplus_kw: Net solar surplus available for export at current interval (kW).
        max_selling_capacity_kw: Physical inverter/feeder export limit (kW).
        min_acceptable_price_usd_kwh: Minimum reservation price ($/kWh), typically >= utility feed-in tariff.
    """
    agent_id: str
    available_surplus_kw: float
    max_selling_capacity_kw: float
    min_acceptable_price_usd_kwh: float

    def __post_init__(self) -> None:
        if self.available_surplus_kw < 0:
            raise ValueError(f"SellerAgent '{self.agent_id}': available_surplus_kw cannot be negative.")
        if self.max_selling_capacity_kw < 0:
            raise ValueError(f"SellerAgent '{self.agent_id}': max_selling_capacity_kw cannot be negative.")
        if self.min_acceptable_price_usd_kwh < 0:
            raise ValueError(f"SellerAgent '{self.agent_id}': min_acceptable_price_usd_kwh cannot be negative.")

    @property
    def effective_supply_limit_kw(self) -> float:
        """Maximum power (kW) the seller can actually supply at the current interval."""
        return float(min(self.available_surplus_kw, self.max_selling_capacity_kw))

    def allocate_sale(
        self,
        requested_kw: float,
        offered_price_usd_kwh: float,
        allow_partial: bool = False,
    ) -> float:
        """
        Validate and allocate energy sale (kW).
        Raises ValueError if requested_kw exceeds effective supply (when allow_partial=False)
        or if offered_price_usd_kwh is below min_acceptable_price_usd_kwh.
        """
        if requested_kw < -1e-6:
            raise ValueError("Requested sale quantity cannot be negative.")
        if requested_kw > 1e-6 and offered_price_usd_kwh < self.min_acceptable_price_usd_kwh - 1e-6:
            raise ValueError(
                f"Offered price ({offered_price_usd_kwh}) is below seller's minimum acceptable price "
                f"({self.min_acceptable_price_usd_kwh})."
            )

        limit = self.effective_supply_limit_kw
        if requested_kw > limit + 1e-6:
            if not allow_partial:
                raise ValueError(
                    f"Insufficient supply: requested {requested_kw:.2f} kW, "
                    f"but effective available supply is {limit:.2f} kW."
                )
            return limit

        return float(max(0.0, requested_kw))


@dataclass
class BatteryAgent:
    """
    Industrial Battery Energy Storage System (BESS) Agent.

    Mathematical State Transition (interval duration dt_hours):
        E(t + 1) = E(t) + (eta_ch * P_ch(t) - (1 / eta_dis) * P_dis(t)) * dt_hours

    Constraints:
        E_min <= E(t) <= E_max
        0 <= P_ch(t) <= P_ch_max
        0 <= P_dis(t) <= P_dis_max
    """
    agent_id: str
    soc_kwh: float
    max_capacity_kwh: float
    min_soc_kwh: float = 50.0
    charging_limit_kw: float = 150.0
    discharging_limit_kw: float = 150.0
    charging_efficiency: float = 0.95
    discharging_efficiency: float = 0.95
    degradation_cost_usd_kwh: float = 0.01
    history: List[Dict[str, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_capacity_kwh <= 0:
            raise ValueError("max_capacity_kwh must be strictly positive.")
        if self.min_soc_kwh < 0 or self.min_soc_kwh > self.max_capacity_kwh:
            raise ValueError("min_soc_kwh must satisfy 0 <= min_soc_kwh <= max_capacity_kwh.")
        if not (self.min_soc_kwh - 1e-6 <= self.soc_kwh <= self.max_capacity_kwh + 1e-6):
            raise ValueError(
                f"Initial soc_kwh ({self.soc_kwh}) must lie within [{self.min_soc_kwh}, {self.max_capacity_kwh}]."
            )
        if self.charging_limit_kw < 0 or self.discharging_limit_kw < 0:
            raise ValueError("Charging and discharging power limits must be non-negative.")
        if not (0.0 < self.charging_efficiency <= 1.0) or not (0.0 < self.discharging_efficiency <= 1.0):
            raise ValueError("Charging and discharging efficiencies must be in (0, 1].")

    @property
    def soc_fraction(self) -> float:
        """Current State of Charge as a fraction in [0, 1]."""
        return float(self.soc_kwh / self.max_capacity_kwh)

    def max_feasible_charge_kw(self, dt_hours: float = 1.0) -> float:
        """
        Maximum grid-side charging power (kW) that will not exceed max_capacity_kwh:
            eta_ch * P_ch * dt <= E_max - E(t)
        """
        headroom_kwh = max(0.0, self.max_capacity_kwh - self.soc_kwh)
        capacity_bound_kw = headroom_kwh / (self.charging_efficiency * dt_hours)
        return float(min(self.charging_limit_kw, capacity_bound_kw))

    def max_feasible_discharge_kw(self, dt_hours: float = 1.0) -> float:
        """
        Maximum grid-side discharging power (kW) that will not drop below min_soc_kwh:
            (P_dis / eta_dis) * dt <= E(t) - E_min
        """
        available_kwh = max(0.0, self.soc_kwh - self.min_soc_kwh)
        capacity_bound_kw = (available_kwh * self.discharging_efficiency) / dt_hours
        return float(min(self.discharging_limit_kw, capacity_bound_kw))

    def charge(self, power_kw: float, dt_hours: float = 1.0, clip: bool = False) -> float:
        """
        Execute a charging transition over `dt_hours`.
        If `clip=False`, raises ValueError if `power_kw` violates power limits or exceeds max capacity.
        Returns actual grid-side charging power applied (kW).
        """
        if power_kw < -1e-6:
            raise ValueError("Charging power must be non-negative.")
        if dt_hours <= 0:
            raise ValueError("dt_hours must be positive.")

        max_allowed = self.max_feasible_charge_kw(dt_hours)
        if not clip:
            if power_kw > self.charging_limit_kw + 1e-6:
                raise ValueError(
                    f"Charging power {power_kw:.2f} kW exceeds charging_limit_kw ({self.charging_limit_kw:.2f} kW)."
                )
            if power_kw > max_allowed + 1e-6:
                raise ValueError(
                    f"Charging {power_kw:.2f} kW for {dt_hours}h would exceed max_capacity_kwh "
                    f"({self.max_capacity_kwh:.2f} kWh) from current SoC ({self.soc_kwh:.2f} kWh)."
                )
            applied_kw = max(0.0, power_kw)
        else:
            applied_kw = float(np.clip(power_kw, 0.0, max_allowed))

        soc_before = self.soc_kwh
        energy_added = self.charging_efficiency * applied_kw * dt_hours
        self.soc_kwh = float(min(self.max_capacity_kwh, self.soc_kwh + energy_added))

        self.history.append(
            {
                "action": "charge",
                "charge_kw": round(applied_kw, 4),
                "discharge_kw": 0.0,
                "soc_before_kwh": round(soc_before, 4),
                "soc_after_kwh": round(self.soc_kwh, 4),
            }
        )
        return applied_kw

    def discharge(self, power_kw: float, dt_hours: float = 1.0, clip: bool = False) -> float:
        """
        Execute a discharging transition over `dt_hours`.
        If `clip=False`, raises ValueError if `power_kw` violates power limits or drops below min_soc_kwh.
        Returns actual grid-side discharging power delivered (kW).
        """
        if power_kw < -1e-6:
            raise ValueError("Discharging power must be non-negative.")
        if dt_hours <= 0:
            raise ValueError("dt_hours must be positive.")

        max_allowed = self.max_feasible_discharge_kw(dt_hours)
        if not clip:
            if power_kw > self.discharging_limit_kw + 1e-6:
                raise ValueError(
                    f"Discharging power {power_kw:.2f} kW exceeds discharging_limit_kw ({self.discharging_limit_kw:.2f} kW)."
                )
            if power_kw > max_allowed + 1e-6:
                raise ValueError(
                    f"Discharging {power_kw:.2f} kW for {dt_hours}h would drop SoC below min_soc_kwh "
                    f"({self.min_soc_kwh:.2f} kWh) from current SoC ({self.soc_kwh:.2f} kWh)."
                )
            applied_kw = max(0.0, power_kw)
        else:
            applied_kw = float(np.clip(power_kw, 0.0, max_allowed))

        soc_before = self.soc_kwh
        internal_energy_withdrawn = (applied_kw / self.discharging_efficiency) * dt_hours
        self.soc_kwh = float(max(self.min_soc_kwh, self.soc_kwh - internal_energy_withdrawn))

        self.history.append(
            {
                "action": "discharge",
                "charge_kw": 0.0,
                "discharge_kw": round(applied_kw, 4),
                "soc_before_kwh": round(soc_before, 4),
                "soc_after_kwh": round(self.soc_kwh, 4),
            }
        )
        return applied_kw

    def step(self, charge_kw: float, discharge_kw: float, dt_hours: float = 1.0, clip: bool = False) -> float:
        """
        Apply a general time-step update (either charging, discharging, or idle).
        Simultaneous non-zero charging and discharging is rejected unless negligible solver tolerance.
        """
        if charge_kw > 1e-4 and discharge_kw > 1e-4:
            raise ValueError("Simultaneous charging and discharging is physically invalid.")
        if charge_kw >= discharge_kw and charge_kw > 1e-7:
            self.charge(charge_kw, dt_hours=dt_hours, clip=clip)
        elif discharge_kw > 1e-7:
            self.discharge(discharge_kw, dt_hours=dt_hours, clip=clip)
        else:
            self.history.append(
                {
                    "action": "idle",
                    "charge_kw": 0.0,
                    "discharge_kw": 0.0,
                    "soc_before_kwh": round(self.soc_kwh, 4),
                    "soc_after_kwh": round(self.soc_kwh, 4),
                }
            )
        return self.soc_kwh


def create_agents_for_interval(
    df_interval: pd.DataFrame,
) -> Tuple[List[BuyerAgent], List[SellerAgent]]:
    """
    Instantiate BuyerAgent and SellerAgent objects from a single time-step slice of `energy_profiles.csv`.
    """
    buyers: List[BuyerAgent] = []
    sellers: List[SellerAgent] = []

    for _, row in df_interval.iterrows():
        pid = str(row["participant_id"])
        surplus = float(row["surplus_kw"])
        deficit = float(row["deficit_kw"])
        grid_buy = float(row["electricity_price_usd_kwh"])
        grid_sell = float(row["feed_in_price_usd_kwh"])

        if deficit > 0.0:
            buyers.append(
                BuyerAgent(
                    agent_id=pid,
                    demand_kw=deficit,
                    max_purchase_kw=round(deficit * 1.25 + 10.0, 3),
                    max_price_usd_kwh=grid_buy,
                )
            )
        if surplus > 0.0:
            sellers.append(
                SellerAgent(
                    agent_id=pid,
                    available_surplus_kw=surplus,
                    max_selling_capacity_kw=round(surplus * 1.10 + 10.0, 3),
                    min_acceptable_price_usd_kwh=grid_sell,
                )
            )

    return buyers, sellers


def simulate_agents_over_horizon(
    df: pd.DataFrame,
    output_csv_path: Optional[str] = "results/tables/agent_results.csv",
) -> pd.DataFrame:
    """
    Simulate industrial buyers, solar sellers, and a central microgrid BatteryAgent
    across all 24 time intervals using rule-based heuristic matching (baseline before optimization)
    and save Deliverable #2 (`results/tables/agent_results.csv`).
    """
    battery = BatteryAgent(
        agent_id="Microgrid_BESS_1",
        soc_kwh=200.0,
        max_capacity_kwh=500.0,
        min_soc_kwh=50.0,
        charging_limit_kw=150.0,
        discharging_limit_kw=150.0,
        charging_efficiency=0.95,
        discharging_efficiency=0.95,
    )

    records: List[Dict] = []
    for t_step, df_t in df.groupby("time_step"):
        buyers, sellers = create_agents_for_interval(df_t)
        total_demand = sum(b.demand_kw for b in buyers)
        total_surplus = sum(s.effective_supply_limit_kw for s in sellers)
        grid_buy = float(df_t["electricity_price_usd_kwh"].iloc[0])
        grid_sell = float(df_t["feed_in_price_usd_kwh"].iloc[0])
        p2p_price = float(df_t["p2p_reference_price_usd_kwh"].iloc[0])

        direct_p2p = min(total_demand, total_surplus)
        excess_solar = max(0.0, total_surplus - direct_p2p)
        residual_demand = max(0.0, total_demand - direct_p2p)

        soc_before = battery.soc_kwh
        batt_charge = 0.0
        batt_discharge = 0.0

        # Heuristic battery dispatch: charge from excess solar (or cheap off-peak grid), discharge during deficit
        if excess_solar > 0.0:
            batt_charge = battery.charge(excess_solar, clip=True)
        elif residual_demand > 0.0 and grid_buy >= 0.15:
            batt_discharge = battery.discharge(residual_demand, clip=True)

        records.append(
            {
                "time_step": int(t_step),
                "num_buyers": len(buyers),
                "num_sellers": len(sellers),
                "total_buyer_demand_kw": round(total_demand, 3),
                "total_seller_surplus_kw": round(total_surplus, 3),
                "direct_p2p_matched_kw": round(direct_p2p, 3),
                "battery_charge_kw": round(batt_charge, 3),
                "battery_discharge_kw": round(batt_discharge, 3),
                "battery_soc_before_kwh": round(soc_before, 3),
                "battery_soc_after_kwh": round(battery.soc_kwh, 3),
                "grid_import_kw": round(max(0.0, residual_demand - batt_discharge), 3),
                "grid_export_kw": round(max(0.0, excess_solar - batt_charge), 3),
                "p2p_price_usd_kwh": round(p2p_price, 4),
                "grid_buy_price_usd_kwh": round(grid_buy, 4),
                "grid_sell_price_usd_kwh": round(grid_sell, 4),
            }
        )

    res_df = pd.DataFrame(records)
    if output_csv_path:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(out_path, index=False)

    return res_df


if __name__ == "__main__":
    df_profiles = pd.read_csv("data/generated/energy_profiles.csv")
    agent_df = simulate_agents_over_horizon(
        df_profiles,
        output_csv_path="results/tables/agent_results.csv",
    )
    print("=== MODULE 2: INDUSTRIAL ENERGY AGENTS SUMMARY ===")
    print(agent_df.head(12).to_string(index=False))
    print("\nTotals across 24h:")
    print(
        agent_df[
            [
                "total_buyer_demand_kw",
                "total_seller_surplus_kw",
                "direct_p2p_matched_kw",
                "battery_charge_kw",
                "battery_discharge_kw",
                "grid_import_kw",
                "grid_export_kw",
            ]
        ]
        .sum()
        .round(2)
        .to_string()
    )
    print("\nSaved CSV: results/tables/agent_results.csv")

