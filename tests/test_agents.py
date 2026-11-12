"""
Unit Tests for Module 2: Industrial Energy Agents
=================================================
Tests required by specification:
1. Create sample buyers.
2. Create sample sellers.
3. Create sample battery.
4. Test charging.
5. Test discharging.
6. Test invalid limits (overcharging, deep discharging, invalid power bounds, negative parameters).
7. Test insufficient supply.
"""

import numpy as np
import pytest

from src.agents import BatteryAgent, BuyerAgent, SellerAgent


def test_create_sample_buyers():
    buyer = BuyerAgent(
        agent_id="Factory_B",
        demand_kw=250.0,
        max_purchase_kw=300.0,
        max_price_usd_kwh=0.22,
    )
    assert buyer.agent_id == "Factory_B"
    assert buyer.demand_kw == 250.0
    assert buyer.max_purchase_kw == 300.0
    assert buyer.max_price_usd_kwh == 0.22

    cost_info = buyer.evaluate_procurement_cost(
        p2p_purchased_kw=150.0,
        p2p_price_usd_kwh=0.14,
        grid_price_usd_kwh=0.22,
    )
    assert np.isclose(cost_info["p2p_purchased_kw"], 150.0)
    assert np.isclose(cost_info["grid_import_kw"], 100.0)
    assert np.isclose(cost_info["total_cost_usd"], 150.0 * 0.14 + 100.0 * 0.22)


def test_create_sample_sellers():
    seller = SellerAgent(
        agent_id="Factory_A",
        available_surplus_kw=180.0,
        max_selling_capacity_kw=200.0,
        min_acceptable_price_usd_kwh=0.07,
    )
    assert seller.agent_id == "Factory_A"
    assert seller.effective_supply_limit_kw == 180.0

    allocated = seller.allocate_sale(requested_kw=120.0, offered_price_usd_kwh=0.12)
    assert np.isclose(allocated, 120.0)


def test_create_sample_battery():
    battery = BatteryAgent(
        agent_id="BESS_1",
        soc_kwh=200.0,
        max_capacity_kwh=500.0,
        min_soc_kwh=50.0,
        charging_limit_kw=150.0,
        discharging_limit_kw=150.0,
        charging_efficiency=0.95,
        discharging_efficiency=0.95,
    )
    assert battery.soc_kwh == 200.0
    assert np.isclose(battery.soc_fraction, 0.40)


def test_battery_charging():
    battery = BatteryAgent(
        agent_id="BESS_1",
        soc_kwh=200.0,
        max_capacity_kwh=500.0,
        min_soc_kwh=50.0,
        charging_limit_kw=150.0,
        discharging_limit_kw=150.0,
        charging_efficiency=0.95,
        discharging_efficiency=0.95,
    )
    applied_kw = battery.charge(power_kw=100.0, dt_hours=1.0)
    assert np.isclose(applied_kw, 100.0)
    assert np.isclose(battery.soc_kwh, 200.0 + 100.0 * 0.95)
    assert len(battery.history) == 1
    assert battery.history[-1]["action"] == "charge"


def test_battery_discharging():
    battery = BatteryAgent(
        agent_id="BESS_1",
        soc_kwh=200.0,
        max_capacity_kwh=500.0,
        min_soc_kwh=50.0,
        charging_limit_kw=150.0,
        discharging_limit_kw=150.0,
        charging_efficiency=0.95,
        discharging_efficiency=0.95,
    )
    applied_kw = battery.discharge(power_kw=95.0, dt_hours=1.0)
    assert np.isclose(applied_kw, 95.0)
    # Internal energy withdrawn = 95.0 / 0.95 = 100.0 kWh
    assert np.isclose(battery.soc_kwh, 100.0)
    assert battery.history[-1]["action"] == "discharge"


def test_invalid_limits():
    # 1. Invalid BuyerAgent parameters
    with pytest.raises(ValueError):
        BuyerAgent(agent_id="BadBuyer", demand_kw=-10.0, max_purchase_kw=50.0, max_price_usd_kwh=0.15)
    with pytest.raises(ValueError):
        BuyerAgent(agent_id="BadBuyer2", demand_kw=100.0, max_purchase_kw=50.0, max_price_usd_kwh=0.15)

    # 2. Invalid BatteryAgent initialization (SoC outside [min_soc, max_capacity])
    with pytest.raises(ValueError):
        BatteryAgent(agent_id="BadBatt", soc_kwh=600.0, max_capacity_kwh=500.0, min_soc_kwh=50.0)
    with pytest.raises(ValueError):
        BatteryAgent(agent_id="BadBatt2", soc_kwh=20.0, max_capacity_kwh=500.0, min_soc_kwh=50.0)

    # 3. Prevent charging above power limit or above maximum capacity
    battery = BatteryAgent(
        agent_id="BESS_Bounds",
        soc_kwh=450.0,
        max_capacity_kwh=500.0,
        min_soc_kwh=50.0,
        charging_limit_kw=150.0,
        discharging_limit_kw=150.0,
        charging_efficiency=0.95,
        discharging_efficiency=0.95,
    )
    with pytest.raises(ValueError, match="exceeds charging_limit_kw"):
        battery.charge(power_kw=180.0)

    with pytest.raises(ValueError, match="exceed max_capacity_kwh"):
        battery.charge(power_kw=100.0)  # 450 + 95 = 545 > 500

    # Clipping mode safely caps charging at max_capacity_kwh
    clipped_ch = battery.charge(power_kw=100.0, clip=True)
    assert np.isclose(battery.soc_kwh, 500.0)
    assert np.isclose(clipped_ch, 50.0 / 0.95)

    # 4. Prevent discharging below min_soc_kwh or above discharging limit
    battery_low = BatteryAgent(
        agent_id="BESS_Low",
        soc_kwh=80.0,
        max_capacity_kwh=500.0,
        min_soc_kwh=50.0,
        charging_limit_kw=150.0,
        discharging_limit_kw=150.0,
        charging_efficiency=0.95,
        discharging_efficiency=0.95,
    )
    with pytest.raises(ValueError, match="exceeds discharging_limit_kw"):
        battery_low.discharge(power_kw=160.0)

    with pytest.raises(ValueError, match="drop SoC below min_soc_kwh"):
        battery_low.discharge(power_kw=50.0)  # 80 - 50/0.95 = 27.37 < 50

    clipped_dis = battery_low.discharge(power_kw=50.0, clip=True)
    assert np.isclose(battery_low.soc_kwh, 50.0)
    assert np.isclose(clipped_dis, 30.0 * 0.95)


def test_insufficient_supply():
    seller = SellerAgent(
        agent_id="Factory_D",
        available_surplus_kw=80.0,
        max_selling_capacity_kw=150.0,
        min_acceptable_price_usd_kwh=0.07,
    )
    buyer = BuyerAgent(
        agent_id="Factory_B",
        demand_kw=220.0,
        max_purchase_kw=250.0,
        max_price_usd_kwh=0.20,
    )

    # Requesting 220 kW from a seller with only 80 kW raises ValueError when allow_partial=False
    with pytest.raises(ValueError, match="Insufficient supply"):
        seller.allocate_sale(requested_kw=buyer.demand_kw, offered_price_usd_kwh=0.14, allow_partial=False)

    # With allow_partial=True, seller allocates only its 80 kW available surplus
    partial_sale = seller.allocate_sale(requested_kw=buyer.demand_kw, offered_price_usd_kwh=0.14, allow_partial=True)
    assert np.isclose(partial_sale, 80.0)

    # Buyer's max_feasible_p2p_purchase also caps at available supply
    feasible_p2p = buyer.max_feasible_p2p_purchase(available_supply_kw=seller.effective_supply_limit_kw)
    assert np.isclose(feasible_p2p, 80.0)

