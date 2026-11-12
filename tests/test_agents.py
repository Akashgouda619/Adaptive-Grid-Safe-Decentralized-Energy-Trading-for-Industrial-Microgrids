"""
Unit Tests for Module 2: Industrial Energy Agents (INR ₹/kWh)
=============================================================
"""

import numpy as np
import pytest

from src.agents import BatteryAgent, BuyerAgent, SellerAgent


def test_create_sample_buyers():
    buyer = BuyerAgent(
        agent_id="Factory_B",
        demand_kw=250.0,
        max_purchase_kw=300.0,
        max_price_inr_kwh=11.50,
    )
    assert buyer.agent_id == "Factory_B"
    assert buyer.demand_kw == 250.0
    assert buyer.max_purchase_kw == 300.0
    assert buyer.max_price_inr_kwh == 11.50

    cost_info = buyer.evaluate_procurement_cost(
        p2p_purchased_kw=150.0,
        p2p_price_inr_kwh=6.50,
        grid_price_inr_kwh=11.50,
    )
    assert np.isclose(cost_info["p2p_purchased_kw"], 150.0)
    assert np.isclose(cost_info["grid_import_kw"], 100.0)
    assert np.isclose(cost_info["total_cost_inr"], 150.0 * 6.50 + 100.0 * 11.50)


def test_create_sample_sellers():
    seller = SellerAgent(
        agent_id="Factory_A",
        available_surplus_kw=180.0,
        max_selling_capacity_kw=200.0,
        min_acceptable_price_inr_kwh=3.50,
    )
    assert seller.agent_id == "Factory_A"
    assert seller.effective_supply_limit_kw == 180.0

    allocated = seller.allocate_sale(requested_kw=120.0, offered_price_inr_kwh=6.00)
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
    assert np.isclose(battery.soc_kwh, 100.0)
    assert battery.history[-1]["action"] == "discharge"


def test_invalid_limits():
    with pytest.raises(ValueError):
        BuyerAgent(agent_id="BadBuyer", demand_kw=-10.0, max_purchase_kw=50.0, max_price_inr_kwh=8.50)
    with pytest.raises(ValueError):
        BuyerAgent(agent_id="BadBuyer2", demand_kw=100.0, max_purchase_kw=50.0, max_price_inr_kwh=8.50)

    with pytest.raises(ValueError):
        BatteryAgent(agent_id="BadBatt", soc_kwh=600.0, max_capacity_kwh=500.0, min_soc_kwh=50.0)
    with pytest.raises(ValueError):
        BatteryAgent(agent_id="BadBatt2", soc_kwh=20.0, max_capacity_kwh=500.0, min_soc_kwh=50.0)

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
        battery.charge(power_kw=100.0)

    clipped_ch = battery.charge(power_kw=100.0, clip=True)
    assert np.isclose(battery.soc_kwh, 500.0)
    assert np.isclose(clipped_ch, 50.0 / 0.95)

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
        battery_low.discharge(power_kw=50.0)

    clipped_dis = battery_low.discharge(power_kw=50.0, clip=True)
    assert np.isclose(battery_low.soc_kwh, 50.0)
    assert np.isclose(clipped_dis, 30.0 * 0.95)


def test_insufficient_supply():
    seller = SellerAgent(
        agent_id="Factory_D",
        available_surplus_kw=80.0,
        max_selling_capacity_kw=150.0,
        min_acceptable_price_inr_kwh=3.50,
    )
    buyer = BuyerAgent(
        agent_id="Factory_B",
        demand_kw=220.0,
        max_purchase_kw=250.0,
        max_price_inr_kwh=10.00,
    )

    with pytest.raises(ValueError, match="Insufficient supply"):
        seller.allocate_sale(requested_kw=buyer.demand_kw, offered_price_inr_kwh=6.50, allow_partial=False)

    partial_sale = seller.allocate_sale(requested_kw=buyer.demand_kw, offered_price_inr_kwh=6.50, allow_partial=True)
    assert np.isclose(partial_sale, 80.0)

    feasible_p2p = buyer.max_feasible_p2p_purchase(available_supply_kw=seller.effective_supply_limit_kw)
    assert np.isclose(feasible_p2p, 80.0)
