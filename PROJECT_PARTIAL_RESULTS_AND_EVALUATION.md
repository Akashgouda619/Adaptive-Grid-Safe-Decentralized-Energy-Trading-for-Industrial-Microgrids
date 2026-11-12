# Adaptive, Grid-Safe Decentralized Energy Trading for Industrial Microgrids
## Partial Results and Evaluation Preparation Document (Modules 0–5)

> **Where these numbers come from.** Every number here was read from files the code actually generated: `data/generated/energy_profiles.csv`, `results/tables/*.csv`, and the terminal output of `python main.py` and `python -m pytest`. The most recent full test run gave **26 passed, 1 warning in 11.50 s** (the warning is a third-party `anyio` deprecation notice, not something in our code). Nothing in this document is a sample or made-up value. Where a metric was not measured, the document says so.

---

## Table of Contents
1. [Project Overview](#section-1-project-overview)
2. [System Architecture](#section-2-system-architecture)
3. [Module-by-Module Explanation](#section-3-module-by-module-explanation)
4. [Partial Results](#section-4-partial-results)
5. [Centralized Optimization vs ADMM](#section-5-centralized-optimization-vs-admm)
6. [Mathematical Formulations](#section-6-mathematical-formulations)
7. [What We Have Not Implemented Yet](#section-7-what-we-have-not-implemented-yet)
8. [Evaluator Explanation Script](#section-8-evaluator-explanation-script)
9. [Possible Viva Questions and Answers](#section-9-possible-viva-questions-and-answers)
10. [Live Demonstration Guide](#section-10-live-demonstration-guide)
11. [Project Status Summary](#section-11-project-status-summary)
12. [Important Technical Limitations](#section-12-important-technical-limitations)

---

# SECTION 1: PROJECT OVERVIEW

### 1.1 Project Title
**Adaptive, Grid-Safe Decentralized Energy Trading for Industrial Microgrids**

### 1.2 Problem Statement
An industrial microgrid is a group of factories on a shared local electrical network. The network connects to the main utility grid at one point, the **Point of Common Coupling (PCC)**. Some factories have large rooftop solar plants. At midday they often produce more power than they use. Other factories, such as a 24/7 foundry, use far more than they generate.

Without coordination:
- Surplus factories sell their excess solar to the utility at a **low feed-in tariff** (in our data, about \$0.05–\$0.09/kWh).
- Deficit factories buy from the utility at a **high time-of-use tariff** (about \$0.09–\$0.24/kWh).
- Battery storage is either missing or used without considering the whole microgrid.

The microgrid as a whole therefore spends more money than it has to. The question is how to decide **who supplies whom, when the battery charges or discharges, and how much is imported or exported**, so that total cost is as low as possible while every physical limit is respected.

### 1.3 Why Industrial Microgrids Need Decentralized Energy Trading
- **Privacy:** Factories may not want to share internal cost data or production schedules with a central operator.
- **Scalability:** One central solver must collect everyone's data and solve one large problem. As participants are added, this becomes a bottleneck and a single point of failure.
- **Autonomy:** Each factory (and the battery owner) wants to control its own equipment.
- **Coordination cost:** Distributed methods such as ADMM need repeated rounds of messages. Reducing those messages is the long-term research question of this project.

### 1.4 What Our Proposed System Attempts to Solve
1. Model the microgrid participants: buyers, solar sellers, and a battery.
2. Compute the **economically optimal** energy allocation with a centralized convex optimizer. This is our reference ("ground truth").
3. Compute the **same** allocation with a **distributed** algorithm (standard ADMM), where each agent solves only its own small problem and exchanges messages with the others.
4. Compare the two in cost, accuracy, iterations, and message count.
5. *(Future research, not yet implemented)* Reduce ADMM communication with **adaptive event-triggered** messaging while keeping cost close to optimal and the grid feasible.

### 1.5 Main Objectives
| # | Objective | Status |
|---|---|---|
| 1 | Generate reproducible synthetic solar, demand, and price data | Done (Module 1) |
| 2 | Model buyer, seller, and battery agents with physical limits | Done (Module 2) |
| 3 | Formulate and solve a centralized convex energy market | Done (Module 3) |
| 4 | Implement standard ADMM for the same problem | Done (Module 4) |
| 5 | Compare centralized vs ADMM on identical data | Done (Module 5) |
| 6 | Adaptive event-triggered ADMM | **Design only, not implemented** |
| 7 | Independent grid feasibility (power-flow) validation | **Not implemented** |

### 1.6 SDG 9 Connection (Industry, Innovation and Infrastructure)
- **9.4 (upgrade industries for sustainability):** Using local solar surplus and storage inside an industrial cluster means less grid import. In our 24-hour simulation, optimized grid import fell from 12,379.62 kWh (baseline) to 9,332.16 kWh (centralized). This is a simulation result, not a measured real-world saving.
- **Resilient infrastructure:** Distributed coordination avoids relying on a single central controller.
- **Innovation:** The planned event-triggered ADMM aims to make distributed energy coordination cheaper to communicate.

### 1.7 Scope of the Current Implementation
- **Software-only simulation.** No hardware, sensors, or real electricity trading.
- **Data:** 4 synthetic factories × 24 hourly intervals = 96 records, with a fixed random seed (42).
- **Assets:** one shared battery (500 kWh, 150 kW charge/discharge) and one PCC connection to the utility grid.
- **Algorithms:** an uncoordinated baseline, a rule-based agent heuristic, centralized convex optimization (CVXPY + Clarabel), and standard exchange ADMM.
- **Evaluation:** cost, computation time, iterations, residuals, message count, and allocation differences.

### 1.8 Planned but Not Yet Implemented
- Adaptive event-triggered ADMM (main research contribution).
- Independent grid feasibility validator: network power flow, voltage, and line limits.
- Integrated rolling or real-time market simulation.
- Extensive experiments: many seeds, scaling to more participants, rho sensitivity.
- Per-participant settlement and fairness analysis.
- Streamlit dashboard.
- Final integration and research documentation.

---

# SECTION 2: SYSTEM ARCHITECTURE

### 2.1 Implemented Components (from the actual code)
| Layer | File | Main entry points |
|---|---|---|
| Data generation | `src/data_generator.py` | `generate_solar_profile`, `generate_demand_profile`, `generate_electricity_prices`, `generate_energy_profiles`, `plot_energy_profiles` |
| Agents | `src/agents.py` | `BuyerAgent`, `SellerAgent`, `BatteryAgent`, `create_agents_for_interval`, `simulate_agents_over_horizon` |
| Centralized optimization | `src/centralized_optimizer.py` | `MicrogridParameters`, `compute_baseline_allocation`, `solve_centralized_market` |
| Distributed optimization | `src/admm_optimizer.py` | `solve_admm_market`, `plot_admm_convergence` |
| Evaluation | `src/evaluation.py` | `evaluate_and_compare_algorithms`, `plot_algorithm_comparison` |
| Pipeline | `main.py` | `main()` |

### 2.2 Implemented Data Flow (with Planned Modules Shown Separately)

```mermaid
flowchart TD
    subgraph DONE["COMPLETED AND TESTED (Modules 0-5)"]
        A["Module 1: data_generator.py<br/>generate_energy_profiles seed=42"] --> B[("energy_profiles.csv<br/>96 rows = 4 factories x 24 h")]
        A --> G1["solar_demand_profile.png<br/>+ 3 individual graphs"]
        B --> C["Module 2: agents.py<br/>simulate_agents_over_horizon<br/>rule-based heuristic"]
        C --> C1[("agent_results.csv")]
        B --> D["Module 3: centralized_optimizer.py<br/>solve_centralized_market<br/>CVXPY + CLARABEL"]
        B --> BL["compute_baseline_allocation<br/>grid-only baseline"]
        B --> E["Module 4: admm_optimizer.py<br/>solve_admm_market rho=0.002<br/>6 agents"]
        D --> D1[("centralized_results.csv")]
        E --> E1[("admm_results.csv<br/>admm_convergence_history.csv")]
        E --> G2["admm_convergence.png"]
        D --> F["Module 5: evaluation.py<br/>evaluate_and_compare_algorithms"]
        E --> F
        BL --> F
        F --> F1[("algorithm_comparison.csv")]
        F --> G3["algorithm_comparison.png"]
        M["main.py"] -.runs.-> A
        M -.runs.-> C
        M -.runs.-> F
    end

    subgraph PLANNED["PLANNED - NOT IMPLEMENTED"]
        P1["Adaptive Event-Triggered ADMM"]
        P2["Grid Feasibility Validator<br/>power flow, voltage, line limits"]
        P3["Integrated Market Simulation"]
        P4["Extensive Experiments"]
        P5["Streamlit Dashboard"]
    end

    E -.future.-> P1
    D -.future.-> P2
    E -.future.-> P2
```

### 2.3 How the Pieces Connect
- `main.py` generates the data once and passes the **same DataFrame** to the agent simulation and to `evaluate_and_compare_algorithms`. That function then runs the baseline, the centralized solver, and ADMM, so all three use **identical input**.
- **Important detail:** the agent objects from Module 2 are **not** passed into the optimizers. Both optimizers read the DataFrame directly and build their own matrices. The battery parameters (500 kWh, 50 kWh minimum, 200 kWh initial, 150 kW limits, 95% efficiencies) are the same in `simulate_agents_over_horizon` and in `MicrogridParameters`, but they are defined separately in each place.

---

# SECTION 3: MODULE-BY-MODULE EXPLANATION

## MODULE 0: Environment and Project Setup

| Item | Details |
|---|---|
| **Purpose** | Create a reproducible Python environment and project folder structure |
| **Why needed** | Optimization libraries (CVXPY, Clarabel) must be installed and checked before any model can run |
| **Files** | `requirements.txt`, `src/__init__.py`, `tests/__init__.py`, `.venv/` |
| **Python** | 3.14.4 (`C:\Python314\python.exe`) |
| **Virtual environment** | `.venv`, created with `python -m venv .venv --system-site-packages` |

**Installed and verified versions** (real output of the import check):

| Package | Version |
|---|---|
| numpy | 2.4.6 |
| pandas | 3.0.3 |
| matplotlib | 3.11.0 |
| scipy | 1.17.1 |
| cvxpy | 1.9.3 |
| clarabel | 0.11.1 |
| pytest | 9.2.0 |

Solvers CVXPY reported as installed: `['CLARABEL', 'SCS', 'SCIPY', 'HIGHS', 'OSQP']`.

**Processing logic and test.** A small problem, minimize (x−3)² subject to x ≥ 1, was solved with CLARABEL. Output: `status optimal, x* = 3.0, obj* = 0.0`.

**Errors and fixes during setup**
1. `pip install` first failed with `getaddrinfo failed` because the sandbox had no network access. It was re-run with network access.
2. `pytest.exe` raised `ModuleNotFoundError: No module named 'src'`. Fixed by adding `tests/__init__.py` and running `python -m pytest`.

**`requirements.txt` contents:** numpy, pandas, matplotlib, scipy, cvxpy, clarabel, pytest, streamlit. Versions are not pinned. Streamlit is listed but not used yet.

**How to explain:** "We built an isolated Python environment, installed scientific and optimization libraries, and confirmed the Clarabel solver works on a tiny test problem before building anything else."

**Possible questions**
- *Why `--system-site-packages`?* NumPy, Pandas, Matplotlib, and SciPy were already installed globally. This option reuses them, and only CVXPY, Clarabel, and pytest were installed into the venv.
- *Why Clarabel?* It is an open-source interior-point solver that handles linear, quadratic, and conic problems, and CVXPY supports it directly. Our problem has a quadratic objective with linear constraints, which suits it well.

---

## MODULE 1: Synthetic Energy Data Generator

| Item | Details |
|---|---|
| **Purpose** | Produce realistic but explicitly **synthetic** hourly profiles for multiple factories |
| **Why needed** | We have no real industrial meter data. Synthetic data is reproducible and controllable |
| **File** | `src/data_generator.py` |
| **Tests** | `tests/test_data_generator.py` (7 tests) |
| **Outputs** | `data/generated/energy_profiles.csv`; `results/graphs/solar_demand_profile.png`, `solar_generation.png`, `industrial_demand.png`, `net_surplus_deficit.png` |

### Input: `DEFAULT_FACTORY_SPECS` (4 factories)
| Participant | Type | Solar capacity (kW) | Base demand (kW) | Peak demand (kW) | Shift |
|---|---|---|---|---|---|
| Factory_A | Solar_Rich_Assembly | 450 | 70 | 190 | 08:00–17:00 |
| Factory_B | Heavy_Foundry_24_7 | 120 | 260 | 380 | 06:00–22:00 |
| Factory_C | Chemical_Processing_TwoShift | 240 | 130 | 290 | 06:00–20:00 |
| Factory_D | Eco_Warehouse_SolarHub | 500 | 55 | 115 | 07:00–18:00 |

### Time Intervals
`num_intervals = 24` hourly steps (`hours = 0..23`, Δt = 1 h). Timestamps start at `2025-06-15 00:00` (an arbitrary synthetic date).

### Solar Generation Logic (`generate_solar_profile`)
Sunrise $t_r = 6.0$, sunset $t_s = 18.5$. Solar is non-zero only when $t_r < t < t_s$, which in our data means hours 7 to 18:

$$
S_i(t) = \operatorname{round}\Big(\operatorname{clip}\big(C_i \cdot \sin^{1.15}\!\big(\pi\tfrac{t-t_r}{t_s-t_r}\big)\cdot \xi_{i,t},\; 0,\; C_i\big),\,3\Big)
$$
$$
\xi_{i,t} = \operatorname{clip}\big(1 + \epsilon_{i,t},\; 0.55,\; 1.05\big),\qquad \epsilon_{i,t}\sim\mathcal{N}(0,\,0.07^2)
$$

- $C_i$ is the installed solar capacity (kW).
- $\sin^{1.15}$ gives a bell shape that peaks at midday.
- $\xi$ is a "cloudiness" factor between 0.55 and 1.05.
- Output is clipped so it never exceeds capacity or goes negative.

### Industrial Demand Logic (`generate_demand_profile`)
Let span $=$ peak $-$ base. During shift hours, demand $=$ base $+$ span × load_factor, where the load factor depends on the factory type:

| Type keyword | Load factor $L(h)$ during shift |
|---|---|
| `Foundry` | $0.85 + 0.15\sin\big(\pi\frac{h-h_{start}}{h_{end}-h_{start}}\big)$ |
| `TwoShift` | $0.90 - 0.20\,e^{-0.5((h-13)/1.2)^2}$ (shift-change dip at 13:00) |
| `Warehouse` | $0.40 + 0.45e^{-0.5((h-9)/1.8)^2} + 0.45e^{-0.5((h-16)/1.8)^2}$ (two logistics peaks) |
| otherwise (Assembly) | $0.75 + 0.25\sin\big(\pi\frac{h-h_{start}}{h_{end}-h_{start}}\big)$ |

- Within 1 hour outside the shift, demand $=$ base $+ 0.25\cdot$span (ramp-up and ramp-down shoulder).
- At all other times, demand $=$ base.
- Multiplicative noise is then applied: $D \leftarrow D\cdot\operatorname{clip}(\mathcal{N}(1, 0.05^2), 0.85, 1.15)$, followed by $\max(0,\cdot)$ and rounding to 3 decimals.

### Electricity Prices (`generate_electricity_prices`)
| Period | Grid buy (\$/kWh) | Feed-in (\$/kWh) |
|---|---|---|
| Off-peak (21:00–08:00) | 0.10 | 0.05 |
| Mid-peak (08:00–17:00) | 0.16 | 0.07 |
| Peak (17:00–21:00) | 0.24 | 0.09 |

- Jitter $\mathcal{N}(0, 0.003^2)$ is added to the buy price, and half of that jitter to the feed-in price.
- Buy price is clipped to [0.08, 0.30]. Feed-in is clipped to [0.03, buy − 0.02], so feed-in is always below the buy price.
- P2P reference price $= \tfrac12(\text{buy}+\text{feed-in})$.

### Randomness and Seeds
A single generator, `np.random.default_rng(seed)`, is shared by all random draws, in a fixed order: prices first, then solar and demand for each factory. With the same seed (default 42) the output is **identical**. A different seed gives different profiles. Both behaviours are tested.

### Surplus and Deficit
$$
\text{Net}_{i,t} = S_{i,t} - D_{i,t},\qquad \text{Surplus}_{i,t}=\max(0,\text{Net}_{i,t}),\qquad \text{Deficit}_{i,t}=\max(0,-\text{Net}_{i,t})
$$
A factory can never have both a surplus and a deficit in the same hour.

### CSV and Graph Generation
- `energy_profiles.csv` has 13 columns: `time_step, timestamp, hour, participant_id, factory_type, solar_kw, demand_kw, net_energy_kw, surplus_kw, deficit_kw, electricity_price_usd_kwh, feed_in_price_usd_kwh, p2p_reference_price_usd_kwh`.
- `plot_energy_profiles` uses the non-interactive `Agg` backend and saves:
  - a 3-panel combined figure (solar, demand, net with shaded aggregate surplus and deficit);
  - three individual figures.

### Tests Performed (all passed)
| Test | What it checks |
|---|---|
| `test_correct_number_of_records` | 4 participants × 24 = 96 rows, at least 3 participants, CSV created |
| `test_no_missing_values` | No NaN anywhere |
| `test_reproducibility_with_identical_seeds` | Same seed gives an identical DataFrame; a different seed gives different solar |
| `test_non_negative_solar_and_demand` | Solar, demand, surplus, deficit ≥ 0; price > 0; buy > feed-in (48-hour run) |
| `test_surplus_and_deficit_calculations` | Net, surplus, and deficit match the formulas; never both > 0 |
| `test_suitable_time_series_behaviour` | Zero solar at night; > 50 kW at 11–13 h; daytime demand > night demand |
| `test_plot_generation` | All 4 PNGs exist and are > 1000 bytes |

**Actual result:** `7 passed` (Module 1 run). The project-wide run gave `26 passed`.

**How to explain:** "Each factory has a solar plant and a demand pattern that matches its type: a 24/7 foundry, a two-shift chemical plant, a day-shift assembly plant, and a warehouse with two logistics peaks. Solar follows a sine-shaped daylight curve with random cloud effects. We fix the random seed, so anyone running our code gets exactly the same data."

**Possible questions**
- *Is this real data?* No. It is synthetic and labelled as such everywhere. The shapes are designed to be plausible, but they are not calibrated against real measurements.
- *Why does every factory's solar peak exactly equal its capacity at 12:00?* Because the noise factor can reach 1.05, and the output is then clipped at capacity. That is a deliberate physical cap: the inverter cannot exceed its rating.

---

## MODULE 2: Industrial Energy Agents

| Item | Details |
|---|---|
| **Purpose** | Represent participants as objects with physical and economic limits |
| **File** | `src/agents.py` |
| **Tests** | `tests/test_agents.py` (7 tests) |
| **Output** | `results/tables/agent_results.csv` (24 rows) |

### BuyerAgent (dataclass)
| Attribute | Meaning |
|---|---|
| `agent_id` | Name, e.g. `Factory_B` |
| `demand_kw` | Net deficit to be covered this hour |
| `max_purchase_kw` | Upper limit on P2P purchase (must be ≥ demand, otherwise `ValueError`) |
| `max_price_usd_kwh` | Highest acceptable price (must be > 0) |

Methods:
- `max_feasible_p2p_purchase(available_supply_kw)` returns min(demand, max_purchase, available supply).
- `evaluate_procurement_cost(p2p_kw, p2p_price, grid_price)` splits demand into a P2P part and a grid part and returns both costs. It raises an error if the P2P price is above `max_price_usd_kwh` or the quantity is above `max_purchase_kw`.

### SellerAgent (dataclass)
| Attribute | Meaning |
|---|---|
| `available_surplus_kw` | Solar surplus this hour |
| `max_selling_capacity_kw` | Export (inverter or feeder) limit |
| `min_acceptable_price_usd_kwh` | Lowest acceptable price |

- `effective_supply_limit_kw` $=\min(\text{surplus}, \text{max selling capacity})$.
- `allocate_sale(requested, price, allow_partial)` raises **"Insufficient supply"** if the request exceeds that limit and `allow_partial=False`. With `allow_partial=True` it returns the limit. It also rejects any price below the seller's minimum.

### BatteryAgent (dataclass)
| Attribute | Default (also used in the simulation) |
|---|---|
| `soc_kwh` | 200 kWh initial |
| `max_capacity_kwh` | 500 kWh |
| `min_soc_kwh` | 50 kWh |
| `charging_limit_kw` / `discharging_limit_kw` | 150 kW / 150 kW |
| `charging_efficiency` / `discharging_efficiency` | 0.95 / 0.95 |
| `degradation_cost_usd_kwh` | 0.01 (stored, but not used inside the agent methods) |

**State of charge transition:**
$$
E_{t+1} = E_t + \Big(\eta_{ch}P^{ch}_t - \tfrac{1}{\eta_{dis}}P^{dis}_t\Big)\Delta t
$$

**Feasible power limits at the current state:**
$$
P^{ch}_{\max,\text{feasible}} = \min\Big(P^{ch}_{\max},\ \tfrac{E_{\max}-E_t}{\eta_{ch}\Delta t}\Big),\qquad
P^{dis}_{\max,\text{feasible}} = \min\Big(P^{dis}_{\max},\ \tfrac{\eta_{dis}(E_t-E_{\min})}{\Delta t}\Big)
$$

- `charge()` and `discharge()` with `clip=False` raise a `ValueError` if a request breaks the power limit or would push SoC outside $[E_{\min}, E_{\max}]$. With `clip=True` they cap the power at the feasible value.
- `step()` rejects simultaneous charging and discharging (both > 1e-4 kW).
- Every action is recorded in `history`.

### How the Agents Interact (`simulate_agents_over_horizon`)
This is a **rule-based heuristic**, not an optimization. For each hour:

1. `create_agents_for_interval` creates a `BuyerAgent` for each factory with a deficit and a `SellerAgent` for each factory with a surplus:
   - buyer: `max_purchase = 1.25·deficit + 10`, `max_price` = grid buy price;
   - seller: `max_sell = 1.10·surplus + 10`, `min_price` = feed-in price.
2. Direct P2P $=\min(\text{total demand}, \text{total surplus})$.
3. Any excess solar charges the battery, clipped to what it can accept.
4. Otherwise, if demand is still unmet and the buy price is ≥ \$0.15/kWh, the battery discharges (clipped).
5. Whatever remains is grid import or grid export.

### Tests Performed (all passed)
| Test | Checks |
|---|---|
| `test_create_sample_buyers` | Attributes; cost split 150 kW @ 0.14 + 100 kW @ 0.22 |
| `test_create_sample_sellers` | Effective limit 180 kW; allocation of 120 kW |
| `test_create_sample_battery` | SoC fraction 0.40 |
| `test_battery_charging` | 100 kW for 1 h moves 200 → 295 kWh |
| `test_battery_discharging` | 95 kW for 1 h moves 200 → 100 kWh (95/0.95 = 100 kWh withdrawn) |
| `test_invalid_limits` | Negative demand, SoC outside bounds, over-power, over-capacity, below-minimum SoC; clipping stops exactly at 500 and 50 kWh |
| `test_insufficient_supply` | Requesting 220 kW from an 80 kW seller raises an error, or returns 80 kW when partial is allowed |

**Actual result:** `7 passed`.

**How to explain:** "Buyers, sellers, and the battery are Python classes with physical limits built in. The battery can never be overcharged or drained below its minimum. If we ask it to, it either refuses with an error or caps the request, depending on the mode. The 24-hour agent simulation is a simple greedy rule. We use it to show how the agents behave, not as the optimal solution."

**Possible questions**
- *Are the agents used inside the optimizer?* Not as objects. The optimizers read the same CSV data and use the same parameter values (for example, buyer limit 1.25·D + 10 and the same battery specs). Connecting the agent objects directly to the optimizers is future integration work.
- *Are the buyer's max price and seller's min price enforced in the optimization?* **No.** They are validated only inside the agent methods. The centralized model uses the grid tariffs as costs and treats internal P2P payments as transfers inside the coalition.

---

## MODULE 3: Centralized Energy Market Optimization

| Item | Details |
|---|---|
| **Purpose** | Find the minimum-cost allocation for the whole microgrid over 24 hours at once |
| **File** | `src/centralized_optimizer.py` |
| **Tests** | `tests/test_centralized.py` (6 tests) |
| **Solver** | CVXPY 1.9.3 with `solver=cp.CLARABEL` |
| **Output** | `results/tables/centralized_results.csv` |

### Parameters (`MicrogridParameters` defaults)
| Parameter | Value |
|---|---|
| Battery capacity / minimum / initial / terminal minimum | 500 / 50 / 200 / 200 kWh |
| Charge / discharge limit | 150 / 150 kW |
| Charge / discharge efficiency | 0.95 / 0.95 |
| Degradation cost $c_{deg}$ | \$0.01/kWh |
| P2P transaction (wheeling) fee $c_{p2p}$ | \$0.002/kWh |
| Regularization weight $\alpha$ | 1e-4 |
| PCC limit $G_{\max}$ | 2000 kW |
| Δt | 1 h |

### Decision Variables (for $t = 0..23$, $i$ = 4 factories)
| Variable | CVXPY name | Meaning |
|---|---|---|
| $b_{i,t}\ge0$ | `buyer_procurement` | Energy received by factory $i$ (fixed equal to its deficit) |
| $s_{i,t}\ge0$ | `seller_supply` | Solar surplus factory $i$ offers to the microgrid |
| $p^{p2p}_t\ge0$ | `p2p_traded` | Energy traded inside the microgrid |
| $G^{imp}_t, G^{exp}_t\ge0$ | `grid_import`, `grid_export` | Exchange with the utility at the PCC |
| $P^{ch}_t, P^{dis}_t\ge0$ | `battery_charge`, `battery_discharge` | Battery power |
| $E_t$, $t=0..24$ | `battery_soc` | Battery energy (25 values) |

### Objective (exactly as coded)
$$
\min\ \underbrace{\sum_t\big(\pi^{buy}_t G^{imp}_t - \pi^{sell}_t G^{exp}_t\big)\Delta t}_{\text{grid cost}}
+\underbrace{c_{p2p}\sum_t p^{p2p}_t\Delta t}_{\text{P2P fee}}
+\underbrace{c_{deg}\sum_t (P^{ch}_t+P^{dis}_t)\Delta t}_{\text{degradation}}
+\underbrace{\tfrac{\alpha}{2}\big(\|s\|^2+\|P^{ch}\|^2+\|P^{dis}\|^2+\|G^{imp}\|^2+\|G^{exp}\|^2\big)}_{\text{regularization}}
$$

### Constraints (exactly as coded)
1. **Demand satisfaction:** $b_{i,t} = D_{i,t}$ and $b_{i,t}\le B^{\max}_{i,t}$, where $B^{\max}=1.25D+10$ (or an override value in tests).
2. **Seller supply limit:** $s_{i,t}\le \text{Surplus}_{i,t}$ (or $\min(\text{Surplus}, \text{override})$).
3. **Battery:** $E_0=200$; $50\le E_t\le500$; $E_{24}\ge200$; $P^{ch}_t,P^{dis}_t\le150$; $E_{t+1}=E_t+(0.95P^{ch}_t-P^{dis}_t/0.95)\Delta t$.
4. **PCC limit:** $G^{imp}_t, G^{exp}_t\le 2000$.
5. **Energy balance at each hour:** $\sum_i s_{i,t}+P^{dis}_t+G^{imp}_t=\sum_i b_{i,t}+P^{ch}_t+G^{exp}_t$.
6. **P2P definition:**
   - $p^{p2p}_t\le\sum_i s_{i,t}+P^{dis}_t$
   - $p^{p2p}_t\le\sum_i b_{i,t}+P^{ch}_t$
   - $p^{p2p}_t\ge\sum_i s_{i,t}+P^{dis}_t-G^{exp}_t$

   Because the fee is minimized, $p^{p2p}_t$ settles at the lower bound: local supply that is not exported.

### Pricing Assumptions (documented in the code)
- P2P clearing price $\pi^{p2p}_t=\tfrac12(\pi^{buy}_t+\pi^{sell}_t)$. In a whole-coalition cost minimization, what a buyer pays a seller internally cancels out. So only the small wheeling fee appears in the objective. **The P2P price is written to the CSV but does not affect the solution.**
- **Baseline** (`compute_baseline_allocation`): no P2P and no battery. Every deficit is bought at $\pi^{buy}$ and every surplus is sold at $\pi^{sell}$.

### How the Optimal Allocation Is Calculated
CVXPY converts the problem into a convex quadratic program and Clarabel solves it with an interior-point method. Because the objective is convex and all constraints are linear, the solution is the **global** optimum. The regularization makes it strictly convex in the regularized variables, so that solution is unique.

> **Honest note about regularization:** with α = 1e-4, the regularization term is **not negligible**. The optimal objective is 1584.4192, while the pure economic cost is \$1241.27. So the regularization adds about **343.15** (~21.7% of the objective). It penalizes large grid imports (G² terms), which gives a mild **peak-shaving** effect. For example, the optimizer discharges 28.86 kW at hour 6, an off-peak hour where import is the highest of the morning (756.57 kW). It also charges from the grid at hours 21–23 to restore the required end-of-day SoC of 200 kWh. A purely cost-driven model might not choose these actions. The reported **economic cost** excludes the regularization term.

### Tests Performed (all passed)
| Test | Checks |
|---|---|
| `test_solver_status_and_objective_value` | Status `optimal`; finite objective; cost < baseline; savings > 0 |
| `test_energy_balance` | Supply side equals demand side at every hour within 1e-3 kW |
| `test_buyer_purchase_limits` | With a 600 kW override, $0\le b\le600$ |
| `test_seller_supply_limits` | With an 80 kW override, $0\le s\le80$ |
| `test_battery_constraints` | $E_0=200$, $E_{24}\ge200$, SoC within [50, 500], power within [0, 150], SoC equation at every step |
| `test_infeasible_scenarios` | Buyer limit 10 kW (< demand) gives `infeasible`; PCC limit 0 gives `infeasible` |

**Actual result:** `6 passed`.

**How to explain:** "This is the 'ideal planner' view. One solver sees everyone's data and decides all 24 hours together. It must meet every factory's deficit, cannot use more solar than is available, must keep the battery within its physical limits, and must balance supply and demand every hour. It minimizes grid import cost, minus export revenue, plus small fees and battery wear."

---

## MODULE 4: Standard ADMM Distributed Optimization

| Item | Details |
|---|---|
| **Purpose** | Solve the **same** problem in a distributed way, where each agent solves only its own subproblem |
| **File** | `src/admm_optimizer.py` |
| **Tests** | `tests/test_admm.py` (6 tests) |
| **Outputs** | `results/tables/admm_results.csv`, `results/tables/admm_convergence_history.csv`, `results/graphs/admm_convergence.png` |
| **Settings used** | ρ = 0.002, `max_iters` = 150, `abs_tol` = 1e-3, `rel_tol` = 1e-4 |

### What ADMM Means
ADMM stands for **Alternating Direction Method of Multipliers**. It splits a large optimization problem into smaller local problems. These are coordinated through **prices** (dual variables) and **consensus** (agreement) steps that repeat until everyone's decisions are consistent. We use the **exchange (sharing) form**: each agent chooses its own net power injection, and the coordination step makes sure all injections add up to zero (power balance).

### Problem Decomposition: M = 6 Agents
| Agent | Local variable $x_m(t)$ | Local constraints | Local cost $f_m$ |
|---|---|---|---|
| Factories A–D (m = 0..3) | $x_i = s_i - D_i$ | $0\le s_{i,t}\le \text{Surplus}_{i,t}$ | $c_{p2p}\sum_t s_{i,t} + \frac{\alpha}{2}\|s_i\|^2$ |
| Battery (m = 4) | $x_b = P^{dis}-P^{ch}$ | Full SoC dynamics and limits (same as Module 3) | $c_{deg}\sum(P^{ch}+P^{dis}) + c_{p2p}\sum P^{dis} + \frac{\alpha}{2}(\|P^{ch}\|^2+\|P^{dis}\|^2)$ |
| PCC coordinator (m = 5) | $x_g = G^{imp}-G^{exp}$ | $0\le G^{imp},G^{exp}\le2000$ | $\sum(\pi^{buy}G^{imp} - (\pi^{sell}+c_{p2p})G^{exp}) + \frac{\alpha}{2}(\|G^{imp}\|^2+\|G^{exp}\|^2)$ |

**Why the local costs add up to the centralized objective:** the centralized fee is $c_{p2p}\,p^{p2p}_t = c_{p2p}(\sum_i s_{i,t}+P^{dis}_t-G^{exp}_t)$. That expression is split across the agents: $+c_{p2p}$ on each $s$ term, $+c_{p2p}$ on $P^{dis}$, and $-c_{p2p}$ on $G^{exp}$. Adding the local costs gives back the centralized objective.

### Variables
- **Local variables** $x_m\in\mathbb{R}^{24}$: each agent's net injection profile, stored in a 6 × 24 array `x_agents`.
- **Consensus variables** $z_m$: the closest profiles to $x$ that exactly balance, $\sum_m z_m=0$ (`z_agents`).
- **Dual variable** $u\in\mathbb{R}^{24}$: scaled price, shared by all agents (`u_dual`). The microgrid **shadow price** is $\lambda_t=\rho u_t$ (column `admm_shadow_price_usd_kwh`).
- **Penalty ρ**: weight of the quadratic term that pulls each agent toward agreement.

### Iteration Process (exactly as coded)
Starting point:
- each factory begins at its own surplus minus deficit;
- the battery starts idle ($x_b=0$);
- the PCC starts by balancing the rest;
- $u=0$.

At iteration $k$:

1. **Target:** $\text{target}_m = z^k_m - u^k$.
2. **Factory update (closed form, no solver):**
$$
s_{i}^{k+1}=\operatorname{clip}\!\Big(\frac{\rho\,(D_i+\text{target}_i) - c_{p2p}\Delta t}{\alpha+\rho},\ 0,\ \text{Surplus}_i\Big),\qquad x_i^{k+1}=s_i^{k+1}-D_i
$$
3. **Battery update:** a CVXPY/Clarabel QP (parameterized, so it is rebuilt cheaply each iteration):
$$x_b^{k+1}=\arg\min_{x_b\in\mathcal{X}_b} f_b(x_b)+\tfrac{\rho}{2}\|x_b-\text{target}_b\|^2$$
4. **PCC update:** the same form, solved with a CVXPY/Clarabel QP.
5. **Averaging (z-update):** $\bar{x}^{k+1}=\tfrac1M\sum_m x_m^{k+1}$, then $z_m^{k+1}=x_m^{k+1}-\bar{x}^{k+1}$.
6. **Dual update:** $u^{k+1}=u^k+\bar{x}^{k+1}$.

### Residuals and Stopping Criteria (exactly as coded)
$$
\|r^{k+1}\|=\|x^{k+1}-z^{k+1}\|_F=\sqrt{M}\,\|\bar x^{k+1}\|_2=\frac{\|\sum_m x_m^{k+1}\|_2}{\sqrt{M}}
\qquad
\|s^{k+1}\|=\rho\,\|z^{k+1}-z^{k}\|_F
$$
$$
\epsilon^{pri}=\sqrt{MN_t}\,\epsilon^{abs}+\epsilon^{rel}\max(\|x\|_F,\|z\|_F),\qquad
\epsilon^{dual}=\sqrt{MN_t}\,\epsilon^{abs}+\epsilon^{rel}\,\rho\sqrt{M}\,\|u\|_2
$$

The algorithm stops when $\|r\|\le\epsilon^{pri}$ **and** $\|s\|\le\epsilon^{dual}$, or when it reaches `max_iters`.
- **Primal residual:** how far the agents are from balancing supply and demand (kW).
- **Dual residual:** how much the consensus profiles are still changing between iterations.

**Message counting:** `messages_exchanged = k × 2 × M`. Each round, every agent sends one profile and receives one update. This is a **count of logical messages**. No real network is simulated.

### How ADMM Differs from the Centralized Approach
| Aspect | Centralized (Module 3) | Our ADMM (Module 4) |
|---|---|---|
| Who solves | One solver with all data | 6 local subproblems plus averaging |
| Data shared | Everything | Only net-injection profiles and the price signal |
| Iterations | 1 solve | 54 rounds in our run |
| Exact balance | Yes (residual 0.0) | Approximate (residual within tolerance) |
| Execution | Single process | **Simulated** distributed: the loop runs sequentially in one Python process |

### Tests Performed (all passed)
| Test | Checks |
|---|---|
| `test_small_numerical_example` | 3 factories × 6 daytime hours (seed 101) converges; files written |
| `test_compare_with_centralized_optimization` | Full 24 h: ADMM objective and cost within **0.1%** of centralized |
| `test_convergence_behaviour` | Final residuals < 5% of initial; final residuals within tolerance |
| `test_verify_residual_calculations` | Final primal residual equals $\|\text{balance residual}\|_2/\sqrt{5}$ (5 agents in the small case) |
| `test_stopping_criteria` | Loose tolerance stops before 100 iterations; `max_iters=3` with 1e-12 tolerance stops at 3 with `converged=False` |
| `test_different_rho_values` | ρ = 0 raises `ValueError`; ρ ∈ {0.001, 0.002, 0.005} all converge, with costs within \$0.50 of each other |

**Actual result:** `6 passed`.

> **Development note on ρ:** an earlier run during development used ρ = 0.05 with `abs_tol` = 1e-2. It converged in 104 iterations at a cost of \$1254.67, about 1.1% above the centralized optimum. This was a looser, less accurate convergence. After matching ρ to the \$/kWh scale of the problem (ρ = 0.002, `abs_tol` 1e-3), the gap dropped to 0.02% in 54 iterations. This shows that **ADMM performance depends strongly on ρ**.

**How to explain:** "Instead of one planner, every factory, the battery, and the grid connection each solve a small problem about their own equipment. A coordinator averages their plans, sees whether supply and demand balance, and adjusts a price signal. The process repeats. When the plans agree within tolerance, we stop. Here that took 54 rounds and gave almost exactly the centralized cost."

---

## MODULE 5: Performance Evaluation

| Item | Details |
|---|---|
| **Files** | `src/evaluation.py`, `main.py` |
| **Outputs** | `results/tables/algorithm_comparison.csv`, `results/graphs/algorithm_comparison.png`; it also regenerates `centralized_results.csv`, `admm_results.csv`, `admm_convergence_history.csv`, and `admm_convergence.png` |
| **Tests** | No separate test file for `evaluation.py`. It is checked end to end by running `main.py` (all 8 output files confirmed present). The functions it calls are covered by Module 3 and 4 tests |

- **Algorithms compared:** Uncoordinated Baseline, Centralized (Clarabel), Standard ADMM (ρ = 0.002).
- **Input data:** the same DataFrame (seed 42, 4 factories, 24 h) passed to all three, so the scenarios are **identical**.
- **Metrics calculated:**
  - total trading cost;
  - regularized objective;
  - savings vs baseline;
  - computation time;
  - iterations;
  - messages exchanged;
  - primal and dual residuals;
  - total P2P, import, and export energy;
  - MAE between ADMM and centralized for seller supply, P2P, import, export, and SoC;
  - maximum difference in net grid power.

> **Transparency note on `algorithm_comparison.csv`:** some values in the Baseline and Centralized rows are **fixed placeholders in the code**, not measurements:
> - Baseline `computation_time_sec = 0.001`, `iterations = 1`;
> - Centralized `iterations = 1`, `messages_exchanged = 12` (assumed: each of the 6 agents sends its data once and receives its schedule once);
> - Centralized `dual_residual = 0.0`.
>
> The centralized and ADMM **times are measured** with `time.perf_counter()`. Both include CVXPY model-building time, and they change slightly from run to run (centralized measured 0.4409 s when run alone and 0.24806 s inside `main.py`).

Results and interpretation are in Sections 4 and 5.

---

# SECTION 4: PARTIAL RESULTS

All values come from the generated files and the last `main.py` run.

### 4.1 Participants and Data Size
| Measure | Value | Source |
|---|---|---|
| Industrial participants | **4** (Factory_A–D) | `energy_profiles.csv` |
| Time intervals | 24 hourly | same |
| Records | 96, with 0 missing values | same |
| Battery | 1 shared (500 kWh) | `MicrogridParameters` |

### 4.2 Solar, Demand, Surplus, and Deficit per Factory (24 h)
| Factory | Solar (kWh) | Solar peak (kW, hour) | Demand (kWh) | Demand min–max (kW) | Surplus (kWh) | Deficit (kWh) | Hours in surplus |
|---|---|---|---|---|---|---|---|
| Factory_A (Assembly) | 3430.03 | 450.0 @ 12 | 2822.71 | 66.97–195.98 | 1523.97 | 916.65 | 9 |
| Factory_B (Foundry) | 912.78 | 120.0 @ 12 | 8151.91 | 248.05–388.90 | 0.00 | 7239.13 | 0 |
| Factory_C (Chemical) | 1786.46 | 240.0 @ 12 | 5264.12 | 118.77–294.43 | 1.48 | 3479.14 | 1 |
| Factory_D (Warehouse) | 3755.96 | 500.0 @ 12 | 1849.86 | 52.52–103.52 | 2650.80 | 744.70 | 11 |
| **Total** | **9885.22** | – | **18088.60** | – | **4176.25** | **12379.62** | – |

- **What was measured:** hourly energy per factory, summed over 24 hours (kW × 1 h = kWh).
- **What it means:** Factories A and D are natural **sellers** at midday. Factory B is always a **buyer**. Factory C is almost always a buyer.
- **Why it matters:** the microgrid has 4,176 kWh of surplus but 12,380 kWh of deficit, so local trade can only cover part of the need. The rest has to come from the grid.
- **Conclusion:** the scenario has a clear structure of complementary prosumers, which is the setting where P2P trading is useful.

**Aggregate microgrid net power:** the microgrid as a whole is in **net surplus only in hours 10–15**. Peak aggregate surplus is 430.92 kW at hour 12 and peak aggregate deficit is 785.43 kW at hour 6. Solar is non-zero in hours 7–18.

**Prices:** grid buy \$0.094–\$0.243/kWh; feed-in \$0.047–\$0.091/kWh.

Graphs:
- `results/graphs/solar_demand_profile.png` (3-panel overview)
- `results/graphs/solar_generation.png`
- `results/graphs/industrial_demand.png`
- `results/graphs/net_surplus_deficit.png`

### 4.3 Rule-Based Agent Simulation (`agent_results.csv`)
| Total over 24 h | Value |
|---|---|
| Buyer-hours / seller-hours | 75 / 21 |
| Total buyer deficit | 12379.62 kWh |
| Total seller surplus | 4176.25 kWh |
| Direct P2P matched | 2635.36 kWh |
| Battery charge / discharge | 473.68 / 570.00 kWh |
| Grid import / export | 9174.26 / 1067.21 kWh |
| Final battery SoC | **50 kWh** (started at 200) |

- **Meaning:** the greedy rule matches surplus to deficit hour by hour and uses the battery opportunistically.
- **Caution:** its grid import (9174.26 kWh) is *lower* than the optimizer's (9332.16 kWh). This is **not** because the heuristic is better. It ends the day with the battery drained to 50 kWh, whereas the optimizer must return it to 200 kWh. The two are **not directly comparable**, and the heuristic's monetary cost is **not computed** in the current implementation.

### 4.4 Main Algorithm Comparison (`algorithm_comparison.csv`)
| Metric | Uncoordinated Baseline | Centralized (Clarabel) | Standard ADMM (ρ = 0.002) |
|---|---|---|---|
| Total net trading cost | **\$1535.76** | **\$1241.27** | **\$1241.52** |
| Regularized objective | – | 1584.4192 | 1584.4449 |
| Savings vs baseline | \$0.00 | \$294.49 (19.18%) | \$294.24 (19.16%) |
| Computation time | 0.001 s *(placeholder)* | 0.24806 s (measured) | 0.38113 s (measured) |
| Iterations | 1 *(placeholder)* | 1 *(placeholder)* | **54** (measured) |
| Messages exchanged | 0 | 12 *(assumed)* | 648 (= 54 × 2 × 6) |
| Final primal residual | 0 | 0.000000 kW | 0.209264 |
| Final dual residual | 0 | 0 *(placeholder)* | 0.002212 |
| Total P2P traded | 0 kWh | 3679.04 kWh | 3679.32 kWh |
| Total grid import | 12379.62 kWh | 9332.16 kWh | 9332.25 kWh |
| Total grid export | 4176.25 kWh | 1067.21 kWh | 1066.92 kWh |

**Interpretation, one result at a time**
- **Cost (\$1535.76 → \$1241.27):** coordination through P2P and battery dispatch cuts the modelled 24-hour cost by **19.18%** in this synthetic scenario. It shows the *value of coordination* under our tariffs. It does not predict real savings.
- **ADMM cost \$1241.52:** the distributed method reaches **within \$0.2468 (0.0199%)** of the centralized optimum. This is the key correctness result for Module 4.
- **Computation time:** for this small problem, centralized was faster (0.248 s vs 0.381 s). ADMM was run sequentially in one process, so this timing tells us **nothing** about real distributed wall-clock time, which would also include network delays.
- **Iterations and messages:** ADMM needed 54 coordination rounds (648 logical messages). This is the **communication overhead** that the future event-triggered method aims to reduce.
- **Residuals:** ADMM's final primal residual of 0.209 (which corresponds to a 0.513 kW L2 norm of the hourly imbalance, and a maximum hourly imbalance of 0.392 kW) is below the tolerance $\epsilon^{pri}=0.3257$. The dual residual of 0.00221 is below $\epsilon^{dual}=0.01221$.

### 4.5 Allocation Differences: ADMM vs Centralized
| Metric | Value |
|---|---|
| Cost gap | \$0.2468 (0.0199%) |
| Seller supply MAE | 0.0 kW |
| P2P traded MAE | 1.0081 kW |
| Grid import MAE | 1.0882 kW |
| Grid export MAE | 0.1617 kW |
| Battery SoC MAE | 1.1184 kWh |
| Maximum net-grid-power difference (any hour) | 6.9066 kW |

**Meaning:** the two schedules are nearly the same. Both charge the battery at hours 11–14 and 21–23 and discharge at hours 6, 8, and 17–20. Both start and end at 200 kWh SoC and reach the 50 and 500 kWh limits. Both use **all** available seller surplus (4176.25 kWh). The largest single-hour difference, 6.9 kW, is small compared with the hourly flows of about 500–900 kW.

### 4.6 Centralized Hourly Schedule Highlights (`centralized_results.csv`)
| Hour | Seller supply | Battery | SoC end | Import | Export | Optimized cost | Baseline cost |
|---|---|---|---|---|---|---|---|
| 6 | 0 | discharge 28.86 | 169.62 | 756.57 | 0 | \$76.31 | \$78.86 |
| 8 | 147.51 | discharge 113.64 | 50.00 | 246.36 | 0 | \$41.05 | \$70.82 |
| 12 | 666.91 | charge 150.00 | 297.05 | 0 | 280.92 | – | – |
| 14 | 577.21 | charge 84.75 | 500.00 | 0 | 195.34 | – | – |
| 18 | 0 | discharge 149.99 | 333.29 | 610.65 | 0 | – | – |
| 20 | 0 | discharge 130.78 | 50.00 | 621.88 | 0 | – | – |
| 23 | 0 | charge 90.19 | 200.00 | 609.71 | 0 | – | – |

(Units: kW or kWh. Cells marked "–" are in the CSV but not reproduced here.)

**What the schedule shows:**
- The battery stores midday solar that would otherwise be exported at about \$0.07, and releases it in the **evening peak (17–20 h, about \$0.24)**.
- It recharges from the off-peak grid at 21–23 h because of the terminal SoC constraint.
- Hours 0–5 are identical to the baseline: no solar, and the battery is held for later.

### 4.7 ADMM Convergence (`admm_convergence_history.csv`, 54 rows)
| Iteration | Economic cost (\$) | Primal residual | Dual residual |
|---|---|---|---|
| 1 | 1026.95 | 180.39 | 0.7612 |
| 3 | 808.19 | 297.35 | 0.2671 |
| 10 | 1397.08 | 102.42 | 0.1578 |
| 20 | 1187.31 | 39.10 | 0.02944 |
| 30 | 1248.47 | 4.95 | 0.02458 |
| 40 | 1244.88 | 2.13 | 0.00731 |
| 50 | 1239.73 | 1.24 | 0.00219 |
| 54 | 1241.52 | 0.209 | 0.00221 |

- The dual criterion was first met at iteration 27. The primal criterion was met only at iteration **54**, which is where the algorithm stopped.
- **Unexpected-looking behaviour, explained:** in early iterations the cost (for example \$808.19 at iteration 3) is **below** the optimum. It also overshoots (about \$1,415 near iteration 11; see `admm_convergence.png`). The early "cheap" iterates are **infeasible**: supply and demand do not balance yet (primal residual about 297). So those costs are not achievable. The cost settles only as the residual shrinks.
- Residuals decrease **with oscillations**, not monotonically. This is normal for ADMM.

**Shadow prices:** $\lambda_t=\rho u_t$ ranges from −0.304 to −0.044 \$/kWh. The negative sign comes from our convention ($x$ = injection). The magnitude roughly follows the marginal cost of grid import plus the regularization gradient. For example, at hour 23: $\pi^{buy} + \alpha G^{imp} = 0.0999 + 10^{-4}\times606.86 \approx 0.1606$, compared with $|\lambda_{23}| = 0.1609$. Interpreting these values as real locational prices is **not validated** in the current implementation.

### 4.8 Metrics Not Measured
| Metric | Status |
|---|---|
| Per-participant bills / fairness indices | Not measured in the current implementation. |
| Network voltage, line loading, losses | Not measured in the current implementation. |
| Real network communication latency or bytes | Not measured in the current implementation. |
| Multi-seed statistical variation | Not measured in the current implementation. |
| Scalability with more participants | Not measured in the current implementation. |
| Heuristic agent simulation cost (\$) | Not measured in the current implementation. |

---

# SECTION 5: CENTRALIZED OPTIMIZATION VS ADMM

| Dimension | Centralized | Standard ADMM (ours) |
|---|---|---|
| **How it works** | One convex QP over all variables and all 24 h | 6 local QPs (4 closed-form, 2 with Clarabel), averaging, and a price update, repeated |
| **Decision-making** | Central planner decides for everyone | Each agent decides its own profile in response to a shared price and target |
| **Information needed** | All demand, surplus, battery, and price data | Each agent knows only its own data plus the broadcast average and price |
| **Computation** | 1 solve, 0.248 s (this run) | 54 rounds, 0.381 s (sequential, this run) |
| **Coordination** | 12 messages *(assumed count)* | 648 logical messages |
| **Balance accuracy** | Exact (residual 0) | Within tolerance (maximum hourly imbalance 0.392 kW) |
| **Advantages** | Exact, fast for small problems, simple | Privacy, local autonomy, parallelizable, no single solver that holds all data |
| **Limitations** | Single point of failure; needs all private data; one large problem as the system grows | Many rounds and messages; sensitive to ρ; only approximately feasible when it stops |

**Did ADMM reach a comparable objective?** Yes, in this scenario. The regularized objective was 1584.4449 vs 1584.4192 (gap 0.0016%), and the economic cost was \$1241.52 vs \$1241.27 (gap 0.0199%).

**What this does *not* show:** that ADMM is *better*. With 4 factories, centralized optimization is faster and exact. ADMM's value is privacy and decentralization, and it pays for that with communication rounds. Reducing that cost is the purpose of the planned research contribution.

---

# SECTION 6: MATHEMATICAL FORMULATIONS

### 6.1 Notation
| Symbol | Meaning | Value / unit |
|---|---|---|
| $t\in\{0..23\}$, $\Delta t$ | Hour index, step length | 1 h |
| $i\in\{A,B,C,D\}$ | Factory index | 4 factories |
| $S_{i,t}, D^{tot}_{i,t}$ | Solar generation, gross demand | kW |
| $\text{Sur}_{i,t}, D_{i,t}$ | Surplus, deficit (net) | kW |
| $\pi^{buy}_t, \pi^{sell}_t$ | Grid import tariff, feed-in tariff | \$/kWh |
| $b_{i,t}, s_{i,t}$ | Buyer procurement, seller supply | kW |
| $p^{p2p}_t$ | Internal P2P volume | kW |
| $G^{imp}_t, G^{exp}_t$ | PCC import, export | kW |
| $P^{ch}_t, P^{dis}_t, E_t$ | Battery charge, discharge, SoC | kW, kW, kWh |
| $\eta_{ch},\eta_{dis}$ | Efficiencies | 0.95, 0.95 |
| $c_{deg}, c_{p2p}, \alpha$ | Degradation cost, P2P fee, regularization weight | 0.01, 0.002, 1e-4 |
| $M$, $\rho$ | Number of ADMM agents, penalty | 6, 0.002 |

### 6.2 Surplus and Deficit
$$\text{Net}_{i,t}=S_{i,t}-D^{tot}_{i,t},\quad \text{Sur}_{i,t}=\max(0,\text{Net}_{i,t}),\quad D_{i,t}=\max(0,-\text{Net}_{i,t})$$
These split a factory's net position into what it can offer and what it needs.

### 6.3 Energy Allocation and Balance
$$\sum_i s_{i,t}+P^{dis}_t+G^{imp}_t=\sum_i b_{i,t}+P^{ch}_t+G^{exp}_t,\qquad b_{i,t}=D_{i,t},\quad 0\le s_{i,t}\le\text{Sur}_{i,t}$$
Every kW consumed (including battery charging and export) must come from local solar, the battery, or the grid.

$$p^{p2p}_t=\sum_i s_{i,t}+P^{dis}_t-G^{exp}_t\quad(\text{at the optimum})$$
Internal trade is the local supply that is not exported.

### 6.4 Optimization Objective
$$
J=\sum_t\Big[\pi^{buy}_tG^{imp}_t-\pi^{sell}_tG^{exp}_t+c_{p2p}p^{p2p}_t+c_{deg}(P^{ch}_t+P^{dis}_t)\Big]\Delta t+\tfrac{\alpha}{2}\Big(\|s\|^2+\|P^{ch}\|^2+\|P^{dis}\|^2+\|G^{imp}\|^2+\|G^{exp}\|^2\Big)
$$
The reported **economic cost** is $J$ without the $\tfrac{\alpha}{2}$ term.

### 6.5 Baseline Cost
$$J^{base}=\sum_t\big(\pi^{buy}_t\textstyle\sum_iD_{i,t}-\pi^{sell}_t\sum_i\text{Sur}_{i,t}\big)\Delta t = \$1535.76$$

### 6.6 Battery Constraints
$$E_0=200,\quad E_{t+1}=E_t+\big(\eta_{ch}P^{ch}_t-P^{dis}_t/\eta_{dis}\big)\Delta t,\quad 50\le E_t\le500,\quad E_{24}\ge200,\quad 0\le P^{ch}_t,P^{dis}_t\le150$$
Charging stores only 95% of the energy drawn. Discharging 1 kWh to the bus removes 1/0.95 kWh from the battery. The terminal constraint stops the optimizer from "cheating" by emptying the battery at the end of the day.

> In the optimization model, simultaneous charging and discharging is **not explicitly forbidden** (that would need integer variables). Because both actions carry degradation cost and efficiency losses, the optimizer has no reason to do both at once. In our results, no hour has both non-zero. `BatteryAgent.step()` does forbid it explicitly.

### 6.7 ADMM Updates
$$
\begin{aligned}
x_m^{k+1}&=\arg\min_{x_m\in\mathcal{X}_m}\ f_m(x_m)+\tfrac{\rho}{2}\big\|x_m-(z_m^k-u^k)\big\|_2^2 \quad (m=1..M)\\
\bar x^{k+1}&=\tfrac1M\textstyle\sum_m x_m^{k+1},\qquad z_m^{k+1}=x_m^{k+1}-\bar x^{k+1}\\
u^{k+1}&=u^k+\bar x^{k+1},\qquad \lambda^{k+1}=\rho\,u^{k+1}
\end{aligned}
$$
Each agent balances its own cost against staying close to its target. Averaging projects the plans onto "total injection = 0". The price $u$ rises or falls in proportion to the remaining imbalance.

### 6.8 Residuals and Convergence
$$\|r^{k}\|_2=\sqrt{M}\,\|\bar x^{k}\|_2,\qquad \|s^{k}\|_2=\rho\,\|z^{k}-z^{k-1}\|_F$$
$$\text{Stop if }\ \|r^k\|\le\sqrt{MN_t}\epsilon^{abs}+\epsilon^{rel}\max(\|x^k\|_F,\|z^k\|_F)\ \text{ and }\ \|s^k\|\le\sqrt{MN_t}\epsilon^{abs}+\epsilon^{rel}\rho\sqrt{M}\|u^k\|_2$$
The primal residual measures infeasibility (supply–demand mismatch). The dual residual measures how much the consensus is still changing; when both are small, the solution is close to optimal. Convergence is guaranteed because the problem is convex and closed with linear coupling. Our implementation does not include a separate convergence proof.

---

# SECTION 7: WHAT WE HAVE NOT IMPLEMENTED YET

> **Numbering note.** In the earlier development chat and in `DEVELOPMENT_PROGRESS.md`, the adaptive event-triggered ADMM *design* was labelled "Module 6". The official roadmap below uses Module 6 for the grid feasibility validator. **Event-triggered ADMM is not implemented in any module.** We suggest presenting it as the core of the research phase (Modules 7–8) and fixing the numbering in `DEVELOPMENT_PROGRESS.md` after the evaluation.

### Main Research Contribution: Adaptive Event-Triggered ADMM *(design only)*
- **Purpose:** cut the 648-message overhead. In later ADMM rounds, many agents' profiles change very little, yet they still transmit every round.
- **Planned trigger:** agent $m$ transmits only if $\|x_m^{k+1}-\hat{x}_m\|_2>\tau_m^k$, where $\hat x_m$ is its last transmitted profile. Otherwise the coordinator reuses $\hat x_m$.
- **Planned adaptive threshold:**
$$\tau_m^k=\min\!\big(\tau_{\max},\ \max(\tau_{\min},\ \eta\,\|r^k\|/\sqrt{M}+\tau_0\theta^k)\big),\quad 0<\theta<1$$
  The threshold is large while the system is far from balance and shrinks toward zero. Its decaying part is summable, which is the condition commonly used to argue that inexact ADMM still converges. This still has to be verified for our specific scheme.
- **When to re-optimize:** within ADMM, only agents whose change exceeds $\tau$ send updates. Across time (in a future rolling simulation), the full market would be re-solved only when forecast errors or price changes exceed set thresholds.
- **Overhead metrics:** transmitted messages $\sum_k\sum_m\gamma_m^k$ vs $M\cdot K$; communication saving ratio; iterations; final cost gap to centralized; final residuals.
- **Preserving feasibility:** local constraints (SoC, supply limits) are enforced in every local solve. A final check (the Module 6 validator) would confirm network limits.
- **Status: Not implemented.**

| Module | Purpose | Why necessary | Planned implementation | How it extends the system |
|---|---|---|---|---|
| **6 – Grid feasibility validator** | Check that market schedules are electrically feasible | Market energy balance ≠ network feasibility. The title says "grid-safe", but today only the PCC limit (2000 kW, never binding) is modelled | A distribution network model (e.g. DistFlow or DC power flow), with voltage and line-limit checks on centralized and ADMM schedules | Turns "grid-safe" from a claim into a verified property |
| **7 – Integrated market simulation** | Run agents, market, and battery together over time | Agents and optimizers are currently linked only through shared data | Rolling horizon, agent objects feeding the optimizer, per-participant settlement at the P2P price | Realistic operation; enables fairness and bill analysis |
| **8 – Extensive evaluation** | Research experiments | One seed and 4 factories cannot support general claims | Many seeds, more participants, ρ sweeps, standard vs event-triggered ADMM, statistics | Evidence-based research conclusions |
| **9 – Streamlit dashboard** | Interactive demonstration | Easier to explore results | Parameter sliders and live graphs (Streamlit is in `requirements.txt` but unused) | Usability and presentation |
| **10 – Final integration and documentation** | Final report | Reproducibility | Pinned dependencies, full documentation, final paper or report | Completed project |

---

# SECTION 8: EVALUATOR EXPLANATION SCRIPT

**1. Introduction (30 s)**
"Good morning. Our project is *Adaptive, Grid-Safe Decentralized Energy Trading for Industrial Microgrids*. We simulate factories that share a local grid. Some have extra solar and some need power. We use optimization to decide how they should share energy and use a shared battery so the whole group pays less. Today we'll show a working partial prototype: synthetic data, agents, a centralized optimizer, and a distributed ADMM optimizer, with real test results."

**2. Problem statement (1 min)**
"At midday, a factory with a big solar plant sells its extra power to the utility for about 7 cents a unit. At the same moment, a nearby foundry buys from the utility for about 16 cents. That's wasteful. If they trade locally and use a battery to move solar into the expensive evening hours, the group saves money. There are two challenges. First, a central planner needs everyone's private data. Second, distributed methods need a lot of communication rounds. Our long-term research goal is to reduce that communication while keeping results close to optimal and grid-safe."

**3. Architecture**
"We have five working modules, all run from `main.py`. Module 1 generates data. Module 2 defines the agents. Module 3 is the centralized optimizer. Module 4 is ADMM. Module 5 compares them. All modules receive exactly the same data. The adaptive event-triggered part and the grid feasibility validator are planned, not built."

**4. Synthetic data**
"We generate 24 hours of data for four factory types: a solar-rich assembly plant, a 24/7 foundry, a two-shift chemical plant, and a solar warehouse. Solar follows a sine-shaped daylight curve with random cloud effects. Demand follows each factory's shift pattern. Prices follow a time-of-use tariff. The seed is fixed, so results are reproducible. The data is synthetic, not real meter data."

**5. Agents**
"Buyers have a demand and price limits. Sellers have a surplus and a minimum price. The battery tracks its state of charge with 95% efficiency in each direction and is limited to between 50 and 500 kWh and 150 kW of power. Our tests show it refuses or caps any request that would break these limits."

**6. Centralized optimization**
"Here one solver sees everything. Using CVXPY with the Clarabel solver, we minimize grid import cost, minus export revenue, plus small P2P and battery-wear costs. Constraints: meet every deficit, don't exceed available solar, respect battery limits, end the day with the battery back at 200 kWh, and balance supply and demand every hour. It cut the 24-hour cost from \$1,535.76 to \$1,241.27, about 19%, in our synthetic scenario."

**7. ADMM**
"In ADMM, each factory, the battery, and the grid connection solve only their own small problem. A coordinator averages their plans, measures the imbalance, and updates a price signal. This repeats until the imbalance and the changes are below tolerance. With rho equal to 0.002, it converged in 54 rounds."

**8. Preliminary results**
"ADMM reached \$1,241.52, within 25 cents, or 0.02%, of the centralized optimum, and the battery schedules almost overlap. But it needed 54 rounds and 648 messages, while the centralized solver needed one solve. It was also slower here, because the problem is small and we ran it on one computer. So we are not claiming ADMM is better. It gives privacy and decentralization at a communication cost. That cost is exactly what our future work targets."

**9. Limitations**
"The data is synthetic. The battery model is linear. There is no electrical network model yet, so 'grid-safe' currently means only power balance and a PCC limit. ADMM's distributed behaviour is simulated in one process. And event-triggering is not implemented yet."

**10. Future plan**
"Next we'll build a grid feasibility validator, then implement adaptive event-triggered ADMM, where agents send updates only when their plan changes enough. Then we'll run experiments across many scenarios to measure how many messages we save and how much accuracy we lose."

---

# SECTION 9: POSSIBLE VIVA QUESTIONS AND ANSWERS

**Energy trading and microgrids**
1. **What is an industrial microgrid?** A cluster of industrial loads, generation (here solar), and storage on a local network with one connection (the PCC) to the utility grid.
2. **What is P2P energy trading?** Participants exchange energy directly within the microgrid instead of each one trading only with the utility.
3. **Why is P2P beneficial in our scenario?** Feed-in (about \$0.07) is far below the import price (about \$0.16) at midday. Using surplus locally avoids buying at the high price. The centralized result shows 19.18% lower modelled cost.
4. **Which factories are buyers and which are sellers?** Factory_B is always a buyer. Factory_C is a buyer except for 1 hour. Factories A and D are sellers for 9 and 11 hours respectively and buyers otherwise.
5. **What is the PCC?** The Point of Common Coupling, where the microgrid connects to the utility. All grid import and export passes through it (limited to 2000 kW in our model).

**Synthetic data**

6. **Why synthetic data?** We have no access to real factory data. Synthetic data is reproducible and lets us control scenarios. The trade-off is that it is not validated against real measurements.
7. **How is reproducibility ensured?** A single `np.random.default_rng(seed)` with seed 42 and a fixed draw order. The test `test_reproducibility_with_identical_seeds` confirms identical output.
8. **How is solar modelled?** $C\cdot\sin^{1.15}(\pi(t-6)/12.5)$ multiplied by a cloud factor clipped to [0.55, 1.05], clipped to [0, C], and zero outside 6:00–18:30.

**Agents and battery**

9. **What prevents battery overcharging?** `max_feasible_charge_kw` limits charging to $(E_{\max}-E)/(\eta_{ch}\Delta t)$. `charge()` raises an error (or clips) if a request exceeds it. The optimizer enforces $E_t\le500$.
10. **Why divide by η when discharging?** To deliver $P$ kW to the bus, the battery must give up $P/\eta_{dis}$ kWh internally because of losses.
11. **Why is there a terminal SoC constraint?** Without it the optimizer would empty the battery by the end of the day for free energy. That is unrealistic and would not repeat on the next day.
12. **What happens with insufficient supply?** `SellerAgent.allocate_sale` raises "Insufficient supply", or returns only the available amount if partial allocation is allowed. In the optimizer, the grid covers any shortfall. If the grid limit is set to 0, the problem is reported `infeasible` (tested).

**CVXPY and centralized optimization**

13. **What is CVXPY?** A Python modelling language for convex optimization. You write the objective and constraints; it checks convexity and sends the problem to a solver such as Clarabel.
14. **Why is the problem convex?** The objective is linear plus a sum of squares (convex), and every constraint is linear. So any local optimum is the global optimum.
15. **What are the decision variables?** $b, s$ (4 × 24 each), $p^{p2p}, G^{imp}, G^{exp}, P^{ch}, P^{dis}$ (24 each), and $E$ (25).
16. **Why is the P2P price not in the objective?** Internal payments from buyers to sellers cancel out when we minimize the whole coalition's cost. Only the wheeling fee remains. The P2P price would matter for splitting the savings between participants, which is not yet implemented.
17. **What is the regularization term and does it change the answer?** $\frac{\alpha}{2}\|\cdot\|^2$ with α = 1e-4. It makes the objective strictly convex, giving a unique solution that ADMM can match. It adds about 343 to the objective and slightly shapes the dispatch (mild peak shaving). The reported economic cost excludes it.
18. **What does "infeasible" mean in your tests?** No allocation satisfies all constraints. For example, a buyer limit of 10 kW is less than its fixed demand.

**ADMM**

19. **What is ADMM?** An iterative method that splits a problem into local subproblems coordinated through consensus and dual (price) updates, using an augmented Lagrangian.
20. **What are the local variables in your implementation?** Each agent's 24-hour net power injection $x_m$: factory $s_i-D_i$, battery $P^{dis}-P^{ch}$, PCC $G^{imp}-G^{exp}$.
21. **What is the consensus variable?** $z_m=x_m-\bar x$. It is the closest set of profiles that exactly balance, i.e. sum to zero every hour.
22. **What is the dual variable?** The scaled price $u$ (one value per hour). $\lambda=\rho u$ acts as a shadow price of the power-balance constraint and is updated by $u\leftarrow u+\bar x$.
23. **What is ρ and how did you choose it?** The penalty weight in the augmented Lagrangian. Too large forces agreement before costs are optimized; too small makes agreement slow. ρ = 0.05 gave a 1.1% cost gap in 104 iterations under looser tolerance. ρ = 0.002, matched to the \$/kWh scale, gave a 0.02% gap in 54 iterations. ρ ∈ {0.001, 0.002, 0.005} all converge (tested).
24. **What is the primal residual physically?** $\sqrt{M}\|\bar x\|$, a scaled measure of hourly supply–demand mismatch. The final value was 0.209, and the maximum hourly imbalance was 0.392 kW.
25. **What is the dual residual?** $\rho\|z^{k+1}-z^k\|$. It shows how much the agreed plan is still changing. Small means the solution is close to stationary and optimal.
26. **Why does the ADMM cost drop below the optimum early on?** Those iterates do not balance supply and demand (large primal residual), so they are infeasible and their costs are not achievable.
27. **Does ADMM always converge?** For convex problems of this structure, standard theory guarantees convergence for any ρ > 0. Speed depends on ρ. We verified convergence empirically for the tested settings.

**Overhead, fairness, feasibility, event-triggering**

28. **Is ADMM faster than centralized?** Not in our results: 0.381 s vs 0.248 s, and ADMM ran sequentially in one process. Real distributed timing would also include network delays, which we did not measure.
29. **How is communication overhead measured?** Coordination rounds (54) and logical messages ($k\times2\times M$ = 648). Bytes and latency are not measured.
30. **Is the trading fair?** Not evaluated yet. We do not compute per-participant bills or savings shares. That is planned for Module 7.
31. **Is the schedule grid-feasible?** It satisfies energy balance, battery limits, and the PCC limit. We have **not** checked voltages, line flows, or losses. That is planned for Module 6.
32. **What is event-triggered ADMM?** A variant where an agent transmits only when its decision changed by more than a threshold, which saves messages. It is our planned contribution and is not implemented.
33. **How will you know event-triggering works?** By comparing message counts and iterations with standard ADMM at the same final cost gap and residual tolerance, across many scenarios.

**SDG, limitations, future**

34. **How does this relate to SDG 9?** It supports sustainable, resilient industrial infrastructure by making better use of local renewables and storage, and it explores innovative distributed coordination.
35. **What is your biggest limitation?** No electrical network validation, and synthetic data only. So the 19% saving is a modelled result under our assumptions.
36. **Why only 4 factories?** It is enough to show complementary buyers and sellers and to verify correctness. Scaling experiments are planned.

---

# SECTION 10: LIVE DEMONSTRATION GUIDE

All commands run in PowerShell from the project root:
`c:\Users\Akash\Adaptive, Grid-Safe Decentralized Energy Trading for Industrial Microgrids`

### 10.1 Setup
```powershell
# Activate the environment (optional; the commands below call .venv directly)
.\.venv\Scripts\Activate.ps1

# Only if packages are missing (needs internet)
.\.venv\Scripts\pip.exe install -r requirements.txt
```
If activation is blocked by the execution policy, run `Set-ExecutionPolicy -Scope Process Bypass` first, or just use the `.\.venv\Scripts\python.exe ...` commands below.

### 10.2 Run Everything
```powershell
.\.venv\Scripts\python.exe main.py
```
This prints the 5 pipeline steps, the comparison table, the allocation differences, and a check that all 8 output files exist.

### 10.3 Run Individual Modules
```powershell
.\.venv\Scripts\python.exe -m src.data_generator          # Module 1
.\.venv\Scripts\python.exe -m src.agents                  # Module 2
.\.venv\Scripts\python.exe -m src.centralized_optimizer   # Module 3
.\.venv\Scripts\python.exe -m src.admm_optimizer          # Module 4
.\.venv\Scripts\python.exe -m src.evaluation              # Module 5
```
Run modules 2–5 after module 1 (or after `main.py`), because they read `data/generated/energy_profiles.csv`.

### 10.4 Run Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v                          # all 26 tests
.\.venv\Scripts\python.exe -m pytest tests/test_admm.py -v       # one module
```

### 10.5 Output Locations
| Type | Files |
|---|---|
| Data | `data/generated/energy_profiles.csv` |
| Tables | `results/tables/agent_results.csv`, `centralized_results.csv`, `admm_results.csv`, `admm_convergence_history.csv`, `algorithm_comparison.csv` |
| Graphs | `results/graphs/solar_demand_profile.png`, `solar_generation.png`, `industrial_demand.png`, `net_surplus_deficit.png`, `admm_convergence.png`, `algorithm_comparison.png` |

### 10.6 Suggested Demonstration Order and What to Say
1. **Run `python -m pytest -v`.** "All 26 automated tests pass. They cover data validity, battery limits, optimizer constraints, infeasibility detection, and ADMM agreement with the centralized solution."
2. **Run `python main.py`.** "One command regenerates everything. Here is the cost table: baseline \$1,535.76, centralized \$1,241.27, ADMM \$1,241.52."
3. **Open `solar_demand_profile.png`.**
   - Top panel: "Solar peaks at noon for every factory, scaled to its capacity."
   - Middle panel: "Each factory has its own shift pattern. The foundry stays high all day."
   - Bottom panel: "The microgrid as a whole has surplus only from 10 to 15 h (green). The rest of the day is deficit (red)."
4. **Open `centralized_results.csv`.** "The battery charges from midday solar at hours 11–14, reaches 500 kWh, and discharges in the evening peak, hours 17–20. It is back to 200 kWh at midnight."
5. **Open `admm_convergence.png`.**
   - Left: "Primal and dual residuals fall, with oscillations, until both are below their dashed tolerances at iteration 54."
   - Right: "Cost swings early, because those plans don't balance yet, and then settles at \$1,241.52."
6. **Open `algorithm_comparison.png`.**
   - Bar chart: "19% saving from coordination; ADMM matches centralized."
   - Middle: "Net grid exchange curves overlap almost exactly."
   - Right: "Battery SoC trajectories overlap."
7. **Close with limitations and next steps** (Sections 7 and 12).

---

# SECTION 11: PROJECT STATUS SUMMARY

| Module | Status | Evidence | Remaining work |
|---|---|---|---|
| 0 – Environment and setup | Completed and tested | `.venv`, `requirements.txt`; import and Clarabel check printed `optimal x* = 3.0` | Pin package versions |
| 1 – Synthetic data generator | Completed and tested | `src/data_generator.py`; 7/7 tests; `energy_profiles.csv` (96 rows); 4 graphs | Optional calibration against real profiles |
| 2 – Industrial energy agents | Completed and tested | `src/agents.py`; 7/7 tests; `agent_results.csv` | Connect agent objects directly to the optimizers; compute heuristic cost |
| 3 – Centralized optimization | Completed and tested | `src/centralized_optimizer.py`; 6/6 tests; status `optimal`; `centralized_results.csv` | Study the effect of regularization; optional unregularized comparison |
| 4 – Standard ADMM | Completed and tested | `src/admm_optimizer.py`; 6/6 tests; converged in 54 iterations; `admm_results.csv`, `admm_convergence_history.csv`, `admm_convergence.png` | Wider ρ study; adaptive ρ |
| 5 – Performance evaluation | Implemented but partially tested | `src/evaluation.py`, `main.py` run successfully; `algorithm_comparison.csv/.png`. No dedicated unit test file; some baseline and centralized fields are placeholders | Add `tests/test_evaluation.py`; replace placeholders with measured values |
| Adaptive event-triggered ADMM | Not implemented | Mathematical design only (Section 7) | Implement, test, and compare |
| 6 – Grid feasibility validator | Not implemented | – | Network model and power-flow checks |
| 7 – Integrated market simulation | Not implemented | – | Rolling horizon, settlement, fairness |
| 8 – Extensive evaluation | Not implemented | – | Multi-seed and scaling experiments |
| 9 – Streamlit dashboard | Not implemented | – | Interactive UI |
| 10 – Final integration and documentation | In progress | `README.md`, `DEVELOPMENT_PROGRESS.md`, this document | Final report; fix module numbering in `DEVELOPMENT_PROGRESS.md` |

---

# SECTION 12: IMPORTANT TECHNICAL LIMITATIONS

| # | Limitation | Where in the code | Honest answer to faculty |
|---|---|---|---|
| 1 | **Synthetic data**, one seed, one 24 h day | `generate_energy_profiles(seed=42)` | "The shapes are plausible but not calibrated. The 19% saving is valid only for this synthetic scenario. Multi-seed experiments are planned." |
| 2 | **No electrical network model** (no voltages, line limits, or losses); "grid-safe" is not yet verified | Only power balance and the PCC limit in `solve_centralized_market` | "Today we guarantee energy balance and battery and PCC limits. Real grid feasibility needs power-flow validation, which is our next module." |
| 3 | The **PCC limit (2000 kW) never binds** (maximum import about 757 kW) | `MicrogridParameters.pcc_max_kw` | "It's modelled and tested in the infeasibility test, but it doesn't affect this scenario." |
| 4 | **Simplified battery**: linear, constant efficiency, no degradation dynamics, simultaneous charge and discharge not forbidden in the optimizer | `battery_*` constraints | "A standard linear model for planning studies. The optimizer never chose simultaneous operation in our results." |
| 5 | **Regularization adds about 343 to the objective** and slightly shapes the dispatch | `regularization_weight = 1e-4` | "It ensures a unique solution for ADMM to match. We report economic cost separately and plan to study smaller α." |
| 6 | **Buyer and seller price limits are not constraints in the optimizer**; the P2P price does not affect allocation | `BuyerAgent.max_price_usd_kwh`, `SellerAgent.min_acceptable_price_usd_kwh` | "We minimize total coalition cost. Individual price limits and settlement are part of the planned market simulation." |
| 7 | **No fairness or settlement analysis** | – | "We can show the group saves money, but not yet how the savings are split." |
| 8 | **ADMM is simulated** in one sequential process; message counts are logical | `solve_admm_market` loop | "Timing doesn't represent real distributed deployment. We count rounds and messages as the overhead metric." |
| 9 | **ADMM sensitive to ρ** and stops with a small residual imbalance (maximum 0.392 kW per hour) | `rho`, `abs_tol` | "It is within the standard Boyd et al. stopping criteria. A residual imbalance would be covered by the grid in practice." |
| 10 | **Placeholder values** in `algorithm_comparison.csv` (baseline time 0.001 s, centralized iterations 1, messages 12, dual residual 0) | `evaluate_and_compare_algorithms` | "Those cells are fixed descriptive values, not measurements. Centralized and ADMM times are measured." |
| 11 | **Agent heuristic is not comparable** to the optimizer (it ends with SoC 50 kWh vs the required 200) | `simulate_agents_over_horizon` | "It illustrates agent behaviour. The proper benchmark is the grid-only baseline." |
| 12 | **Event-triggered ADMM not implemented** | – | "It's our proposed contribution. The design is ready, and implementation follows after approval." |
| 13 | **No real electricity trading**, hardware, or communication network | – | "This is a software simulation by design." |
| 14 | `evaluation.py` has **no dedicated unit test file** | `tests/` | "It's verified end to end through `main.py`, and its building blocks are unit-tested. We'll add direct tests." |

---

*Document generated from the actual project state on 2026-11-12. Verification: all filenames listed exist in the workspace; numbers were extracted from the CSV files listed above; equations were checked against `src/*.py`; test claims reflect the latest executed run (26 passed).*

