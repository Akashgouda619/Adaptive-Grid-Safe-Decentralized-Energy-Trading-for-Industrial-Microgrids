# Adaptive, Grid-Safe Decentralized Energy Trading for Industrial Microgrids

## 1. Project Overview
This repository implements a modular software simulation and convex optimization benchmark for peer-to-peer (P2P) energy trading and battery energy storage dispatch in an industrial microgrid.

### Implemented Modules (Functional Partial Prototype)
- **Module 0 (`requirements.txt`, `.venv`):** Python 3.14 environment with `numpy`, `pandas`, `matplotlib`, `scipy`, `cvxpy`, `clarabel`, and `pytest`.
- **Module 1 (`src/data_generator.py`):** Reproducible synthetic 24-hour solar PV generation, multi-shift industrial factory demand profiles (`Factory_A` to `Factory_D`), net surplus/deficit calculations, and Time-of-Use (TOU) electricity tariffs.
- **Module 2 (`src/agents.py`):** Object-oriented industrial microgrid participants (`BuyerAgent`, `SellerAgent`, and `BatteryAgent`) with strict State-of-Charge (SoC) transition physics, round-trip charging/discharging efficiencies, and capacity/power limit enforcement.
- **Module 3 (`src/centralized_optimizer.py`):** Multi-period centralized convex market optimization solved via `CVXPY` + `CLARABEL` minimizing net utility import cost, P2P wheeling fees, and battery degradation subject to PCC power balance and battery SoC constraints.
- **Module 4 (`src/admm_optimizer.py`):** Standard Exchange Alternating Direction Method of Multipliers (ADMM) distributed optimization across $M = 6$ autonomous agents (4 factory prosumers + 1 BESS + 1 PCC coordinator), tracking primal/dual residuals, coordination rounds, and message complexity.
- **Module 5 (`src/evaluation.py` & `main.py`):** Quantitative performance comparison between Uncoordinated Baseline, Centralized Convex Optimization, and Standard ADMM on identical input data.

> **Research Status Note:** Adaptive Event-Triggered ADMM (Module 6) is currently proposed at the mathematical design stage and has **not** yet been claimed as implemented.

---

## 2. Project Structure
```text
├── data/
│   └── generated/
│       └── energy_profiles.csv
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── agents.py
│   ├── centralized_optimizer.py
│   ├── admm_optimizer.py
│   └── evaluation.py
├── tests/
│   ├── __init__.py
│   ├── test_data_generator.py
│   ├── test_agents.py
│   ├── test_centralized.py
│   └── test_admm.py
├── results/
│   ├── graphs/
│   │   ├── solar_demand_profile.png
│   │   ├── admm_convergence.png
│   │   └── algorithm_comparison.png
│   └── tables/
│       ├── agent_results.csv
│       ├── centralized_results.csv
│       ├── admm_results.csv
│       ├── admm_convergence_history.csv
│       └── algorithm_comparison.csv
├── main.py
├── requirements.txt
├── README.md
└── DEVELOPMENT_PROGRESS.md
```

---

## 3. How to Run
### Execute Full End-to-End Simulation
```powershell
.\.venv\Scripts\python.exe main.py
```
*(Or, with `.venv` activated: `python main.py`)*

### Run Complete Unit Test Suite (26 Tests)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 4. Summary of Benchmark Results (24-Hour Horizon)

| Algorithm | Total Net Trading Cost ($) | Savings vs. Baseline ($) | Savings (%) | Solve Time (s) | Iterations (Rounds) | Messages Exchanged | Primal Residual (kW) | Dual Residual |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uncoordinated Baseline** | \$1,535.76 | \$0.00 | 0.00% | 0.0010 s | 1 | 0 | 0.000000 | 0.000000 |
| **Centralized Optimization (Clarabel)** | \$1,241.27 | \$294.49 | 19.18% | 0.2481 s | 1 | 12 | 0.000000 | 0.000000 |
| **Standard Exchange ADMM ($\rho=0.002$)** | \$1,241.52 | \$294.24 | 19.16% | 0.3811 s | 54 | 648 | 0.209264 | 0.002212 |
