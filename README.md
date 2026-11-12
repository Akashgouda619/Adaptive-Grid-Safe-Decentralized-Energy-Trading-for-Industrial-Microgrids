# Adaptive, Grid-Safe Decentralized Energy Trading for Industrial Microgrids

## 1. Project Overview
This repository implements a complete software simulation, convex optimization benchmark, adaptive event-triggered distributed optimization algorithm, 5-bus 11 kV radial distribution grid validator, and interactive Streamlit dashboard for peer-to-peer (P2P) energy trading in an industrial microgrid (modeled in **Indian Rupees ₹ INR**).

### Completed Modules
- **Module 0 (`requirements.txt`, `.venv`):** Python 3.14 environment with `numpy`, `pandas`, `matplotlib`, `scipy`, `cvxpy`, `clarabel`, `pytest`, and `streamlit`.
- **Module 1 (`src/data_generator.py`):** Reproducible synthetic 24-hour solar PV generation, multi-shift industrial factory demand profiles (`Factory_A` to `Factory_D`), net surplus/deficit calculations, and Indian HT Time-of-Use (TOU) electricity tariffs (`₹6.00/kWh` off-peak, `₹8.50/kWh` daytime, `₹11.50/kWh` peak; feed-in `₹3.00–₹4.20/kWh`).
- **Module 2 (`src/agents.py`):** Object-oriented industrial microgrid participants (`BuyerAgent`, `SellerAgent`, and `BatteryAgent`) with strict State-of-Charge (SoC) transition physics, round-trip charging/discharging efficiencies, and capacity/power limit enforcement.
- **Module 3 (`src/centralized_optimizer.py`):** Multi-period centralized convex market optimization solved via `CVXPY` + `CLARABEL` minimizing net utility import cost, P2P wheeling fees (`₹0.10/kWh`), and battery degradation (`₹0.50/kWh`).
- **Module 4 (`src/admm_optimizer.py`):** Standard Exchange Alternating Direction Method of Multipliers (ADMM) distributed optimization across $M = 6$ autonomous agents.
- **Module 5 (`src/evaluation.py` & `main.py`):** Quantitative performance comparison across Uncoordinated Baseline, Centralized Convex Optimization, Standard ADMM, and Adaptive Event-Triggered ADMM.
- **Module 6 (`src/adaptive_admm_optimizer.py`):** **Adaptive Event-Triggered ADMM** with doubly-adaptive summable triggering thresholds, reducing inter-agent message broadcasts by **60.17%** while matching the centralized optimal cost within **`0.002%` (`₹1.34`)**.
- **Module 7 (`src/grid_validator.py` & `app.py`):** **5-Bus 11 kV Radial Distribution Grid Feasibility Validator** (verifying nodal voltages within `[0.95, 1.05] p.u.` and feeder thermal loading `< 100%`) and **Interactive Streamlit Dashboard**.

---

## 2. How to Run
### A. Execute Full End-to-End Simulation
```powershell
.\.venv\Scripts\python.exe main.py
```
### B. Run Complete Unit Test Suite (31 Tests)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
### C. Launch Interactive Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## 3. Summary of Final Benchmark Results (24-Hour Horizon, Indian Rupees ₹ INR)

| Algorithm | Total Net Trading Cost (₹ INR) | Savings vs. Baseline (₹) | Savings (%) | Solve Time (s) | Iterations | Messages Exchanged | Comm. Savings vs. Std ADMM (%) | Grid-Safe (5-Bus 11 kV) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uncoordinated Baseline** | ₹83,264.10 | ₹0.00 | 0.00% | 0.0010 s | 1 | 0 | — | True |
| **Centralized Optimization (Clarabel)** | ₹67,595.21 | ₹15,668.88 | 18.82% | 0.2959 s | 1 | 12 | — | True |
| **Standard Exchange ADMM ($\rho=0.10$)** | ₹67,596.56 | ₹15,667.54 | 18.82% | 0.6347 s | 77 | 924 | 0.00% | True |
| **Adaptive Event-Triggered ADMM ($\rho=0.10$)** | **₹67,596.55** | **₹15,667.54** | **18.82%** | **0.5415 s** | **77** | **368** | **60.17%** | **True** |

### 5-Bus 11 kV Distribution Grid Validation Summary
- **Nodal Voltage Range:** `[0.99122 p.u., 1.00507 p.u.]` (strictly within IEEE / Indian Grid Code safe limits `[0.95, 1.05] p.u.`).
- **Peak Feeder Branch Loading:** `82.96%` (strictly below `100%` thermal rating).
- **Peak PCC Transformer Loading:** `36.57%` of `2000 kVA` rating.
- **Estimated 24h Distribution Ohmic Losses:** `58.75 kWh`.
