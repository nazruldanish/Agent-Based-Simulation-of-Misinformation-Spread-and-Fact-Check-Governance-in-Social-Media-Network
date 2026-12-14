# Misinformation ABM – ISP623 Group Project

Agent-based simulation of misinformation spread and fact-check governance on a
social media network, built with Python Mesa 3.

## Easiest way to run (no typing)

You need **Python 3.12 or newer** (python.org; on Windows tick "Add python.exe to PATH").

| Step | Windows (double-click) | Mac / Linux (in Terminal) |
|---|---|---|
| 1. Setup + tests (first time only, needs internet) | `1_setup_and_test_WINDOWS.bat` | `./1_setup_and_test_MAC.sh` |
| 2. Live demo (opens http://localhost:8765) | `2_run_demo_WINDOWS.bat` | `./2_run_demo_MAC.sh` |
| 3. Re-run all experiments + charts (optional, ~15 min) | `3_run_experiments_WINDOWS.bat` | `./3_run_experiments_MAC.sh` |

Step 1 should end with **7/7 tests passed**. In the demo: change sliders, press **Reset**, then **Play** or **Step**.

## Live demo controls

* **Left sidebar ("[New run]" settings):** change them, then press **RESET**, then **Play**.
* **"Live interventions" bar (top):** acts on the running simulation immediately, with no reset:
  switch policy, change label effect / forwarding limit / bot detection,
  **Publish correction now**, **Remove all bots now**.
  Each intervention appears in the event log and as a dotted line on the reach chart.

## Manual install

```
pip install -r requirements.txt
```

## Files

| File | What it does |
|---|---|
| `model.py` | MisinfoModel: hourly schedule, governance policies G0-G4, live interventions, metrics |
| `agents.py` | `User`, `Bot`, `FactChecker` agents and their sense-think-act rules |
| `network.py` | Community-structured scale-free network (the environment) |
| `tests.py` | 7 verification tests – run `python tests.py` |
| `experiments.py` | Batch runner (Monte Carlo sweeps, ≥50 runs per condition) – writes `data/exp_*.csv` |
| `analysis.py` | Mean ± 95% CI, Wilson intervals, Kruskal-Wallis tests, all charts – writes `figures/` and `data/summary_*.csv` |
| `app.py` | Live demo in the browser – `solara run app.py`, then open http://localhost:8765 |
| `snapshot.py`, `diagrams.py` | Extra report figures |
| `data/` | Results of all 7,300 runs used in the report |
| `figures/` | All report figures |

## Policies

`G0` none · `G1` fact-check + label · `G2` bot removal · `G3` forwarding limit ·
`G4` prebunking · `G12` = G1 + G2

## Quick check in Python

```python
from model import run_once
m = run_once(policy="G1", fc_delay=3, rng=1)
print(m.results())
```

## Reproducing the report

```
python tests.py
python experiments.py      # about 13 minutes on 2 CPU cores
python analysis.py
```
Every run uses a fixed seed, so the numbers match the report exactly.
