"""
Batch experiments (Monte Carlo parameter sweeps) for the misinformation model.
Every condition is run RUNS times with different, recorded random seeds.

Usage:  python experiments.py            -> runs every experiment, writes CSV files to data/
        python experiments.py A B        -> runs only experiments A and B
"""
import itertools
import os
import sys
import time
from multiprocessing import Pool

import pandas as pd

from model import run_once

RUNS = 50                     # minimum required by the specification
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

EXPERIMENTS = {
    # A: tipping point - bot share x gullibility, no governance
    "A": dict(grid={"bot_share": [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20],
                    "gullibility": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]},
              fixed={"policy": "G0"}),
    # B: correction race - fact-check delay x label effect (policy G1)
    "B": dict(grid={"fc_delay": [1, 3, 6, 12, 24, 48],
                    "label_effect": [0.0, 0.25, 0.5, 0.75, 1.0]},
              fixed={"policy": "G1"}),
    # C: network structure x forwarding limit (policy G3) ...
    "C": dict(grid={"cross_links": [0.02, 0.1, 0.3, 0.5],
                    "forward_limit": [1, 2, 5, 20]},
              fixed={"policy": "G3"}),
    # ... plus the no-limit baseline for each network structure
    "C0": dict(grid={"cross_links": [0.02, 0.1, 0.3, 0.5]}, fixed={"policy": "G0"}),
    # D: bot removal speed x bot share (policy G2)
    "D": dict(grid={"bot_detect": [0.02, 0.05, 0.1, 0.3, 1.0],
                    "bot_share": [0.02, 0.05, 0.10, 0.20]},
              fixed={"policy": "G2"}),
    # E: policy comparison (100 runs each, with time series)
    "E": dict(grid={"policy": ["G0", "G1", "G2", "G3", "G4", "G12"]}, fixed={},
              runs=100, series=True),
    # F: echo chambers and corrections - network structure x (G0 vs G1)
    "F": dict(grid={"cross_links": [0.02, 0.1, 0.3, 0.5], "policy": ["G0", "G1"]},
              fixed={}),
    # G: does fact-checking plus prebunking (G14) beat each policy alone?
    "G": dict(grid={"policy": ["G0", "G1", "G4", "G14"]}, fixed={}, runs=100),
    # H: sensitivity to the novelty time constant tau (hours), without and with G1
    "H": dict(grid={"tau": [12, 24, 48], "policy": ["G0", "G1"]}, fixed={}),
}


def _job(args):
    exp, cond_id, run, params, series = args
    seed = 100_000 * (ord(exp[0]) - 64) + 1_000 * cond_id + run
    m = run_once(rng=seed, **params)
    row = {"experiment": exp, "condition": cond_id, "run": run, "seed": seed, **params,
           **m.results()}
    ts = None
    if series:
        df = m.datacollector.get_model_vars_dataframe()
        ts = [{"experiment": exp, "condition": cond_id, "run": run, "tick": t, **params,
               "misinformed": r.misinformed / m.n_users, "fake_reach": r.fake_reach,
               "true_reach": r.true_reach, "sceptics": r.sceptics / m.n_users}
              for t, r in df.iterrows()]
    return row, ts


def run_experiment(name):
    spec = EXPERIMENTS[name]
    keys = list(spec["grid"])
    combos = list(itertools.product(*spec["grid"].values()))
    runs = spec.get("runs", RUNS)
    jobs = []
    for cond_id, values in enumerate(combos):
        params = {**spec["fixed"], **dict(zip(keys, values))}
        for r in range(runs):
            jobs.append((name, cond_id, r, params, spec.get("series", False)))
    t0 = time.time()
    rows, series = [], []
    with Pool(os.cpu_count()) as pool:
        for row, ts in pool.imap_unordered(_job, jobs, chunksize=8):
            rows.append(row)
            if ts:
                series.extend(ts)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).sort_values(["condition", "run"]).to_csv(
        os.path.join(OUT, f"exp_{name}.csv"), index=False)
    if series:
        pd.DataFrame(series).to_csv(os.path.join(OUT, f"exp_{name}_timeseries.csv"),
                                    index=False)
    print(f"Experiment {name}: {len(combos)} conditions x {runs} runs = {len(jobs)} runs "
          f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    for name in (sys.argv[1:] or EXPERIMENTS):
        run_experiment(name)
