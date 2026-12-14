#!/bin/bash
# Re-runs all 7,300 simulations (10-15 minutes) and redraws every chart.
cd "$(dirname "$0")"
source .venv/bin/activate
python experiments.py
python analysis.py
