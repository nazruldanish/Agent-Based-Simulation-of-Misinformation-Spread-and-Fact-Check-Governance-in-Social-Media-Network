#!/bin/bash
# Starts the live demo at http://localhost:8765 . Press Ctrl+C to stop.
cd "$(dirname "$0")"
source .venv/bin/activate
python -m solara run app.py
