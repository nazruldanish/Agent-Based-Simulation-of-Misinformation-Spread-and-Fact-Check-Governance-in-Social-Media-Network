#!/bin/bash
# One-time setup: creates a private Python environment (.venv), installs the libraries, runs the tests.
cd "$(dirname "$0")"
PY=python3
$PY -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)" || {
  echo "Python 3.12 or newer is needed. Install it from https://www.python.org/downloads/"; exit 1; }
[ -d .venv ] || $PY -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo; echo "===== Running verification tests ====="
python tests.py
