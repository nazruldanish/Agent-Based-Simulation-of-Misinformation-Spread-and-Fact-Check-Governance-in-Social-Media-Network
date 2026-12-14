@echo off
REM Re-runs all 7,300 simulations (10-15 minutes) and redraws every chart.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python experiments.py
python analysis.py
pause
