@echo off
REM Starts the live demo. Your browser opens http://localhost:8765 . Close this window to stop.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m solara run app.py
pause
