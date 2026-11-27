@echo off
setlocal
cd /d "%~dp0"
title SmartCell Unified Application
echo ================================================
echo SMARTCELL - Unified Blood Cell Screening Research
echo ================================================
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 or 3.12 and add it to PATH.
  pause
  exit /b 1
)
python -m pip install -r requirements-integration.txt
if errorlevel 1 (
  echo Dependency installation failed. Check your internet connection and Python environment.
  pause
  exit /b 1
)
start "" http://127.0.0.1:5000
python integration_app.py
pause
