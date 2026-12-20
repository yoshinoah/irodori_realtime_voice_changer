@echo off
cd /d "%~dp0"
py -3.12 --version >nul 2>nul
if not errorlevel 1 (
  py -3.12 scripts\setup.py --torch-index-url https://download.pytorch.org/whl/cu126
  goto done
)
py -3.11 --version >nul 2>nul
if not errorlevel 1 (
  py -3.11 scripts\setup.py --torch-index-url https://download.pytorch.org/whl/cu126
  goto done
)
echo Python 3.11-3.12 is required. Install it from python.org and run again.
:done
pause
