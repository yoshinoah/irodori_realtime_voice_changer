@echo off
cd /d "%~dp0"
py -3.12 --version >nul 2>nul
if not errorlevel 1 (
  py -3.12 scripts\setup.py --interactive %*
  goto done
)
py -3 --version >nul 2>nul
if not errorlevel 1 (
  py -3 scripts\setup.py --interactive %*
  goto done
)
python --version >nul 2>nul
if not errorlevel 1 (
  python scripts\setup.py --interactive %*
  goto done
)
echo Python 3.12 (or 3.10+ for CPU/VOICEVOX mode) is required.
echo Install Python from https://www.python.org/ and run SETUP.bat again.
:done
pause
