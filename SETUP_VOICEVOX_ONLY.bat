@echo off
cd /d "%~dp0"
py -3.12 --version >nul 2>nul
if not errorlevel 1 (
  py -3.12 scripts\setup.py --voicevox-only %*
  goto done
)
py -3 --version >nul 2>nul
if not errorlevel 1 (
  py -3 scripts\setup.py --voicevox-only %*
  goto done
)
python --version >nul 2>nul
if not errorlevel 1 (
  python scripts\setup.py --voicevox-only %*
  goto done
)
echo Python 3.10+ is required. Install Python 3.12 from python.org and run again.
:done
pause
