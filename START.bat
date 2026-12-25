@echo off
cd /d "%~dp0"
set PYTHONPATH=src;third_party\Irodori-TTS
if exist .venv-gui\Scripts\python.exe (
  .venv-gui\Scripts\python.exe -m irodori_opt.gui_app
) else (
  echo Run SETUP.bat first.
)
pause
