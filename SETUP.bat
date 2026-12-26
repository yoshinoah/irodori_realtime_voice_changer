@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not "%~1"=="" goto run_direct

echo ============================================================
echo  Irodori Realtime Voice Changer セットアップ
echo ============================================================
echo  導入する構成を選んでください:
echo    [1] フル構成        (NVIDIA GPU + CPU + VOICEVOX / Python 3.12 + Git必須)
echo    [2] CPU軽量構成     (Irodori CPU + VOICEVOX / PyTorch・Git不要・VRAM 0)
echo    [3] VOICEVOX専用    (超軽量・約30秒 / PyTorch・Git不要)
echo.
set "CHOICE="
set /p "CHOICE=番号を入力 [1-3] (そのままEnterで 1): "
if "%CHOICE%"=="" set "CHOICE=1"
if "%CHOICE%"=="2" goto run_cpu
if "%CHOICE%"=="3" goto run_vv
goto run_full

:run_direct
py -3.12 --version >nul 2>nul
if not errorlevel 1 (
  py -3.12 scripts\setup.py --torch-index-url https://download.pytorch.org/whl/cu126 %*
  goto done
)
python --version >nul 2>nul
if not errorlevel 1 (
  python scripts\setup.py --torch-index-url https://download.pytorch.org/whl/cu126 %*
  goto done
)
goto no_py

:run_full
py -3.12 --version >nul 2>nul
if not errorlevel 1 (
  py -3.12 scripts\setup.py --torch-index-url https://download.pytorch.org/whl/cu126
  goto done
)
python --version >nul 2>nul
if not errorlevel 1 (
  python scripts\setup.py --torch-index-url https://download.pytorch.org/whl/cu126
  goto done
)
goto no_py

:run_cpu
py -3.12 --version >nul 2>nul
if not errorlevel 1 (
  py -3.12 scripts\setup.py --cpu-only
  goto done
)
py -3 --version >nul 2>nul
if not errorlevel 1 (
  py -3 scripts\setup.py --cpu-only
  goto done
)
python --version >nul 2>nul
if not errorlevel 1 (
  python scripts\setup.py --cpu-only
  goto done
)
goto no_py

:run_vv
py -3.12 --version >nul 2>nul
if not errorlevel 1 (
  py -3.12 scripts\setup.py --voicevox-only
  goto done
)
py -3 --version >nul 2>nul
if not errorlevel 1 (
  py -3 scripts\setup.py --voicevox-only
  goto done
)
python --version >nul 2>nul
if not errorlevel 1 (
  python scripts\setup.py --voicevox-only
  goto done
)
goto no_py

:no_py
echo Python 3.12 が見つかりません。https://www.python.org/ からインストールして再実行してください。
:done
pause
