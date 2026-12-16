@echo off
setlocal
title AutoZoneAxis - Au - English
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONPATH="
set "OPENBLAS_NUM_THREADS=1"
set "PYTHON=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo The local Python environment is missing.
    pause
    exit /b 1
)
where.exe wt.exe >nul 2>nul
if errorlevel 1 (
    "%PYTHON%" -u "%~dp0launch.py" %*
    if errorlevel 1 pause
) else (
    wt.exe -w new new-tab --title "AutoZoneAxis - Au - English" --suppressApplicationTitle -d "%~dp0." "%PYTHON%" -u "%~dp0launch.py" %*
)
