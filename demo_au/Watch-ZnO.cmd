@echo off
setlocal
title AutoZoneAxis - ZnO - English
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONPATH="
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "PYTHON=%~dp0..\..\.venv\Scripts\python.exe"
if not defined AUTOZONE_TWIN_ROOT if exist "%~dp0..\..\.runtime\beta-z\MLM3_Challenges\mlm3\zone_axis.py" set "AUTOZONE_TWIN_ROOT=%~dp0..\..\.runtime\beta-z"
if not exist "%PYTHON%" (
    echo The local Python environment is missing.
    pause
    exit /b 1
)
where.exe wt.exe >nul 2>nul
if errorlevel 1 (
    "%PYTHON%" -u "%~dp0launch.py" --specimen zno --beta-z 10 %*
    if errorlevel 1 pause
) else (
    wt.exe -w new new-tab --title "AutoZoneAxis - ZnO - English" --suppressApplicationTitle -d "%~dp0." "%PYTHON%" -u "%~dp0launch.py" --specimen zno --beta-z 10 %*
)
