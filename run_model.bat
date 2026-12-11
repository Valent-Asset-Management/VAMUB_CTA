@echo off
rem Runs the CTA commodity model: refreshes Bloomberg data, rebuilds the HTML
rem report and stores the run in data\metrics.db. Needs the Bloomberg terminal
rem running and logged in. If the refresh fails the report is built from cached
rem data (see logs\daily_<date>.log).
rem
rem   run_model.bat             full run, opens the report when done
rem   run_model.bat --no-open   do not open the report
rem   run_model.bat --cached    skip the Bloomberg refresh, use cached data

setlocal
cd /d "%~dp0"

set "PY=%~dp0vamub_cta_venv\Scripts\python.exe"
set "OPEN=1"
set "CACHED=0"
:args
if "%~1"=="" goto run
if /i "%~1"=="--no-open" set "OPEN=0"
if /i "%~1"=="--cached" set "CACHED=1"
shift
goto args

:run
if "%CACHED%"=="1" (
    "%PY%" scripts\daily_report.py
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\daily_run.ps1
)
if errorlevel 2 (
    echo.
    echo Bloomberg refresh FAILED - report built from cached data, see logs\.
    pause
) else if errorlevel 1 (
    echo.
    echo Model run FAILED - see logs\ for details.
    pause
    exit /b 1
)

echo.
echo Done. Report: %~dp0reports\daily\latest.html
if "%OPEN%"=="1" start "" "%~dp0reports\daily\latest.html"
endlocal
