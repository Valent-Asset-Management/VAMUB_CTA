# Daily run: refresh Bloomberg data, rebuild the HTML report.
# Requires the Bloomberg terminal to be running/logged in for the data refresh;
# if the refresh fails, the report is still rebuilt from cached data and the log
# shows REFRESH FAILED.

$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root "vamub_cta_venv\Scripts\python.exe"
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ("daily_" + (Get-Date -Format "yyyy-MM-dd") + ".log")

Set-Location $Root
"=== $(Get-Date -Format s) daily run start ===" | Tee-Object $Log -Append

& $Py scripts\pull_bbg.py --refresh 2>&1 | Tee-Object $Log -Append
$RefreshOk = ($LASTEXITCODE -eq 0)
if (-not $RefreshOk) {
    "REFRESH FAILED (exit $LASTEXITCODE) - building report from cached data" | Tee-Object $Log -Append
}

& $Py scripts\daily_report.py 2>&1 | Tee-Object $Log -Append
if ($LASTEXITCODE -ne 0) {
    "REPORT FAILED (exit $LASTEXITCODE)" | Tee-Object $Log -Append
    exit 1
}
"=== $(Get-Date -Format s) daily run done ===" | Tee-Object $Log -Append
if (-not $RefreshOk) { exit 2 }
