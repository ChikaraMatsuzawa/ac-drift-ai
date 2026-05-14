$ErrorActionPreference = "Stop"

# Go to repository root
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -Path "$RepoRoot\.."

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "Starting Assetto Corsa AI Learning Suite" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# The training script manages the telemetry logger automatically.
# Set AC_TRAIN_AUTO_LOGGER=0 to disable if you prefer to run the logger manually.
Write-Host "Starting SAC Training (auto-logger enabled)..." -ForegroundColor Green
python apps\ac-train\train_sac.py

Write-Host ""
Write-Host "Training finished or stopped via Ctrl+C." -ForegroundColor Yellow
