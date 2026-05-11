$ErrorActionPreference = "Stop"

# Go to repository root
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -Path "$RepoRoot\.."

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "Starting Assetto Corsa AI Learning Suite" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# Start logger in a new PowerShell window
Write-Host "Starting AC Telemetry Logger in a new window..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd apps\ac-logger; python logger.py"

# Wait a brief moment to ensure logger starts
Start-Sleep -Seconds 2

# Start training in the current window
Write-Host "Starting SAC Training..."
python apps\ac-train\train_sac.py

Write-Host "`nTraining finished or stopped via Ctrl+C." -ForegroundColor Yellow
Write-Host "You can now close the AC Logger window manually." -ForegroundColor Yellow
