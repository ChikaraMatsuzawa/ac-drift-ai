$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot\..

Write-Host "Starting TensorBoard..." -ForegroundColor Green
Write-Host "URL: http://localhost:6006/" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop." -ForegroundColor Yellow

python -c "import sys; from tensorboard.main import run_main; sys.argv[0] = 'tensorboard'; sys.exit(run_main())" --logdir artifacts/logs/sac --bind_all
