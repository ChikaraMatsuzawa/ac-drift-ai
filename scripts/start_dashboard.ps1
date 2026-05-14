# Start the AC Telemetry Dashboard
$TELEMETRY_PATH = $args[0]
$PORT = 3005

Write-Host "Starting AC Telemetry Dashboard..." -ForegroundColor Cyan

if ($TELEMETRY_PATH) {
    Write-Host "Monitoring specific file: $TELEMETRY_PATH" -ForegroundColor Yellow
    Start-Process node -ArgumentList "apps/ac-dashboard/server.js `"$TELEMETRY_PATH`"" -NoNewWindow
} else {
    Write-Host "Auto-detecting latest log file..." -ForegroundColor Yellow
    Start-Process node -ArgumentList "apps/ac-dashboard/server.js" -NoNewWindow
}

Write-Host "Waiting for server to start..."
Start-Sleep -Seconds 2

Write-Host "Opening dashboard at http://localhost:$PORT" -ForegroundColor Green
Start-Process "http://localhost:$PORT"
