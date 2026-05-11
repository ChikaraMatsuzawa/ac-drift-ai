@echo off
setlocal
cd /d "%~dp0\.."

echo =========================================
echo Starting Assetto Corsa AI Learning Suite
echo =========================================

:: Start the logger in a separate window
echo Starting AC Telemetry Logger...
start "AC Telemetry Logger" cmd /c "cd apps\ac-logger && python logger.py && pause"

:: Wait a brief moment to ensure logger starts
timeout /t 2 /nobreak >nul

:: Start the training script in the current window
echo Starting SAC Training...
python apps\ac-train\train_sac.py

echo.
echo Training finished or stopped via Ctrl+C.
echo You can now close the AC Logger window manually.
pause
