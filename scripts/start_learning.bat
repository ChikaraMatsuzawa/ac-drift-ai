@echo off
setlocal
cd /d "%~dp0\.."

echo =========================================
echo Starting Assetto Corsa AI Learning Suite
echo =========================================

:: Start the training script (it will automatically start/stop the logger)
echo Starting SAC Training (with auto-logger)...
python apps\ac-train\train_sac.py

echo.
echo Training finished or stopped.
pause
