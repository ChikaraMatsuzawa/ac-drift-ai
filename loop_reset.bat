@echo off
set PYTHONPATH=C:\Users\Chikara\Documents\dev\ac-drift-ai-stack\packages\ac-core\src
set AC_RESET_PULSES=10
set AC_RESET_INTERVAL_SEC=3.0
set AC_VJOY_RESET_PRESS_MS=200
set AC_USE_VJOY=1

echo ========================================================
echo Sending Reset Pulses (Button 8) every 3 seconds.
echo Please click "Back to Pit" in Assetto Corsa's control
echo settings to map it to the virtual button.
echo ========================================================

python apps\ac-control\reset_smoke.py
pause
