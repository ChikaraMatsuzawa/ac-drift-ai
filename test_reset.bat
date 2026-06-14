@echo off
setlocal
cd /d "%~dp0"

echo ========================================================
echo Running Reset Button Test (vJoy Button 8 and 7)
echo Pressing buttons with 250ms hold time.
echo ========================================================

set PYTHONPATH=packages/ac-core/src
set AC_RESET_PULSES=1
set AC_VJOY_RESET_PRESS_MS=250
set AC_USE_VJOY=1
set AC_USE_KEYBOARD_RESET=1

python apps\ac-control\reset_smoke.py
pause
