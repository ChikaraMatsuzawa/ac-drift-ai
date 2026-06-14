@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo Starting Monza Circuit Training (vJoy Control)
echo ==========================================

:: Configure PYTHONPATH to find ac_core package
set PYTHONPATH=packages/ac-core/src

:: Configure task and track
set AC_TRAIN_TASK=circuit
set AC_TRAIN_WAYPOINTS_FILE=monza_fast_lane.csv

:: Bypassing pit exit since car starts directly on track
set AC_ENV_AUTO_EXIT_PIT_ON_RESET=0

:: Control and Training Configuration
set AC_USE_VJOY=1
set AC_USE_KEYBOARD_RESET=1
set AC_VJOY_RESET_PRESS_MS=200
set AC_ENV_RESET_SETTLE_SEC=1.0
set AC_TRAIN_WALL_MARGIN=2.0
set AC_TRAIN_TIMESTEPS=300000
set AC_TRAIN_SAVE_EVERY_STEPS=10000
set AC_TRAIN_LEARNING_STARTS=3000
set AC_TRAIN_BATCH_SIZE=256

:: Resume Configuration
:: set AC_TRAIN_RESUME_MODEL=artifacts\models\sac\sac_ac_drift_ckpt_180000_steps.zip

python apps\ac-train\train_sac.py

echo.
echo Training finished or stopped.
pause
