@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo Starting Monza Circuit Evaluation (Deterministic mode)
echo ==========================================

:: Configure PYTHONPATH
set PYTHONPATH=packages/ac-core/src

:: Configure task and track
set AC_TRAIN_TASK=circuit
set AC_TRAIN_WAYPOINTS_FILE=monza_fast_lane.csv
set AC_TRAIN_WALL_MARGIN=2.0

:: Define model path (defaults to latest)
set AC_EVAL_MODEL=artifacts\models\sac\sac_ac_drift_latest.zip

python apps\ac-train\eval_sac.py

echo.
echo Evaluation finished.
pause
