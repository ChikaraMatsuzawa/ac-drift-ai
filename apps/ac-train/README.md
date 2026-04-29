# ac-train

SAC training entrypoint for Assetto Corsa drift environment.

## Purpose

- Run end-to-end RL training with `AssettoCorsaDriftEnv`
- Save periodic checkpoints and final/latest models
- Keep training logs for later analysis

## Prerequisites

- Windows Python (not WSL Python)
- Assetto Corsa running on the same host
- vJoy configured and verified (if using real control output)

## Install dependencies

```bash
pip install stable-baselines3
```

## Usage

```bash
cd apps/ac-train
python train_sac.py
```

## Main environment variables

- `AC_TRAIN_TIMESTEPS` (default `10000`)
- `AC_TRAIN_SAVE_EVERY_STEPS` (default `5000`)
- `AC_TRAIN_CONTROL_HZ` (default `10.0`)
- `AC_ENV_MIN_EPISODE_STEPS` (default `30`)
- `AC_ENV_DONE_HOLD_STEPS` (default `5`)
- `AC_ENV_RESET_SETTLE_SEC` (default `0.2`)
- `AC_ENV_AUTO_EXIT_PIT_ON_RESET` (default `true`)
- `AC_ENV_PIT_EXIT_TIMEOUT_SEC` (default `20.0`)
- `AC_ENV_PIT_EXIT_THROTTLE` (default `0.35`)
- `AC_ENV_PIT_EXIT_STEERING` (default `0.0`)
- `AC_ENV_PIT_EXIT_BRAKE` (default `0.0`)
- `AC_ENV_PIT_EXIT_MIN_SPEED_KMH` (default `5.0`)
- `AC_ENV_SHIFT_UP_ON_RESET` (default `true`)
- `AC_ENV_SHIFT_UP_PRESS_SEC` (default `0.08`)
- `AC_ENV_ACTION_MAX_DELTA_STEERING` (default `0.12`)
- `AC_ENV_ACTION_MAX_DELTA_THROTTLE` (default `0.08`)
- `AC_ENV_ACTION_MAX_DELTA_BRAKE` (default `0.08`)
- `AC_ENV_PENALTY_PITCH_WEIGHT` (default `0.08`)
- `AC_ENV_PENALTY_ACC_G_WEIGHT` (default `0.06`)
- `AC_ENV_PENALTY_ACTION_DELTA_WEIGHT` (default `0.05`)
- `AC_ENV_UNSAFE_PITCH_ABS_THRESHOLD` (default `0.6`)
- `AC_ENV_UNSAFE_ACC_G_ABS_THRESHOLD` (default `2.8`)
- `AC_ENV_UNSAFE_YAW_RATE_ABS_THRESHOLD` (default `3.5`)
- `AC_ENV_UNSAFE_TERMINATION_PENALTY` (default `0.8`)
- `AC_ENV_PENALTY_REV_MATCH_WEIGHT` (default `0.05`)
- `AC_ENV_REV_MATCH_HOLD_STEPS` (default `10`)
- `AC_ENV_REV_MATCH_CLUTCH_THRESHOLD` (default `0.6`)
- `AC_ENV_REV_MATCH_RPM_THRESHOLD` (default `5000.0`)
- `AC_ENV_REV_MATCH_THROTTLE_THRESHOLD` (default `0.2`)
- `AC_ENV_REV_MATCH_EXEMPT_BEFORE_SHIFT_STEPS` (default `3`)
- `AC_ENV_REV_MATCH_EXEMPT_AFTER_SHIFT_STEPS` (default `5`)
- `AC_TRAIN_LEARNING_STARTS` (default `1000`)
- `AC_TRAIN_BATCH_SIZE` (default `256`)
- `AC_TRAIN_SEED` (default `42`)
- `AC_TRAIN_DEVICE` (default `auto`)
- `AC_TRAIN_MODEL_DIR` (default `artifacts/models/sac`)
- `AC_TRAIN_LOG_DIR` (default `artifacts/logs/sac`)
- `AC_USE_VJOY` (default `true`)

## Example (PowerShell)

```powershell
cd C:\Users\Chikara\Documents\dev\ac-drift-ai-stack\apps\ac-train
$env:AC_USE_VJOY = "1"
$env:AC_TRAIN_TIMESTEPS = "20000"
$env:AC_TRAIN_SAVE_EVERY_STEPS = "5000"
$env:AC_ENV_MIN_EPISODE_STEPS = "60"
$env:AC_ENV_DONE_HOLD_STEPS = "8"
$env:AC_ENV_AUTO_EXIT_PIT_ON_RESET = "1"
$env:AC_ENV_PIT_EXIT_TIMEOUT_SEC = "25"
$env:AC_ENV_PIT_EXIT_THROTTLE = "0.4"
$env:AC_ENV_SHIFT_UP_ON_RESET = "1"
$env:AC_ENV_SHIFT_UP_PRESS_SEC = "0.10"
$env:AC_ENV_ACTION_MAX_DELTA_STEERING = "0.10"
$env:AC_ENV_ACTION_MAX_DELTA_THROTTLE = "0.07"
$env:AC_ENV_ACTION_MAX_DELTA_BRAKE = "0.07"
$env:AC_ENV_UNSAFE_ACC_G_ABS_THRESHOLD = "2.5"
$env:AC_ENV_REV_MATCH_HOLD_STEPS = "8"
$env:AC_ENV_PENALTY_REV_MATCH_WEIGHT = "0.08"
$env:AC_ENV_REV_MATCH_EXEMPT_BEFORE_SHIFT_STEPS = "3"
$env:AC_ENV_REV_MATCH_EXEMPT_AFTER_SHIFT_STEPS = "6"
python train_sac.py
```
