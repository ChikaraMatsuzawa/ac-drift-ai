# ac-train

SAC reinforcement learning entrypoint for the Assetto Corsa autonomous driving stack.

## Purpose

- Run end-to-end RL training with `AssettoCorsaDriftEnv`
- Save periodic checkpoints and final/latest models to `artifacts/models/sac/`
- Write TensorBoard logs and monitor CSV to `artifacts/logs/sac/`
- Optionally auto-start / auto-stop the telemetry logger

## Prerequisites

- Windows Python (not WSL Python)
- Assetto Corsa running on the same host
- vJoy configured and verified (if using real control output)

## Install dependencies

```bash
pip install stable-baselines3 gymnasium numpy
```

## Usage

```bash
# From repo root:
python apps\ac-train\train_sac.py
```

Or use the convenience scripts:

```powershell
.\scripts\start_learning.ps1   # PowerShell
.\scripts\start_learning.bat   # Command Prompt
```

## Evaluation

```bash
python apps\ac-train\eval_sac.py
```

Loads `artifacts/models/sac/sac_ac_drift_latest.zip` and runs the policy in a
live loop. Press Ctrl-C to stop.

## Environment variables

### Training control

| Variable | Default | Description |
|----------|---------|-------------|
| `AC_TRAIN_TASK` | `circle` | Task to train: `straight` or `circle` |
| `AC_TRAIN_TIMESTEPS` | `300000` | Total training timesteps |
| `AC_TRAIN_SAVE_EVERY_STEPS` | `10000` | Checkpoint interval |
| `AC_TRAIN_LEARNING_STARTS` | `3000` | Steps before gradient updates begin |
| `AC_TRAIN_BATCH_SIZE` | `256` | SAC minibatch size |
| `AC_TRAIN_SEED` | `42` | Random seed |
| `AC_TRAIN_DEVICE` | `auto` | PyTorch device (`auto`, `cpu`, `cuda`) |
| `AC_TRAIN_CONTROL_HZ` | `10.0` | Control loop frequency (Hz) |
| `AC_TRAIN_TARGET_SPEED_KMH` | `40.0` | Target cruising / circuit speed |
| `AC_TRAIN_TARGET_RADIUS_M` | `20.0` | Target circular path radius (circle task only) |
| `AC_TRAIN_AUTO_LOGGER` | `1` | Auto-start/stop telemetry logger |
| `AC_TRAIN_RESUME_MODEL` | `` | Path to `.zip` model to resume from (circle task) |
| `AC_TRAIN_MODEL_DIR` | `artifacts/models/sac` | Model save directory |
| `AC_TRAIN_LOG_DIR` | `artifacts/logs/sac` | TensorBoard / monitor log directory |
| `AC_USE_VJOY` | `1` | Use vJoy for real control output |

### Environment parameters

| Variable | Default | Description |
|----------|---------|-------------|
| `AC_ENV_MIN_EPISODE_STEPS` | `300` | Grace period before stall termination |
| `AC_ENV_DONE_HOLD_STEPS` | `5` | Consecutive low-motion steps to trigger stall |
| `AC_ENV_RESET_SETTLE_SEC` | `0.2` | Pause after reset before reading state |
| `AC_ENV_AUTO_EXIT_PIT_ON_RESET` | `1` | Automatically drive out of pit on reset |
| `AC_ENV_PIT_EXIT_TIMEOUT_SEC` | `20.0` | Max time allowed for pit exit |
| `AC_ENV_PIT_EXIT_THROTTLE` | `0.35` | Throttle used during pit exit |
| `AC_ENV_PIT_EXIT_STEERING` | `0.0` | Steering used during pit exit |
| `AC_ENV_PIT_EXIT_BRAKE` | `0.0` | Brake used during pit exit |
| `AC_ENV_PIT_EXIT_MIN_SPEED_KMH` | `35.0` | Speed threshold to consider pit exit complete |
| `AC_ENV_SHIFT_UP_ON_RESET` | `1` | Press shift-up once after reset |
| `AC_ENV_SHIFT_UP_PRESS_SEC` | `0.08` | Duration of shift-up keypress |
| `AC_ENV_ACTION_MAX_DELTA_STEERING` | `0.12` | Max steering change per step |
| `AC_ENV_ACTION_MAX_DELTA_THROTTLE` | `1.0` | Max throttle change per step |
| `AC_ENV_ACTION_MAX_DELTA_BRAKE` | `1.0` | Max brake change per step |
| `AC_ENV_PENALTY_PITCH_WEIGHT` | `0.0` | Pitch penalty weight (0 = disabled) |
| `AC_ENV_PENALTY_ACC_G_WEIGHT` | `0.0` | Longitudinal/lateral G penalty weight |
| `AC_ENV_PENALTY_ACTION_DELTA_WEIGHT` | `0.5` | Quadratic action-smoothness penalty weight |
| `AC_ENV_UNSAFE_PITCH_ABS_THRESHOLD` | `0.6` | Pitch (rad) triggering unsafe termination |
| `AC_ENV_UNSAFE_ACC_G_ABS_THRESHOLD` | `2.8` | G-force triggering unsafe termination |
| `AC_ENV_UNSAFE_YAW_RATE_ABS_THRESHOLD` | `3.5` | Yaw rate (rad/s) triggering unsafe termination |
| `AC_ENV_UNSAFE_TERMINATION_PENALTY` | `0.8` | Reward penalty on unsafe termination |
| `AC_ENV_PENALTY_REV_MATCH_WEIGHT` | `0.05` | Rev-match abuse penalty weight |
| `AC_ENV_REV_MATCH_HOLD_STEPS` | `10` | Steps before rev-match penalty activates |
| `AC_ENV_REV_MATCH_CLUTCH_THRESHOLD` | `0.6` | Clutch level for rev-match detection |
| `AC_ENV_REV_MATCH_RPM_THRESHOLD` | `5000.0` | RPM threshold for rev-match detection |
| `AC_ENV_REV_MATCH_THROTTLE_THRESHOLD` | `0.2` | Throttle threshold for rev-match detection |
| `AC_ENV_REV_MATCH_EXEMPT_BEFORE_SHIFT_STEPS` | `3` | Pre-shift exemption steps |
| `AC_ENV_REV_MATCH_EXEMPT_AFTER_SHIFT_STEPS` | `5` | Post-shift exemption steps |

## Example — straight-line task (PowerShell)

```powershell
$env:AC_TRAIN_TASK             = "straight"
$env:AC_TRAIN_TIMESTEPS        = "300000"
$env:AC_TRAIN_TARGET_SPEED_KMH = "40.0"
$env:AC_TRAIN_AUTO_LOGGER      = "1"
python apps\ac-train\train_sac.py
```

## Example — circle task, resume from checkpoint (PowerShell)

```powershell
$env:AC_TRAIN_TASK             = "circle"
$env:AC_TRAIN_TIMESTEPS        = "200000"
$env:AC_TRAIN_TARGET_SPEED_KMH = "30.0"
$env:AC_TRAIN_RESUME_MODEL     = "artifacts\models\sac\sac_ac_drift_latest.zip"
python apps\ac-train\train_sac.py
```
