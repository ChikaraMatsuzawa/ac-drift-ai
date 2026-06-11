# ac-drift-ai-stack

Assetto Corsa autonomous driving AI — telemetry stack and SAC reinforcement learning monorepo.

## Repository layout

```
apps/
  ac-sender/    Shared memory → UDP JSON telemetry sender
  ac-control/   AC control smoke tests (vJoy / env reset)
  ac-train/     SAC training and evaluation entrypoints
  ac-logger/    Shared memory → local JSONL telemetry logger
  ac-dashboard/ Real-time telemetry web dashboard (Node.js)
packages/
  ac-core/      Shared library: reader, payload, timing, env, adapters, wrappers
docs/           Notes and operating procedures
scripts/        Utility scripts for development and training
```

## Quick start

### Prerequisites

- Windows Python (not WSL — required for AC shared memory access)
- Assetto Corsa running on the same host
- vJoy configured and verified (see `docs/vjoy-verification.md`)

### 1. Install dependencies

```bash
pip install stable-baselines3 gymnasium numpy
```

For the telemetry dashboard:

```bash
# Node.js is required
node apps/ac-dashboard/server.js
```

### 2. Run training

```powershell
# From repo root — straight-line cruising task (40 km/h target)
$env:AC_TRAIN_TASK = "straight"
.\scripts\start_learning.ps1

# Or via batch file
.\scripts\start_learning.bat
```

### 3. Run evaluation

```powershell
$env:AC_TRAIN_TASK = "straight"
python apps\ac-train\eval_sac.py
```

### 4. Launch the telemetry dashboard

```powershell
.\scripts\start_dashboard.ps1
# Opens http://localhost:3005 in your browser
```

### 5. View TensorBoard

```powershell
.\scripts\launch_tensorboard.ps1
# Opens http://localhost:6006
```

### 6. Plot learning curve

```bash
python scripts/plot_learning_curve.py
# Saves learning_curve.png to repo root
```

## Task selection (`AC_TRAIN_TASK`)

| Value | Description | Action Space | Wrapper Stack |
|-------|-------------|--------------|---------------|
| `straight` | Constant-speed straight-line driving | 1-D (throttle only) | `ThrottleOnly` → `StraightLine` → `NormalizeObs` |
| `circle` | Grip-based circular driving with curriculum | 2-D (steer + pedal) | `OnePedal` → `GripCircle` → `NormalizeObs` |
| `drift` | Drift-based circular driving with curriculum | 2-D (steer + pedal) | `OnePedal` → `DriftCircle` → `NormalizeObs` |
| `circuit` | Circuit lap-based driving | 3-D (steer, gas, brake) | `CircuitLap` → `NormalizeObs` |

> **Circle task tip:** The 2-D action space and curriculum learning require more training time.
> Start with `AC_TRAIN_TIMESTEPS=500000` or more and monitor curriculum level-ups in the console output.

> **Drift task tip:** Use `AC_TRAIN_RESUME_MODEL` to transfer-learn from a trained grip circle model.
> This dramatically speeds up convergence since the agent already knows basic steering and throttle control.

## Environment wrappers (`packages/ac-core/src/ac_core/envs/wrappers/`)

| Wrapper | Purpose |
|---------|---------|
| `ThrottleOnlyWrapper` | Reduces action space to 1-D throttle |
| `OnePedalWrapper` | Merges gas/brake into a single signed axis |
| `StraightLineWrapper` | Gaussian speed reward + yaw penalty + termination logic |
| `BaseTrackingWrapper` | Base class for path-tracking tasks, computes CTE, heading error, and previews |
| `GripCircleWrapper` | Circular driving reward with curriculum learning |
| `DriftCircleWrapper` | Drift-based circular driving with slip angle & countersteer rewards |
| `CircuitLapWrapper` | Circuit lap-based driving reward with progress tracking and safety termination |
| `NormalizeObservationWrapper` | Fixed-range per-feature scaling to prevent NN input explosion |

## Key environment variables

See `apps/ac-train/README.md` for the full list. The most commonly used:

```powershell
$env:AC_TRAIN_TASK             = "straight"   # or "circle"
$env:AC_TRAIN_TIMESTEPS        = "300000"
$env:AC_TRAIN_TARGET_SPEED_KMH = "40.0"
$env:AC_TRAIN_AUTO_LOGGER      = "1"          # auto-start telemetry logger
$env:AC_TRAIN_RESUME_MODEL     = ""           # path to .zip to resume from
$env:AC_USE_VJOY               = "1"
```

## Notes

- `ac_core` is imported from `packages/ac-core/src/ac_core` — no install needed, path is added at runtime.
- `artifacts/` (models, logs, telemetry) is git-ignored.
- `brain/` and `.agents/` (AI conversation artifacts) are git-ignored.

## Documents

- vJoy setup and verification: `docs/vjoy-verification.md`
- Training entrypoint reference: `apps/ac-train/README.md`
- Migration notes: `docs/migration.md`
