# ac-drift-ai-stack

Assetto Corsa drift automation and telemetry stack monorepo.

## Repository layout

- `apps/ac-sender`: Shared memory -> UDP JSON telemetry sender
- `apps/ac-control`: AC control test scripts (vJoy / env reset smoke)
- `apps/ac-train`: SAC training entrypoint and training docs
- `apps/ac-logger`: Shared memory -> local JSONL logger
- `packages/ac-core`: Shared modules (reader, payload, timing, env, adapters)
- `docs`: Notes and operating procedures
- `scripts`: Utility scripts for development and release

## Quick start

### 1. Sender

```bash
cd apps/ac-sender
python sender.py
```

### 2. Logger

```bash
cd apps/ac-logger
python logger.py
```

### 3. Env smoke test

```bash
cd apps/ac-control
python env_smoke.py
```

vJoy output (optional):

```bash
pip install pyvjoy
AC_USE_VJOY=1 python env_smoke.py
```

### 4. Reset smoke test

```bash
cd apps/ac-control
python reset_smoke.py
```

### 5. SAC training

```bash
cd apps/ac-train
python train_sac.py
```

## Notes

- Windows Python is required to access Assetto Corsa named shared memory.
- Running from WSL/Linux cannot read AC shared memory directly.
- `ac_core` is sourced from `packages/ac-core/src/ac_core`.

## Documents

- vJoy verification: `docs/vjoy-verification.md`
- Training entrypoint notes: `apps/ac-train/README.md`
