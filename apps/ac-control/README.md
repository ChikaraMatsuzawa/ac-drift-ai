# ac-control

Assetto Corsa control-side smoke scripts.

## Purpose

- Verify vJoy control output from Python
- Verify reset pulse behavior before RL training runs
- Verify AC key config mapping (steer/throttle/brake/shift)

## Scripts

- `env_smoke.py`: Runs Env with random actions and optional vJoy output
- `reset_smoke.py`: Sends reset button pulses for mapping validation
- `keyconfig_smoke.py`: Sends axis + shift up/down test input for AC mapping checks

## Usage

### env_smoke

```bash
cd apps/ac-control
AC_USE_VJOY=1 python env_smoke.py
```

### reset_smoke

```bash
cd apps/ac-control
python reset_smoke.py
```

### keyconfig_smoke

```bash
cd apps/ac-control
AC_USE_VJOY=1 python keyconfig_smoke.py
```

Optional shift button mapping:

- `AC_VJOY_SHIFT_UP_BUTTON`
- `AC_VJOY_SHIFT_DOWN_BUTTON`

## Notes

- Run with Windows Python, not WSL Python.
- Shared package is loaded from `packages/ac-core/src`.
