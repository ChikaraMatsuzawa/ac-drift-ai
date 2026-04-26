# vJoy Verification Guide

This document describes how to verify vJoy control output for the RL pipeline.

## Scope

- Verify that Python can connect to vJoy
- Verify axis and button output from env_smoke.py
- Verify Assetto Corsa receives the virtual controller input

## Prerequisites

- Windows host (not WSL)
- vJoy driver installed and enabled
- Python environment with pyvjoy installed
- Assetto Corsa installed

## 1. Install pyvjoy

```powershell
cd C:\Users\Chikara\Documents\dev\ac-drift-ai-stack
pip install pyvjoy
```

## 2. Verify vJoy device on Windows

1. Open Run dialog with Win+R.
2. Execute joy.cpl.
3. Confirm a vJoy device appears in the game controller list.
4. Open Properties and keep this window visible for axis/button checks.

## 3. Run env_smoke with vJoy enabled

```powershell
cd C:\Users\Chikara\Documents\dev\ac-drift-ai-stack\apps\ac-control
$env:AC_USE_VJOY = "1"
python env_smoke.py
```

Expected behavior:

- No startup error from pyvjoy/vJoy
- During loop execution, steering/throttle/brake bars move in vJoy Properties
- Reset button pulse is triggered when env reset occurs

## 4. Verify in Assetto Corsa

1. Start Assetto Corsa on the same Windows host.
2. In control settings, assign vJoy axes to steering/throttle/brake.
3. Run env_smoke.py again with AC_USE_VJOY=1.
4. Confirm the in-game wheel and pedals respond to random actions.

## 5. Quick troubleshooting

- Error: vJoy is Windows-only
  - Run from PowerShell/cmd on Windows, not from WSL Python.

- Error: pyvjoy is not installed
  - Install with pip install pyvjoy in the same interpreter you use to run scripts.

- Error: Failed to open vJoy device 1
  - Check vJoy installation, device count, and whether another app is locking the device.

- Axes do not move in joy.cpl
  - Confirm AC_USE_VJOY is set to 1 in current shell.
  - Ensure env_smoke.py is using the same repository path.

- AC receives no input
  - Rebind controls to vJoy in AC settings.
  - Disable conflicting physical controller bindings for the same axes.

## 6. Verify reset button pulse only

Use this when axis control works but reset does not trigger in AC.

```powershell
cd C:\Users\Chikara\Documents\dev\ac-drift-ai-stack\apps\ac-control
$env:AC_USE_VJOY = "1"
$env:AC_VJOY_RESET_BUTTON = "8"
$env:AC_VJOY_RESET_BUTTON_SECONDARY = "7"
$env:AC_VJOY_RESET_PRESS_MS = "120"
$env:AC_RESET_PULSES = "1"
$env:AC_RESET_INTERVAL_SEC = "1.0"
python reset_smoke.py
```

Expected behavior:

- Script prints each reset pulse index
- Each pulse sends button `8` then button `7`
- AC reacts if reset-related actions are mapped to those vJoy buttons

If AC does not react:

- Check AC control mapping for the reset action
- Increase `AC_VJOY_RESET_PRESS_MS` (for example 150-250)
- Ensure no other software overrides the same button mapping

## 7. Optional environment variables

- `AC_VJOY_DEVICE_ID` (default `1`)
- `AC_VJOY_RESET_BUTTON` (default `8`)
- `AC_VJOY_RESET_BUTTON_SECONDARY` (default `7`)
- `AC_VJOY_RESET_PRESS_MS` (default `80`)
- `AC_VJOY_RESET_COOLDOWN_MS` (default `300`)
- `AC_VJOY_AXIS_STEER` (default `50`)
- `AC_VJOY_AXIS_THROTTLE` (default `53`)
- `AC_VJOY_AXIS_BRAKE` (default `52`)
- `AC_VJOY_AXIS_HANDBRAKE` (optional, unset by default)
- `AC_VJOY_SHIFT_UP_BUTTON` (default `2`)
- `AC_VJOY_SHIFT_DOWN_BUTTON` (default `1`)

Axis environment variables should be set as decimal integers.

## 8. Reflect AC key config (steer/throttle/brake/shift)

Set the env vars to match the vJoy axis/button numbers assigned in Assetto Corsa.

```powershell
cd C:\Users\Chikara\Documents\dev\ac-drift-ai-stack\apps\ac-control
$env:AC_USE_VJOY = "1"
$env:AC_VJOY_AXIS_STEER = "50"
$env:AC_VJOY_AXIS_THROTTLE = "53"
$env:AC_VJOY_AXIS_BRAKE = "52"
$env:AC_VJOY_SHIFT_UP_BUTTON = "2"
$env:AC_VJOY_SHIFT_DOWN_BUTTON = "1"
$env:AC_KEYCONFIG_STEP_INTERVAL_SEC = "1.5"
$env:AC_KEYCONFIG_AXIS_RAMP_SEC = "2.0"
$env:AC_KEYCONFIG_AXIS_RAMP_STEPS = "40"
$env:AC_KEYCONFIG_STEER_ABS_MAX = "0.8"
$env:AC_KEYCONFIG_PEDAL_MAX = "1.0"
python keyconfig_smoke.py
```

Notes:

- Steering/throttle/brake are sent during axis check in `keyconfig_smoke.py`.
- Steering/throttle/brake are changed independently and continuously with ramp motion.
- Shift buttons are sent as one-shot pulses for `Action.shift_up` / `Action.shift_down`.
- `AC_KEYCONFIG_STEP_INTERVAL_SEC` controls wait time between each step.
- `AC_KEYCONFIG_AXIS_RAMP_SEC` controls ramp duration per one-way segment.
- `AC_KEYCONFIG_AXIS_RAMP_STEPS` controls smoothness (more steps = smoother).
- `AC_KEYCONFIG_STEER_ABS_MAX` controls steering ramp max absolute value.
- `AC_KEYCONFIG_PEDAL_MAX` controls throttle/brake ramp max value.

## 9. Exit and cleanup

```powershell
Remove-Item Env:AC_USE_VJOY -ErrorAction SilentlyContinue
Remove-Item Env:AC_VJOY_RESET_BUTTON -ErrorAction SilentlyContinue
Remove-Item Env:AC_VJOY_RESET_BUTTON_SECONDARY -ErrorAction SilentlyContinue
Remove-Item Env:AC_VJOY_RESET_PRESS_MS -ErrorAction SilentlyContinue
Remove-Item Env:AC_RESET_PULSES -ErrorAction SilentlyContinue
Remove-Item Env:AC_RESET_INTERVAL_SEC -ErrorAction SilentlyContinue
Remove-Item Env:AC_VJOY_AXIS_STEER -ErrorAction SilentlyContinue
Remove-Item Env:AC_VJOY_AXIS_THROTTLE -ErrorAction SilentlyContinue
Remove-Item Env:AC_VJOY_AXIS_BRAKE -ErrorAction SilentlyContinue
Remove-Item Env:AC_VJOY_AXIS_HANDBRAKE -ErrorAction SilentlyContinue
Remove-Item Env:AC_VJOY_SHIFT_UP_BUTTON -ErrorAction SilentlyContinue
Remove-Item Env:AC_VJOY_SHIFT_DOWN_BUTTON -ErrorAction SilentlyContinue
Remove-Item Env:AC_KEYCONFIG_STEP_INTERVAL_SEC -ErrorAction SilentlyContinue
Remove-Item Env:AC_KEYCONFIG_AXIS_RAMP_SEC -ErrorAction SilentlyContinue
Remove-Item Env:AC_KEYCONFIG_AXIS_RAMP_STEPS -ErrorAction SilentlyContinue
Remove-Item Env:AC_KEYCONFIG_STEER_ABS_MAX -ErrorAction SilentlyContinue
Remove-Item Env:AC_KEYCONFIG_PEDAL_MAX -ErrorAction SilentlyContinue
```
