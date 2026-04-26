from pathlib import Path
import os
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_PACKAGE_ROOT = REPO_ROOT / "packages" / "ac-core" / "src"
if str(SHARED_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(SHARED_PACKAGE_ROOT))

from ac_core.adapters.vjoy_controller import (  # noqa: E402
    Action,
    VJoyUnavailableError,
    create_vjoy_controller,
    load_vjoy_config_from_env,
)


def _lerp(start: float, end: float, t: float) -> float:
    return start + (end - start) * t


def _run_axis_ramp(
    controller,
    axis_name: str,
    start: float,
    end: float,
    steps: int,
    duration_sec: float,
    pause_sec: float,
) -> None:
    if steps < 1:
        raise SystemExit("AC_KEYCONFIG_AXIS_RAMP_STEPS must be >= 1")
    if duration_sec < 0:
        raise SystemExit("AC_KEYCONFIG_AXIS_RAMP_SEC must be >= 0")

    sleep_sec = duration_sec / steps if steps > 0 else 0.0
    print(f"axis ramp ({axis_name}): {start:.2f} -> {end:.2f}")

    for index in range(steps + 1):
        ratio = index / steps
        value = _lerp(start, end, ratio)

        steering = value if axis_name == "steering" else 0.0
        throttle = value if axis_name == "throttle" else 0.0
        brake = value if axis_name == "brake" else 0.0
        controller.apply_action(Action(steering=steering, throttle=throttle, brake=brake))
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    if pause_sec > 0:
        time.sleep(pause_sec)


def main() -> None:
    config = load_vjoy_config_from_env()
    step_interval_sec = float(os.getenv("AC_KEYCONFIG_STEP_INTERVAL_SEC", "1.0"))
    axis_ramp_sec = float(os.getenv("AC_KEYCONFIG_AXIS_RAMP_SEC", "2.0"))
    axis_ramp_steps = int(os.getenv("AC_KEYCONFIG_AXIS_RAMP_STEPS", "40"))
    steer_abs_max = float(os.getenv("AC_KEYCONFIG_STEER_ABS_MAX", "0.8"))
    pedal_max = float(os.getenv("AC_KEYCONFIG_PEDAL_MAX", "1.0"))
    if step_interval_sec < 0:
        raise SystemExit("AC_KEYCONFIG_STEP_INTERVAL_SEC must be >= 0")
    if not 0.0 <= steer_abs_max <= 1.0:
        raise SystemExit("AC_KEYCONFIG_STEER_ABS_MAX must be in [0, 1]")
    if not 0.0 <= pedal_max <= 1.0:
        raise SystemExit("AC_KEYCONFIG_PEDAL_MAX must be in [0, 1]")

    print(
        "vJoy keyconfig smoke: "
        f"device={config.device_id}, "
        f"steer_axis={hex(config.steering_axis)}, throttle_axis={hex(config.throttle_axis)}, "
        f"brake_axis={hex(config.brake_axis)}, shift_up={config.shift_up_button_id}, "
        f"shift_down={config.shift_down_button_id}, interval_sec={step_interval_sec}, "
        f"axis_ramp_sec={axis_ramp_sec}, axis_ramp_steps={axis_ramp_steps}, "
        f"steer_abs_max={steer_abs_max}, pedal_max={pedal_max}"
    )

    try:
        controller = create_vjoy_controller(config=config, fallback_noop=False)
    except (VJoyUnavailableError, ValueError) as exc:
        print(f"Failed to initialize vJoy controller: {exc}")
        raise SystemExit(1)

    print("step 1/6: axis neutral")
    controller.apply_action(Action(steering=0.0, throttle=0.0, brake=0.0))
    time.sleep(step_interval_sec)

    print("step 2/6: steering ramp (independent)")
    _run_axis_ramp(controller, "steering", 0.0, steer_abs_max, axis_ramp_steps, axis_ramp_sec, 0.0)
    _run_axis_ramp(controller, "steering", steer_abs_max, -steer_abs_max, axis_ramp_steps * 2, axis_ramp_sec * 2, 0.0)
    _run_axis_ramp(controller, "steering", -steer_abs_max, 0.0, axis_ramp_steps, axis_ramp_sec, step_interval_sec)

    print("step 3/6: throttle ramp (independent)")
    _run_axis_ramp(controller, "throttle", 0.0, pedal_max, axis_ramp_steps, axis_ramp_sec, 0.0)
    _run_axis_ramp(controller, "throttle", pedal_max, 0.0, axis_ramp_steps, axis_ramp_sec, step_interval_sec)

    print("step 4/6: brake ramp (independent)")
    _run_axis_ramp(controller, "brake", 0.0, pedal_max, axis_ramp_steps, axis_ramp_sec, 0.0)
    _run_axis_ramp(controller, "brake", pedal_max, 0.0, axis_ramp_steps, axis_ramp_sec, step_interval_sec)

    press_sec = config.reset_press_ms / 1000.0

    if config.shift_up_button_id is not None:
        print("step 5/6: shift up pulse")
        controller.apply_action(Action(steering=0.0, throttle=0.0, brake=0.0, shift_up=True))
        time.sleep(press_sec)
        controller.apply_action(Action(steering=0.0, throttle=0.0, brake=0.0, shift_up=False))
        print("shift up pulse sent")
        time.sleep(step_interval_sec)
    else:
        print("shift up button is not configured (AC_VJOY_SHIFT_UP_BUTTON)")
        print("step 5/6: skipped")
        time.sleep(step_interval_sec)

    if config.shift_down_button_id is not None:
        print("step 6/6: shift down pulse")
        controller.apply_action(Action(steering=0.0, throttle=0.0, brake=0.0, shift_down=True))
        time.sleep(press_sec)
        controller.apply_action(Action(steering=0.0, throttle=0.0, brake=0.0, shift_down=False))
        print("shift down pulse sent")
    else:
        print("shift down button is not configured (AC_VJOY_SHIFT_DOWN_BUTTON)")
        print("step 6/6: skipped")

    print("keyconfig smoke test completed")


if __name__ == "__main__":
    main()
