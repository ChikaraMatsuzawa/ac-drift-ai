from pathlib import Path
import os
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_PACKAGE_ROOT = REPO_ROOT / "packages" / "ac-core" / "src"
if str(SHARED_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(SHARED_PACKAGE_ROOT))

from ac_core.adapters.vjoy_controller import (
    VJoyUnavailableError,
    create_vjoy_controller,
    load_vjoy_config_from_env,
)


def main() -> None:
    pulses = int(os.getenv("AC_RESET_PULSES", "1"))
    interval_sec = float(os.getenv("AC_RESET_INTERVAL_SEC", "1.0"))

    config = load_vjoy_config_from_env()
    print(
        "vJoy reset smoke config: "
        f"device={config.device_id}, button={config.reset_button_id}, "
        f"secondary_button={config.reset_button_secondary_id}, "
        f"press_ms={config.reset_press_ms}, cooldown_ms={config.reset_cooldown_ms}, "
        f"pulses={pulses}, interval_sec={interval_sec}"
    )

    try:
        controller = create_vjoy_controller(config=config, fallback_noop=False)
    except (VJoyUnavailableError, ValueError) as exc:
        print(f"Failed to initialize vJoy controller: {exc}")
        raise SystemExit(1)

    for index in range(pulses):
        controller.trigger_reset()
        print(f"reset pulse {index + 1}/{pulses}")
        if index + 1 < pulses:
            time.sleep(interval_sec)

    # Allow time for vJoy driver to process the last button release packet before exiting
    time.sleep(0.5)
    print("reset smoke test completed")


if __name__ == "__main__":
    main()
