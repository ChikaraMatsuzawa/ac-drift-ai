from pathlib import Path
import os
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_PACKAGE_ROOT = REPO_ROOT / "packages" / "ac-core" / "src"
if str(SHARED_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(SHARED_PACKAGE_ROOT))

from ac_core.adapters.vjoy_controller import create_vjoy_controller
from ac_core.envs.ac_env import AssettoCorsaDriftEnv
from ac_core.envs.wrappers.drift_circle import DriftCircleWrapper
from ac_core.envs.wrappers.circle import GripCircleWrapper


def main() -> None:
    print("Starting Wrapper Smoke Test...")
    use_vjoy = os.getenv("AC_USE_VJOY", "0") == "1"
    vjoy = create_vjoy_controller(fallback_noop=True) if use_vjoy else None

    # Base Env
    base_env = AssettoCorsaDriftEnv(control_hz=10.0, vjoy=vjoy)

    # 1. Test DriftCircleWrapper
    print("\n--- Testing DriftCircleWrapper ---")
    env = DriftCircleWrapper(base_env, randomize=False)
    try:
        obs, info = env.reset()
        print(f"DriftCircleWrapper reset obs shape={obs.shape}")
        print(f"Initial tracking info: {info.get('tracking')}")

        for step in range(5):
            action = np.array([0.0, 0.2, 0.0], dtype=np.float32)  # steer=0, throttle=0.2, brake=0
            obs, reward, terminated, truncated, info = env.step(action)
            print(
                f"step={step} speed={obs[0]:.2f} reward={reward:.3f} "
                f"terminated={terminated} tracking={info.get('tracking')} "
                f"drift_angle_reward={info.get('drift_angle_reward'):.3f}"
            )
            time.sleep(0.01)
    finally:
        env.close()

    # 2. Test GripCircleWrapper
    print("\n--- Testing GripCircleWrapper ---")
    base_env = AssettoCorsaDriftEnv(control_hz=10.0, vjoy=vjoy)
    env = GripCircleWrapper(base_env, randomize=False)
    try:
        obs, info = env.reset()
        print(f"GripCircleWrapper reset obs shape={obs.shape}")

        for step in range(5):
            action = np.array([0.0, 0.2, 0.0], dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            print(
                f"step={step} speed={obs[0]:.2f} reward={reward:.3f} "
                f"terminated={terminated} tracking={info.get('tracking')} "
                f"speed_reward={info.get('speed_reward'):.3f}"
            )
            time.sleep(0.01)
    finally:
        env.close()

    print("\nWrapper Smoke Test Completed Successfully!")


if __name__ == "__main__":
    main()
