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


def main() -> None:
    use_vjoy = os.getenv("AC_USE_VJOY", "0") == "1"
    vjoy = create_vjoy_controller(fallback_noop=True) if use_vjoy else None
    env = AssettoCorsaDriftEnv(control_hz=10.0, vjoy=vjoy)
    try:
        obs, info = env.reset()
        print(f"reset obs shape={obs.shape}, packetId={info.get('payload', {}).get('packetId')}")

        for step in range(100):
            action = np.array(
                [
                    np.random.uniform(-1.0, 1.0),
                    np.random.uniform(0.0, 1.0),
                    np.random.uniform(0.0, 0.5),
                ],
                dtype=np.float32,
            )
            obs, reward, terminated, truncated, info = env.step(action)
            if step % 10 == 0:
                print(
                    f"step={step} speed={obs[0]:.2f} reward={reward:.3f} "
                    f"terminated={terminated} truncated={truncated}"
                )
            if terminated or truncated:
                obs, info = env.reset()
            time.sleep(0.01)
    finally:
        env.close()


if __name__ == "__main__":
    main()
