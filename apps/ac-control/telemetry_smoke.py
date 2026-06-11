from pathlib import Path
import os
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_PACKAGE_ROOT = REPO_ROOT / "packages" / "ac-core" / "src"
if str(SHARED_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(SHARED_PACKAGE_ROOT))

from ac_core.envs.ac_env import AssettoCorsaDriftEnv


def main() -> None:
    print("Initializing environment...")
    # raw_mode=True to bypass standard reward calculations
    env = AssettoCorsaDriftEnv(control_hz=10.0, raw_mode=True)
    try:
        print("Resetting environment (please ensure Assetto Corsa is running)...")
        obs, info = env.reset()
        
        # Verify track_spline_length
        spline_len = env.track_spline_length
        print(f"\n[STATIC DATA] Track Spline Length: {spline_len:.2f} meters\n")

        print("Reading telemetry for 20 steps...")
        for step in range(20):
            # Send neutral action
            action = [0.0, 0.0, 0.0]
            obs, reward, terminated, truncated, info = env.step(action)
            payload = info.get("payload", {})
            
            ncp = payload.get("normalizedCarPosition")
            coords = payload.get("carCoordinates")
            dist = payload.get("distanceTraveled")
            speed = payload.get("speedKmh")
            
            print(
                f"Step {step:02d}: Speed={speed} km/h | "
                f"NormalizedPos={ncp} | Coords={coords} | Dist={dist}"
            )
            time.sleep(0.1)
    except Exception as e:
        print(f"Error occurred: {e}")
    finally:
        env.close()
        print("Environment closed.")


if __name__ == "__main__":
    main()
