import os
import sys
from pathlib import Path
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_PACKAGE_ROOT = REPO_ROOT / "packages" / "ac-core" / "src"
if str(SHARED_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(SHARED_PACKAGE_ROOT))

from ac_core.adapters.vjoy_controller import create_vjoy_controller
from ac_core.envs.ac_env import AssettoCorsaDriftEnv
from ac_core.envs.wrappers import (
    GripCircleWrapper,
    StraightLineWrapper,
    OnePedalWrapper,
    ThrottleOnlyWrapper,
    NormalizeObservationWrapper,
)

try:
    from stable_baselines3 import SAC
except ImportError as exc:
    raise SystemExit("stable-baselines3 is required.") from exc

def main():
    use_vjoy = True
    vjoy = create_vjoy_controller(fallback_noop=not use_vjoy) if use_vjoy else None

    task = os.getenv("AC_TRAIN_TASK", "circle").strip().lower()

    # Build the base environment with the same settings used during training.
    # raw_mode=True for straight: delegates reward logic to StraightLineWrapper.
    base_env = AssettoCorsaDriftEnv(
        vjoy=vjoy,
        min_episode_steps=300,
        raw_mode=(task == "straight"),
    )
    
    # Build the wrapper stack to exactly match training configuration.
    if task == "straight":
        env = ThrottleOnlyWrapper(base_env)
        target_speed_kmh = float(os.getenv("AC_TRAIN_TARGET_SPEED_KMH", "40.0"))
        env = StraightLineWrapper(env, target_speed_kmh=target_speed_kmh, max_steps=5000)
        env = NormalizeObservationWrapper(env)  # must match training stack
        print(f"Evaluation Task: Straight Line Driving - Throttle Only (Target: {target_speed_kmh} km/h)")
    else:
        env = OnePedalWrapper(base_env)
        target_speed_kmh = float(os.getenv("AC_TRAIN_TARGET_SPEED_KMH", "40.0"))
        target_radius_m = float(os.getenv("AC_TRAIN_TARGET_RADIUS_M", "20.0"))
        env = GripCircleWrapper(env, target_speed_kmh=target_speed_kmh, target_radius_m=target_radius_m, max_steps=5000)
        print(f"Evaluation Task: Steady-State Cornering (Target Speed: {target_speed_kmh} km/h, Radius: {target_radius_m} m)")

    # Load the latest saved model.
    model_dir = Path(REPO_ROOT / "artifacts" / "models" / "sac")
    model_path = model_dir / "sac_ac_drift_latest.zip"
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Check if training has completed and saved the model.")
        return

    print(f"Loading model from {model_path}...")
    model = SAC.load(model_path, env=env)

    print("Starting evaluation. Press Ctrl+C to stop.")
    obs, info = env.reset()

    step_count = 0
    try:
        while True:
            # deterministic=False keeps some exploration; use True for a clean benchmark.
            action, _states = model.predict(obs, deterministic=False)
            if step_count % 10 == 0:  # log once per second at 10 Hz
                print(f"AI Action: {action}")
            
            obs, reward, terminated, truncated, info = env.step(action)
            step_count += 1
            
            if terminated or truncated:
                print(f"Episode finished (terminated={terminated}, truncated={truncated})")
                print(f"  Final Info: {info}")
                print("Resetting...")
                obs, info = env.reset()
    except KeyboardInterrupt:
        print("\nEvaluation stopped by user.")
    finally:
        env.close()

if __name__ == "__main__":
    main()
