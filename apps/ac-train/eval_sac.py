import os
import sys
from pathlib import Path
import time

# Configure stdout to handle unicode characters on Windows (cp932)
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_PACKAGE_ROOT = REPO_ROOT / "packages" / "ac-core" / "src"
if str(SHARED_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(SHARED_PACKAGE_ROOT))

from ac_core.adapters.vjoy_controller import create_vjoy_controller
from ac_core.envs.ac_env import AssettoCorsaDriftEnv
from ac_core.envs.wrappers import (
    GripCircleWrapper,
    DriftCircleWrapper,
    StraightLineWrapper,
    OnePedalWrapper,
    ThrottleOnlyWrapper,
    NormalizeObservationWrapper,
    CircuitLapWrapper,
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
    elif task == "drift":
        env = OnePedalWrapper(base_env)
        target_speed_kmh = float(os.getenv("AC_TRAIN_TARGET_SPEED_KMH", "50.0"))
        target_radius_m = float(os.getenv("AC_TRAIN_TARGET_RADIUS_M", "20.0"))
        target_slip_deg = float(os.getenv("AC_TRAIN_TARGET_SLIP_DEG", "15.0"))
        generalize = os.getenv("AC_TRAIN_GENERALIZE", "false").strip().lower() in {"1", "true", "yes", "on"}
        if generalize:
            env = DriftCircleWrapper(
                env,
                target_speed_kmh=target_speed_kmh,
                target_radius_m=target_radius_m,
                max_steps=5000,
                randomize=True,
                speed_range=(target_speed_kmh, target_speed_kmh),
                radius_range=(target_radius_m, target_radius_m),
                target_slip_deg=target_slip_deg,
            )
            env = NormalizeObservationWrapper(env)
            print(
                f"Evaluation Task: Generalized Drift Cornering "
                f"(Evaluating at Speed: {target_speed_kmh} km/h, Radius: {target_radius_m} m, Slip Target: {target_slip_deg} deg)"
            )
        else:
            env = DriftCircleWrapper(
                env,
                target_speed_kmh=target_speed_kmh,
                target_radius_m=target_radius_m,
                max_steps=5000,
                target_slip_deg=target_slip_deg,
            )
            env = NormalizeObservationWrapper(env)
            print(f"Evaluation Task: Drift Cornering (Target Speed: {target_speed_kmh} km/h, Radius: {target_radius_m} m, Slip Target: {target_slip_deg} deg)")
    elif task == "circuit":
        env = OnePedalWrapper(base_env)
        waypoints_file = os.getenv("AC_TRAIN_WAYPOINTS_FILE", "monza_fast_lane.csv")
        wall_margin = float(os.getenv("AC_TRAIN_WALL_MARGIN", "1.0"))
        
        env = CircuitLapWrapper(
            env,
            waypoints_file=waypoints_file,
            wall_margin=wall_margin,
        )
        env = NormalizeObservationWrapper(env)
        print(f"Evaluation Task: Circuit Lap Driving (Waypoints: {waypoints_file})")
    else:
        env = OnePedalWrapper(base_env)
        target_speed_kmh = float(os.getenv("AC_TRAIN_TARGET_SPEED_KMH", "40.0"))
        target_radius_m = float(os.getenv("AC_TRAIN_TARGET_RADIUS_M", "20.0"))
        generalize = os.getenv("AC_TRAIN_GENERALIZE", "false").strip().lower() in {"1", "true", "yes", "on"}
        if generalize:
            # Build with randomize=True so the obs space is 11-D (matching training),
            # but we immediately override the target to the user-specified values.
            # The wrapper will sample once at reset; we override after construction.
            env = GripCircleWrapper(
                env,
                target_speed_kmh=target_speed_kmh,
                target_radius_m=target_radius_m,
                max_steps=5000,
                randomize=True,
                speed_range=(target_speed_kmh, target_speed_kmh),  # fixed range = no randomization
                radius_range=(target_radius_m, target_radius_m),
            )
            env = NormalizeObservationWrapper(env)
            print(
                f"Evaluation Task: Generalized Grip Cornering "
                f"(Evaluating at Speed: {target_speed_kmh} km/h, Radius: {target_radius_m} m)"
            )
        else:
            env = GripCircleWrapper(env, target_speed_kmh=target_speed_kmh, target_radius_m=target_radius_m, max_steps=5000)
            env = NormalizeObservationWrapper(env)  # must match training stack
            print(f"Evaluation Task: Steady-State Cornering (Target Speed: {target_speed_kmh} km/h, Radius: {target_radius_m} m)")


    # Load the saved model.
    model_dir = Path(REPO_ROOT / "artifacts" / "models" / "sac")
    model_env_str = os.getenv("AC_EVAL_MODEL")
    if model_env_str:
        model_path = Path(model_env_str)
    else:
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
            # deterministic=True completely eliminates exploratory jitter/noise,
            # providing a perfectly smooth, production-ready driving style.
            action, _states = model.predict(obs, deterministic=True)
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
