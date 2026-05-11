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
from ac_core.envs.wrappers import GripCircleWrapper

try:
    from stable_baselines3 import SAC
except ImportError as exc:
    raise SystemExit("stable-baselines3 is required.") from exc

def main():
    # 環境の初期化 (学習時と同じ設定)
    use_vjoy = True
    vjoy = create_vjoy_controller(fallback_noop=not use_vjoy) if use_vjoy else None
    
    # 評価用なのでリセット後のタイムアウトやペナルティ設定は標準でOK
    base_env = AssettoCorsaDriftEnv(vjoy=vjoy)
    
    # グリップ円旋回ラッパー（評価時はタイムアウトを長めに設定）
    target_speed_kmh = float(os.getenv("AC_TRAIN_TARGET_SPEED_KMH", "40.0"))
    target_radius_m = float(os.getenv("AC_TRAIN_TARGET_RADIUS_M", "20.0"))
    env = GripCircleWrapper(base_env, target_speed_kmh=target_speed_kmh, target_radius_m=target_radius_m, max_steps=5000)

    # 最新のモデルを読み込む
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
    
    try:
        while True:
            # deterministic=True にすることで、ランダム探索(ノイズ)を消してAIの「本気」の実力を出させる
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                print(f"Episode finished (terminated={terminated}, truncated={truncated}). Resetting...")
                obs, info = env.reset()
    except KeyboardInterrupt:
        print("\nEvaluation stopped by user.")
    finally:
        env.close()

if __name__ == "__main__":
    main()
