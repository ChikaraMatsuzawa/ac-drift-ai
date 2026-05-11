from __future__ import annotations

from datetime import datetime
from pathlib import Path
import os
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_PACKAGE_ROOT = REPO_ROOT / "packages" / "ac-core" / "src"
if str(SHARED_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(SHARED_PACKAGE_ROOT))

from ac_core.adapters.vjoy_controller import create_vjoy_controller
from ac_core.envs.ac_env import AssettoCorsaDriftEnv
from ac_core.envs.wrappers import GripCircleWrapper, StraightLineWrapper

try:
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, CallbackList
    from stable_baselines3.common.monitor import Monitor
except ImportError as exc:
    raise SystemExit(
        "stable-baselines3 is required. Install with: pip install stable-baselines3\n"
        "Run this with Windows Python (not WSL) for Assetto Corsa shared memory access."
    ) from exc


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise SystemExit(f"{name} must be boolean: {raw}")


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise SystemExit(f"{name} must be integer: {raw}") from exc


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise SystemExit(f"{name} must be number: {raw}") from exc

class InfoLoggerCallback(BaseCallback):
    """Logs custom reward components from the info dict to TensorBoard."""
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.roll_speed = 0.0
        self.roll_yaw = 0.0
        self.roll_grip = 0.0
        self.roll_base = 0.0
        self.roll_pen = 0.0
        self.last_curriculum_speed = 0.0
        self.step_count = 0

    def _on_step(self) -> bool:
        info = self.locals.get("infos", [{}])[0]
        self.roll_speed += info.get("speed_reward", 0.0)
        self.roll_yaw += info.get("yaw_reward", 0.0)
        self.roll_grip += info.get("grip_reward", 0.0)
        self.roll_base += info.get("base_reward", 0.0)
        self.roll_pen += info.get("action_penalty", 0.0)
        self.last_curriculum_speed = info.get("curriculum_target_speed", 0.0)
        self.step_count += 1

        # Log average over the episode when it ends
        if self.locals.get("dones", [False])[0]:
            if self.step_count > 0:
                self.logger.record("custom_rewards/speed_reward", self.roll_speed / self.step_count)
                self.logger.record("custom_rewards/yaw_reward", self.roll_yaw / self.step_count)
                self.logger.record("custom_rewards/grip_reward", self.roll_grip / self.step_count)
                self.logger.record("custom_rewards/base_reward", self.roll_base / self.step_count)
                self.logger.record("custom_rewards/action_penalty", self.roll_pen / self.step_count)
                self.logger.record("custom_rewards/curriculum_target_speed", self.last_curriculum_speed)
            self.roll_speed = 0.0
            self.roll_yaw = 0.0
            self.roll_grip = 0.0
            self.roll_base = 0.0
            self.roll_pen = 0.0
            self.step_count = 0
        return True



def main() -> None:
    total_timesteps = _parse_int_env("AC_TRAIN_TIMESTEPS", 300_000)
    save_freq = _parse_int_env("AC_TRAIN_SAVE_EVERY_STEPS", 10_000)
    control_hz = _parse_float_env("AC_TRAIN_CONTROL_HZ", 10.0)
    min_episode_steps = _parse_int_env("AC_ENV_MIN_EPISODE_STEPS", 100)
    done_hold_steps = _parse_int_env("AC_ENV_DONE_HOLD_STEPS", 5)
    reset_settle_sec = _parse_float_env("AC_ENV_RESET_SETTLE_SEC", 0.2)
    auto_exit_pit_on_reset = _parse_bool_env("AC_ENV_AUTO_EXIT_PIT_ON_RESET", False)
    pit_exit_timeout_sec = _parse_float_env("AC_ENV_PIT_EXIT_TIMEOUT_SEC", 20.0)
    pit_exit_throttle = _parse_float_env("AC_ENV_PIT_EXIT_THROTTLE", 0.35)
    pit_exit_steering = _parse_float_env("AC_ENV_PIT_EXIT_STEERING", 0.0)
    pit_exit_brake = _parse_float_env("AC_ENV_PIT_EXIT_BRAKE", 0.0)
    pit_exit_min_speed_kmh = _parse_float_env("AC_ENV_PIT_EXIT_MIN_SPEED_KMH", 15.0)
    shift_up_on_reset = _parse_bool_env("AC_ENV_SHIFT_UP_ON_RESET", True)
    shift_up_press_sec = _parse_float_env("AC_ENV_SHIFT_UP_PRESS_SEC", 0.08)
    action_max_delta_steering = _parse_float_env("AC_ENV_ACTION_MAX_DELTA_STEERING", 0.12)
    action_max_delta_throttle = _parse_float_env("AC_ENV_ACTION_MAX_DELTA_THROTTLE", 0.08)
    action_max_delta_brake = _parse_float_env("AC_ENV_ACTION_MAX_DELTA_BRAKE", 0.08)
    penalty_pitch_weight = _parse_float_env("AC_ENV_PENALTY_PITCH_WEIGHT", 0.08)
    penalty_acc_g_weight = _parse_float_env("AC_ENV_PENALTY_ACC_G_WEIGHT", 0.06)
    penalty_action_delta_weight = _parse_float_env("AC_ENV_PENALTY_ACTION_DELTA_WEIGHT", 0.05)
    unsafe_pitch_abs_threshold = _parse_float_env("AC_ENV_UNSAFE_PITCH_ABS_THRESHOLD", 0.6)
    unsafe_acc_g_abs_threshold = _parse_float_env("AC_ENV_UNSAFE_ACC_G_ABS_THRESHOLD", 2.8)
    unsafe_yaw_rate_abs_threshold = _parse_float_env("AC_ENV_UNSAFE_YAW_RATE_ABS_THRESHOLD", 3.5)
    unsafe_termination_penalty = _parse_float_env("AC_ENV_UNSAFE_TERMINATION_PENALTY", 0.8)
    penalty_rev_match_weight = _parse_float_env("AC_ENV_PENALTY_REV_MATCH_WEIGHT", 0.05)
    rev_match_hold_steps = _parse_int_env("AC_ENV_REV_MATCH_HOLD_STEPS", 10)
    rev_match_clutch_threshold = _parse_float_env("AC_ENV_REV_MATCH_CLUTCH_THRESHOLD", 0.6)
    rev_match_rpm_threshold = _parse_float_env("AC_ENV_REV_MATCH_RPM_THRESHOLD", 5000.0)
    rev_match_throttle_threshold = _parse_float_env("AC_ENV_REV_MATCH_THROTTLE_THRESHOLD", 0.2)
    rev_match_exempt_before_shift_steps = _parse_int_env("AC_ENV_REV_MATCH_EXEMPT_BEFORE_SHIFT_STEPS", 3)
    rev_match_exempt_after_shift_steps = _parse_int_env("AC_ENV_REV_MATCH_EXEMPT_AFTER_SHIFT_STEPS", 5)
    learning_starts = _parse_int_env("AC_TRAIN_LEARNING_STARTS", 1_000)
    batch_size = _parse_int_env("AC_TRAIN_BATCH_SIZE", 256)
    seed = _parse_int_env("AC_TRAIN_SEED", 42)
    use_vjoy = _parse_bool_env("AC_USE_VJOY", True)
    device = os.getenv("AC_TRAIN_DEVICE", "auto")

    model_dir = Path(os.getenv("AC_TRAIN_MODEL_DIR", str(REPO_ROOT / "artifacts" / "models" / "sac")))
    log_dir = Path(os.getenv("AC_TRAIN_LOG_DIR", str(REPO_ROOT / "artifacts" / "logs" / "sac")))
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    vjoy = create_vjoy_controller(fallback_noop=not use_vjoy) if use_vjoy else None
    env = AssettoCorsaDriftEnv(
        control_hz=control_hz,
        vjoy=vjoy,
        min_episode_steps=min_episode_steps,
        done_hold_steps=done_hold_steps,
        reset_settle_sec=reset_settle_sec,
        auto_exit_pit_on_reset=auto_exit_pit_on_reset,
        pit_exit_timeout_sec=pit_exit_timeout_sec,
        pit_exit_throttle=pit_exit_throttle,
        pit_exit_steering=pit_exit_steering,
        pit_exit_brake=pit_exit_brake,
        pit_exit_min_speed_kmh=pit_exit_min_speed_kmh,
        shift_up_on_reset=shift_up_on_reset,
        shift_up_press_sec=shift_up_press_sec,
        action_max_delta_steering=action_max_delta_steering,
        action_max_delta_throttle=action_max_delta_throttle,
        action_max_delta_brake=action_max_delta_brake,
        penalty_pitch_weight=penalty_pitch_weight,
        penalty_acc_g_weight=penalty_acc_g_weight,
        penalty_action_delta_weight=penalty_action_delta_weight,
        unsafe_pitch_abs_threshold=unsafe_pitch_abs_threshold,
        unsafe_acc_g_abs_threshold=unsafe_acc_g_abs_threshold,
        unsafe_yaw_rate_abs_threshold=unsafe_yaw_rate_abs_threshold,
        unsafe_termination_penalty=unsafe_termination_penalty,
        penalty_rev_match_weight=penalty_rev_match_weight,
        rev_match_hold_steps=rev_match_hold_steps,
        rev_match_clutch_threshold=rev_match_clutch_threshold,
        rev_match_rpm_threshold=rev_match_rpm_threshold,
        rev_match_throttle_threshold=rev_match_throttle_threshold,
        rev_match_exempt_before_shift_steps=rev_match_exempt_before_shift_steps,
        rev_match_exempt_after_shift_steps=rev_match_exempt_after_shift_steps,
    )

    # Wrap environment based on selected task
    task = os.getenv("AC_TRAIN_TASK", "circle").lower()
    if task == "straight":
        target_speed_kmh = _parse_float_env("AC_TRAIN_TARGET_SPEED_KMH", 40.0)
        env = StraightLineWrapper(env, target_speed_kmh=target_speed_kmh)
        print(f"Task: Straight Line Driving (Target: {target_speed_kmh} km/h)")
    else:
        target_speed_kmh = _parse_float_env("AC_TRAIN_TARGET_SPEED_KMH", 40.0)
        target_radius_m = _parse_float_env("AC_TRAIN_TARGET_RADIUS_M", 20.0)
        env = GripCircleWrapper(env, target_speed_kmh=target_speed_kmh, target_radius_m=target_radius_m)
        print(f"Task: Steady-State Cornering (Target Speed: {target_speed_kmh} km/h, Radius: {target_radius_m} m)")

    monitored_env = Monitor(env, filename=str(log_dir / "monitor.csv"))

    checkpoint = CheckpointCallback(
        save_freq=max(1, save_freq),
        save_path=str(model_dir),
        name_prefix="sac_ac_drift_ckpt",
        save_replay_buffer=True,
        save_vecnormalize=False,
    )
    
    info_logger = InfoLoggerCallback()
    callbacks = CallbackList([checkpoint, info_logger])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_model_base = model_dir / f"sac_ac_drift_final_{timestamp}"
    latest_model_base = model_dir / "sac_ac_drift_latest"

    print(
        "Starting SAC training: "
        f"timesteps={total_timesteps}, save_freq={save_freq}, control_hz={control_hz}, "
        f"min_episode_steps={min_episode_steps}, done_hold_steps={done_hold_steps}, "
        f"learning_starts={learning_starts}, batch_size={batch_size}, seed={seed}, "
        f"use_vjoy={use_vjoy}, auto_exit_pit_on_reset={auto_exit_pit_on_reset}, "
        f"shift_up_on_reset={shift_up_on_reset}, "
        f"action_max_delta_steering={action_max_delta_steering}, "
        f"action_max_delta_throttle={action_max_delta_throttle}, "
        f"action_max_delta_brake={action_max_delta_brake}, device={device}"
    )
    print(f"model_dir={model_dir}")
    print(f"log_dir={log_dir}")

    model = SAC(
        "MlpPolicy",
        monitored_env,
        verbose=1,
        tensorboard_log=str(log_dir),
        learning_starts=learning_starts,
        batch_size=batch_size,
        seed=seed,
        device=device,
        ent_coef=0.1, # Force higher initial exploration to prevent local minima
    )

    try:
        model.learn(total_timesteps=total_timesteps, callback=callbacks, tb_log_name=f"sac_ac_{task}")
    finally:
        model.save(str(final_model_base))
        model.save(str(latest_model_base))
        monitored_env.close()
        print(f"Saved final model: {final_model_base}.zip")
        print(f"Saved latest model: {latest_model_base}.zip")


if __name__ == "__main__":
    main()
