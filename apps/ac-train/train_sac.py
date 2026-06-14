from __future__ import annotations

from datetime import datetime
from pathlib import Path
import os
import sys
import subprocess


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
    """Log per-episode reward components from the info dict to TensorBoard."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.roll_speed = 0.0
        self.roll_yaw = 0.0
        self.roll_grip = 0.0
        self.roll_drift_angle = 0.0
        self.roll_countersteer = 0.0
        self.roll_base = 0.0
        self.roll_pen = 0.0
        self.last_curriculum_speed = 0.0
        self.last_body_slip_deg = 0.0
        self.last_target_slip_deg = 0.0
        
        # Lap driving metrics
        self.roll_progress_reward = 0.0
        self.roll_cte_penalty = 0.0
        self.roll_heading_penalty = 0.0
        self.last_normalized_pos = 0.0
        
        self.step_count = 0

    def _on_step(self) -> bool:
        info = self.locals.get("infos", [{}])[0]
        self.roll_speed += info.get("speed_reward", 0.0)
        self.roll_yaw += info.get("yaw_reward", 0.0)
        self.roll_grip += info.get("grip_reward", 0.0)
        self.roll_drift_angle += info.get("drift_angle_reward", 0.0)
        self.roll_countersteer += info.get("countersteer_reward", 0.0)
        self.roll_base += info.get("base_reward", 0.0)
        self.roll_pen += info.get("action_penalty", 0.0)
        self.last_curriculum_speed = info.get("curriculum_target_speed", 0.0)
        self.last_body_slip_deg = info.get("body_slip_angle_deg", 0.0)
        self.last_target_slip_deg = info.get("target_slip_deg", 0.0)
        
        # Lap driving tracking
        lap_info = info.get("lap_tracking", {})
        self.roll_progress_reward += lap_info.get("progress_reward", 0.0)
        self.roll_cte_penalty += lap_info.get("cte_penalty", 0.0)
        self.roll_heading_penalty += lap_info.get("heading_penalty", 0.0)
        if "normalized_pos" in lap_info:
            self.last_normalized_pos = lap_info.get("normalized_pos", 0.0)
            
        self.step_count += 1

        # Flush averages to TensorBoard at the end of each episode.
        if self.locals.get("dones", [False])[0]:
            if self.step_count > 0:
                self.logger.record("custom_rewards/speed_reward", self.roll_speed / self.step_count)
                self.logger.record("custom_rewards/yaw_reward", self.roll_yaw / self.step_count)
                self.logger.record("custom_rewards/grip_reward", self.roll_grip / self.step_count)
                self.logger.record("custom_rewards/drift_angle_reward", self.roll_drift_angle / self.step_count)
                self.logger.record("custom_rewards/countersteer_reward", self.roll_countersteer / self.step_count)
                self.logger.record("custom_rewards/base_reward", self.roll_base / self.step_count)
                self.logger.record("custom_rewards/action_penalty", self.roll_pen / self.step_count)
                self.logger.record("custom_rewards/curriculum_target_speed", self.last_curriculum_speed)
                self.logger.record("custom_rewards/body_slip_angle_deg", self.last_body_slip_deg)
                self.logger.record("custom_rewards/target_slip_deg", self.last_target_slip_deg)
                
                # Circuit lap metrics
                self.logger.record("custom_rewards/lap_progress_reward", self.roll_progress_reward / self.step_count)
                self.logger.record("custom_rewards/lap_cte_penalty", self.roll_cte_penalty / self.step_count)
                self.logger.record("custom_rewards/lap_heading_penalty", self.roll_heading_penalty / self.step_count)
                self.logger.record("custom_rewards/lap_normalized_pos", self.last_normalized_pos)
                
            self.roll_speed = 0.0
            self.roll_yaw = 0.0
            self.roll_grip = 0.0
            self.roll_drift_angle = 0.0
            self.roll_countersteer = 0.0
            self.roll_base = 0.0
            self.roll_pen = 0.0
            self.last_body_slip_deg = 0.0
            self.last_target_slip_deg = 0.0
            
            # Reset circuit lap metrics
            self.roll_progress_reward = 0.0
            self.roll_cte_penalty = 0.0
            self.roll_heading_penalty = 0.0
            self.last_normalized_pos = 0.0
            
            self.step_count = 0
        return True



def main() -> None:
    total_timesteps = _parse_int_env("AC_TRAIN_TIMESTEPS", 300_000)
    save_freq = _parse_int_env("AC_TRAIN_SAVE_EVERY_STEPS", 10_000)
    control_hz = _parse_float_env("AC_TRAIN_CONTROL_HZ", 10.0)
    min_episode_steps = _parse_int_env("AC_ENV_MIN_EPISODE_STEPS", 300)
    done_hold_steps = _parse_int_env("AC_ENV_DONE_HOLD_STEPS", 5)
    reset_settle_sec = _parse_float_env("AC_ENV_RESET_SETTLE_SEC", 0.2)
    auto_exit_pit_on_reset = _parse_bool_env("AC_ENV_AUTO_EXIT_PIT_ON_RESET", True)
    pit_exit_timeout_sec = _parse_float_env("AC_ENV_PIT_EXIT_TIMEOUT_SEC", 20.0)
    pit_exit_throttle = _parse_float_env("AC_ENV_PIT_EXIT_THROTTLE", 0.35)
    pit_exit_steering = _parse_float_env("AC_ENV_PIT_EXIT_STEERING", 0.0)
    pit_exit_brake = _parse_float_env("AC_ENV_PIT_EXIT_BRAKE", 0.0)
    pit_exit_min_speed_kmh = _parse_float_env("AC_ENV_PIT_EXIT_MIN_SPEED_KMH", 35.0)
    shift_up_on_reset = _parse_bool_env("AC_ENV_SHIFT_UP_ON_RESET", True)
    shift_up_press_sec = _parse_float_env("AC_ENV_SHIFT_UP_PRESS_SEC", 0.08)
    action_max_delta_steering = _parse_float_env("AC_ENV_ACTION_MAX_DELTA_STEERING", 0.06)
    action_max_delta_throttle = _parse_float_env("AC_ENV_ACTION_MAX_DELTA_THROTTLE", 0.2)
    action_max_delta_brake = _parse_float_env("AC_ENV_ACTION_MAX_DELTA_BRAKE", 0.2)
    penalty_pitch_weight = _parse_float_env("AC_ENV_PENALTY_PITCH_WEIGHT", 0.0)
    penalty_acc_g_weight = _parse_float_env("AC_ENV_PENALTY_ACC_G_WEIGHT", 0.0)
    penalty_action_delta_weight = _parse_float_env("AC_ENV_PENALTY_ACTION_DELTA_WEIGHT", 0.5)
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
    learning_starts = _parse_int_env("AC_TRAIN_LEARNING_STARTS", 3000)
    batch_size = _parse_int_env("AC_TRAIN_BATCH_SIZE", 256)
    seed = _parse_int_env("AC_TRAIN_SEED", 42)
    use_vjoy = _parse_bool_env("AC_USE_VJOY", True)
    device = os.getenv("AC_TRAIN_DEVICE", "auto")

    # Generalization parameters (grip circle and drift circle).
    generalize = _parse_bool_env("AC_TRAIN_GENERALIZE", False)
    speed_range_min = _parse_float_env("AC_TRAIN_SPEED_RANGE_MIN", 20.0)
    speed_range_max = _parse_float_env("AC_TRAIN_SPEED_RANGE_MAX", 50.0)
    radius_range_min = _parse_float_env("AC_TRAIN_RADIUS_RANGE_MIN", 15.0)
    radius_range_max = _parse_float_env("AC_TRAIN_RADIUS_RANGE_MAX", 35.0)
    max_lateral_g = _parse_float_env("AC_TRAIN_MAX_LATERAL_G", 1.0)
    target_slip_deg = _parse_float_env("AC_TRAIN_TARGET_SLIP_DEG", 15.0)

    model_dir = Path(os.getenv("AC_TRAIN_MODEL_DIR", str(REPO_ROOT / "artifacts" / "models" / "sac")))
    log_dir = Path(os.getenv("AC_TRAIN_LOG_DIR", str(REPO_ROOT / "artifacts" / "logs" / "sac")))
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    vjoy = create_vjoy_controller(fallback_noop=not use_vjoy) if use_vjoy else None

    # Determine task early so raw_mode can be set at env construction time
    task = os.getenv("AC_TRAIN_TASK", "circle").strip().lower()
    if task not in ("straight", "circle", "drift", "circuit"):
        raise SystemExit(f"Unknown AC_TRAIN_TASK: {task!r}. Must be 'straight', 'circle', 'drift', or 'circuit'.")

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
        # straight task and circuit task delegate all reward logic to wrappers.
        raw_mode=(task in ("straight", "circuit")),
    )

    # Determine if this is a 2-D task (shared action space for circle, drift, & circuit).
    is_2d_task = task in ("circle", "drift", "circuit")
    
    # Wrap environment based on selected task.
    if task == "straight":
        # 1-D throttle-only action space for pure speed control.
        env = ThrottleOnlyWrapper(env)
        target_speed_kmh = _parse_float_env("AC_TRAIN_TARGET_SPEED_KMH", 40.0)
        env = StraightLineWrapper(env, target_speed_kmh=target_speed_kmh)
        # Fixed-range normalisation prevents neural-net input explosion.
        env = NormalizeObservationWrapper(env)
        print(f"Task: Straight Line Driving - Throttle Only (Target: {target_speed_kmh} km/h)")
    elif task == "circuit":
        # 2-D action space (steering, accel_brake) using OnePedalWrapper
        env = OnePedalWrapper(env)
        waypoints_file = os.getenv("AC_TRAIN_WAYPOINTS_FILE", "monza_fast_lane.csv")
        progress_weight = _parse_float_env("AC_TRAIN_PROGRESS_WEIGHT", 1.0)
        cte_penalty_weight = _parse_float_env("AC_TRAIN_CTE_PENALTY_WEIGHT", 0.05)
        heading_penalty_weight = _parse_float_env("AC_TRAIN_HEADING_PENALTY_WEIGHT", 0.5)
        wall_margin = _parse_float_env("AC_TRAIN_WALL_MARGIN", 1.0)
        
        env = CircuitLapWrapper(
            env,
            waypoints_file=waypoints_file,
            progress_weight=progress_weight,
            cte_penalty_weight=cte_penalty_weight,
            heading_penalty_weight=heading_penalty_weight,
            wall_margin=wall_margin,
        )
        env = NormalizeObservationWrapper(env)
        print(f"Task: Circuit Lap Driving - 2D Controls (Waypoints: {waypoints_file})")
    elif task == "drift":
        # 2-D longitudinal control for drift-circle task.
        env = OnePedalWrapper(env)
        target_speed_kmh = _parse_float_env("AC_TRAIN_TARGET_SPEED_KMH", 50.0)
        target_radius_m = _parse_float_env("AC_TRAIN_TARGET_RADIUS_M", 20.0)
        env = DriftCircleWrapper(
            env,
            target_speed_kmh=target_speed_kmh,
            target_radius_m=target_radius_m,
            randomize=generalize,
            speed_range=(speed_range_min, speed_range_max),
            radius_range=(radius_range_min, radius_range_max),
            max_lateral_g=max_lateral_g,
            target_slip_deg=target_slip_deg,
        )
        env = NormalizeObservationWrapper(env)
        if generalize:
            print(
                f"Task: Generalized Drift Cornering "
                f"(Speed: {speed_range_min}-{speed_range_max} km/h, "
                f"Radius: {radius_range_min}-{radius_range_max} m, "
                f"Max Lateral G: {max_lateral_g})"
            )
        else:
            print(f"Task: Drift Cornering (Target Speed: {target_speed_kmh} km/h, Radius: {target_radius_m} m)")
    else:
        # 2-D longitudinal control for grip-circle task.
        env = OnePedalWrapper(env)
        target_speed_kmh = _parse_float_env("AC_TRAIN_TARGET_SPEED_KMH", 40.0)
        target_radius_m = _parse_float_env("AC_TRAIN_TARGET_RADIUS_M", 20.0)
        env = GripCircleWrapper(
            env,
            target_speed_kmh=target_speed_kmh,
            target_radius_m=target_radius_m,
            randomize=generalize,
            speed_range=(speed_range_min, speed_range_max),
            radius_range=(radius_range_min, radius_range_max),
            max_lateral_g=max_lateral_g,
        )
        env = NormalizeObservationWrapper(env)
        if generalize:
            print(
                f"Task: Generalized Grip Cornering "
                f"(Speed: {speed_range_min}-{speed_range_max} km/h, "
                f"Radius: {radius_range_min}-{radius_range_max} m, "
                f"Max Lateral G: {max_lateral_g})"
            )
        else:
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

    # Optionally resume from a specific saved model (set AC_TRAIN_RESUME_MODEL to a .zip path).
    resume_model_path_str = os.getenv("AC_TRAIN_RESUME_MODEL", "")
    resume_model_path = Path(resume_model_path_str) if resume_model_path_str else None

    if resume_model_path and resume_model_path.exists() and is_2d_task:
        print(f"Resuming from model: {resume_model_path}")
        model = SAC.load(
            str(resume_model_path),
            env=monitored_env,
            tensorboard_log=str(log_dir),
            device=device,
        )
        
        # Load corresponding replay buffer if exists
        model_name = resume_model_path.name
        buffer_path = None
        if "ckpt" in model_name and "_steps.zip" in model_name:
            buffer_name = model_name.replace("ckpt", "ckpt_replay_buffer").replace(".zip", ".pkl")
            buffer_path = resume_model_path.parent / buffer_name
        else:
            # Fallback
            possible_buffer = resume_model_path.with_suffix(".pkl")
            if possible_buffer.exists():
                buffer_path = possible_buffer
                
        if buffer_path and buffer_path.exists():
            print(f"Loading replay buffer from: {buffer_path}")
            model.load_replay_buffer(str(buffer_path))
        else:
            print(f"Warning: Replay buffer not found or could not be resolved for {resume_model_path}")
    else:
        if resume_model_path_str and not (resume_model_path and resume_model_path.exists()):
            print(f"Warning: AC_TRAIN_RESUME_MODEL not found: {resume_model_path_str}")
        if task == "straight":
            print("Task is 'straight' (1-D action space) - starting fresh.")
        else:
            print("No resume model specified - starting fresh.")
        model = SAC(
            "MlpPolicy",
            monitored_env,
            verbose=1,
            tensorboard_log=str(log_dir),
            learning_starts=learning_starts,
            batch_size=batch_size,
            seed=seed,
            device=device,
            ent_coef="auto",
            target_entropy="auto",
        )

    try:
        # Optionally auto-start the telemetry logger as a subprocess.
        auto_logger = _parse_bool_env("AC_TRAIN_AUTO_LOGGER", True)
        logger_proc = None
        if auto_logger:
            logger_script = REPO_ROOT / "apps" / "ac-logger" / "logger.py"
            if logger_script.exists():
                print(f"Starting auto-logger: {logger_script}")
                logger_proc = subprocess.Popen(
                    [sys.executable, str(logger_script)],
                    cwd=str(REPO_ROOT / "apps" / "ac-logger"),
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
                )
            else:
                print(f"Warning: Logger script not found at {logger_script}")

        model.learn(total_timesteps=total_timesteps, callback=callbacks, tb_log_name=f"sac_ac_{task}")
    finally:
        # Ensure logger is stopped cleanly on exit or Ctrl-C.
        if 'logger_proc' in locals() and logger_proc is not None:
            print("Stopping auto-logger...")
            logger_proc.terminate()
            try:
                logger_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger_proc.kill()
        
        model.save(str(final_model_base))
        model.save(str(latest_model_base))
        monitored_env.close()
        print(f"Saved final model: {final_model_base}.zip")
        print(f"Saved latest model: {latest_model_base}.zip")


if __name__ == "__main__":
    main()
