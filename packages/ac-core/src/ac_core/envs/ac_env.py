"""Base Gymnasium environment for the Assetto Corsa drift-control stack.

Architecture
------------
AssettoCorsaDriftEnv reads AC shared memory (physics + graphics), converts it
to a fixed observation vector, applies rate-limited actions via vJoy, and
computes a reward signal.

Two reward modes are supported:

* **Standard mode** (``raw_mode=False``): The full drift-oriented reward
  (speed + yaw + rear-slip) is computed here. Used by GripCircleWrapper.
* **Raw mode** (``raw_mode=True``): Only the action-smoothness penalty is
  emitted; all other reward logic is delegated to a task wrapper such as
  StraightLineWrapper. This eliminates reward double-counting.

In both modes the env also performs stall detection and signals termination
when the vehicle has been stationary for ``done_hold_steps`` consecutive steps.
"""
from __future__ import annotations

import time
import math
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:
    gym = None
    spaces = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

from ac_core.adapters.vjoy_controller import Action, NoopVJoyController, VJoyController
from ac_core.observation import OBSERVATION_KEYS, payload_to_observation
from ac_core.payload import build_payload
from ac_core.reader import (
    open_graphics_mmap,
    open_physics_mmap,
    open_static_mmap,
    read_frame,
    read_static_frame,
)
from ac_core.timing import sleep_to_rate


BaseEnv = gym.Env if gym is not None else object


class AssettoCorsaDriftEnv(BaseEnv):
    metadata = {"render_modes": []}

    def __init__(
        self,
        control_hz: float = 20.0,
        vjoy: VJoyController | None = None,
        min_episode_steps: int = 30,
        done_hold_steps: int = 5,
        reset_settle_sec: float = 0.2,
        auto_exit_pit_on_reset: bool = False,
        pit_exit_timeout_sec: float = 20.0,
        pit_exit_throttle: float = 0.35,
        pit_exit_steering: float = 0.0,
        pit_exit_brake: float = 0.0,
        pit_exit_min_speed_kmh: float = 35.0,
        shift_up_on_reset: bool = True,
        shift_up_press_sec: float = 0.08,
        action_max_delta_steering: float = 0.06,
        action_max_delta_throttle: float = 0.2,
        action_max_delta_brake: float = 0.2,
        penalty_pitch_weight: float = 0.0,
        penalty_acc_g_weight: float = 0.0,
        penalty_action_delta_weight: float = 0.1,
        unsafe_pitch_abs_threshold: float = 0.6,
        unsafe_acc_g_abs_threshold: float = 2.8,
        unsafe_yaw_rate_abs_threshold: float = 3.5,
        unsafe_termination_penalty: float = 0.8,
        penalty_rev_match_weight: float = 0.05,
        rev_match_hold_steps: int = 10,
        rev_match_clutch_threshold: float = 0.6,
        rev_match_rpm_threshold: float = 5000.0,
        rev_match_throttle_threshold: float = 0.2,
        rev_match_exempt_before_shift_steps: int = 3,
        rev_match_exempt_after_shift_steps: int = 5,
        raw_mode: bool = False,
    ):
        if _IMPORT_ERROR is not None:
            raise RuntimeError("gymnasium is required to use AssettoCorsaDriftEnv") from _IMPORT_ERROR
        if control_hz <= 0:
            raise ValueError("control_hz must be greater than 0")
        if min_episode_steps < 0:
            raise ValueError("min_episode_steps must be >= 0")
        if done_hold_steps < 1:
            raise ValueError("done_hold_steps must be >= 1")
        if reset_settle_sec < 0:
            raise ValueError("reset_settle_sec must be >= 0")
        if pit_exit_timeout_sec < 0:
            raise ValueError("pit_exit_timeout_sec must be >= 0")
        if shift_up_press_sec < 0:
            raise ValueError("shift_up_press_sec must be >= 0")
        if action_max_delta_steering < 0 or action_max_delta_throttle < 0 or action_max_delta_brake < 0:
            raise ValueError("action max deltas must be >= 0")
        if penalty_pitch_weight < 0 or penalty_acc_g_weight < 0 or penalty_action_delta_weight < 0:
            raise ValueError("penalty weights must be >= 0")
        if penalty_rev_match_weight < 0:
            raise ValueError("penalty_rev_match_weight must be >= 0")
        if unsafe_pitch_abs_threshold < 0 or unsafe_acc_g_abs_threshold < 0 or unsafe_yaw_rate_abs_threshold < 0:
            raise ValueError("unsafe thresholds must be >= 0")
        if unsafe_termination_penalty < 0:
            raise ValueError("unsafe_termination_penalty must be >= 0")
        if rev_match_hold_steps < 1:
            raise ValueError("rev_match_hold_steps must be >= 1")
        if rev_match_exempt_before_shift_steps < 0 or rev_match_exempt_after_shift_steps < 0:
            raise ValueError("rev-match shift exemption steps must be >= 0")
        if rev_match_clutch_threshold < 0 or rev_match_rpm_threshold < 0 or rev_match_throttle_threshold < 0:
            raise ValueError("rev-match thresholds must be >= 0")

        self.control_hz = control_hz
        self.interval = 1.0 / control_hz
        self.vjoy = vjoy or NoopVJoyController()
        self.min_episode_steps = min_episode_steps
        self.done_hold_steps = done_hold_steps
        self.reset_settle_sec = reset_settle_sec
        self.auto_exit_pit_on_reset = auto_exit_pit_on_reset
        self.pit_exit_timeout_sec = pit_exit_timeout_sec
        self.pit_exit_throttle = float(np.clip(pit_exit_throttle, 0.0, 1.0))
        self.pit_exit_steering = float(np.clip(pit_exit_steering, -1.0, 1.0))
        self.pit_exit_brake = float(np.clip(pit_exit_brake, 0.0, 1.0))
        self.pit_exit_min_speed_kmh = max(0.0, pit_exit_min_speed_kmh)
        self.shift_up_on_reset = shift_up_on_reset
        self.shift_up_press_sec = shift_up_press_sec
        self.action_max_delta_steering = action_max_delta_steering
        self.action_max_delta_throttle = action_max_delta_throttle
        self.action_max_delta_brake = action_max_delta_brake
        self.penalty_pitch_weight = penalty_pitch_weight
        self.penalty_acc_g_weight = penalty_acc_g_weight
        self.penalty_action_delta_weight = penalty_action_delta_weight
        self.unsafe_pitch_abs_threshold = unsafe_pitch_abs_threshold
        self.unsafe_acc_g_abs_threshold = unsafe_acc_g_abs_threshold
        self.unsafe_yaw_rate_abs_threshold = unsafe_yaw_rate_abs_threshold
        self.unsafe_termination_penalty = unsafe_termination_penalty
        self.penalty_rev_match_weight = penalty_rev_match_weight
        self.rev_match_hold_steps = rev_match_hold_steps
        self.rev_match_clutch_threshold = rev_match_clutch_threshold
        self.rev_match_rpm_threshold = rev_match_rpm_threshold
        self.rev_match_throttle_threshold = rev_match_throttle_threshold
        self.rev_match_exempt_before_shift_steps = rev_match_exempt_before_shift_steps
        self.rev_match_exempt_after_shift_steps = rev_match_exempt_after_shift_steps
        self.raw_mode = raw_mode

        self.action_space = spaces.Box(low=np.array([-1.0, 0.0, 0.0], dtype=np.float32), high=np.array([1.0, 1.0, 1.0], dtype=np.float32), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(len(OBSERVATION_KEYS),), dtype=np.float32)

        self._shm_physics = None
        self._shm_graphics = None
        self._shm_static = None
        self.track_spline_length = 0.0
        self._episode_steps = 0
        self._low_motion_steps = 0
        self._last_action = Action(steering=0.0, throttle=0.0, brake=0.0)
        self._last_action_delta = np.zeros(3, dtype=np.float32)
        self._rev_match_steps = 0
        self._prev_gear = 0
        self._shift_after_exempt_steps_left = 0

    def _ensure_mmap(self) -> None:
        if self._shm_physics is not None and self._shm_graphics is not None and self._shm_static is not None:
            return
        if self._shm_physics is None:
            self._shm_physics, _ = open_physics_mmap()
        if self._shm_graphics is None:
            self._shm_graphics, _ = open_graphics_mmap()
        if self._shm_static is None:
            self._shm_static, _ = open_static_mmap()
            static_frame = read_static_frame(self._shm_static)
            self.track_spline_length = float(static_frame.trackSplineLength)

    def _read_payload(self) -> dict[str, Any]:
        self._ensure_mmap()
        physics, graphics = read_frame(self._shm_physics, self._shm_graphics)
        return build_payload(physics, graphics, "1.2", "0.1.0", "envVersion")

    def _extract_pitch_acc_g(self, payload: dict[str, Any]) -> tuple[float, float, float]:
        phase_b = payload.get("telemetry", {}).get("phaseB", {})
        extended = payload.get("telemetry", {}).get("extended", {})

        pitch = float(phase_b.get("pitch", payload.get("pitch", 0.0)))
        acc_g = payload.get("accG") or extended.get("accG") or [0.0, 0.0, 0.0]
        acc_g_long_abs = abs(float(acc_g[0])) if len(acc_g) > 0 else 0.0
        acc_g_lat_abs = abs(float(acc_g[2])) if len(acc_g) > 2 else 0.0
        return pitch, acc_g_long_abs, acc_g_lat_abs

    def _is_rev_match_state(self, payload: dict[str, Any]) -> bool:
        clutch = abs(float(payload.get("clutch", 0.0)))
        rpms = float(payload.get("rpms", 0.0))
        throttle = abs(float(payload.get("gas", 0.0)))
        return (
            clutch >= self.rev_match_clutch_threshold
            and rpms >= self.rev_match_rpm_threshold
            and throttle >= self.rev_match_throttle_threshold
        )

    def _gear_from_payload(self, payload: dict[str, Any]) -> int:
        try:
            return int(payload.get("gear", 0))
        except Exception:
            return 0

    def _is_rev_match_penalty_exempt(self, payload: dict[str, Any]) -> bool:
        current_gear = self._gear_from_payload(payload)

        if current_gear != self._prev_gear:
            self._shift_after_exempt_steps_left = self.rev_match_exempt_after_shift_steps

        in_post_shift_exempt = self._shift_after_exempt_steps_left > 0
        if in_post_shift_exempt:
            self._shift_after_exempt_steps_left -= 1

        shifting_intent = self._last_action.shift_up or self._last_action.shift_down
        in_pre_shift_exempt = shifting_intent and self.rev_match_exempt_before_shift_steps > 0

        self._prev_gear = current_gear
        return in_pre_shift_exempt or in_post_shift_exempt

    def _rate_limited_action(self, action: np.ndarray) -> Action:
        steering_target = float(np.clip(action[0], -1.0, 1.0))
        throttle_target = float(np.clip(action[1], 0.0, 1.0))
        brake_target = float(np.clip(action[2], 0.0, 1.0))

        prev = self._last_action
        steer_delta = float(np.clip(steering_target - prev.steering, -self.action_max_delta_steering, self.action_max_delta_steering))
        throttle_delta = float(np.clip(throttle_target - prev.throttle, -self.action_max_delta_throttle, self.action_max_delta_throttle))
        brake_delta = float(np.clip(brake_target - prev.brake, -self.action_max_delta_brake, self.action_max_delta_brake))

        applied = Action(
            steering=float(np.clip(prev.steering + steer_delta, -1.0, 1.0)),
            throttle=float(np.clip(prev.throttle + throttle_delta, 0.0, 1.0)),
            brake=float(np.clip(prev.brake + brake_delta, 0.0, 1.0)),
        )
        self._last_action = applied
        self._last_action_delta = np.array([abs(steer_delta), abs(throttle_delta), abs(brake_delta)], dtype=np.float32)
        return applied

    def _compute_reward_done(self, obs: np.ndarray, payload: dict[str, Any]) -> tuple[float, bool]:
        """Compute reward and termination flag for the current step.

        Stall detection runs unconditionally in both modes: if the vehicle
        speed stays below 3 km/h and yaw rate below 0.1 rad/s for
        ``done_hold_steps`` consecutive steps (after the grace period
        ``min_episode_steps``), the episode is terminated.

        In raw_mode the function returns only the quadratic action-smoothness
        penalty so that the wrapping task can own all reward shaping.
        """
        speed = float(obs[0])
        yaw_rate = abs(float(obs[6]))
        pitch, acc_g_long_abs, acc_g_lat_abs = self._extract_pitch_acc_g(payload)

        # Stall detection — active in both modes.
        low_motion_now = speed < 3.0 and yaw_rate < 0.1
        if low_motion_now:
            self._low_motion_steps += 1
        else:
            self._low_motion_steps = 0
        stall_done = self._episode_steps >= self.min_episode_steps and self._low_motion_steps >= self.done_hold_steps

        if self.raw_mode:
            # Delegate all reward/termination logic to the task wrapper.
            # Return only the action-smoothness penalty so it remains in scope
            # for wrappers that log it via info["action_penalty"].
            action_penalty = self.penalty_action_delta_weight * float(np.mean(np.square(self._last_action_delta)))
            return -action_penalty, stall_done

        # Standard drift-mode reward: speed progress + yaw + rear-slip.
        slip_rear_avg = abs(float(obs[7]))
        reward = 0.0
        reward += min(speed / 60.0, 1.0)
        reward += min(yaw_rate / 2.0, 1.0)
        reward += max(0.0, 1.0 - abs(slip_rear_avg - 0.6))

        reward -= self.penalty_pitch_weight * abs(pitch)
        reward -= self.penalty_acc_g_weight * max(acc_g_long_abs, acc_g_lat_abs)
        # Quadratic action-delta penalty discourages jerky inputs.
        reward -= self.penalty_action_delta_weight * float(np.mean(np.square(self._last_action_delta)))

        if self._is_rev_match_state(payload):
            self._rev_match_steps += 1
        else:
            self._rev_match_steps = 0

        if self._is_rev_match_penalty_exempt(payload):
            self._rev_match_steps = 0
        elif self._rev_match_steps >= self.rev_match_hold_steps:
            reward -= self.penalty_rev_match_weight * float(self._rev_match_steps - self.rev_match_hold_steps + 1)

        unsafe_motion = (
            abs(pitch) >= self.unsafe_pitch_abs_threshold
            or acc_g_long_abs >= self.unsafe_acc_g_abs_threshold
            or acc_g_lat_abs >= self.unsafe_acc_g_abs_threshold
            or yaw_rate >= self.unsafe_yaw_rate_abs_threshold
        )
        if unsafe_motion:
            reward -= self.unsafe_termination_penalty
            stall_done = True
        return reward, stall_done

    def _auto_takeoff(self) -> None:
        """Drive the car out of the pit lane at the start of each episode.

        The target speed and steering are randomized slightly each reset to
        diversify the initial state distribution.
        """
        if not self.auto_exit_pit_on_reset:
            return

        import random

        # Slightly randomize exit speed and angle to diversify initial states.
        target_speed = self.pit_exit_min_speed_kmh + random.uniform(-2.0, 5.0)
        target_steer = self.pit_exit_steering + random.uniform(-0.05, 0.05)
        target_steer = float(np.clip(target_steer, -1.0, 1.0))

        try:
            started = time.perf_counter()
            while time.perf_counter() - started < self.pit_exit_timeout_sec:
                payload = self._read_payload()
                in_pit = bool(payload.get("isInPit") or payload.get("isInPitLane"))
                speed_kmh = float(payload.get("speedKmh", 0.0))

                # Exit condition: car is out of pit and has reached target speed.
                if not in_pit and speed_kmh >= target_speed:
                    break

                # Simple proportional throttle control.
                speed_err = target_speed - speed_kmh
                throttle = self.pit_exit_throttle
                if speed_err > 10.0:
                    throttle = min(1.0, throttle * 1.5)
                elif speed_err < 0.0:
                    throttle = 0.0

                self.vjoy.apply_action(
                    Action(
                        steering=target_steer,
                        throttle=float(np.clip(throttle, 0.0, 1.0)),
                        brake=self.pit_exit_brake,
                    )
                )
                time.sleep(self.interval)
        finally:
            self.vjoy.apply_action(Action(steering=0.0, throttle=0.0, brake=0.0))

    def _shift_up_once_after_reset(self) -> None:
        if not self.shift_up_on_reset:
            return

        # Read current gear to check if we are already in gear
        payload = self._read_payload()
        initial_gear = self._gear_from_payload(payload)

        # Gear values in Assetto Corsa Shared Memory: 0 = N (or R/N), 1 = 1st, 2 = 2nd...
        # If we are already in 1st gear or higher, do nothing
        if initial_gear >= 1:
            return

        self.vjoy.apply_action(Action(steering=0.0, throttle=0.0, brake=0.0, shift_up=True))
        try:
            time.sleep(self.shift_up_press_sec)
        finally:
            self.vjoy.apply_action(Action(steering=0.0, throttle=0.0, brake=0.0, shift_up=False))

        # Dynamically wait until the gear changes to 1st gear or higher
        # Timeout after 2.0 seconds to prevent hangs if the shift fails
        start_wait = time.perf_counter()
        gear_engaged = False
        while time.perf_counter() - start_wait < 2.0:
            payload = self._read_payload()
            current_gear = self._gear_from_payload(payload)
            if current_gear >= 1:  # 1st gear or higher
                gear_engaged = True
                break
            time.sleep(0.02)  # Check every 20ms

        wait_time = time.perf_counter() - start_wait
        if gear_engaged:
            print(f"[Reset Shift] Gear engaged to {current_gear} after {wait_time:.3f}s. Proceeding to takeoff.")
        else:
            print(f"[Reset Shift] Warning: Gear did not engage (stayed at {current_gear}) after {wait_time:.3f}s. Proceeding anyway.")
        
        self._shift_after_exempt_steps_left = self.rev_match_exempt_after_shift_steps

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        _ = options
        self._episode_steps = 0
        self._low_motion_steps = 0
        self._last_action = Action(steering=0.0, throttle=0.0, brake=0.0)
        self._last_action_delta = np.zeros(3, dtype=np.float32)
        self._rev_match_steps = 0
        payload_pre_reset = self._read_payload()
        self._prev_gear = self._gear_from_payload(payload_pre_reset)
        self._shift_after_exempt_steps_left = 0

        payload_pre = self._read_payload()
        coords_pre = payload_pre.get("telemetry", {}).get("core", {}).get("carCoordinates", [0.0, 0.0, 0.0])
        x_pre, z_pre = coords_pre[0], coords_pre[2]

        self.vjoy.trigger_reset()

        # Dynamically wait until the vehicle is teleported to the start position and settles (speed < 1 km/h)
        start_wait = time.perf_counter()
        settled = False
        teleported = False
        last_coords = [x_pre, 0.0, z_pre]
        stable_count = 0

        # Wait at least a small amount of time to allow the trigger to register
        time.sleep(self.reset_settle_sec)

        while time.perf_counter() - start_wait < 5.0:
            try:
                payload_curr = self._read_payload()
            except Exception:
                time.sleep(0.05)
                continue

            core = payload_curr.get("telemetry", {}).get("core", {})
            curr_coords = core.get("carCoordinates", [0.0, 0.0, 0.0])
            curr_x, curr_z = curr_coords[0], curr_coords[2]
            speed_kmh = float(payload_curr.get("speedKmh", 0.0))

            # Skip loading/invalid coordinates, but mark teleported as True
            if abs(curr_x) < 0.1 and abs(curr_z) < 0.1:
                teleported = True
                stable_count = 0
                time.sleep(0.05)
                continue

            # Detect teleportation (moved more than 5 meters from pre-reset coords)
            dist_from_pre = math.sqrt((curr_x - x_pre)**2 + (curr_z - z_pre)**2)
            if dist_from_pre > 5.0:
                teleported = True

            # Calculate movement since last check to detect when car has fully stopped
            dist_from_last = math.sqrt((curr_x - last_coords[0])**2 + (curr_z - last_coords[2])**2)
            last_coords = curr_coords

            if dist_from_last < 0.05 and speed_kmh < 1.0:
                # If we detected teleportation OR enough time has passed (cooldown/fallback for same-spot reset)
                if teleported or (time.perf_counter() - start_wait > 1.5):
                    stable_count += 1
                    if stable_count >= 3:  # Stable for ~150ms
                        settled = True
                        break
            else:
                stable_count = 0

            time.sleep(0.05)

        wait_time = time.perf_counter() - start_wait
        if settled:
            print(f"[Reset Settle] Vehicle settled at {last_coords[0]:.2f}, {last_coords[2]:.2f} after {wait_time:.3f}s. Teleported: {teleported}")
        else:
            print(f"[Reset Settle] Warning: Vehicle did not settle within 5.0s. Proceeding anyway. Teleported: {teleported}")

        self._shift_up_once_after_reset()
        self._auto_takeoff()
        payload = self._read_payload()
        self._prev_gear = self._gear_from_payload(payload)
        obs = payload_to_observation(payload)
        info = {"payload": payload}
        return obs, info

    def step(self, action: np.ndarray):
        loop_started = time.perf_counter()
        applied_action = self._rate_limited_action(action)
        self.vjoy.apply_action(applied_action)

        sleep_to_rate(loop_started, self.interval)

        payload = self._read_payload()
        obs = payload_to_observation(payload)
        self._episode_steps += 1
        reward, terminated = self._compute_reward_done(obs, payload)
        truncated = False

        info = {
            "payload": payload,
            "applied_action": {
                "steering": applied_action.steering,
                "throttle": applied_action.throttle,
                "brake": applied_action.brake,
            },
            "applied_action_delta": self._last_action_delta.tolist(),
            "action_penalty": self.penalty_action_delta_weight * float(np.mean(np.square(self._last_action_delta))),
        }
        return obs, reward, terminated, truncated, info

    def close(self):
        try:
            self.vjoy.release_all_inputs()
        except Exception:
            pass
        if self._shm_physics is not None:
            self._shm_physics.close()
            self._shm_physics = None
        if self._shm_graphics is not None:
            self._shm_graphics.close()
            self._shm_graphics = None
        if self._shm_static is not None:
            self._shm_static.close()
            self._shm_static = None
