"""Gymnasium wrapper for drift-based circular driving with curriculum learning.

The agent is rewarded for maintaining a controlled drift (rear-wheel slide)
around a circular path. Builds on the foundation of GripCircleWrapper but
replaces grip-centric rewards with drift-specific ones:
  - drift_angle_reward: rewards maintaining target rear slip angle
  - countersteer_reward: rewards appropriate counter-steering during drift

Designed to wrap OnePedalWrapper + AssettoCorsaDriftEnv.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math

from ac_core.envs.wrappers.base_tracking import BaseTrackingWrapper
from ac_core.geometry import generate_circle_waypoints

# Gravity constant for lateral-G constraint.
_GRAVITY_MS2 = 9.81


class DriftCircleWrapper(BaseTrackingWrapper):
    """
    Wrapper to train drifting on a circular path with Curriculum Learning.
    Starts with mild slip targets at low speed and gradually increases
    both speed and target slip angle.

    Generalization mode (``randomize=True``):
        Each ``reset()`` samples a new (speed, radius) pair from the configured
        ranges, keeping only combinations where the theoretical lateral
        acceleration v²/r does not exceed ``max_lateral_g * g``.  Two extra
        observations (target_speed_kmh, target_radius_m) are appended to the
        observation vector so the agent knows what goal it should pursue.
    """

    def __init__(
        self,
        env,
        target_speed_kmh: float = 50.0,
        target_radius_m: float = 20.0,
        max_steps: int = 2000,
        # --- Generalization parameters ---
        randomize: bool = False,
        speed_range: tuple[float, float] = (25.0, 45.0),
        radius_range: tuple[float, float] = (15.0, 30.0),
        max_lateral_g: float = 1.5,
        target_slip_deg: float = 15.0,
    ):
        self.max_target_speed_kmh = target_speed_kmh
        self.target_radius_m = target_radius_m
        self.max_steps = max_steps
        self.current_step = 0

        # Generalization config.
        self.randomize = randomize
        self.speed_range = speed_range
        self.radius_range = radius_range
        self.max_lateral_g = max_lateral_g

        # Curriculum state.
        # Phase 1: Start with gentle drift at low speed.
        self.current_target_speed = 20.0 if not randomize else target_speed_kmh
        self.target_slip_deg = 8.0 if not randomize else target_slip_deg
        self.max_target_slip_deg = 30.0   # degrees - final target
        self.dynamic_min_steps = 150
        self.success_steps_at_current_level = 0

        self.prev_action = np.zeros(3)

        # 円形のウェイポイントを動的に生成
        center = getattr(env.unwrapped, "circle_center", (0.0, 0.0))
        waypoints_data = generate_circle_waypoints(center, self.target_radius_m)

        # BaseTrackingWrapper の初期化
        # extend_observation=False にすることで、既存 of 9D/11D 観測の互換性を完全に保つ
        super().__init__(env, waypoints_data, extend_observation=False)

        # Extend observation space when generalization is enabled.
        if self.randomize:
            base_obs = self.env.observation_space
            low = np.concatenate([base_obs.low, np.array([0.0, 0.0], dtype=np.float32)])
            high = np.concatenate([base_obs.high, np.array([np.inf, np.inf], dtype=np.float32)])
            self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def _update_waypoints(self) -> None:
        """半径変更時に追従用ウェイポイントを再生成して更新する。"""
        center = getattr(self.env.unwrapped, "circle_center", (0.0, 0.0))
        waypoints_data = generate_circle_waypoints(center, self.target_radius_m)
        self.wp_coords = np.stack([waypoints_data["x"], waypoints_data["z"]], axis=1).astype(np.float32)
        self.wp_s = waypoints_data["spline_s"].astype(np.float32)
        self.wp_wall_left = waypoints_data["wall_left"].astype(np.float32)
        self.wp_wall_right = waypoints_data["wall_right"].astype(np.float32)
        self.wp_speed = waypoints_data["target_speed"].astype(np.float32)
        self.wp_radius = waypoints_data["radius"].astype(np.float32)
        self.wp_angles = self._calculate_wp_angles()

    def _sample_target(self, rng: np.random.Generator) -> tuple[float, float]:
        """Sample a (speed_kmh, radius_m) pair satisfying the lateral-G cap.

        Uses rejection sampling: draw uniformly from the configured rectangle
        and keep only physically feasible combinations.
        """
        for _ in range(200):
            speed = rng.uniform(self.speed_range[0], self.speed_range[1])
            radius = rng.uniform(self.radius_range[0], self.radius_range[1])
            speed_ms = speed / 3.6
            lateral_g = (speed_ms ** 2) / (radius * _GRAVITY_MS2)
            if lateral_g <= self.max_lateral_g:
                return speed, radius
        # Fallback: clamp speed to satisfy G limit at min radius.
        radius = self.radius_range[1]
        max_speed_ms = np.sqrt(self.max_lateral_g * _GRAVITY_MS2 * radius)
        speed = min(self.speed_range[1], max_speed_ms * 3.6)
        return speed, radius

    def _append_target_obs(self, obs: np.ndarray) -> np.ndarray:
        """Append [target_speed_kmh, target_radius_m] to the observation."""
        return np.concatenate([
            obs,
            np.array([self.current_target_speed, self.target_radius_m], dtype=np.float32),
        ])

    def reset(self, **kwargs):
        self.current_step = 0
        self.prev_action = np.zeros(3)

        if self.randomize:
            rng = np.random.default_rng()
            speed, radius = self._sample_target(rng)
            self.current_target_speed = speed
            self.target_radius_m = radius
            print(
                f"[Generalize Drift] New target: speed={speed:.1f} km/h, "
                f"radius={radius:.1f} m, "
                f"lateral_g={((speed/3.6)**2 / (radius * _GRAVITY_MS2)):.2f} G"
            )
            self._update_waypoints()

        obs_tuple = super().reset(**kwargs)
        if self.randomize:
            if isinstance(obs_tuple, tuple):
                obs, info = obs_tuple
                return self._append_target_obs(obs), info
            return self._append_target_obs(obs_tuple)
        return obs_tuple

    def step(self, action):
        throttle = float(action[1])
        brake = float(action[2]) if len(action) > 2 else 0.0

        obs, reward, terminated, truncated, info = super().step(action)
        self.current_step += 1

        # Respect dynamic survival quota; only allow early stop on extreme spinout.
        is_spinout = abs(float(obs[6])) > 4.0  # More lenient than grip (was 3.0)

        if terminated and self.current_step < self.dynamic_min_steps and not is_spinout:
            terminated = False

        # obs indices: 0=speedKmh, 5=steerAngle, 6=yaw_rate, 7=slip_rear_avg, 8=lateral_velocity
        speed_kmh = float(obs[0])
        steer_angle = float(obs[5])  # -1.0 to 1.0
        yaw_rate = float(obs[6])
        slip_rear_avg = float(obs[7])
        lateral_vel = float(obs[8])
        speed_ms = speed_kmh / 3.6

        # Target yaw rate for the desired circular path at current speed.
        current_target_yaw_rate = speed_ms / self.target_radius_m

        # --- Speed Reward (weight: 0.30) ---
        # Same as grip circle but with reduced weight.
        speed_reward = float(np.clip(
            1.0 - (abs(speed_kmh - self.current_target_speed) / max(1.0, self.current_target_speed)),
            0.1, 1.0
        ))

        # --- Yaw Reward (weight: 0.20) ---
        # Reward for maintaining circular motion (same as grip).
        yaw_diff = abs(abs(yaw_rate) - current_target_yaw_rate)
        yaw_reward = float(np.clip(
            1.0 - (yaw_diff / max(0.1, current_target_yaw_rate)),
            0.1, 1.0
        ))

        # --- Drift Angle Reward (weight: 0.30) ---
        # Compute rear slip angle from wheel slip values.
        # Higher slip_rear_avg means more rear-wheel sliding.
        # We want it to be near the target slip angle.
        target_slip_rad = math.radians(self.target_slip_deg)
        # slip_rear_avg is already in a useful range (0 = no slip, higher = more slip)
        # Approximate body sideslip angle from lateral velocity and forward speed
        if speed_ms > 1.0:
            body_slip_angle = abs(math.atan2(abs(lateral_vel), speed_ms))
        else:
            body_slip_angle = 0.0

        # Combine body slip and wheel slip for drift quality assessment
        # Use a Gaussian-like reward centered on target slip
        slip_error = abs(body_slip_angle - target_slip_rad)
        tolerance = target_slip_rad * 0.5  # Allow 50% deviation from target
        drift_angle_reward = float(np.clip(
            math.exp(-(slip_error ** 2) / max(0.001, 2 * tolerance ** 2)),
            0.1, 1.0
        ))

        # Bonus: penalize zero drift (we WANT some slip!)
        if body_slip_angle < math.radians(3.0) and speed_kmh > 15.0:
            drift_angle_reward *= 0.5  # Halve reward when not drifting at speed

        # --- Countersteer Reward (weight: 0.10) ---
        # In a proper drift, the steering direction opposes the yaw direction.
        # yaw_rate > 0 means turning right -> countersteer should be left (steer < 0)
        # yaw_rate < 0 means turning left -> countersteer should be right (steer > 0)
        # Normalize steer angle (-450 to 450 degrees raw) to [-1.0, 1.0] before quality evaluation
        steer_angle_normalized = steer_angle / 450.0

        if abs(yaw_rate) > 0.3 and body_slip_angle > math.radians(5.0):
            # Check if steering opposes yaw (countersteer)
            countersteer_quality = -steer_angle_normalized * np.sign(yaw_rate)
            # Scale countersteer reward so that half-lock countersteer (0.5 normalized) gives maximum 1.0 reward
            countersteer_reward = float(np.clip(countersteer_quality / 0.5, 0.0, 1.0))

            # 🚨 Аンダーステア判定：ヨーとステアが同方向（逆操舵でない）場合、ドリフト報酬をほぼ全損させてハックを防ぐ
            if countersteer_quality <= 0.0:
                drift_angle_reward *= 0.1

            # 🚨 駆動スリップ判定：後輪が空転していない場合（ただ慣性で滑っているだけ）、パワーオーバーを促すため報酬を半減
            if slip_rear_avg < 0.25:
                drift_angle_reward *= 0.5
        else:
            # At low yaw rate or low slip, don't penalize steer direction.
            countersteer_reward = 0.5

        # --- Sideslip Penalty (weight: 0.05) ---
        # Only penalize excessive sideslip (more lenient than grip)
        excessive_slip = max(0.0, body_slip_angle - math.radians(self.max_target_slip_deg + 10.0))
        sideslip_penalty = float(np.clip(excessive_slip / math.radians(20.0), 0.0, 1.0))

        # --- Weighted additive base reward ---
        base_reward = (
            speed_reward * 0.30
            + yaw_reward * 0.20
            + drift_angle_reward * 0.30
            + countersteer_reward * 0.10
            - sideslip_penalty * 0.05
        )

        # --- Curriculum advancement ---
        # Advance when drift angle is near target AND speed is maintained
        if not self.randomize:
            if (speed_reward > 0.80
                    and drift_angle_reward > 0.60
                    and self.current_target_speed < self.max_target_speed_kmh):
                self.success_steps_at_current_level += 1
                if self.success_steps_at_current_level > 1000:
                    # Increase speed by 2 km/h and slip target by 2 degrees
                    self.current_target_speed = min(
                        self.max_target_speed_kmh,
                        self.current_target_speed + 2.0
                    )
                    self.target_slip_deg = min(
                        self.max_target_slip_deg,
                        self.target_slip_deg + 1.5
                    )
                    self.dynamic_min_steps = min(self.max_steps - 100, self.dynamic_min_steps + 25)
                    self.success_steps_at_current_level = 0
                    print(
                        f"Drift Curriculum Level Up! "
                        f"Speed: {self.current_target_speed:.1f} km/h, "
                        f"Target Slip: {self.target_slip_deg:.1f} deg, "
                        f"Min Steps: {self.dynamic_min_steps}"
                    )

        # --- Simultaneous throttle+brake penalty ---
        if throttle > 0.1 and brake > 0.1:
            penalty = -0.2 * min(throttle, brake)
        else:
            penalty = 0.0

        self.prev_action = np.copy(action)

        # Always apply base env action delta penalty
        action_penalty = info.get("action_penalty", 0.0)
        custom_reward = base_reward + penalty - action_penalty

        # --- Final termination conditions ---
        termination_reason = None
        if is_spinout and not terminated:
            terminated = True
            custom_reward -= 3.0  # Lighter penalty than grip (spinouts more expected in drift)
            termination_reason = "spinout"

        if terminated and speed_kmh < 3.0:
            custom_reward -= 50.0
            termination_reason = "stall"

        if self.current_step >= self.max_steps and not terminated:
            truncated = True
            custom_reward += 50.0
            termination_reason = "completed"

        if terminated or truncated:
            print(f"[Episode End] Reason: {termination_reason} | Steps: {self.current_step}")

        # Add to info dict for logging
        info["speed_reward"] = speed_reward
        info["yaw_reward"] = yaw_reward
        info["drift_angle_reward"] = drift_angle_reward
        info["countersteer_reward"] = countersteer_reward
        info["base_reward"] = base_reward
        info["body_slip_angle_deg"] = math.degrees(body_slip_angle)
        info["target_slip_deg"] = self.target_slip_deg
        info["curriculum_target_speed"] = self.current_target_speed

        # Append target to obs when in generalization mode.
        if self.randomize:
            obs = self._append_target_obs(obs)

        return obs, custom_reward, terminated, truncated, info
