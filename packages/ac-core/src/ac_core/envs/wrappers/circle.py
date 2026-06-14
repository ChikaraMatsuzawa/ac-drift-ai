"""Gymnasium wrapper for grip-based circular driving with curriculum learning.

The agent is initially rewarded for maintaining a slow, stable circular path.
As it masters each speed level the curriculum automatically raises the target,
progressing toward the maximum configured speed.

When ``randomize=True`` (generalization mode), the target speed and radius are
sampled uniformly at random on each ``reset()`` from the configured ranges,
subject to a lateral-G constraint (default ≤ 1.0 G).  The observation vector
is extended by two elements (target_speed_kmh, target_radius_m) so the policy
can condition on the current goal.  Curriculum logic is bypassed in this mode.

Designed to wrap OnePedalWrapper + AssettoCorsaDriftEnv.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ac_core.envs.wrappers.base_tracking import BaseTrackingWrapper
from ac_core.geometry import generate_circle_waypoints

# Gravity constant for lateral-G constraint.
_GRAVITY_MS2 = 9.81


class GripCircleWrapper(BaseTrackingWrapper):
    """Wrapper to train grip circular driving with Curriculum Learning.

    Starts at low speed and increases as the agent masters it.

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
        target_speed_kmh: float = 40.0,
        target_radius_m: float = 20.0,
        max_steps: int = 2000,
        # --- Generalization parameters ---
        randomize: bool = False,
        speed_range: tuple[float, float] = (20.0, 50.0),
        radius_range: tuple[float, float] = (15.0, 35.0),
        max_lateral_g: float = 1.0,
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

        # Curriculum state (only used when randomize=False).
        self.current_target_speed = 15.0 if not randomize else target_speed_kmh
        self.dynamic_min_steps = 150  # Minimum survival steps; grows with speed.
        self.success_steps_at_current_speed = 0

        self.prev_action = np.zeros(3)

        # 円形のウェイポイントを動的に生成
        center = getattr(env.unwrapped, "circle_center", (0.0, 0.0))
        waypoints_data = generate_circle_waypoints(center, self.target_radius_m)

        # BaseTrackingWrapper の初期化
        # extend_observation=False にすることで、既存の 9D/11D 観測の互換性を完全に保つ
        super().__init__(env, waypoints_data, extend_observation=False)

        # Extend observation space when generalization is enabled.
        if self.randomize:
            base_obs = self.env.observation_space
            low = np.concatenate([base_obs.low, np.array([0.0, 0.0], dtype=np.float32)])
            high = np.concatenate([base_obs.high, np.array([np.inf, np.inf], dtype=np.float32)])
            self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    # --- Internal helpers ---------------------------------------------------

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
        and keep only physically feasible combinations.  With typical ranges
        (20-50 km/h, 15-35 m) most draws are valid, so this terminates fast.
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

    # --- Gymnasium interface ------------------------------------------------

    def reset(self, **kwargs):
        self.current_step = 0
        self.prev_action = np.zeros(3)

        if self.randomize:
            rng = np.random.default_rng()
            speed, radius = self._sample_target(rng)
            self.current_target_speed = speed
            self.target_radius_m = radius
            print(
                f"[Generalize] New target: speed={speed:.1f} km/h, "
                f"radius={radius:.1f} m, "
                f"lateral_g={((speed/3.6)**2 / (radius * _GRAVITY_MS2)):.2f} G"
            )
            self._update_waypoints()

        obs_tuple = super().reset(**kwargs)
        if self.randomize:
            # reset returns (obs, info)
            if isinstance(obs_tuple, tuple):
                obs, info = obs_tuple
                return self._append_target_obs(obs), info
            return self._append_target_obs(obs_tuple)
        return obs_tuple

    def step(self, action):
        throttle = float(action[1])
        brake = float(action[2]) if len(action) > 2 else 0.0

        # Step the environment via BaseTrackingWrapper
        obs, reward, terminated, truncated, info = super().step(action)
        self.current_step += 1

        # Respect the dynamic survival quota; only allow early stop on spinout.
        is_spinout = abs(float(obs[6])) > 3.0

        if terminated and self.current_step < self.dynamic_min_steps and not is_spinout:
            terminated = False

        # obs indices: 0=speedKmh, 6=yaw_rate, 7=slip_rear_avg, 8=lateral_velocity
        speed_kmh = float(obs[0])
        yaw_rate = float(obs[6])
        slip_rear_avg = float(obs[7])
        lateral_vel = float(obs[8])
        speed_ms = speed_kmh / 3.6

        # Target yaw rate for the desired circular path at current speed.
        current_target_yaw_rate = speed_ms / self.target_radius_m

        # Normalised rewards clipped to [0.1, 1.0] to avoid zero gradients.
        speed_reward = float(np.clip(1.0 - (abs(speed_kmh - self.current_target_speed) / max(1.0, self.current_target_speed)), 0.1, 1.0))
        yaw_diff = abs(abs(yaw_rate) - current_target_yaw_rate)
        yaw_reward = float(np.clip(1.0 - (yaw_diff / max(0.1, current_target_yaw_rate)), 0.1, 1.0))
        grip_reward = float(np.clip(1.0 - (abs(slip_rear_avg) / 2.0), 0.1, 1.0))
        sideslip_penalty = float(np.clip(abs(lateral_vel) / max(1.0, speed_ms), 0.0, 1.0))

        # Weighted additive base reward.
        base_reward = (speed_reward * 0.6) + (yaw_reward * 0.2) + (grip_reward * 0.2)
        base_reward -= sideslip_penalty * 0.1

        # Curriculum advancement (only in non-generalization mode).
        if not self.randomize and speed_reward > 0.85 and self.current_target_speed < self.max_target_speed_kmh:
            self.success_steps_at_current_speed += 1
            if self.success_steps_at_current_speed > 800: # Mastery required: ~80 seconds of good driving
                self.current_target_speed = min(self.max_target_speed_kmh, self.current_target_speed + 1.0)
                self.dynamic_min_steps = min(self.max_steps - 100, self.dynamic_min_steps + 25)
                self.success_steps_at_current_speed = 0
                print(f"Curriculum Level Up! Speed: {self.current_target_speed:.1f} km/h, Min Steps: {self.dynamic_min_steps}")

        # Simultaneous throttle+brake penalty (prevents torque fighting).
        if throttle > 0.1 and brake > 0.1:
            penalty = -0.2 * min(throttle, brake)
        else:
            penalty = 0.0

        self.prev_action = np.copy(action)
        # 常にベース環境のアクション差分ペナルティを反映させる
        action_penalty = info.get("action_penalty", 0.0)
        custom_reward = base_reward + penalty - action_penalty

        # Final termination conditions.
        termination_reason = None
        if is_spinout and not terminated:
            terminated = True
            custom_reward -= 5.0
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
        info["grip_reward"] = grip_reward
        info["base_reward"] = base_reward
        info["curriculum_target_speed"] = self.current_target_speed
        info["dynamic_min_steps"] = float(self.dynamic_min_steps)
        info["target_radius_m"] = self.target_radius_m

        # Append target to obs when in generalization mode.
        if self.randomize:
            obs = self._append_target_obs(obs)

        return obs, custom_reward, terminated, truncated, info
