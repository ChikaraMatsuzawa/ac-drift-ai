"""Gymnasium wrapper for grip-based circular driving with curriculum learning.

The agent is initially rewarded for maintaining a slow, stable circular path.
As it masters each speed level the curriculum automatically raises the target,
progressing toward the maximum configured speed.

Designed to wrap OnePedalWrapper + AssettoCorsaDriftEnv.
"""
import gymnasium as gym
import numpy as np

class GripCircleWrapper(gym.Wrapper):
    """
    Wrapper to train grip circular driving with Curriculum Learning.
    Starts at low speed and increases as the agent masters it.
    """
    
    def __init__(self, env, target_speed_kmh: float = 40.0, target_radius_m: float = 20.0, max_steps: int = 2000):
        super().__init__(env)
        self.max_target_speed_kmh = target_speed_kmh
        self.target_radius_m = target_radius_m
        self.max_steps = max_steps
        self.current_step = 0
        
        # Curriculum state.
        self.current_target_speed = 15.0
        self.dynamic_min_steps = 150  # Minimum survival steps; grows with speed.
        self.success_steps_at_current_speed = 0
        
        self.prev_action = np.zeros(3)

    def reset(self, **kwargs):
        self.current_step = 0
        self.prev_action = np.zeros(3)
        return self.env.reset(**kwargs)

    def step(self, action):
        throttle = float(action[1])
        brake = float(action[2]) if len(action) > 2 else 0.0

        # Step the environment
        obs, reward, terminated, truncated, info = self.env.step(action)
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

        # Curriculum advancement: promote speed target after sustained mastery.
        if speed_reward > 0.85 and self.current_target_speed < self.max_target_speed_kmh:
            self.success_steps_at_current_speed += 1
            if self.success_steps_at_current_speed > 2000: # Mastery required: ~200 seconds of good driving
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
        # Pass through any negative base-env signal (e.g. action-delta penalty).
        if reward < 0:
            penalty += float(reward)

        custom_reward = base_reward + penalty

        # Final termination conditions.
        if is_spinout and not terminated:
            terminated = True
            custom_reward -= 5.0

        if terminated and speed_kmh < 3.0:
            custom_reward -= 50.0

        if self.current_step >= self.max_steps and not terminated:
            truncated = True
            custom_reward += 50.0 

        # Add to info dict for logging
        info["speed_reward"] = speed_reward
        info["yaw_reward"] = yaw_reward
        info["grip_reward"] = grip_reward
        info["base_reward"] = base_reward
        info["curriculum_target_speed"] = self.current_target_speed
        info["dynamic_min_steps"] = float(self.dynamic_min_steps)

        return obs, custom_reward, terminated, truncated, info
