"""Gymnasium wrapper that shapes rewards for constant-speed straight-line driving.

Designed to wrap ThrottleOnlyWrapper + AssettoCorsaDriftEnv(raw_mode=True).
The base env emits only the action-smoothness penalty; this wrapper owns
all speed and directional reward shaping.
"""
import gymnasium as gym
import numpy as np

class StraightLineWrapper(gym.Wrapper):
    """
    Wrapper to train constant speed straight driving.
    Focuses on speed maintenance and minimizing yaw/lateral movement.
    """
    
    def __init__(self, env, target_speed_kmh: float = 40.0, max_steps: int = 2000):
        super().__init__(env)
        self.target_speed_kmh = target_speed_kmh
        self.max_steps = max_steps
        self.current_step = 0

    def reset(self, **kwargs):
        self.current_step = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.current_step += 1

        # 0:speedKmh, 5:steerAngle, 6:yaw_rate, 8:lateral_velocity
        speed_kmh = float(obs[0])
        steer = float(obs[5])
        yaw_rate = float(obs[6])
        lateral_vel = float(obs[8])

        # 1. Speed reward — Gaussian bell centred on target speed.
        # Sigma=10 gives a sharp peak while still rewarding near-target speeds.
        sigma = 10.0
        speed_reward = float(np.exp(-0.5 * ((speed_kmh - self.target_speed_kmh) / sigma) ** 2))
        
        # 2. Yaw reward — penalise any rotation around the vertical axis.
        yaw_reward = float(np.exp(-0.5 * (yaw_rate / 0.5) ** 2))

        # 3. Combine: speed dominates (80%), direction is secondary (20%).
        custom_reward = speed_reward * 0.8 + yaw_reward * 0.2
        
        # 4a. Low-speed penalty — discourages stopping while not yet stalled.
        if speed_kmh < 10.0:
            low_speed_penalty = 0.5 * (1.0 - speed_kmh / 10.0)
            custom_reward -= low_speed_penalty
        
        # 4b. Overspeed penalty — heavy but no termination, so the agent
        #     learns to brake rather than simply dying.
        if speed_kmh > 60.0:
            overspeed_penalty = 1.0 + (speed_kmh - 60.0) * 0.1
            custom_reward -= overspeed_penalty

        # 5. Termination logic: spin-out or prolonged standstill.
        is_spinout = abs(yaw_rate) > 2.0
        is_stopped = speed_kmh < 5.0 and self.current_step > 150
        
        if (is_spinout or is_stopped) and not terminated:
            terminated = True

        if self.current_step >= self.max_steps and not terminated:
            truncated = True

        # 6. Sum wrapper reward with base env reward (action-smoothness penalty).
        final_reward = custom_reward + reward

        # Info for logging
        info["speed_reward"] = speed_reward
        info["yaw_reward"] = yaw_reward
        info["action_penalty"] = info.get("action_penalty", 0.0)
        info["base_reward"] = custom_reward
        info["target_speed_kmh"] = self.target_speed_kmh

        return obs, final_reward, terminated, truncated, info
