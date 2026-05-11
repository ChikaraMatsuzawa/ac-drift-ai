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

        # 1. Speed Reward (Exponential)
        speed_reward = float(np.exp(-((speed_kmh - self.target_speed_kmh)**2) / 50.0))
        
        # 2. Straightness Reward (Encourage zero yaw, lateral velocity and steering)
        # We use exponentials to have a sharp peak at zero.
        yaw_reward = float(np.exp(-(yaw_rate**2) / 0.05))
        lat_v_reward = float(np.exp(-(lateral_vel**2) / 0.1))
        steer_reward = float(np.exp(-(steer**2) / 0.02))
        
        # 3. Weighted Base Reward
        base_reward = (speed_reward * 0.5) + (yaw_reward * 0.2) + (lat_v_reward * 0.2) + (steer_reward * 0.1)

        # 4. Action Penalties (pass through from base env)
        custom_reward = base_reward
        if reward < 0:
            custom_reward += float(reward)

        # 5. Termination Logic
        # Terminate if we stop or spin/turn too much
        is_spinout = abs(yaw_rate) > 2.0
        is_stopped = speed_kmh < 10.0 and self.current_step > 50
        
        if (is_spinout or is_stopped) and not terminated:
            terminated = True
            custom_reward -= 10.0

        if self.current_step >= self.max_steps and not terminated:
            truncated = True
            custom_reward += 50.0

        # Info for logging
        info["speed_reward"] = speed_reward
        info["yaw_reward"] = yaw_reward
        info["base_reward"] = base_reward
        info["target_speed_kmh"] = self.target_speed_kmh

        return obs, custom_reward, terminated, truncated, info
