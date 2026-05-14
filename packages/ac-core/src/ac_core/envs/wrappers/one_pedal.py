"""Action wrapper that merges throttle and brake into a single signed axis.

Reduces the 3-D action space [steer, gas, brake] to 2-D [steer, accel_brake]
where positive values apply throttle and negative values apply brake.
This halves the longitudinal action dimensionality for grip-cornering tasks.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class OnePedalWrapper(gym.ActionWrapper):
    """
    ActionWrapper to consolidate throttle and brake into a single longitudinal axis.
    Reduces action space from 3D (steer, gas, brake) to 2D (steer, accel_brake).
    
    accel_brake > 0: Throttle
    accel_brake < 0: Brake
    """
    
    def __init__(self, env):
        super().__init__(env)
        
        # New 2-D action space: [steer ∈ [-1,1], accel_brake ∈ [-1,1]].
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

    def action(self, action):
        steer = float(action[0])
        pedal = float(action[1])  # >0 → throttle, <0 → brake
        
        if pedal >= 0:
            gas = pedal
            brake = 0.0
        else:
            gas = 0.0
            brake = abs(pedal)
            
        # Expand back to the base env's 3-D [steer, gas, brake] format.
        return np.array([steer, gas, brake], dtype=np.float32)
