"""Action wrapper that reduces the action space to throttle only.

Steering and brake are fixed to zero, leaving a 1-D action space.  This is
the simplest possible longitudinal-control task and serves as the starting
point for the straight-line cruising curriculum.
"""
import gymnasium as gym
import numpy as np

class ThrottleOnlyWrapper(gym.ActionWrapper):
    """
    Wrapper to limit action space to throttle only.
    Steering and Brake are fixed to 0.0.
    Action space: [1] (throttle 0.0 to 1.0)
    """
    def __init__(self, env):
        super().__init__(env)
        # Scalar action space: throttle ∈ [0, 1].
        self.action_space = gym.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)

    def action(self, action):
        # action[0] is throttle (0.0 to 1.0)
        throttle = float(np.clip(action[0], 0.0, 1.0))
        
        # [steering, throttle, brake]
        return np.array([0.0, throttle, 0.0], dtype=np.float32)
