import gymnasium as gym
import numpy as np


# Observation order matches OBSERVATION_KEYS in ac_core.observation:
#   0: speedKmh       (0–200+ km/h)
#   1: rpms           (0–9000 RPM)
#   2: gear           (0–6)
#   3: gas            (0–1)
#   4: brake          (0–1)
#   5: steerAngle     (-450–+450 degrees in AC)
#   6: yaw_rate       (roughly -5 to +5 rad/s)
#   7: slip_rear_avg  (0–2+)
#   8: lateral_velocity (-10–+10 m/s)

_OBS_SCALES = np.array(
    [
        1.0 / 100.0,   # speedKmh → /100  (so 100 km/h = 1.0)
        1.0 / 7000.0,  # rpms → /7000  (typical redline ~7000)
        1.0 / 6.0,     # gear → /6
        1.0,           # gas already 0-1
        1.0,           # brake already 0-1
        1.0 / 450.0,   # steerAngle → /450
        1.0 / 3.0,     # yaw_rate → /3
        1.0 / 2.0,     # slip_rear_avg → /2
        1.0 / 10.0,    # lateral_velocity → /10
    ],
    dtype=np.float32,
)

_OBS_CLIP = 3.0  # Clip to ±3 sigma equivalent to prevent outlier explosions


class NormalizeObservationWrapper(gym.ObservationWrapper):
    """
    Scales raw AC observations to a roughly [-1, 1] range so that all
    features contribute equally to the neural network inputs.

    Normalization is done via fixed per-feature scale constants derived
    from known sensor ranges — no running statistics required, making it
    safe for real-time training with a live simulator.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        # Update observation space bounds to reflect normalization
        n = len(_OBS_SCALES)
        self.observation_space = gym.spaces.Box(
            low=-_OBS_CLIP,
            high=_OBS_CLIP,
            shape=(n,),
            dtype=np.float32,
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        scaled = obs * _OBS_SCALES
        return np.clip(scaled, -_OBS_CLIP, _OBS_CLIP).astype(np.float32)
