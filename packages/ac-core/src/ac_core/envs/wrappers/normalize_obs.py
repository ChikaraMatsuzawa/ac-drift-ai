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
#
# Generalization mode appends:
#   9: target_speed_kmh (20–50 km/h)
#  10: target_radius_m  (15–35 m)

_BASE_OBS_SCALES = np.array(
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

_TARGET_OBS_SCALES = np.array(
    [
        1.0 / 50.0,    # target_speed_kmh → /50  (50 km/h = 1.0)
        1.0 / 35.0,    # target_radius_m → /35   (35 m = 1.0)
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

    Automatically handles 9-D (standard), 11-D (generalized), and 31-D (tracking)
    observation vectors.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        obs_dim = env.observation_space.shape[0]
        if obs_dim == len(_BASE_OBS_SCALES) + len(_TARGET_OBS_SCALES):
            # Generalization mode: 11-D observations.
            self._scales = np.concatenate([_BASE_OBS_SCALES, _TARGET_OBS_SCALES])
        elif obs_dim > len(_BASE_OBS_SCALES):
            # Tracking mode: 9-D + CTE + HeadingError + Preview points (e.g., 31-D).
            preview_dists = getattr(env, "preview_distances", (10.0, 20.0, 40.0, 80.0, 160.0))
            preview_scales = []
            for dist in preview_dists:
                preview_scales.extend([
                    1.0 / max(2.0, dist * 0.5), # dx
                    1.0 / dist,                 # dz
                    1.0 / 10.0,                 # wall_left
                    1.0 / 10.0,                 # wall_right
                ])
            tracking_scales = np.array([
                1.0 / 5.0,   # cte
                1.0 / 1.0,   # heading_error
            ] + preview_scales, dtype=np.float32)
            self._scales = np.concatenate([_BASE_OBS_SCALES, tracking_scales])
        else:
            # Standard mode: 9-D observations.
            self._scales = _BASE_OBS_SCALES.copy()
        # Update observation space bounds to reflect normalization
        self.observation_space = gym.spaces.Box(
            low=-_OBS_CLIP,
            high=_OBS_CLIP,
            shape=(len(self._scales),),
            dtype=np.float32,
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        scaled = obs * self._scales
        return np.clip(scaled, -_OBS_CLIP, _OBS_CLIP).astype(np.float32)
