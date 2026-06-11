import unittest
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ac_core.envs.wrappers.normalize_obs import NormalizeObservationWrapper


class DummyEnv(gym.Env):

    def __init__(self, obs_dim: int):
        super().__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        # Mock preview_distances if tracking
        if obs_dim > 11:
            self.preview_distances = (10.0, 20.0, 40.0, 80.0, 160.0)


class TestNormalizeObservationWrapper(unittest.TestCase):

    def test_normalize_9d(self):
        env = DummyEnv(9)
        wrapper = NormalizeObservationWrapper(env)
        self.assertEqual(wrapper.observation_space.shape[0], 9)

        # Raw speed = 100km/h -> normalized = 1.0
        obs = np.array([100.0, 7000.0, 6.0, 1.0, 0.0, 450.0, 3.0, 2.0, 10.0], dtype=np.float32)
        norm_obs = wrapper.observation(obs)
        expected = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(norm_obs, expected, rtol=1e-5)

    def test_normalize_11d(self):
        env = DummyEnv(11)
        wrapper = NormalizeObservationWrapper(env)
        self.assertEqual(wrapper.observation_space.shape[0], 11)

        obs = np.array([100.0, 7000.0, 6.0, 1.0, 0.0, 450.0, 3.0, 2.0, 10.0, 50.0, 35.0], dtype=np.float32)
        norm_obs = wrapper.observation(obs)
        expected = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(norm_obs, expected, rtol=1e-5)

    def test_normalize_31d(self):
        env = DummyEnv(31)
        wrapper = NormalizeObservationWrapper(env)
        self.assertEqual(wrapper.observation_space.shape[0], 31)

        # Build raw observation for 31D
        # 9D base + 2D (cte=5.0, heading_err=1.0) + 5 * [dx, dz, left, right]
        # values chosen to yield 1.0 normalized value
        # dx scaling: 1.0 / max(2.0, dist * 0.5)
        # dz scaling: 1.0 / dist
        # left/right scaling: 1.0 / 10.0
        base = [100.0, 7000.0, 6.0, 1.0, 0.0, 450.0, 3.0, 2.0, 10.0]
        tracking = [5.0, 1.0]
        preview = []
        preview_dists = [10.0, 20.0, 40.0, 80.0, 160.0]
        for dist in preview_dists:
            dx = max(2.0, dist * 0.5)
            dz = dist
            left = 10.0
            right = 10.0
            preview.extend([dx, dz, left, right])

        obs = np.array(base + tracking + preview, dtype=np.float32)
        norm_obs = wrapper.observation(obs)
        expected = np.ones(31, dtype=np.float32)
        expected[4] = 0.0  # brake is 0.0
        np.testing.assert_allclose(norm_obs, expected, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
