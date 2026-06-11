import unittest
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ac_core.envs.wrappers.drift_circle import DriftCircleWrapper


class DummyEnv(gym.Env):
    """テスト用のダミー環境。"""

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)
        self.track_spline_length = 1000.0
        self.circle_center = (0.0, 0.0)

    def _read_payload(self):
        return {
            "telemetry": {
                "core": {"carCoordinates": [0.0, 0.0, 0.0]},
                "phaseB": {"heading": 0.0},
            }
        }

    def reset(self, **kwargs):
        obs = np.zeros(9, dtype=np.float32)
        info = {"payload": self._read_payload()}
        return obs, info

    def step(self, action):
        # obs: 0=speedKmh, 5=steerAngle, 6=yaw_rate, 7=slip_rear_avg, 8=lateral_velocity
        obs = np.zeros(9, dtype=np.float32)
        obs[0] = 30.0  # speed_kmh
        obs[5] = 100.0  # steerAngle (countersteer test)
        obs[6] = 1.0  # yaw_rate
        obs[7] = 0.5  # slip_rear_avg
        obs[8] = -2.0  # lateral_velocity (drift)
        reward = 0.0
        terminated = False
        truncated = False
        info = {
            "action_penalty": 0.0,
            "payload": {
                "telemetry": {
                    "core": {"carCoordinates": [1.0, 0.0, 2.0]},
                    "phaseB": {"heading": 0.1},
                }
            }
        }
        return obs, reward, terminated, truncated, info


class TestDriftCircleWrapper(unittest.TestCase):

    def test_drift_circle_wrapper(self):
        env = DummyEnv()
        wrapper = DriftCircleWrapper(env, randomize=False)

        # 観測空間は拡張されず 9D (extend_observation=False)
        self.assertEqual(wrapper.observation_space.shape[0], 9)

        # Reset時の動作確認
        obs, info = wrapper.reset()
        self.assertEqual(len(obs), 9)

        # Step時の動作確認
        action = np.array([0.0, 0.5, 0.0])  # throttle = 0.5
        obs, reward, terminated, truncated, info = wrapper.step(action)

        self.assertEqual(len(obs), 9)
        self.assertIn("tracking", info)
        self.assertIn("drift_angle_reward", info)
        self.assertIn("countersteer_reward", info)


if __name__ == "__main__":
    unittest.main()
