import unittest
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ac_core.envs.wrappers.base_tracking import BaseTrackingWrapper


class DummyEnv(gym.Env):
    """テスト用のダミー環境。ベースの9次元観測値とアクションを模倣。"""

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)
        # track_spline_length のモック
        self.track_spline_length = 1000.0

    def reset(self, **kwargs):
        # 9D ダミー観測
        obs = np.zeros(9, dtype=np.float32)
        # ダミーのペイロード (x=0.0, y=0.0, z=0.0, heading=0.0)
        info = {
            "payload": {
                "telemetry": {
                    "core": {"carCoordinates": [0.0, 0.0, 0.0]},
                    "phaseB": {"heading": 0.0},
                }
            }
        }
        return obs, info

    def step(self, action):
        obs = np.zeros(9, dtype=np.float32)
        reward = 0.0
        terminated = False
        truncated = False
        # ダミーのペイロード (x=1.0, y=0.0, z=2.0, heading=0.1)
        info = {
            "payload": {
                "telemetry": {
                    "core": {"carCoordinates": [1.0, 0.0, 2.0]},
                    "phaseB": {"heading": 0.1},
                }
            }
        }
        return obs, reward, terminated, truncated, info


class TestBaseTrackingWrapper(unittest.TestCase):

    def test_wrapper_observation_extension(self):
        # 1. ウェイポイントのダミーデータ作成 (直線状)
        waypoints_data = {
            "x": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "y": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "z": np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float32),
            "spline_s": np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float32),
            "wall_left": np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32),
            "wall_right": np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32),
            "target_speed": np.array([50.0, 50.0, 50.0, 50.0], dtype=np.float32),
            "radius": np.array([999.0, 999.0, 999.0, 999.0], dtype=np.float32),
        }

        env = DummyEnv()
        # プレビュー距離を短く設定してテスト (10m, 20m)
        # 元の 9D + CTE(1D) + HeadingError(1D) + 2点 * 4D (dx, dz, left, right) = 19D
        wrapper = BaseTrackingWrapper(env, waypoints_data, preview_distances=(10.0, 20.0))

        # 観測空間の次元確認
        self.assertEqual(wrapper.observation_space.shape[0], 19)

        # 2. Reset時の動作確認
        obs, info = wrapper.reset()
        self.assertEqual(len(obs), 19)
        # 最初は 0,0 にいるので、CTE=0, HeadingError=0
        self.assertAlmostEqual(obs[9], 0.0)  # CTE
        self.assertAlmostEqual(obs[10], 0.0)  # HeadingError

        # 3. Step時の動作確認 (carCoordinates=[1.0, 0.0, 2.0], heading=0.1)
        # 直線 [0,0] -> [0,10] に対し、右側に 1m ずれているので CTE = 1.0
        # コース角度は 0.0 (北向き)。headingは 0.1。よって heading_err = 0.1
        action = np.array([0.0, 0.0, 0.0])
        obs, reward, terminated, truncated, info = wrapper.step(action)

        self.assertEqual(len(obs), 19)
        self.assertAlmostEqual(obs[9], 1.0, places=5)  # CTE
        self.assertAlmostEqual(obs[10], 0.1, places=5)  # HeadingError

        # info["tracking"] の確認
        self.assertIn("tracking", info)
        self.assertAlmostEqual(info["tracking"]["cte"], 1.0, places=5)
        self.assertAlmostEqual(info["tracking"]["heading_error"], 0.1, places=5)
        self.assertEqual(info["tracking"]["nearest_wp_idx"], 0)

    def test_wrapper_without_observation_extension(self):
        waypoints_data = {
            "x": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "y": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "z": np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float32),
            "spline_s": np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float32),
            "wall_left": np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32),
            "wall_right": np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32),
            "target_speed": np.array([50.0, 50.0, 50.0, 50.0], dtype=np.float32),
            "radius": np.array([999.0, 999.0, 999.0, 999.0], dtype=np.float32),
        }

        env = DummyEnv()
        wrapper = BaseTrackingWrapper(env, waypoints_data, extend_observation=False)

        # 観測空間は拡張されず 9D
        self.assertEqual(wrapper.observation_space.shape[0], 9)

        # Reset時の動作確認
        obs, info = wrapper.reset()
        self.assertEqual(len(obs), 9)

        # Step時の動作確認
        action = np.array([0.0, 0.0, 0.0])
        obs, reward, terminated, truncated, info = wrapper.step(action)

        self.assertEqual(len(obs), 9)
        self.assertAlmostEqual(info["tracking"]["cte"], 1.0, places=5)
        self.assertAlmostEqual(info["tracking"]["heading_error"], 0.1, places=5)


if __name__ == "__main__":
    unittest.main()
