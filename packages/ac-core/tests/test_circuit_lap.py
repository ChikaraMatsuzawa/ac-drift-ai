import unittest
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ac_core.envs.wrappers.circuit_lap import CircuitLapWrapper


class DummyEnv(gym.Env):

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)
        self.track_spline_length = 1000.0

    def _read_payload(self):
        return {
            "telemetry": {
                "core": {
                    "carCoordinates": [0.0, 0.0, 0.0],
                    "normalizedCarPosition": 0.0,
                    "accG": [0.0, 0.0, 0.0],
                },
                "phaseB": {
                    "heading": 0.0,
                    "pitch": 0.0,
                },
            }
        }

    def reset(self, **kwargs):
        obs = np.zeros(9, dtype=np.float32)
        info = {"payload": self._read_payload()}
        return obs, info

    def step(self, action):
        obs = np.zeros(9, dtype=np.float32)
        reward = 0.0
        terminated = False
        truncated = False
        info = {
            "action_penalty": 0.01,
            "payload": {
                "telemetry": {
                    "core": {
                        "carCoordinates": [1.0, 0.0, 2.0],
                        "normalizedCarPosition": 0.01,  # 0.01 進んだ
                        "accG": [0.1, 0.0, 0.2],
                    },
                    "phaseB": {
                        "heading": 0.05,
                        "pitch": 0.01,
                    },
                }
            },
        }
        return obs, reward, terminated, truncated, info


class TestCircuitLapWrapper(unittest.TestCase):

    def test_circuit_lap_wrapper(self):
        # 1. ダミーウェイポイントデータの定義
        # x, y, z, spline_s, wall_left, wall_right, target_speed, radius
        import tempfile
        import os

        # 一時的な CSV ファイルを作成してパスを渡す
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".csv") as temp_csv:
            temp_csv.write("x,y,z,spline_s,wall_left,wall_right,target_speed,radius\n")
            temp_csv.write("0.0,0.0,0.0,0.0,5.0,5.0,50.0,999.0\n")
            temp_csv.write("0.0,0.0,10.0,10.0,5.0,5.0,50.0,999.0\n")
            temp_csv.write("0.0,0.0,20.0,20.0,5.0,5.0,50.0,999.0\n")
            temp_csv.close()

            try:
                env = DummyEnv()
                # プレビュー点数は5個 (10m, 20m, 40m, 80m, 160m)
                # 拡張観測: 9D (base) + 2D (cte, heading) + 5 * 4D (dx, dz, left, right) = 31D
                wrapper = CircuitLapWrapper(env, temp_csv.name, max_steps=100)

                # 観測空間の確認
                self.assertEqual(wrapper.observation_space.shape[0], 31)

                # Reset
                obs, info = wrapper.reset()
                self.assertEqual(len(obs), 31)

                # Step 1
                action = np.array([0.0, 0.5, 0.0])
                obs, reward, terminated, truncated, info = wrapper.step(action)

                self.assertEqual(len(obs), 31)
                self.assertFalse(terminated)

                # 進行度報酬 = delta_pos(0.01) * track_length(1000) = 10.0
                # CTEペナルティ, Headingペナルティ, action_penalty などを差し引く
                # CTE=1.0 -> 0.05 * 1^2 = 0.05
                # Heading=0.05 -> 0.5 * 0.05^2 = 0.00125
                # action_penalty = 0.01
                # 期待される報酬 = 10.0 - 0.05 - 0.00125 - 0.01 = 9.93875
                self.assertAlmostEqual(reward, 9.93875, places=5)
                self.assertIn("lap_tracking", info)
                self.assertAlmostEqual(info["lap_tracking"]["progress_meters"], 10.0)

            finally:
                os.unlink(temp_csv.name)


if __name__ == "__main__":
    unittest.main()
