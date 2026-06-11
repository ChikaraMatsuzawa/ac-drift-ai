import unittest
import numpy as np
from ac_core.geometry import (
    calculate_cte,
    calculate_heading_error,
    find_nearest_waypoint,
    global_to_local,
)


class TestGeometry(unittest.TestCase):

    def test_find_nearest_waypoint(self):
        waypoints = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        car_pos = np.array([1.9, 2.1])

        # 全探索
        idx = find_nearest_waypoint(car_pos, waypoints)
        self.assertEqual(idx, 2)

        # 局所探索
        idx_local = find_nearest_waypoint(car_pos, waypoints, last_idx=1, search_window=2)
        self.assertEqual(idx_local, 2)

    def test_calculate_cte(self):
        w_near = np.array([0.0, 0.0])
        w_next = np.array([0.0, 10.0])  # 北向き (Zプラス) の直線

        # 直線に対して右側 (Xプラス) にいる場合 (CTE > 0)
        car_pos_right = np.array([2.0, 5.0])
        cte = calculate_cte(car_pos_right, w_near, w_next)
        self.assertTrue(cte > 0.0)
        self.assertAlmostEqual(cte, 2.0)

        # 直線に対して左側 (Xマイナス) にいる場合 (CTE < 0)
        car_pos_left = np.array([-3.0, 5.0])
        cte_l = calculate_cte(car_pos_left, w_near, w_next)
        self.assertTrue(cte_l < 0.0)
        self.assertAlmostEqual(cte_l, -3.0)

    def test_calculate_heading_error(self):
        # 車両が北向き (0.0)、コースが北東向き (pi/4) -> 誤差は -pi/4
        err = calculate_heading_error(0.0, np.pi / 4)
        self.assertAlmostEqual(err, -np.pi / 4)

        # 境界値の正規化テスト
        err_norm = calculate_heading_error(np.pi, -np.pi)
        self.assertAlmostEqual(err_norm, 0.0)

    def test_global_to_local(self):
        # 車両が北向き (0.0)、目標点が右前方 (X=2, Z=5)
        car_pos = np.array([0.0, 0.0])
        target_pos = np.array([2.0, 5.0])

        local = global_to_local(car_pos, 0.0, target_pos)
        self.assertAlmostEqual(local[0], 2.0)  # dx (右に2m)
        self.assertAlmostEqual(local[1], 5.0)  # dz (前に5m)

        # 車両が東向き (pi/2)、目標点が北向き (X=2, Z=5)
        # 東向き車両から見て、グローバルX=2 (東) は「前方2m」、グローバルZ=5 (北) は「左に5m」
        # よって dx = -5.0, dz = 2.0
        local_east = global_to_local(car_pos, np.pi / 2, target_pos)
        self.assertAlmostEqual(local_east[0], -5.0)
        self.assertAlmostEqual(local_east[1], 2.0)


if __name__ == "__main__":
    unittest.main()
