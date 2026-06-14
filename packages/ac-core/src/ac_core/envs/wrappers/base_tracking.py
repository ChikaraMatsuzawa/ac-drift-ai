import csv
import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ac_core.geometry import (
    calculate_cte,
    calculate_heading_error,
    find_nearest_waypoint,
    global_to_local,
)


def load_waypoints_csv(filepath: str) -> dict[str, np.ndarray]:
    """pandasを使わずにCSVからウェイポイントデータを高速ロードするヘルパー関数。

    Args:
        filepath (str): CSVファイルのパス

    Returns:
        dict[str, np.ndarray]: 各カラムのNumPy配列を格納した辞書
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Waypoint file not found: {filepath}")

    data = {
        "x": [],
        "y": [],
        "z": [],
        "spline_s": [],
        "wall_left": [],
        "wall_right": [],
        "target_speed": [],
        "radius": [],
    }

    with open(filepath, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data["x"].append(float(row["x"]))
            data["y"].append(float(row["y"]))
            data["z"].append(float(row["z"]))
            data["spline_s"].append(float(row["spline_s"]))
            data["wall_left"].append(float(row["wall_left"]))
            data["wall_right"].append(float(row["wall_right"]))
            data["target_speed"].append(float(row["target_speed"]))
            data["radius"].append(float(row["radius"]))

    return {k: np.array(v, dtype=np.float32) for k, v in data.items()}


class BaseTrackingWrapper(gym.Wrapper):
    """軌道追従状態（CTE, Heading Error, 前方プレビュー点）を計算し、

    観測空間を拡張するベースラッパー。
    """

    def __init__(
        self,
        env: gym.Env,
        waypoints_data: dict[str, np.ndarray],
        preview_distances: tuple[float, ...] = (10.0, 20.0, 40.0, 80.0, 160.0),
        extend_observation: bool = True,
    ):
        """
        Args:
            env (gym.Env): 拡張元環境
            waypoints_data (dict): load_waypoints_csv でロードしたデータ
            preview_distances (tuple): 前方プレビュー点までの距離（メートル）
            extend_observation (bool): 観測空間を拡張するかどうか（互換性維持のため）
        """
        super().__init__(env)

        # 軌道追従計算に必要なカラムの抽出 (ACの水平面はX座標とZ座標)
        self.wp_coords = np.stack([waypoints_data["x"], waypoints_data["z"]], axis=1).astype(np.float32)
        self.wp_s = waypoints_data["spline_s"].astype(np.float32)
        self.wp_wall_left = waypoints_data["wall_left"].astype(np.float32)
        self.wp_wall_right = waypoints_data["wall_right"].astype(np.float32)
        self.wp_speed = waypoints_data["target_speed"].astype(np.float32)
        self.wp_radius = waypoints_data["radius"].astype(np.float32)

        # 各ウェイポイントから次のウェイポイントへの接線ベクトル角度
        self.wp_angles = self._calculate_wp_angles()

        self.preview_distances = preview_distances
        self.extend_observation = extend_observation
        self.last_wp_idx = 0
        self.cte = 0.0
        self.heading_err = 0.0

        if self.extend_observation:
            # 観測空間の拡張:
            # 元の 9D + CTE(1D) + HeadingError(1D) + 5点 * (dx, dz, wall_left, wall_right)(20D) = 31D
            base_obs = env.observation_space
            self.extension_dim = 2 + len(self.preview_distances) * 4

            low = np.concatenate([base_obs.low, np.full(self.extension_dim, -np.inf, dtype=np.float32)])
            high = np.concatenate([base_obs.high, np.full(self.extension_dim, np.inf, dtype=np.float32)])
            self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def _calculate_wp_angles(self) -> np.ndarray:
        """各ウェイポイントの進行方向ベクトルから、北(Zプラス)を0とした反時計回り角度を事前計算する。

        ACのheading慣習: 北(Z+)=0, 西(X-)=+pi/2, 東(X+)=-pi/2 (反時計回り正)
        ログ実測で確認: 東向き移動時にheadingが負になる。
        atan2(-dX, dZ) でACのheadingと同じ符号規則を再現する。
        """
        num_pts = len(self.wp_coords)
        angles = np.zeros(num_pts, dtype=np.float32)
        for i in range(num_pts):
            p1 = self.wp_coords[i]
            p2 = self.wp_coords[(i + 1) % num_pts]
            diff = p2 - p1
            # ACのheadingは反時計回り正: 北=0, 西=+pi/2, 東=-pi/2
            # atan2(-dX, dZ) で同じ符号規則を再現
            angles[i] = np.arctan2(-diff[0], diff[1])
        return angles

    def _get_tracking_observation(self, base_obs: np.ndarray, payload: dict, force_local: bool = False) -> np.ndarray:
        """現在のテレメトリデータから追従状態を計算し、観測値を拡張する。"""
        core = payload.get("telemetry", {}).get("core", {})
        phase_b = payload.get("telemetry", {}).get("phaseB", {})

        # 1. 車両の現在座標 [X, Z] を取得
        coords = core.get("carCoordinates", [0.0, 0.0, 0.0])
        # AC座標系: coords[0] が X (左右)、coords[2] が Z (奥行き)
        car_pos = np.array([coords[0], coords[2]], dtype=np.float32)

        # 2. 車両の方位角 (heading) を取得
        car_heading = float(phase_b.get("heading", payload.get("heading", 0.0)))

        # 3. 最近傍ウェイポイントの検索 (局所探索)
        prev_idx = self.last_wp_idx
        self.last_wp_idx = find_nearest_waypoint(
            car_pos, self.wp_coords, last_idx=self.last_wp_idx, search_window=100, force_local=force_local
        )

        # 急激なインデックスのジャンプを検出してデバッグ警告を出力
        # (環状コースの末尾から先頭への跨ぎを考慮)
        idx_diff = abs(self.last_wp_idx - prev_idx)
        num_wps = len(self.wp_coords)
        if idx_diff > num_wps / 2:
            idx_diff = num_wps - idx_diff
        
        # 最初の reset 時 (prev_idx=0) は除外
        if idx_diff > 10 and prev_idx != 0:
            step_str = str(getattr(self, 'current_step', 'unknown'))
            print(f"[Waypoint Jump Warning] Step: {step_str} | "
                  f"Index jumped by {idx_diff} ({prev_idx} -> {self.last_wp_idx}) | "
                  f"Car Pos: [{car_pos[0]:.2f}, {car_pos[1]:.2f}] | force_local: {force_local}")

        idx_near = self.last_wp_idx
        idx_next = (idx_near + 1) % len(self.wp_coords)

        # 4. CTE と Heading Error の計算
        cte = calculate_cte(car_pos, self.wp_coords[idx_near], self.wp_coords[idx_next])
        heading_err = calculate_heading_error(car_heading, self.wp_angles[idx_near])

        # メンバ変数に保存 (infoへの書き出しやサブクラスでの利用のため)
        self.cte = cte
        self.heading_err = heading_err

        # 観測空間を拡張しない場合は、元の観測値をそのまま返す
        if not self.extend_observation:
            return base_obs

        # 5. 前方プレビュー点の計算 (等比級数距離)
        s_near = self.wp_s[idx_near]
        track_len = self.env.unwrapped.track_spline_length
        if track_len <= 0.0:
            track_len = float(self.wp_s[-1])  # 共有メモリから取れなかった場合のフォールバック

        preview_obs = []
        for dist in self.preview_distances:
            s_target = (s_near + dist) % track_len

            # バイナリサーチで s_target に最も近いウェイポイントインデックスを高速に探す
            idx_target = int(np.searchsorted(self.wp_s, s_target) % len(self.wp_coords))

            # グローバル座標から車体ローカル座標 [dx, dz] への変換
            target_pos = self.wp_coords[idx_target]
            local_pos = global_to_local(car_pos, car_heading, target_pos)

            # コース幅
            w_left = self.wp_wall_left[idx_target]
            w_right = self.wp_wall_right[idx_target]

            preview_obs.extend([float(local_pos[0]), float(local_pos[1]), float(w_left), float(w_right)])

        # 6. ベース観測値の末尾に結合
        tracking_vec = np.array([cte, heading_err] + preview_obs, dtype=np.float32)
        return np.concatenate([base_obs, tracking_vec])

    def reset(self, **kwargs):
        obs_tuple = self.env.reset(**kwargs)
        self.last_wp_idx = 0

        if isinstance(obs_tuple, tuple):
            obs, info = obs_tuple
            payload = info.get("payload", {})
            ext_obs = self._get_tracking_observation(obs, payload, force_local=False)
            
            # リセット時の初期位置追跡のデバッグプリント
            core = payload.get("telemetry", {}).get("core", {})
            coords = core.get("carCoordinates", [0.0, 0.0, 0.0])
            print(f"[Reset Tracking] Initial Car Pos: [{coords[0]:.3f}, {coords[2]:.3f}] | "
                  f"Selected WP Index: {self.last_wp_idx} | CTE: {self.cte:.3f}")
                  
            return ext_obs, info
        else:
            # 引数なしフォールバック
            payload = self.env.unwrapped._read_payload()
            ext_obs = self._get_tracking_observation(obs_tuple, payload, force_local=False)
            
            core = payload.get("telemetry", {}).get("core", {})
            coords = core.get("carCoordinates", [0.0, 0.0, 0.0])
            print(f"[Reset Tracking] Initial Car Pos: [{coords[0]:.3f}, {coords[2]:.3f}] | "
                  f"Selected WP Index: {self.last_wp_idx} | CTE: {self.cte:.3f}")
                  
            return ext_obs

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        payload = info.get("payload", {})
        ext_obs = self._get_tracking_observation(obs, payload, force_local=True)

        # デバッグやカスタム報酬のために、情報を info ディレクトリに追加
        info["tracking"] = {
            "cte": float(self.cte),
            "heading_error": float(self.heading_err),
            "nearest_wp_idx": self.last_wp_idx,
            "nearest_wp_s": float(self.wp_s[self.last_wp_idx]),
        }

        return ext_obs, reward, terminated, truncated, info
