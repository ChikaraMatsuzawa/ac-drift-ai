import gymnasium as gym
import numpy as np
import math
from typing import Any

from ac_core.envs.wrappers.base_tracking import BaseTrackingWrapper, load_waypoints_csv


class CircuitLapWrapper(BaseTrackingWrapper):
    """サーキット周回（Lap Driving）用の強化学習タスクラッパー。

    BaseTrackingWrapper を継承し、観測空間を 31次元（9D + CTE/Heading + プレビュー点）に拡張。
    進行度に基づいた報酬と、コースアウト、逆走、クラッシュ（ピッチ、G、ヨー）の安全終了判定を実装。
    """

    def __init__(
        self,
        env: gym.Env,
        waypoints_file: str,
        max_steps: int = 4000,
        progress_weight: float = 1.0,
        cte_penalty_weight: float = 0.05,
        heading_penalty_weight: float = 0.5,
        wall_margin: float = 1.0,
        unsafe_pitch_abs_threshold: float = 0.6,
        unsafe_acc_g_abs_threshold: float = 2.8,
        unsafe_yaw_rate_abs_threshold: float = 3.5,
    ):
        """
        Args:
            env (gym.Env): 拡張元環境 (AssettoCorsaDriftEnv, raw_mode=True を想定)
            waypoints_file (str): パースされたウェイポイントCSVファイルのパス
            max_steps (int): 1エピソードの最大ステップ数
            progress_weight (float): 進行度（進んだメートル数）に対する報酬の重み
            cte_penalty_weight (float): CTE（二乗）に対するペナルティの重み
            heading_penalty_weight (float): Heading Error（二乗）に対するペナルティの重み
            wall_margin (float): 壁衝突判定の安全マージン（メートル）
        """
        waypoints_data = load_waypoints_csv(waypoints_file)

        # BaseTrackingWrapper の初期化 (観測空間の拡張を有効化: 31次元)
        super().__init__(env, waypoints_data, extend_observation=True)

        self.max_steps = max_steps
        self.progress_weight = progress_weight
        self.cte_penalty_weight = cte_penalty_weight
        self.heading_penalty_weight = heading_penalty_weight
        self.wall_margin = wall_margin

        # 安全終了判定の閾値
        self.unsafe_pitch_abs_threshold = unsafe_pitch_abs_threshold
        self.unsafe_acc_g_abs_threshold = unsafe_acc_g_abs_threshold
        self.unsafe_yaw_rate_abs_threshold = unsafe_yaw_rate_abs_threshold

        self.current_step = 0
        self.prev_normalized_pos = 0.0
        self.reverse_driving_steps = 0

    def _extract_pitch_acc_g(self, payload: dict[str, Any]) -> tuple[float, float, float]:
        core = payload.get("telemetry", {}).get("core", {})
        phase_b = payload.get("telemetry", {}).get("phaseB", {})
        pitch = float(phase_b.get("pitch", payload.get("pitch", 0.0)))
        acc_g = core.get("accG", [0.0, 0.0, 0.0])
        acc_g_long_abs = abs(acc_g[2])
        acc_g_lat_abs = abs(acc_g[0])
        return pitch, acc_g_long_abs, acc_g_lat_abs

    def reset(self, **kwargs):
        obs_tuple = super().reset(**kwargs)
        self.current_step = 0
        self.reverse_driving_steps = 0

        # info から payload を取得して初期位置を記録
        if isinstance(obs_tuple, tuple):
            obs, info = obs_tuple
            payload = info.get("payload", {})
        else:
            obs = obs_tuple
            payload = self.env.unwrapped._read_payload()

        core = payload.get("telemetry", {}).get("core", {})
        self.prev_normalized_pos = float(core.get("normalizedCarPosition", 0.0))

        return obs_tuple

    def step(self, action):
        # 1. ベース環境と BaseTrackingWrapper の step を実行
        obs, reward, terminated, truncated, info = super().step(action)
        self.current_step += 1

        payload = info.get("payload", {})
        core = payload.get("telemetry", {}).get("core", {})

        # 2. 進行度報酬の計算
        curr_normalized_pos = float(core.get("normalizedCarPosition", 0.0))
        delta_pos = curr_normalized_pos - self.prev_normalized_pos

        # 1周の境界処理 (0.0 <-> 1.0 の跨ぎ)
        if delta_pos < -0.5:
            delta_pos += 1.0
        elif delta_pos > 0.5:
            delta_pos -= 1.0

        self.prev_normalized_pos = curr_normalized_pos

        # コース全長の取得
        track_len = self.env.unwrapped.track_spline_length
        if track_len <= 0.0:
            track_len = float(self.wp_s[-1])

        progress_meters = delta_pos * track_len
        progress_reward = progress_meters * self.progress_weight

        # 3. 軌道追従ペナルティの計算
        cte_penalty = self.cte_penalty_weight * (self.cte ** 2)
        heading_penalty = self.heading_penalty_weight * (self.heading_err ** 2)

        # 4. アクション変化ペナルティ（torque fighting 等を防ぐためにベース環境から取得）
        action_penalty = info.get("action_penalty", 0.0)

        # 5. 安全終了判定 & カスタムペナルティの評価
        custom_reward = progress_reward - cte_penalty - heading_penalty - action_penalty
        termination_reason = None

        # 5a. コースアウト終了判定
        # ロード直後の原点座標 [0,0] は除外する。
        # また、スタートグリッドはレコードライン（ウェイポイント）からズレて配置されるため、
        # 発車してレコードラインへ合流するまでの猶予として、開始 50 ステップ（5秒間）未満、または車速が 20 km/h 未満の低速時は out_of_bounds 判定を猶予する。
        car_coords = payload.get("telemetry", {}).get("core", {}).get("carCoordinates", [0.0, 0.0, 0.0])
        is_loading = (abs(car_coords[0]) < 0.1 and abs(car_coords[2]) < 0.1)
        speed_kmh = float(payload.get("speedKmh", 0.0))
        in_grace_period = (self.current_step < 50 or speed_kmh < 20.0)

        if not is_loading and not in_grace_period:
            idx = self.last_wp_idx
            w_left = float(self.wp_wall_left[idx])
            w_right = float(self.wp_wall_right[idx])

            # cte > 0 は右側へのズレ、cte < 0 は左側へのズレ
            out_right = self.cte > (w_right + self.wall_margin)
            out_left = self.cte < -(w_left + self.wall_margin)
            if out_right or out_left:
                terminated = True
                custom_reward -= 50.0
                termination_reason = "out_of_bounds"
                
                # 詳細なデバッグ出力
                wp_coord = self.wp_coords[idx]
                print(f"[OOB DEBUG] Step: {self.current_step}")
                print(f"  Car Coord: [{car_coords[0]:.3f}, {car_coords[1]:.3f}, {car_coords[2]:.3f}]")
                print(f"  WP Index: {idx} | WP Coord: [{wp_coord[0]:.3f}, {wp_coord[1]:.3f}]")
                print(f"  CTE: {self.cte:.3f} | Heading Err: {self.heading_err:.3f}")
                print(f"  Wall Left: {w_left:.3f} | Wall Right: {w_right:.3f} | Margin: {self.wall_margin:.3f}")
                print(f"  OOB Type: {'Right' if out_right else 'Left'}")

        # 5b. 逆走終了判定 (heading_err が 90度を超えた状態が 10ステップ継続)
        if abs(self.heading_err) > (np.pi / 2.0):
            self.reverse_driving_steps += 1
            if self.reverse_driving_steps >= 3:  # 3ステップ以上続いたらデバッグ出力
                print(f"[Reverse Driving] Step: {self.current_step} | heading_err: {self.heading_err:.3f} rad ({np.degrees(self.heading_err):.1f} deg) | consecutive: {self.reverse_driving_steps}")
        else:
            self.reverse_driving_steps = 0

        if self.reverse_driving_steps >= 10 and not terminated:  # すでに終了済みなら上書きしない
            terminated = True
            custom_reward -= 50.0
            termination_reason = "reverse_driving"
            print(f"[Reverse Driving TRIGGER] Step: {self.current_step} | heading_err: {self.heading_err:.3f} rad ({np.degrees(self.heading_err):.1f} deg) | WP Index: {self.last_wp_idx}")

        # 5c. クラッシュ（ピッチ、G、ヨー）安全判定
        pitch, acc_g_long_abs, acc_g_lat_abs = self._extract_pitch_acc_g(payload)
        yaw_rate = abs(float(obs[6])) if len(obs) > 6 else 0.0

        unsafe_motion = (
            abs(pitch) >= self.unsafe_pitch_abs_threshold
            or acc_g_long_abs >= self.unsafe_acc_g_abs_threshold
            or acc_g_lat_abs >= self.unsafe_acc_g_abs_threshold
            or yaw_rate >= self.unsafe_yaw_rate_abs_threshold
        )
        if unsafe_motion and not terminated:
            terminated = True
            custom_reward -= 50.0
            termination_reason = f"unsafe_motion(pitch={pitch:.2f}, g_long={acc_g_long_abs:.2f}, g_lat={acc_g_lat_abs:.2f}, yaw={yaw_rate:.2f})"
            print(f"[Unsafe Motion] Step: {self.current_step} | pitch={pitch:.2f}, g_long={acc_g_long_abs:.2f}, g_lat={acc_g_lat_abs:.2f}, yaw={yaw_rate:.2f}")

        # 5d. スタール判定 (ベース環境から terminated が True で返された場合)
        if terminated and termination_reason is None:
            # すでに terminated になっている場合はスタール
            custom_reward -= 50.0
            termination_reason = "stall"

        # 6. エピソード打切り (truncated)
        if self.current_step >= self.max_steps and not terminated:
            truncated = True
            custom_reward += 100.0  # 完走ボーナス
            termination_reason = "lap_completed"

        if terminated or truncated:
            print(f"[Episode End] Reason: {termination_reason} | Steps: {self.current_step} | Progress: {curr_normalized_pos:.4f}")

        # info に追跡用のログを埋め込む
        info["lap_tracking"] = {
            "progress_reward": progress_reward,
            "cte_penalty": cte_penalty,
            "heading_penalty": heading_penalty,
            "progress_meters": progress_meters,
            "normalized_pos": curr_normalized_pos,
            "termination_reason": termination_reason,
        }

        return obs, custom_reward, terminated, truncated, info
