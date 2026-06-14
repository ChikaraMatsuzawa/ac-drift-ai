import numpy as np

# Assetto Corsa 幾何計算モジュール
# 車両座標系、軌道追従状態（CTE, Heading Errorなど）、およびローカル座標変換を処理する


def find_nearest_waypoint(
    car_pos: np.ndarray,
    waypoints: np.ndarray,
    last_idx: int = 0,
    search_window: int = 100,
    force_local: bool = False,
) -> int:
    """車両位置から最も近いウェイポイントのインデックスを返す。

    計算負荷を軽減するため、前回のインデックスの近傍を局所探索し、
    見つからない場合は全探索にフォールバックする。
    環状コースの末尾と先頭の跨ぎ（コントロールライン）を考慮したインデックス循環をサポート。

    Args:
        car_pos (np.ndarray): 車両の現在位置 [x, z]
        waypoints (np.ndarray): ウェイポイント配列 [N, 2] (各点 [x, z])
        last_idx (int, optional): 前回の最近傍インデックス. Defaults to 0.
        search_window (int, optional): 局所探索の窓サイズ. Defaults to 100.
        force_local (bool, optional): Trueの場合、境界にあっても全探索フォールバックをスキップし局所探索結果を返す。

    Returns:
        int: 最近傍ウェイポイントのインデックス
    """
    num_pts = len(waypoints)
    if num_pts == 0:
        return 0

    # 局所探索のインデックス範囲を決定（循環を考慮）
    # last_idx が端にある場合も % num_pts により正しくインデックスを循環させる
    local_indices = np.arange(last_idx - search_window, last_idx + search_window) % num_pts
    
    # search_window が大きすぎて重複が発生するのを防ぐ
    if len(local_indices) > num_pts:
        local_indices = np.arange(num_pts)

    # 局所探索範囲での最小距離検索
    local_pts = waypoints[local_indices]
    if len(local_pts) > 0:
        dists = np.sum((local_pts - car_pos) ** 2, axis=1)
        min_local_idx = int(np.argmin(dists))

        # 最小値が探索範囲の両端でなければ、局所的な最小値として採用する
        # force_local が True の場合も、全探索を避けるため局所最小値を採用する
        if force_local or (min_local_idx > 0 and min_local_idx < len(dists) - 1):
            return int(local_indices[min_local_idx])

    # 局所探索で見つからないか境界の場合は全探索
    all_dists = np.sum((waypoints - car_pos) ** 2, axis=1)
    return int(np.argmin(all_dists))


def calculate_cte(car_pos: np.ndarray, w_near: np.ndarray, w_next: np.ndarray) -> float:
    """符号付きCTE（Cross-Track Error / 横偏差）を計算する。

    センターラインに対して車両が右側にいる場合は正、左側にいる場合は負。

    Args:
        car_pos (np.ndarray): 車両位置 [x, z]
        w_near (np.ndarray): 最近傍ウェイポイント [x, z]
        w_next (np.ndarray): その次のウェイポイント [x, z]

    Returns:
        float: 符号付きCTE（メートル）
    """
    line_vec = w_next - w_near
    line_len_sq = float(np.sum(line_vec**2))
    if line_len_sq < 1e-6:
        # 2点間の距離が極めて近い場合は、単純な距離を返す
        return float(np.linalg.norm(car_pos - w_near))

    car_vec = car_pos - w_near

    # 線分 w_near -> w_next への投影比率 t
    t = float(np.dot(car_vec, line_vec) / line_len_sq)
    t = max(0.0, min(1.0, t))

    # 垂線の足（線分上の最接近点）
    projection = w_near + t * line_vec

    # 距離（CTEの絶対値）
    cte_abs = float(np.linalg.norm(car_pos - projection))

    # 左右の符号決定 (外積のY軸成分)
    # X=右(East), Z=奥行き(North) の平面において、
    # 進行方向ベクトル line_vec と車両へのベクトル car_vec の外積から左右を決定。
    # 右側を正にするため、符号を調整: (line_vec[1] * car_vec[0] - line_vec[0] * car_vec[1])
    cross_product = line_vec[1] * car_vec[0] - line_vec[0] * car_vec[1]
    sign = float(np.sign(cross_product))
    if sign == 0.0:
        sign = 1.0

    return cte_abs * sign


def calculate_heading_error(car_heading: float, path_angle: float) -> float:
    """方位角誤差を計算し、[-pi, pi] の範囲に正規化して返す。

    Args:
        car_heading (float): 車両の方位角（ラジアン）
        path_angle (float): 目標軌道の接線角度（ラジアン）

    Returns:
        float: 正規化された方位角誤差（ラジアン）
    """
    err = car_heading - path_angle
    # [-pi, pi] の範囲に正規化
    return float((err + np.pi) % (2 * np.pi) - np.pi)


def global_to_local(car_pos: np.ndarray, car_heading: float, target_pos: np.ndarray) -> np.ndarray:
    """グローバル座標 [x, z] を車体ローカル座標 [dx, dz] に変換する。

    dx: 横方向（右がプラス）
    dz: 前方方向（前がプラス）

    ACの heading 基準:
      heading = 0.0 は Z軸プラス方向 (北/North)
      反時計回り (CCW) に増加する (例: pi/2 は X軸マイナス方向 (西/West))
      ※ログ実測で確認: 東向き移動時にheadingが負になる反時計回り慣習

    Args:
        car_pos (np.ndarray): 車両の現在位置 [x, z]
        car_heading (float): 車両の方位角（ラジアン）
        target_pos (np.ndarray): 目標点のグローバル位置 [x, z]

    Returns:
        np.ndarray: ローカル座標 [dx, dz] (float32)
    """
    dx_glob = target_pos[0] - car_pos[0]
    dz_glob = target_pos[1] - car_pos[1]

    cos_h = np.cos(car_heading)
    sin_h = np.sin(car_heading)

    # 回転行列の適用 (反時計回り基準: ACのheading慣習に合わせる)
    # 車が北(heading=0)を向いているとき: dx=dx_glob, dz=dz_glob (変化なし)
    # 車が西(heading=+pi/2)を向いているとき: 北方向が右(+dx)になる
    dx = dx_glob * cos_h + dz_glob * sin_h
    dz = -dx_glob * sin_h + dz_glob * cos_h

    return np.array([dx, dz], dtype=np.float32)


def generate_circle_waypoints(
    center: tuple[float, float],
    radius: float,
    num_points: int = 360,
) -> dict[str, np.ndarray]:
    """指定された中心座標と半径から円形のウェイポイントデータを生成する。

    円旋回ラッパー（Grip/Drift）で BaseTrackingWrapper を初期化する際に使用。
    進行方向が時計回り（CW）になるように角度を生成。

    Args:
        center (tuple[float, float]): 円の中心 [x, z]
        radius (float): 円の半径（メートル）
        num_points (int, optional): 分割点数. Defaults to 360.

    Returns:
        dict[str, np.ndarray]: ウェイポイントデータの辞書
    """
    # ACのheading は反時計回り正（数学的慣習）: 北(Z+)=0, 西(X-)=+pi/2, 東(X+)=-pi/2
    # atan2(-dX, dZ) で同じ符号規則を再現する。
    angles = np.linspace(2 * np.pi, 0.0, num_points, endpoint=False)
    x = center[0] + radius * np.sin(angles)
    z = center[1] + radius * np.cos(angles)

    # 累積距離（コース全長 2 * pi * radius に対応）
    spline_s = radius * (2 * np.pi - angles)

    # コース幅境界（円旋回なので仮想的に広い境界を設ける）
    wall_left = np.full(num_points, 15.0, dtype=np.float32)
    wall_right = np.full(num_points, 15.0, dtype=np.float32)

    # 推奨速度および半径のダミーデータ
    target_speed = np.zeros(num_points, dtype=np.float32)
    radius_arr = np.full(num_points, radius, dtype=np.float32)

    return {
        "x": x.astype(np.float32),
        "y": np.zeros(num_points, dtype=np.float32),
        "z": z.astype(np.float32),
        "spline_s": spline_s.astype(np.float32),
        "wall_left": wall_left,
        "wall_right": wall_right,
        "target_speed": target_speed,
        "radius": radius_arr,
    }
