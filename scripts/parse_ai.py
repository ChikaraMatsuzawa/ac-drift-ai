import argparse
import os
import struct
import sys
from pathlib import Path

# fast_lane.ai のバイナリ構造に従ってパースし、CSVを出力するスクリプト


def parse_ai_file(filepath: str, output_csv: str) -> None:
    if not os.path.isfile(filepath):
        print(f"Error: File not found at {filepath}")
        sys.exit(1)

    filesize = os.stat(filepath).st_size
    print(f"Reading AI spline file: {filepath} ({filesize} bytes)")

    with open(filepath, "rb") as f:
        # 1. ヘッダーの読み込み (16バイト)
        header_data = f.read(16)
        if len(header_data) < 16:
            print("Error: Invalid header size")
            sys.exit(1)

        header, detail_count, u1, u2 = struct.unpack("4i", header_data)
        print(f"Header Version: {header}")
        print(f"Number of Waypoints: {detail_count}")

        # 2. 理想線データの読み込み (20バイト/ポイント)
        # フォーマット: x_val(float), z_val(float), y_val(float), dist(float), id(int) -> 4f i
        # バイナリ内の順序は x(左右), z(高さ/ゲーム内Y), y(奥行き/ゲーム内Z)
        data_ideal = []
        for i in range(detail_count):
            point_data = f.read(20)
            if len(point_data) < 20:
                print(f"Error: Truncated ideal line data at index {i}")
                sys.exit(1)
            x_val, z_val, y_val, dist, idx = struct.unpack("4f i", point_data)
            
            # ACの標準座標系 [X, Y, Z] (X=左右, Y=高さ, Z=奥行き) にマッピング
            ac_x = x_val
            ac_y = z_val  # バイナリの z_val (2番目のfloat) が高さ
            ac_z = y_val  # バイナリの y_val (3番目のfloat) が奥行き
            data_ideal.append((ac_x, ac_y, ac_z, dist, idx))

        # 3. 詳細データの読み込み (72バイト/ポイント)
        # フォーマット: 18f (18個のfloat)
        data_detail = []
        for i in range(detail_count):
            detail_data = f.read(72)
            if len(detail_data) < 72:
                print(f"Error: Truncated detail data at index {i}")
                sys.exit(1)
            # 18個のfloatをアンパック
            fields = struct.unpack("18f", detail_data)
            data_detail.append(fields)

    print("Parsing completed. Writing CSV file...")

    # CSVの書き出し
    # フォーマット: id, x, y, z, spline_s, target_speed, target_gas, target_brake, radius, wall_left, wall_right
    # x=左右, y=高さ, z=奥行き (ACの標準座標系に合致)
    with open(output_csv, "w", encoding="utf-8") as out:
        out.write(
            "id,x,y,z,spline_s,target_speed,target_gas,target_brake,radius,wall_left,wall_right\n"
        )
        for i in range(detail_count):
            ac_x, ac_y, ac_z, dist, idx = data_ideal[i]
            details = data_detail[i]

            # details インデックスの意味:
            # [1]: 推奨速度 (m/s)
            # [2]: 推奨アクセル (0-1)
            # [3]: 推奨ブレーキ (0-1)
            # [5]: 曲率半径 (radius)
            # [6]: 左境界までの距離 (wallLeft, meters)
            # [7]: 右境界までの距離 (wallRight, meters)
            target_speed = details[1]
            target_gas = details[2]
            target_brake = details[3]
            radius = details[5]
            wall_left = details[6]
            wall_right = details[7]

            out.write(
                f"{idx},{ac_x:.4f},{ac_y:.4f},{ac_z:.4f},{dist:.4f},"
                f"{target_speed:.4f},{target_gas:.4f},{target_brake:.4f},"
                f"{radius:.4f},{wall_left:.4f},{wall_right:.4f}\n"
            )

    print(f"CSV successfully generated at: {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse Assetto Corsa fast_lane.ai binary spline to CSV")
    parser.add_argument("filepath", type=str, help="Path to fast_lane.ai file")
    parser.add_argument("--output", type=str, default=None, help="Path to output CSV file (default: same as input, .csv extension)")

    args = parser.parse_args()

    if args.output is None:
        input_path = Path(args.filepath)
        output_csv = str(input_path.with_suffix(".csv"))
    else:
        output_csv = args.output

    parse_ai_file(args.filepath, output_csv)


if __name__ == "__main__":
    main()
