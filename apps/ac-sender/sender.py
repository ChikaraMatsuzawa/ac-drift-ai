from pathlib import Path
import sys
import time
import socket
import json
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_PACKAGE_ROOT = REPO_ROOT / "packages" / "ac-core" / "src"
if str(SHARED_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(SHARED_PACKAGE_ROOT))

from ac_core.payload import build_payload
from ac_core.reader import open_graphics_mmap, open_physics_mmap, read_frame
from ac_core.timing import sleep_to_rate


SCHEMA_VERSION = "1.2"
SENDER_VERSION = "0.3.0"
SEND_HZ = 60.0


def send_udp(sock: socket.socket, host: str, port: int, payload: dict[str, Any]) -> None:
    message = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    sock.sendto(message, (host, port))


def main():
    # 宛先のIPアドレスとポート
    MAC_IP = "10.32.1.37"  # 実際のIPに変更
    UDP_PORT = 9999

    # UDPソケットの作成
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    try:
        # Assetto CorsaのPhysics共有メモリを開く
        shm_physics, opened_name = open_physics_mmap()
        print(f"AC Shared Memory (Physics) opened: {opened_name}. Sending data...")

        # ラップ/セッション情報用にGraphics共有メモリを開く
        shm_graphics, opened_graphics = open_graphics_mmap()
        print(f"AC Shared Memory (Graphics) opened: {opened_graphics}.")
    except Exception:
        print("Assetto Corsa is not running or memory cannot be accessed.")
        return

    interval = 1.0 / SEND_HZ

    try:
        while True:
            loop_started = time.perf_counter()
            # メモリバッファを構造体として読み込む
            physics, graphics = read_frame(shm_physics, shm_graphics)

            payload = build_payload(
                physics,
                graphics,
                SCHEMA_VERSION,
                SENDER_VERSION,
                "senderVersion",
            )
            send_udp(sock, MAC_IP, UDP_PORT, payload)

            # 約60Hzで送信（1秒間に60回）
            sleep_to_rate(loop_started, interval)
            
    except KeyboardInterrupt:
        print("Stopped sending telemetry.")
    finally:
        shm_physics.close()
        shm_graphics.close()

if __name__ == "__main__":
    main()