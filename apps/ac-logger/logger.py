import atexit
from pathlib import Path
import signal
import sys
import time
from threading import Event


REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_PACKAGE_ROOT = REPO_ROOT / "packages" / "ac-core" / "src"
if str(SHARED_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(SHARED_PACKAGE_ROOT))

from ac_core.payload import build_payload
from ac_core.reader import open_graphics_mmap, open_physics_mmap, read_frame
from ac_core.timing import sleep_to_rate
from config import Config, parse_args
from file_writer import JsonlWriter


SCHEMA_VERSION = "1.2"
LOGGER_VERSION = "0.1.0"


def _install_signal_handlers(stop_event: Event) -> None:
    def _request_stop(signum, _frame):
        print(f"Received signal {signum}. Stopping logger...")
        stop_event.set()

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)


def run(config: Config) -> None:
    stop_event = Event()
    _install_signal_handlers(stop_event)

    interval = 1.0 / config.sampling_hz
    frames_written = 0
    dropped_frames = 0

    with JsonlWriter(
        output_dir=config.output_dir,
        filename_prefix=config.filename_prefix,
        fsync_every_frames=config.fsync_every_frames,
    ) as writer:
        print(f"Logging to: {writer.file_path}")
        atexit.register(writer.close)

        shm_physics = None
        shm_graphics = None

        try:
            while not stop_event.is_set():
                if shm_physics is None or shm_graphics is None:
                    try:
                        shm_physics, physics_name = open_physics_mmap()
                        shm_graphics, graphics_name = open_graphics_mmap()
                        print(f"AC Shared Memory opened: physics={physics_name}, graphics={graphics_name}")
                    except Exception as exc:
                        print(f"Shared memory unavailable ({exc}). Retrying...")
                        time.sleep(config.reconnect_interval_sec)
                        continue

                loop_started = time.perf_counter()
                try:
                    physics, graphics = read_frame(shm_physics, shm_graphics)
                    payload = build_payload(
                        physics,
                        graphics,
                        SCHEMA_VERSION,
                        LOGGER_VERSION,
                        "loggerVersion",
                    )
                    writer.write(payload)
                    frames_written += 1
                except Exception as exc:
                    dropped_frames += 1
                    print(f"Frame dropped ({dropped_frames}): {exc}")

                sleep_to_rate(loop_started, interval)

        finally:
            if shm_physics is not None:
                try:
                    shm_physics.close()
                except BufferError:
                    pass
            if shm_graphics is not None:
                try:
                    shm_graphics.close()
                except BufferError:
                    pass
            print(
                "Logger stopped. "
                f"written={frames_written}, dropped={dropped_frames}, output={writer.file_path}"
            )


def main() -> None:
    config = parse_args()
    run(config)


if __name__ == "__main__":
    main()
