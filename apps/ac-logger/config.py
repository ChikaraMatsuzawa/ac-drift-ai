import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    output_dir: Path
    filename_prefix: str
    sampling_hz: float
    fsync_every_frames: int
    reconnect_interval_sec: float


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Assetto Corsa shared memory logger (local JSONL writer)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs"),
        help="Directory where JSONL logs are stored.",
    )
    parser.add_argument(
        "--filename-prefix",
        type=str,
        default="ac_telemetry",
        help="Prefix used for the output file name.",
    )
    parser.add_argument(
        "--sampling-hz",
        type=float,
        default=60.0,
        help="Sampling frequency in Hz.",
    )
    parser.add_argument(
        "--fsync-every-frames",
        type=int,
        default=1,
        help="How many frames between fsync calls. 1 means every frame.",
    )
    parser.add_argument(
        "--reconnect-interval-sec",
        type=float,
        default=1.0,
        help="Retry interval when shared memory is unavailable.",
    )

    args = parser.parse_args()

    if args.sampling_hz <= 0:
        parser.error("--sampling-hz must be greater than 0")
    if args.fsync_every_frames <= 0:
        parser.error("--fsync-every-frames must be greater than 0")
    if args.reconnect_interval_sec <= 0:
        parser.error("--reconnect-interval-sec must be greater than 0")

    return Config(
        output_dir=args.output_dir,
        filename_prefix=args.filename_prefix,
        sampling_hz=args.sampling_hz,
        fsync_every_frames=args.fsync_every_frames,
        reconnect_interval_sec=args.reconnect_interval_sec,
    )
