import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


class JsonlWriter:
    def __init__(
        self,
        output_dir: Path,
        filename_prefix: str,
        fsync_every_frames: int,
    ) -> None:
        self._output_dir = output_dir
        self._filename_prefix = filename_prefix
        self._fsync_every_frames = fsync_every_frames
        self._frames_written = 0
        self._file = None
        self.file_path = self._build_file_path()

    def _build_file_path(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self._filename_prefix}_{timestamp}.jsonl"
        return self._output_dir / filename

    def open(self) -> None:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._file = self.file_path.open("a", encoding="utf-8", newline="")

    def write(self, payload: dict[str, Any]) -> None:
        if self._file is None:
            raise RuntimeError("Writer is not open")

        line = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
        self._file.write(line)
        self._file.write("\n")
        self._file.flush()

        self._frames_written += 1
        if self._frames_written % self._fsync_every_frames == 0:
            os.fsync(self._file.fileno())

    def close(self) -> None:
        if self._file is None:
            return

        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        self._file = None

    def __enter__(self) -> "JsonlWriter":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
