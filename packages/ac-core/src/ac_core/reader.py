import ctypes
import mmap
import os
from typing import Tuple

from ac_core.ac_shared_memory import (
    GRAPHICS_MAP_NAMES,
    PHYSICS_MAP_NAMES,
    STATIC_MAP_NAMES,
    SPageFileGraphic,
    SPageFilePhysics,
    SPageFileStatic,
)


def open_named_mmap(map_names: tuple[str, ...], size: int) -> tuple[mmap.mmap, str]:
    if os.name != "nt":
        raise RuntimeError(
            "Assetto Corsa shared memory is Windows-only. "
            "Run with Windows Python (PowerShell/cmd), not WSL/Linux."
        )

    last_error = None
    for name in map_names:
        try:
            # tagname mode maps Windows named shared memory published by AC.
            return mmap.mmap(-1, size, tagname=name, access=mmap.ACCESS_READ), name
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Failed to open mmap from {map_names}. Last error: {last_error}")


def open_physics_mmap() -> tuple[mmap.mmap, str]:
    return open_named_mmap(PHYSICS_MAP_NAMES, ctypes.sizeof(SPageFilePhysics))


def open_graphics_mmap() -> tuple[mmap.mmap, str]:
    return open_named_mmap(GRAPHICS_MAP_NAMES, ctypes.sizeof(SPageFileGraphic))


def open_static_mmap() -> tuple[mmap.mmap, str]:
    return open_named_mmap(STATIC_MAP_NAMES, ctypes.sizeof(SPageFileStatic))


def read_frame(shm_physics: mmap.mmap, shm_graphics: mmap.mmap) -> Tuple[SPageFilePhysics, SPageFileGraphic]:
    # Use buffer_copy to avoid exported-buffer lifecycle issues when closing mmap.
    physics = SPageFilePhysics.from_buffer_copy(shm_physics)
    graphics = SPageFileGraphic.from_buffer_copy(shm_graphics)
    return physics, graphics


def read_static_frame(shm_static: mmap.mmap) -> SPageFileStatic:
    return SPageFileStatic.from_buffer_copy(shm_static)
