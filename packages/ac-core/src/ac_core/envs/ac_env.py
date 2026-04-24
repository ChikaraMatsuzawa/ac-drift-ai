from __future__ import annotations

import time
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:
    gym = None
    spaces = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

from ac_core.adapters.vjoy_controller import Action, NoopVJoyController, VJoyController
from ac_core.observation import OBSERVATION_KEYS, payload_to_observation
from ac_core.payload import build_payload
from ac_core.reader import open_graphics_mmap, open_physics_mmap, read_frame
from ac_core.timing import sleep_to_rate


BaseEnv = gym.Env if gym is not None else object


class AssettoCorsaDriftEnv(BaseEnv):
    metadata = {"render_modes": []}

    def __init__(self, control_hz: float = 20.0, vjoy: VJoyController | None = None):
        if _IMPORT_ERROR is not None:
            raise RuntimeError("gymnasium is required to use AssettoCorsaDriftEnv") from _IMPORT_ERROR
        if control_hz <= 0:
            raise ValueError("control_hz must be greater than 0")

        self.control_hz = control_hz
        self.interval = 1.0 / control_hz
        self.vjoy = vjoy or NoopVJoyController()

        self.action_space = spaces.Box(low=np.array([-1.0, 0.0, 0.0], dtype=np.float32), high=np.array([1.0, 1.0, 1.0], dtype=np.float32), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(len(OBSERVATION_KEYS),), dtype=np.float32)

        self._shm_physics = None
        self._shm_graphics = None

    def _ensure_mmap(self) -> None:
        if self._shm_physics is not None and self._shm_graphics is not None:
            return
        self._shm_physics, _ = open_physics_mmap()
        self._shm_graphics, _ = open_graphics_mmap()

    def _read_payload(self) -> dict[str, Any]:
        self._ensure_mmap()
        physics, graphics = read_frame(self._shm_physics, self._shm_graphics)
        return build_payload(physics, graphics, "1.2", "0.1.0", "envVersion")

    def _compute_reward_done(self, obs: np.ndarray) -> tuple[float, bool]:
        speed = float(obs[0])
        yaw_rate = abs(float(obs[6]))
        slip_rear_avg = abs(float(obs[7]))

        # Baseline reward: stable movement with some yaw and controllable rear slip.
        reward = 0.0
        reward += min(speed / 60.0, 1.0)
        reward += min(yaw_rate / 2.0, 1.0)
        reward += max(0.0, 1.0 - abs(slip_rear_avg - 0.6))

        done = speed < 3.0 and yaw_rate < 0.1
        return reward, done

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        _ = options

        self.vjoy.trigger_reset()
        time.sleep(0.2)
        payload = self._read_payload()
        obs = payload_to_observation(payload)
        info = {"payload": payload}
        return obs, info

    def step(self, action: np.ndarray):
        loop_started = time.perf_counter()

        steering = float(np.clip(action[0], -1.0, 1.0))
        throttle = float(np.clip(action[1], 0.0, 1.0))
        brake = float(np.clip(action[2], 0.0, 1.0))
        self.vjoy.apply_action(Action(steering=steering, throttle=throttle, brake=brake))

        sleep_to_rate(loop_started, self.interval)

        payload = self._read_payload()
        obs = payload_to_observation(payload)
        reward, terminated = self._compute_reward_done(obs)
        truncated = False

        info = {"payload": payload}
        return obs, reward, terminated, truncated, info

    def close(self):
        if self._shm_physics is not None:
            self._shm_physics.close()
            self._shm_physics = None
        if self._shm_graphics is not None:
            self._shm_graphics.close()
            self._shm_graphics = None
