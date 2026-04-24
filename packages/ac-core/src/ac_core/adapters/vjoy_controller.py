from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    steering: float
    throttle: float
    brake: float = 0.0
    handbrake: float = 0.0


class VJoyController:
    def apply_action(self, action: Action) -> None:
        raise NotImplementedError("Implement vJoy axis output in a Windows runtime")

    def trigger_reset(self) -> None:
        raise NotImplementedError("Implement reset button mapping in a Windows runtime")


class NoopVJoyController(VJoyController):
    def apply_action(self, action: Action) -> None:
        _ = action

    def trigger_reset(self) -> None:
        return
