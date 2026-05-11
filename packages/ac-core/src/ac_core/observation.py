from __future__ import annotations

from typing import Any

import numpy as np


# Observation order for drift-control baseline.
OBSERVATION_KEYS = (
    "speedKmh",
    "rpms",
    "gear",
    "gas",
    "brake",
    "steerAngle",
    "yaw_rate",
    "slip_rear_avg",
    "lateral_velocity",
)


def payload_to_observation(payload: dict[str, Any]) -> np.ndarray:
    phase_b = payload.get("telemetry", {}).get("phaseB", {})
    extended = payload.get("telemetry", {}).get("extended", {})

    local_angular_velocity = phase_b.get("localAngularVelocity") or extended.get("localAngularVelocity")
    yaw_rate = float(local_angular_velocity[1]) if local_angular_velocity and len(local_angular_velocity) > 1 else 0.0

    local_velocity = phase_b.get("localVelocity") or extended.get("localVelocity") or [0.0, 0.0, 0.0]
    lateral_velocity = float(local_velocity[0])

    wheel_slip = payload.get("wheelSlip") or extended.get("wheelSlip") or [0.0, 0.0, 0.0, 0.0]
    slip_rear_avg = float((wheel_slip[2] + wheel_slip[3]) / 2.0)

    obs = np.array(
        [
            float(payload.get("speedKmh", 0.0)),
            float(payload.get("rpms", 0.0)),
            float(payload.get("gear", 0.0)),
            float(payload.get("gas", 0.0)),
            float(payload.get("brake", 0.0)),
            float(payload.get("steerAngle", 0.0)),
            yaw_rate,
            slip_rear_avg,
            lateral_velocity,
        ],
        dtype=np.float32,
    )
    return obs
