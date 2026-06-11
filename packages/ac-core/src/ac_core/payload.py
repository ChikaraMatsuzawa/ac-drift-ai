import time
from typing import Any

from ac_core.ac_shared_memory import SPageFileGraphic, SPageFilePhysics


def extract_core_fields(physics: SPageFilePhysics, graphics: SPageFileGraphic) -> dict[str, Any]:
    return {
        "packetId": physics.packetId,
        "speedKmh": round(physics.speedKmh, 2),
        "rpms": physics.rpms,
        "gear": physics.gear - 1,
        "gas": round(physics.gas, 3),
        "brake": round(physics.brake, 3),
        "steerAngle": round(physics.steerAngle, 3),
        "fuel": round(physics.fuel, 3),
        "session": graphics.session,
        "position": graphics.position,
        "completedLaps": graphics.completedLaps,
        "currentTime": graphics.currentTime,
        "lastTime": graphics.lastTime,
        "bestTime": graphics.bestTime,
        "isInPit": graphics.isInPit,
        "isInPitLane": graphics.isInPitLane,
        "normalizedCarPosition": round(graphics.normalizedCarPosition, 5),
        "carCoordinates": [round(v, 4) for v in graphics.carCoordinates],
        "distanceTraveled": round(graphics.distanceTraveled, 2),
    }


def extract_thermal_fields(physics: SPageFilePhysics) -> dict[str, list[float]]:
    return {
        "brakeTemp": [round(v, 2) for v in physics.brakeTemp],
        "tyreCoreTemperature": [round(v, 2) for v in physics.tyreCoreTemperature],
    }


def extract_extended_fields(physics: SPageFilePhysics) -> dict[str, list[float]]:
    return {
        "accG": [round(v, 4) for v in physics.accG],
        "wheelLoad": [round(v, 4) for v in physics.wheelLoad],
        "wheelSlip": [round(v, 4) for v in physics.wheelSlip],
        "suspensionTravel": [round(v, 5) for v in physics.suspensionTravel],
        "localAngularVelocity": [round(v, 5) for v in physics.localAngularVelocity],
        "localVelocity": [round(v, 4) for v in physics.localVelocity],
    }


def extract_phase_a_fields(physics: SPageFilePhysics, graphics: SPageFileGraphic) -> dict[str, Any]:
    return {
        "status": graphics.status,
        "distanceTraveled": round(graphics.distanceTraveled, 2),
        "sessionTimeLeft": round(graphics.sessionTimeLeft, 2),
        "currentSectorIndex": graphics.currentSectorIndex,
        "numberOfLaps": graphics.numberOfLaps,
        "tyreCompound": graphics.tyreCompound.strip(),
        "surfaceGrip": round(graphics.surfaceGrip, 3),
        "drs": round(physics.drs, 3),
        "tc": round(physics.tc, 3),
        "abs": round(physics.abs, 3),
        "pitLimiterOn": physics.pitLimiterOn,
        "clutch": round(physics.clutch, 3),
    }


def extract_phase_b_fields(physics: SPageFilePhysics) -> dict[str, Any]:
    return {
        "velocity": [round(v, 4) for v in physics.velocity],
        "heading": round(physics.heading, 5),
        "pitch": round(physics.pitch, 5),
        "roll": round(physics.roll, 5),
        "rideHeight": [round(v, 4) for v in physics.rideHeight],
        "carDamage": [round(v, 4) for v in physics.carDamage],
        "wheelsPressure": [round(v, 3) for v in physics.wheelsPressure],
        "wheelAngularSpeed": [round(v, 3) for v in physics.wheelAngularSpeed],
        "camberRad": [round(v, 5) for v in physics.camberRad],
    }


def extract_phase_c_fields(physics: SPageFilePhysics) -> dict[str, Any]:
    return {
        "tyreWear": [round(v, 4) for v in physics.tyreWear],
        "tyreDirtyLevel": [round(v, 4) for v in physics.tyreDirtyLevel],
        "tyreTempI": [round(v, 2) for v in physics.tyreTempI],
        "tyreTempM": [round(v, 2) for v in physics.tyreTempM],
        "tyreTempO": [round(v, 2) for v in physics.tyreTempO],
        "airTemp": round(physics.airTemp, 2),
        "roadTemp": round(physics.roadTemp, 2),
        "brakeBias": round(physics.brakeBias, 3),
        "numberOfTyresOut": physics.numberOfTyresOut,
    }


def build_payload(
    physics: SPageFilePhysics,
    graphics: SPageFileGraphic,
    schema_version: str,
    producer_version: str,
    producer_version_key: str,
) -> dict[str, Any]:
    core = extract_core_fields(physics, graphics)
    thermal = extract_thermal_fields(physics)
    extended = extract_extended_fields(physics)
    phase_a = extract_phase_a_fields(physics, graphics)
    phase_b = extract_phase_b_fields(physics)
    phase_c = extract_phase_c_fields(physics)

    packet_id = int(core.get("packetId", -1))
    timestamp_ms = int(time.time() * 1000)

    payload: dict[str, Any] = dict(core)
    payload.update(thermal)
    payload.update(extended)

    payload["_meta"] = {
        "schemaVersion": schema_version,
        producer_version_key: producer_version,
        "packetId": packet_id,
        "timestampMs": timestamp_ms,
    }
    payload["flags"] = {
        "hasMissingFields": False,
    }
    payload["telemetry"] = {
        "core": core,
        "thermal": thermal,
        "extended": extended,
        "phaseA": phase_a,
        "phaseB": phase_b,
        "phaseC": phase_c,
    }
    return payload
