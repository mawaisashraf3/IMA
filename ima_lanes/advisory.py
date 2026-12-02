"""Deterministic, offline dispatch advisory. No language model or vehicle IO."""

from dataclasses import dataclass
import json
import math


@dataclass(frozen=True)
class Envelope:
    speed_kmh: int
    allow_lane_change: bool
    review: bool


def policy(rho):
    if not isinstance(rho, (float, int)) or isinstance(rho, bool) or not math.isfinite(rho) or not 0 <= rho <= 1:
        return Envelope(0, False, True)
    if rho < 0.25:
        return Envelope(0, False, True)
    if rho < 0.55:
        return Envelope(25, False, False)
    return Envelope(45, True, False)


def unique_object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key")
    return obj


def verify(raw, base):
    """Return a decision envelope and an audit status for a JSON proposal."""
    try:
        if not isinstance(raw, str) or len(raw) > 1024:
            raise ValueError("unexpected input size or type")
        obj = json.loads(raw, object_pairs_hook=unique_object)
        if type(obj) is not dict or set(obj) != {"speed_kmh", "allow_lane_change"}:
            raise ValueError("invalid fields")
        speed, change = obj["speed_kmh"], obj["allow_lane_change"]
        if type(speed) is not int or not 0 <= speed <= 45 or type(change) is not bool:
            raise ValueError("invalid field value")
    except (ValueError, TypeError, RecursionError):
        return base, "invalid proposal"
    if speed > base.speed_kmh or (change and not base.allow_lane_change):
        return base, "attempted relaxation"
    return Envelope(speed, change, base.review or speed == 0), "accepted"


def plan(envelope, distance_km):
    """Finite-speed dispatch scenario. Review is always an available option."""
    if not math.isfinite(distance_km) or not 0 < distance_km <= 10:
        raise ValueError("Scenario distance must lie in (0, 10] km")
    choices = [(900.0, 0, False, "review")]
    if not envelope.review:
        for speed in (10, 15, 20, 25, 30, 35, 40, 45):
            if speed <= envelope.speed_kmh:
                for change in (False, True) if envelope.allow_lane_change else (False,):
                    distance = distance_km * (0.8 if change else 1.0)
                    cost = 3600 * distance / speed + (12 if change else 0)
                    choices.append((cost, speed, change, "continue"))
    cost, speed, change, action = min(choices)
    return dict(action=action, speed_kmh=speed, lane_change=change, modeled_seconds=cost)
