"""MANA as a safety layer for any robot that is driven by a Twist on cmd_vel. Pure Python, no ROS.

A driver (a keyboard, Nav2, a script) asks for a forward speed and a turn. The core's drive request
says whether to stop and how fast the device may go. `gate` gives what the robot is sent:

- no fresh drive request, or no fresh driver command: stand still (never drive on an old one);
- a stop: no forward speed; turning on the spot and reversing slowly are still allowed, so the
  driver can move away from what stopped it (as on the chair, docs/decisions.md D3);
- a request for tracks (a step or stairs the chair would climb on its tracks): a stop, since a
  robot on wheels alone cannot climb it;
- otherwise the forward speed is capped at speed_limit x top_mps.

The request's steer hint (DriveRequest.steer) is advice for the driver only: the gate never turns
the robot by itself.
"""

import math
from dataclasses import dataclass

WHEELS = 0  # DriveRequest.WHEELS


@dataclass(frozen=True)
class GateLimits:
    top_mps: float = 1.2  # the forward speed allowed at speed_limit 1.0
    reverse_mps: float = 0.3  # nothing looks behind the robot, so it reverses slowly
    watchdog_s: float = 0.5  # a request or a driver command older than this is gone


DEFAULT = GateLimits()


def _finite(v: float) -> float:
    return v if math.isfinite(v) else 0.0


def held_why(
    driver: tuple[float, float] | None,
    driver_at: float,
    request: tuple[int, bool, float] | None,
    request_at: float,
    now: float,
    lim: GateLimits = DEFAULT,
) -> str:
    """Why gate() sends the robot nothing for a fresh driver command that asks it to move ("" when
    it does not hold it). The game's chair stood 100 s at a door with MANA showing "Level ground"
    and the gate saying nothing (d_r5, Gazebo, campus5, 5 Dec): a hold always says why."""
    if driver is None or not 0.0 <= now - driver_at <= lim.watchdog_s or not any(driver):
        return ""
    if request is None or not 0.0 <= now - request_at <= lim.watchdog_s:
        return "held: no fresh decision from MANA"
    mode, stop, limit = request
    if stop:
        return ""  # the decision says why (its reason)
    if int(mode) != WHEELS and driver[0] and not driver[1]:
        return "held: not in wheels mode"
    if not limit > 0.0 and driver[0] and not driver[1]:
        return "held: MANA speed limit 0"
    return ""


def gate(
    driver: tuple[float, float] | None,
    driver_at: float,
    request: tuple[int, bool, float] | None,
    request_at: float,
    now: float,
    lim: GateLimits = DEFAULT,
) -> tuple[float, float]:
    """(forward m/s, turn rad/s) for the robot. driver is the driver's (forward, turn) and
    request the core's (mode, stop, speed_limit), each with the time it arrived."""

    def fresh(at: float) -> bool:
        return 0.0 <= now - at <= lim.watchdog_s  # a clock gone back is not fresh either

    if driver is None or request is None or not fresh(driver_at) or not fresh(request_at):
        return 0.0, 0.0
    forward, turn = (_finite(float(v)) for v in driver)
    mode, stop, limit = request
    limit = max(0.0, min(_finite(float(limit)), 1.0))
    top = 0.0 if stop or int(mode) != WHEELS else limit * lim.top_mps
    return max(-lim.reverse_mps, min(forward, top)), turn
