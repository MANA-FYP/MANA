"""How the test host, or a scripted person, goes round something in the path. Pure Python, no ROS.

The core tells a side (DriveRequest.steer, or "Chair ahead, move left a little."): the
3D camera saw the corridor one device width over to that side open (mana_core.steer). Moving over
means moving onto that corridor: the line held moves one corridor (SHIFT_M) to that side, or as
far as the core asks (DriveRequest.steer_m) when the 3D camera found a smaller move that gets
round. While the side is told the chair turns towards it, a little more each moment (up to
MAX_ANGLE_RAD), and when the core says the way ahead is clear ("Way clear, go ahead.", the side
back to none) it goes on along the new line, never turned more sharply than it was then. The 3D
camera's corridors turn with the chair: turned further, a second chair beyond a gap stood in the
corridor ahead and the advice changed side (Gazebo, 1 Dec, at a fixed 0.5 rad); turned less, the
chair met the obstacle stop before the first one was out of the way (at a fixed 0.25 rad). For a
move of less than a corridor it aims at the new line LOOK_M on, so the turn eases off as the chair
comes over. A new side moves the line again from where the chair is. Only the turn is set here:
the host still caps the speed and holds every stop.
"""

import math

SHIFT_M = 0.9  # one corridor: the chair's 0.8 m and 0.05 m each side (depth_node device_width_m)
MAX_ANGLE_RAD = 0.5  # off the route's heading, at most
MIN_ANGLE_RAD = 0.1  # onto the new line after the way is clear, at least this sharp
LOOK_M = 2.0  # about how far ahead a side is first told, from the front
K_LINE = 1.0  # rad of heading per metre off the line
K_YAW = 2.0  # rad/s of turn per rad of heading error
TURN_MAX = 0.3  # rad/s: the corridor ahead is read about 10 times a second, so this turns about
# 0.1 rad past the heading where it cleared before the core has said so (three frames in a row)


def yaw_of(x: float, y: float, z: float, w: float) -> float:
    """The heading of a quaternion (REP 103)."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _clamp(v: float, limit: float) -> float:
    return max(-limit, min(v, limit))


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class Sidestep:
    """The turn that moves the chair one corridor over for each side told, and holds that line
    parallel to the route. The route is where and how the chair faced at the first call."""

    def __init__(self, shift_m: float = SHIFT_M, max_angle_rad: float = MAX_ANGLE_RAD):
        self.shift_m, self.max_angle = shift_m, max_angle_rad
        self.origin: tuple[float, float, float] | None = None
        self.line = 0.0  # metres left of the route
        self.side = 0
        self.limit = max_angle_rad  # the sharpest heading off the route allowed now
        self.aim = False  # the side told is a move of less than a corridor: aimed at its line

    def lateral(self, x: float, y: float) -> float:
        """How far left of the route the point is."""
        x0, y0, yaw0 = self.origin
        return -math.sin(yaw0) * (x - x0) + math.cos(yaw0) * (y - y0)

    def turn(self, side: int, x: float, y: float, yaw: float, shift_m: float = 0.0) -> float:
        """rad/s, positive to the left, for the side told now (1 left, -1 right, 0 none). shift_m:
        how far over the core asks (DriveRequest.steer_m, a gap that needs less than a corridor);
        0: one corridor (shift_m of the constructor)."""
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
            # a NaN pose (odometry): no turn, and nothing kept from it. _clamp(NaN) is -limit,
            # a full right turn even when told left, and a NaN origin or line stayed for good
            # (#511). The side is not taken either, so a side told now moves the line from
            # the next good pose.
            return 0.0
        if self.origin is None:
            self.origin = (x, y, yaw)
        off, heading = self.lateral(x, y), _wrap(yaw - self.origin[2])
        if side and side != self.side:
            self.line, self.limit = off + side * (shift_m or self.shift_m), self.max_angle
            self.aim = 0.0 < shift_m < self.shift_m - 1e-6
            if self.aim:
                # a gap of less than a corridor: its far side is near the corridors, so no sharper
                # than the line it asks for over LOOK_M (turned further, the far side stood in the
                # corridor ahead and the chair stopped, Gazebo, 2 Dec)
                self.limit = min(self.max_angle, math.atan2(shift_m, LOOK_M))
        elif self.side and not side:  # the way ahead is clear: no sharper than now
            self.limit = min(self.max_angle, max(MIN_ANGLE_RAD, abs(heading)))
        self.side = side
        if side:
            want = side * self.limit  # turning towards the side until the way ahead is clear
            if self.aim:
                # and aimed at the line LOOK_M on, so the turn eases off as the chair comes over:
                # held until the way was clear, the corridor ahead swung onto the gap's far side
                # before the chair was over, and it met the obstacle stop (12 of 12, Gazebo, 1 Dec)
                gap = max(0.0, side * (self.line - off))
                want = side * min(self.limit, math.atan2(gap, LOOK_M))
        else:
            want = _clamp(K_LINE * (self.line - off), self.limit)
        return _clamp(K_YAW * _wrap(want - heading), TURN_MAX)
