"""How the test host, or a scripted person, goes round something in the path. Pure Python, no ROS.

The core tells a side (DriveRequest.steer, or "Chair ahead, move a little to your left."): the
3D camera saw the corridor one device width over to that side open (mana_core.steer). So moving
over means moving onto that corridor: the line held moves one corridor (SHIFT_M) to that side,
and the chair steers onto it and on along it, parallel to the route. A new side moves the line
again from where the chair is; the side going back to none ("Way clear, go ahead.") keeps the line.
The turn is the only thing set here: the host still caps the speed and holds every stop.
"""

import math

SHIFT_M = 0.9  # one corridor: the chair's 0.8 m and 0.05 m each side (depth_node device_width_m)
# off the route's heading while moving over. Not more: the 3D camera's corridors turn with the
# chair, and at 0.5 rad, moving left towards a gap between two chairs, the far chair beyond the gap
# stood in the corridor ahead and the left one, and the advice turned to the right (Gazebo, 1 Dec)
MAX_ANGLE_RAD = 0.25
K_LINE = 1.0  # rad of heading per metre off the line
K_YAW = 2.0  # rad/s of turn per rad of heading error
TURN_MAX = 0.6  # rad/s, below the host's TURN_MAX


def yaw_of(x: float, y: float, z: float, w: float) -> float:
    """The heading of a quaternion (REP 103)."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _clamp(v: float, limit: float) -> float:
    return max(-limit, min(v, limit))


class Sidestep:
    """The turn that holds a line parallel to the route, moved one corridor over for each side
    told. The route is where and how the chair faced at the first call."""

    def __init__(self, shift_m: float = SHIFT_M):
        self.shift_m = shift_m
        self.origin: tuple[float, float, float] | None = None
        self.line = 0.0  # metres left of the route
        self.side = 0

    def lateral(self, x: float, y: float) -> float:
        """How far left of the route the point is."""
        x0, y0, yaw0 = self.origin
        return -math.sin(yaw0) * (x - x0) + math.cos(yaw0) * (y - y0)

    def turn(self, side: int, x: float, y: float, yaw: float) -> float:
        """rad/s, positive to the left, for the side told now (1 left, -1 right, 0 none)."""
        if self.origin is None:
            self.origin = (x, y, yaw)
        off = self.lateral(x, y)
        if side and side != self.side:
            self.line = off + side * self.shift_m
        self.side = side
        want = self.origin[2] + _clamp(K_LINE * (self.line - off), MAX_ANGLE_RAD)
        err = math.atan2(math.sin(want - yaw), math.cos(want - yaw))
        return _clamp(K_YAW * err, TURN_MAX)
