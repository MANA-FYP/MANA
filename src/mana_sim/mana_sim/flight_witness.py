"""The camera's stairs, kept where they are: a second witness for the flight the chair backs onto.

SAHARA climbs backwards. It meets a flight going forwards, and the core asks for the tracks once
its camera (the stairs classifier) and its 3D camera both see the stairs. The chair then turns
round at the foot and backs onto the first riser, and the core looks behind. In Gazebo (campus5,
flight A, 5 Dec) the rear camera's picture there was the flight filling the frame, close up, and
every stairs model called it level ground, while the rear 3D camera read the riser 0.18 m high.
With one sensor the core held "Step behind, stopping" for good, the chair 0.8 m from the riser.

The camera did see that flight, from the front, seconds before. Here that sighting is kept with its
place: the riser line where the 3D camera put it on the ground (odometry), the way the chair faced,
the riser's height, the camera's trust. Going the other way it counts as the camera's report again
(Source.CAMERA, behind) only while the 3D camera behind reads a step up at that same line and of
that height, the chair is backing towards it, and it is fresh in time and near in distance: the
same flight seen by two sensors, not one sensor twice. A step anywhere else, or of another
height, or a flight the camera never saw, stays the 3D camera's alone (a lone step: the core stops).

Pure Python, no ROS: sahara_gate_node.py feeds it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class WitnessSettings:
    pair_s: float = 1.0  # the camera's stairs and the 3D camera's step this near in time: one sight
    keep_s: float = 60.0  # kept this long (turning round and backing take about 20 s)
    keep_m: float = 3.0  # and only while the riser is this near behind the rear 3D camera
    along_m: float = 0.3  # the riser read behind may be this far from the kept line along the way
    across_m: float = 1.0  # and this far to the side of where the camera saw it
    height_m: float = 0.05  # its height this near the kept one
    facing_rad: float = math.radians(35.0)  # the chair's way and the flight's this near
    blind_m: float = 1.0  # a step read at 0 m is somewhere in the 3D camera's near blind zone


@dataclass(frozen=True)
class Sight:
    """A flight the camera and the 3D camera saw together: its first riser's line on the ground."""

    at: float
    x: float  # a point of the riser line (odometry)
    y: float
    yaw: float  # the way into the flight, across the riser line
    height_m: float
    trust: float


class FlightWitness:
    def __init__(self, st: WitnessSettings | None = None):
        self.st = st or WitnessSettings()
        self.camera_at: tuple[float, float] | None = None  # the camera's last stairs: time, trust
        self.sight: Sight | None = None

    def camera_stairs(self, now: float, trust: float) -> None:
        """The camera (stairs classifier) sees stairs up the way the chair goes."""
        self.camera_at = (now, trust)

    def depth_step(
        self, now: float, riser: tuple[float, float], yaw: float, height_m: float
    ) -> None:
        """The 3D camera reads a step up at riser (odometry) the way the chair goes (yaw), going
        forwards: with the camera's stairs at the same moment, the flight is kept."""
        cam = self.camera_at
        if cam is None or not 0.0 <= now - cam[0] <= self.st.pair_s or not math.isfinite(height_m):
            return
        self.sight = Sight(now, riser[0], riser[1], yaw, height_m, cam[1])

    def confirms(
        self,
        now: float,
        camera: tuple[float, float],
        yaw: float,
        distance_m: float,
        height_m: float,
    ) -> float | None:
        """The kept camera's trust when the rear 3D camera's step up (distance_m from the camera at
        camera, odometry, looking along yaw; height_m) is the kept flight; else None."""
        s, st = self.sight, self.st
        if s is None or not 0.0 <= now - s.at <= st.keep_s:
            return None
        if not math.isfinite(height_m) or abs(height_m - s.height_m) > st.height_m:
            return None
        if math.cos(yaw - s.yaw) < math.cos(st.facing_rad):
            return None
        c, si = math.cos(yaw), math.sin(yaw)
        dx, dy = s.x - camera[0], s.y - camera[1]
        ahead = dx * c + dy * si  # the kept riser, along the way the rear camera looks
        aside = -dx * si + dy * c
        if abs(aside) > st.across_m or not -st.along_m <= ahead <= st.keep_m:
            return None
        if distance_m <= 0.05:  # at 0 m: the riser is in the near blind zone
            ok = ahead <= st.blind_m + st.along_m
        else:
            ok = abs(distance_m - ahead) <= st.along_m
        return s.trust if ok else None
