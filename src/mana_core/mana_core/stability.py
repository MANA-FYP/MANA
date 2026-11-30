"""Static tip-over margin of the device. Pure Python, no ROS.

The measure is the static tip-over angle margin: with the device standing still on a slope, the
angle in degrees by which it could tilt further, in the pitch plane or the roll plane, before
the line of gravity through its centre of mass (CoM) falls on a tipping edge of the support
polygon. At each edge it is the angle between the line from the CoM straight down the body axis
and the line from the CoM to the edge (atan2 of the CoM's distance to the edge over its height),
less the angle by which the slope tilts gravity towards that edge. Level, with the CoM at the
centre, it is atan(half the polygon's size / CoM height); on a slope of p degrees it is p less.

It is the angle form of the static stability margin of Messuri and Klein (IEEE J. Robotics and
Automation 1(3), 1985) without the energy: the least tilt that tips the device. The force-angle
measure of Papadopoulos and Rey (Vehicle System Dynamics 33(1), 2000) adds inertial forces; this
one does not, so it holds for a device that moves slowly (docs/decisions.md, D16; docs/mpc-design.md
on the branch docs/mpc-design). The pitch and roll planes are taken one at a time, not together.

Frame as in REP 103: x ahead, y left; pitch positive is nose down, roll positive is left side up.
The polygon is a rectangle centred on the device's centre; the CoM is given from that centre.
"""

import math
from typing import NamedTuple


class Margin(NamedTuple):
    pitch_deg: float  # to tip over the front or the rear edge
    roll_deg: float  # to tip over the left or the right edge

    @property
    def least_deg(self) -> float:
        return min(self.pitch_deg, self.roll_deg)


def _edges(pitch_rad, roll_rad, fore_m, left_m, length_m, width_m):
    """(plane, CoM's distance to the edge, tilt of gravity towards that edge) for each edge."""
    return [
        ("pitch", length_m / 2 - fore_m, -pitch_rad),  # front: nose down moves gravity forward
        ("pitch", length_m / 2 + fore_m, pitch_rad),  # rear
        ("roll", width_m / 2 - left_m, roll_rad),  # left: left side up moves it right, so away
        ("roll", width_m / 2 + left_m, -roll_rad),  # right
    ]


def tip_margin(
    pitch_rad: float,
    roll_rad: float,
    com_height_m: float,
    length_m: float,
    width_m: float,
    com_fore_m: float = 0.0,
    com_left_m: float = 0.0,
) -> Margin:
    """The margin in each plane, in degrees; negative means the device is already past it.
    com_height_m is above the ground contact, length_m and width_m are the polygon's."""
    edges = _edges(pitch_rad, roll_rad, com_fore_m, com_left_m, length_m, width_m)
    least = {"pitch": math.inf, "roll": math.inf}
    for plane, a, tilt in edges:
        least[plane] = min(least[plane], math.degrees(math.atan2(a, com_height_m) + tilt))
    return Margin(least["pitch"], least["roll"])


def margin_per_metre_of_height(
    pitch_rad: float,
    roll_rad: float,
    com_height_m: float,
    length_m: float,
    width_m: float,
    com_fore_m: float = 0.0,
    com_left_m: float = 0.0,
) -> float:
    """How the least margin changes with the CoM's height, in degrees per metre (negative: a
    higher CoM tips sooner). For the edge that governs: d atan2(a, h) / dh = -a / (a^2 + h^2)."""
    h = com_height_m
    edges = _edges(pitch_rad, roll_rad, com_fore_m, com_left_m, length_m, width_m)
    _, a, _ = min(edges, key=lambda e: math.atan2(e[1], h) + e[2])
    return math.degrees(-a / (a * a + h * h))


def with_payload(
    base_kg: float,
    base_com: tuple[float, float, float],
    payload_kg: float,
    payload_com: tuple[float, float, float],
) -> tuple[float, float, float]:
    """The CoM (x ahead, y left, z up, any one origin) of the device with its payload."""
    total = base_kg + payload_kg
    return tuple(
        (base_kg * b + payload_kg * p) / total for b, p in zip(base_com, payload_com, strict=True)
    )
