"""Take slam_toolbox's jumps out of the lidar map pose, with the wheels as the check (#43). No ROS.

slam_toolbox's localisation can jump a metre along a bare corridor, where one stretch of wall
looks like the next, and stay there until a corner or a cabinet sets it right (docs/results.md).
Localisers have no failure check of their own, and ROS users who meet such jumps ignore an update
that implies a very large one; a jump shows as an abrupt change of pose that the motion did not
make. So each lidar pose is compared with the one before it (half a second apart, slam_toolbox
gives about two a second while moving): the wheels' move over that time, turned into the map's
heading, is where it should be. Over half a second the wheels hardly drift, so a difference over
`jump_m` is a jump. It is added to an offset that is taken off every pose after it. The offset
fades with a time constant of `fade_s`, so a lasting correction (the lidar was right after all) is
taken in the end. When the lidar jumps back, the jump cancels the offset: if what is left is under
`jump_m`, the lidar is where it was before the first jump, so the offset is cleared, not left as a
fraction of a metre the other way (Waqas, #181: a 1.2 m jump undone 15 s later left 0.26 m).

The settings come from four runs on the indoor loop (two laps each): with 0.5 m and 60 s the worst
error went from 1.26 to 0.59 m and from 1.13 to 0.33 m in the two with a jump, and stayed the same
(0.35 and 0.40 m) in the two without. Any jump_m from 0.35 to 0.8 m left those two unchanged.
Those four runs were recorded before the loop driver's start-pose fix (#179), so the settings were
tuned on logs with that bias; they were not tuned again after it.

The check needs the wheels' pose to be current. If the wheel odometry stops coming while the chair
moves, the wheels' move reads as nothing and every true step of the lidar looks like a jump, so the
pose would stay where it was (#481). So a wheels' pose older than `stale_s` at the lidar pose's
time is not used: the lidar pose passes (with the offset already held), and the check starts again
from the next pose that has current wheels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

Pose = tuple[float, float, float]  # x, y (m), heading (rad)


@dataclass
class JumpFilter:
    jump_m: float = 0.5
    fade_s: float = 60.0
    stale_s: float = 0.5  # one lidar pose's time, ten of the wheels' (20 Hz): older is not used
    offset: list[float] = field(default_factory=lambda: [0.0, 0.0])  # taken off the lidar pose
    last: tuple[float, Pose, Pose | None] | None = None  # time, lidar pose, wheels' pose at it
    odom: Pose | None = None  # the wheels' latest pose
    odom_t: float | None = None  # its time (None: not given, taken as current)
    jumps: int = 0

    def on_odom(self, odom: Pose, t: float | None = None) -> None:
        self.odom, self.odom_t = odom, t

    def correct(self, t: float, pose: Pose) -> Pose:
        """The lidar pose with the jumps taken out."""
        wheels = self.odom
        if self.odom_t is not None and t - self.odom_t > self.stale_s:
            wheels = None  # the wheels have stopped coming: they cannot check this pose (#481)
        if self.last is not None:
            t0, (x0, y0, a0), o0 = self.last
            if wheels is not None and o0 is not None:
                turn = a0 - o0[2]  # the map's heading minus the wheels' at the last pose
                dx, dy = wheels[0] - o0[0], wheels[1] - o0[1]
                c, s = math.cos(turn), math.sin(turn)
                ex = (pose[0] - x0) - (dx * c - dy * s)
                ey = (pose[1] - y0) - (dx * s + dy * c)
                if math.hypot(ex, ey) > self.jump_m:
                    self.offset[0] += ex
                    self.offset[1] += ey
                    self.jumps += 1
                    if math.hypot(*self.offset) < self.jump_m:  # a jump back: the lidar is right
                        self.offset = [0.0, 0.0]
            fade = math.exp(-max(0.0, t - t0) / self.fade_s)
            self.offset[0] *= fade
            self.offset[1] *= fade
        if self.odom is not None:
            self.last = (t, pose, wheels)
        return pose[0] - self.offset[0], pose[1] - self.offset[1], pose[2]
