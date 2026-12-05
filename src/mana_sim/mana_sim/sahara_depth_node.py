"""ROS 2 node: mana_perception's depth_node for SAHARA's rear 3D camera, with one set of settings
for Drive mode and one for Stair mode (issue #376). Used only by launch/sahara.launch.py.

In Stair mode the body leans back about 46 degrees on level floor: the rear camera is then 0.55 m
above the ground under the tracks instead of 1.55 m, looks 80 degrees down and sits 0.5 m behind
the tracks' end (sahara.stair_camera, from config/sahara_mounts.yaml). There this node
- reads the ground with that height and tilt, and the slope the chair is on instead of the body's
  pitch;
- gives distances as from where the camera is in Drive mode, which is what the core is told;
- takes nothing lower than a stair riser for an obstacle: it is the steps;
- with climb_reverse on (the core's setting), sends a drop that is the landing under the camera
  at the top of a flight as unknown (sahara.landing_under_camera): one no deeper than level
  ground would read there, with the camera as far past the top nosing as the last riser read
  and the odometry since say. A ledge at the top reads deeper than that and goes out as a drop.
  A drop that came into view from further off goes out as one until Stair mode ends or the
  chair has been level for level_hold_s. Off, every drop is sent.
That UNKNOWN goes out on the one ground topic, so the monitor gets the same weakened report as
the core: this is the one place where a stop is relaxed before the monitor sees it (a monitor
rule on the raw drop would stop at every landing).
While the arms are on the way between the modes it reads nothing. In Drive mode it is depth_node.

Parameters: depth_node's (Drive mode), stair_* from sahara.rear_stair_settings, climb_reverse and
level_hold_s (the core's, 2 s). It also reads joint_states, for how far into Stair mode the arms
are, and odom, for how far the chair has travelled.
"""

import copy
import math
from dataclasses import replace

import rclpy
from mana_perception.depth_node import DepthNode
from mana_perception.floor_hazard import Persist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import JointState

from mana_msgs.msg import GroundReport
from mana_sim import sahara


class _Out:
    """A publisher that has the node correct a report before it goes out."""

    def __init__(self, publisher, correct):
        self.publisher, self.correct = publisher, correct

    def publish(self, m) -> None:
        self.correct(m)
        self.publisher.publish(m)


class SaharaDepthNode(DepthNode):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        def p(name: str, value: float) -> float:
            return self.declare_parameter(name, value).value

        height = p("stair_camera_height_m", 0.552)
        pitch = p("stair_camera_pitch_rad", 1.4)
        self.shift_m = p("stair_shift_m", 0.975)
        self.tip_m = p("stair_tip_m", 1.425)
        self.offset_rad = p("stair_pitch_offset_rad", -0.8)
        low = p("stair_min_range_m", -0.3)
        high = p("stair_max_range_m", 3.0)
        obstacle = p("stair_min_obstacle_m", 0.25)
        self.climbs_backwards = self.declare_parameter("climb_reverse", False).value
        self.level_hold_s = p("level_hold_s", 2.0)
        drive = (self.height_m, self.pitch_rad, self.settings, self.structure, self.floor)
        stair = (
            height,
            pitch,
            replace(self.settings, min_range_m=low, max_range_m=high),
            # past the tracks' end: nothing of the chair is in view
            replace(
                self.structure,
                min_range_m=low,
                max_range_m=high,
                body_m=low,
                min_height_m=obstacle,
            ),
            replace(self.floor, min_range_m=low, body_m=low, min_height_m=obstacle),
        )
        self.modes = {False: drive, True: stair}
        self.stair = False
        self.share = 0.0  # of Stair mode, from the rear arm
        self.slope = 0.0  # the last frame was read with
        self.drop_came = False  # the drop being read was read away from the blind zone first
        self.level_since = None  # the chair has been level since (now_s), for drop_came
        self.travelled_m, self.position = 0.0, None  # along the path, from odom
        self.odom_at = math.nan  # the last odometry message's time
        self.top_at_m = math.nan  # travelled_m where the last riser read lies: the top nosing
        self.ground = _Out(self.ground, self.correct_ground)
        self.obstacle = _Out(self.obstacle, self.correct_obstacle)
        self.create_subscription(JointState, "joint_states", self.on_joints, 10)

    def use(self, stair: bool) -> None:
        """The settings of one mode. What was remembered from the other mode's frames goes."""
        if stair == self.stair:
            return
        self.stair = stair
        self.height_m, self.pitch_rad, self.settings, self.structure, self.floor = self.modes[stair]
        if self.cam is not None:
            self.cam = replace(self.cam, height_m=self.height_m, pitch_rad=self.pitch_rad)
        self.chair_pitch = None
        self.hold.last, self.hold.after_climb = None, False
        self.rate.seen.clear()
        self.flight.down_at_s = -math.inf
        self.drop_came, self.level_since = False, None
        self.top_at_m = math.nan
        self.floor_seen, self.floor_wide = Persist(), Persist()

    def on_joints(self, m: JointState) -> None:
        if "rear_arm_left_joint" in m.name:
            self.share = sahara.climb_share(m.position[list(m.name).index("rear_arm_left_joint")])
            if not sahara.arms_moving(self.share):
                self.use(self.share > 0.5)

    def on_odom(self, m: Odometry) -> None:
        """How far the chair has gone, along its path, whichever way: where the top is is told
        by the last riser read, then the way travelled since. A step further than the chair can
        go between two messages (its top speed, and ODOM_JUMP_M) is a jump, not travel: a reset,
        or a slip near the top. It is not counted, and where the top is is forgotten, so that a
        drop there is sent as one (#401 review)."""
        super().on_odom(m)
        here = (m.pose.pose.position.x, m.pose.pose.position.y)
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        at = stamp if stamp > 0.0 else self.now_s()
        if self.position is not None:
            step = math.dist(self.position, here)
            top = sahara.TRACKS_TOP if self.stair else sahara.WHEELS_TOP
            if not step <= top * max(0.0, at - self.odom_at) + sahara.ODOM_JUMP_M:
                self.top_at_m = math.nan
            else:
                self.travelled_m += step
        self.position, self.odom_at = here, at

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_motion(self, m) -> None:
        if self.stair:  # the slope the chair is on, not the pitch of its leaning body
            m = copy.copy(m)
            m.pitch_rad = float(m.pitch_rad) + self.offset_rad
        super().on_motion(m)

    def on_image(self, m) -> None:
        if not sahara.arms_moving(self.share):
            super().on_image(m)

    def pitch_now(self, now, image=None) -> float:
        self.slope = super().pitch_now(now, image)
        return self.slope

    def correct_ground(self, m: GroundReport) -> None:
        if not self.stair:
            return
        self.hold_drop(m)
        if (
            self.climbs_backwards
            and not self.drop_came
            and m.ground == GroundReport.DROP
            and sahara.landing_under_camera(
                m.step_height_m,
                m.distance_m,
                m.seen_to_m,
                self.slope,
                self.travelled_m - self.top_at_m,
                self.tip_m,
            )
        ):
            m.ground, m.trust = GroundReport.UNKNOWN, 0.0
            m.distance_m = m.step_height_m = math.nan
        if m.distance_m != 0.0:  # exactly 0 is the blind zone, "right there": it stays
            m.distance_m += self.shift_m
        if m.seen_to_m > 0.0:
            m.seen_to_m += self.shift_m

    def hold_drop(self, m: GroundReport) -> None:
        """What this frame says about the flight: a drop that came into view from further off
        stays one, whatever it reads like once it is under the camera, and whatever other ground
        is read in between, until Stair mode ends or the chair has been level for level_hold_s;
        a riser read puts the top nosing at that distance from where the chair now is."""
        if m.ground == GroundReport.DROP and m.distance_m != 0.0:
            self.drop_came = True
        if m.ground in (GroundReport.STAIRS_UP, GroundReport.CURB) and m.distance_m > 0.0:
            self.top_at_m = self.travelled_m + m.distance_m
        now = self.now_s()
        if not abs(self.slope) < sahara.LEVEL_RAD:
            self.level_since = None
        elif self.level_since is None:
            self.level_since = now
        elif now - self.level_since >= self.level_hold_s:
            self.drop_came = False

    def correct_obstacle(self, m) -> None:
        if self.stair:
            m.distance_m = max(0.0, m.distance_m + self.shift_m)


def main(args=None):
    rclpy.init(args=args)
    node = SaharaDepthNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
