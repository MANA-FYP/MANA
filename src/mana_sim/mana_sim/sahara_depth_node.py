"""ROS 2 node: mana_perception's depth_node for SAHARA's rear 3D camera, with one set of settings
for Drive mode and one for Stair mode (issue #376). Used only by launch/sahara.launch.py.

In Stair mode the body leans back about 46 degrees on level floor: the rear camera is then 0.55 m
above the ground under the tracks instead of 1.55 m, looks 80 degrees down and sits 0.5 m behind
the tracks' end (sahara.stair_camera, from config/sahara_mounts.yaml). There this node
- reads the ground with that height and tilt, and the slope the chair is on instead of the body's
  pitch;
- gives distances as from where the camera is in Drive mode, which is what the core is told;
- takes nothing lower than a stair riser for an obstacle: it is the steps;
- with climb_reverse on (the core's setting), sends a drop that may be the landing under the
  camera at the top of a flight as unknown (sahara.landing_under_camera), unless it came into
  view from further off. Off, every drop is sent.
While the arms are on the way between the modes it reads nothing. In Drive mode it is depth_node.

Parameters: depth_node's (Drive mode), stair_* from sahara.rear_stair_settings, and climb_reverse.
It also reads joint_states, for how far into Stair mode the arms are.
"""

import copy
import math
from dataclasses import replace

import rclpy
from mana_perception.depth_node import DepthNode
from mana_perception.floor_hazard import Persist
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
        self.reach_m = p("stair_reach_m", 1.425)
        self.offset_rad = p("stair_pitch_offset_rad", -0.8)
        low = p("stair_min_range_m", -0.3)
        high = p("stair_max_range_m", 3.0)
        obstacle = p("stair_min_obstacle_m", 0.25)
        self.climbs_backwards = self.declare_parameter("climb_reverse", False).value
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
        self.drop_came = False
        self.floor_seen, self.floor_wide = Persist(), Persist()

    def on_joints(self, m: JointState) -> None:
        if "rear_arm_left_joint" in m.name:
            self.share = sahara.climb_share(m.position[list(m.name).index("rear_arm_left_joint")])
            if not sahara.arms_moving(self.share):
                self.use(self.share > 0.5)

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
        if m.ground == GroundReport.DROP:
            # a drop that came into view from further off stays one, whatever it reads like once
            # it is under the camera
            self.drop_came = self.drop_came or m.distance_m != 0.0
        elif m.ground != GroundReport.UNKNOWN:
            self.drop_came = False
        if (
            self.climbs_backwards
            and not self.drop_came
            and m.ground == GroundReport.DROP
            and sahara.landing_under_camera(
                m.step_height_m, m.distance_m, m.seen_to_m, self.slope, self.reach_m
            )
        ):
            m.ground, m.trust = GroundReport.UNKNOWN, 0.0
            m.distance_m = m.step_height_m = math.nan
        if m.distance_m != 0.0:  # exactly 0 is the blind zone, "right there": it stays
            m.distance_m += self.shift_m
        if m.seen_to_m > 0.0:
            m.seen_to_m += self.shift_m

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
