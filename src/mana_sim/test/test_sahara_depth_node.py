"""sahara_depth_node: the rear 3D camera's second set of settings, for Stair mode."""

import copy
import math
from pathlib import Path

import pytest
import rclpy
from mana_core.decision import Ground, Limits, Mode, Mount, Source
from mana_core.decision import GroundReport as CoreGround
from mana_core.decision import MotionReport as CoreMotion
from mana_core.two_way import TwoWayCore
from mana_sim.sahara_depth_node import SaharaDepthNode
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState

from mana_msgs.msg import GroundReport, MotionReport, ObstacleReport
from mana_sim import sahara

CONFIG = sahara.load(str(Path(__file__).resolve().parents[1] / "config" / "sahara_mounts.yaml"))
PARAMS = {
    **sahara.depth_settings(CONFIG, "rear_depth_link"),
    **sahara.rear_stair_settings(CONFIG),
}


def made(climb_reverse):
    rclpy.init()
    params = {**PARAMS, "climb_reverse": climb_reverse}
    node = SaharaDepthNode(parameter_overrides=[Parameter(k, value=v) for k, v in params.items()])
    yield node
    node.destroy_node()
    rclpy.shutdown()


@pytest.fixture
def node():  # as on SAHARA, whose core has climb_reverse on
    yield from made(True)


@pytest.fixture
def forward_climber():
    yield from made(False)


def arms(node, share):
    angle = share * sahara.REAR_ARM_STAIR_RAD
    node.on_joints(JointState(name=["rear_arm_left_joint"], position=[angle]))


def test_stair_mode_has_its_own_settings_and_drive_mode_s_are_depth_node_s(node):
    drive = (node.height_m, node.pitch_rad, node.settings, node.structure)
    assert drive[:2] == (1.55, 0.6)
    arms(node, 1.0)
    assert (node.height_m, node.pitch_rad) == pytest.approx((0.551, 1.4), abs=0.002)
    assert node.settings.min_range_m < 0 and node.structure.min_height_m == 0.25
    arms(node, 0.5)  # on the way: the settings wait for the arms to arrive
    assert node.height_m < 1.0
    arms(node, 0.0)
    assert (node.height_m, node.pitch_rad, node.settings, node.structure) == drive


def test_in_stair_mode_the_slope_is_the_ground_s_not_the_leaning_body_s(node):
    lean = CONFIG["chair"]["stair_lean_rad"]
    for share, pitch, slope in ((1.0, lean, 0.0), (0.0, 0.1, 0.1)):
        arms(node, share)
        node.on_motion(MotionReport(pitch_rad=pitch, trust=1.0))
        assert node.chair_pitch[0] == pytest.approx(slope, abs=1e-6)


def ground(kind, distance, step=0.2, seen=1.4):
    return GroundReport(
        ground=kind, distance_m=distance, step_height_m=step, seen_to_m=seen, trust=0.9
    )


def test_in_stair_mode_distances_are_told_from_where_the_camera_is_in_drive_mode(node):
    arms(node, 1.0)
    shift = PARAMS["stair_shift_m"]
    for raw, told in ((0.3, 0.3 + shift), (-0.05, shift - 0.05), (0.0, 0.0)):  # 0: blind zone
        m = ground(GroundReport.CURB, raw)
        node.correct_ground(m)
        assert m.distance_m == pytest.approx(told, abs=1e-5), raw
        assert m.seen_to_m == pytest.approx(1.4 + shift, abs=1e-5)
    m = ObstacleReport(distance_m=0.1)
    node.correct_obstacle(m)
    assert m.distance_m == pytest.approx(0.1 + shift, abs=1e-5)


def test_the_landing_under_the_camera_is_sent_as_unknown_and_a_real_drop_as_a_drop(node):
    arms(node, 1.0)
    node.slope = -0.55  # backing up a flight
    m = ground(GroundReport.DROP, 0.0, step=0.5, seen=2.5)
    node.correct_ground(m)
    assert m.ground == GroundReport.UNKNOWN and m.trust == 0.0 and math.isnan(m.distance_m)
    m = ground(GroundReport.DROP, 0.0, step=1.4, seen=2.5)
    node.correct_ground(m)
    assert m.ground == GroundReport.DROP and m.distance_m == 0.0
    arms(node, 0.0)  # Drive mode: nothing is changed
    m = ground(GroundReport.DROP, 0.0, step=0.5, seen=2.5)
    node.correct_ground(m)
    assert (m.ground, m.distance_m, m.seen_to_m) == (GroundReport.DROP, 0.0, 2.5)


def test_without_climb_reverse_every_drop_is_sent(forward_climber):
    arms(forward_climber, 1.0)
    for slope, step in ((-0.55, 0.5), (-0.4, 0.3)):
        forward_climber.slope = slope
        m = ground(GroundReport.DROP, 0.0, step=step, seen=2.5)
        forward_climber.correct_ground(m)
        assert (m.ground, m.distance_m) == (GroundReport.DROP, 0.0), slope
        assert m.trust == pytest.approx(0.9)


# ---- what the core does with what the node sends, reversing


class Reversing:
    """SAHARA's core with climb_reverse on, looking behind, fed at 10 Hz: the rear camera's
    ground classifier (flat unless named) and the rear 3D camera through the node."""

    def __init__(self, node):
        mounts = sahara.core_mount(CONFIG)
        chair = dict(
            top_mps=1.0, reaction_s=0.5, decel_mps2=1.0, ground_sensors=2, depth_required=True
        )
        ahead = Mount(**chair, **{k: v for k, v in mounts.items() if "." not in k})
        behind = Mount(**chair, **{k[5:]: v for k, v in mounts.items() if k.startswith("rear.")})
        self.core = TwoWayCore(Limits(climb_reverse=True), ahead, behind)
        self.core.look(True)
        self.node, self.t, self.nose_down = node, 0.0, 0.0

    def run(self, m, camera=Ground.FLAT, seconds=0.5):
        for _ in range(round(seconds * 10)):
            self.t += 0.1
            self.core.on_motion(CoreMotion(self.t, 1.0, self.nose_down, 0.0))
            sent = copy.deepcopy(m)
            self.node.correct_ground(sent)
            self.core.on_ground(CoreGround(self.t, 0.9, Source.CAMERA, camera), True)
            self.core.on_ground(
                CoreGround(
                    self.t,
                    sent.trust,
                    Source.DEPTH_CAMERA,
                    Ground(sent.ground),
                    sent.distance_m,
                    sent.step_height_m,
                    sent.seen_to_m,
                ),
                True,
            )
            decision = self.core.tick(self.t)
        assert self.core.behind  # the reasons here say "ahead": core_node says them as "behind"
        return decision

    def climbing(self, uphill):
        """On the tracks, pitched on what it is backing up."""
        arms(self.node, 1.0)
        self.run(ground(GroundReport.STAIRS_UP, 0.5, step=0.17), Ground.STAIRS_UP, 1.0)
        self.nose_down, self.node.slope = uphill, -uphill
        d = self.run(ground(GroundReport.FLAT, math.nan, seen=1.4), seconds=1.0)
        assert (d.mode, d.stop) == (Mode.TRACKS, False), d.reason


@pytest.mark.parametrize(
    "uphill, step, seen",
    [
        (0.227, 1.0, 2.5),  # the route's drop, pitched as on a curb
        (0.227, 0.23, 0.93),  # the curb's own platform (Gazebo): told as a drop, a false stop
        (0.28, 0.3, 2.5),  # pitched just less than on a flight
        (0.55, 1.0, 2.5),  # the route's drop, pitched as on a flight
        (0.55, 0.94, 2.5),  # just deeper than a landing can be
        (0.55, 0.3, 0.99),  # on a flight, ground not running on a metre
    ],
)
def test_a_drop_behind_stops_the_chair_while_it_climbs(node, uphill, step, seen):
    drive = Reversing(node)
    drive.climbing(uphill)
    d = drive.run(ground(GroundReport.DROP, 0.0, step=step, seen=seen))
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


def test_the_landing_at_the_top_does_not_stop_the_climb(node):
    drive = Reversing(node)
    drive.climbing(0.55)
    d = drive.run(ground(GroundReport.DROP, 0.0, step=0.5, seen=2.5))
    assert (d.mode, d.stop) == (Mode.TRACKS, False), d.reason


@pytest.mark.parametrize("raw", [0.3, -0.05, 1.0])
def test_a_drop_that_came_into_view_is_not_taken_for_the_landing(node, raw):
    drive = Reversing(node)
    drive.climbing(0.55)
    drive.run(ground(GroundReport.DROP, raw, step=0.5, seen=2.5))
    d = drive.run(ground(GroundReport.DROP, 0.0, step=0.5, seen=2.5), seconds=5.0)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")
    drive.run(ground(GroundReport.FLAT, math.nan, seen=1.4))  # gone from view: the landing again
    m = ground(GroundReport.DROP, 0.0, step=0.5, seen=2.5)
    node.correct_ground(m)
    assert m.ground == GroundReport.UNKNOWN


def test_a_drop_backed_up_to_on_wheels_stops_as_ever(node):
    drive = Reversing(node)
    drive.node.slope = -0.227
    d = drive.run(ground(GroundReport.DROP, 0.0, step=0.23, seen=0.93), seconds=1.0)
    assert (d.mode, d.stop, d.reason) == (Mode.WHEELS, True, "Drop ahead, stopping")
