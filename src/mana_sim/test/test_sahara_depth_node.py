"""sahara_depth_node: the rear 3D camera's second set of settings, for Stair mode."""

import copy
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rclpy
from mana_core.decision import Ground, Limits, Mode, Mount, Source
from mana_core.decision import GroundReport as CoreGround
from mana_core.decision import MotionReport as CoreMotion
from mana_core.two_way import TwoWayCore, TwoWayMonitor
from mana_perception.synthetic import render
from mana_sim.sahara_depth_node import SaharaDepthNode
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState

from mana_msgs.msg import GroundReport, MotionReport, ObstacleReport
from mana_perception import depth as dp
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


def odometer(node, metres, jump=False):
    """The chair has travelled this far from where it began, in a line: in steps it can make on
    its tracks (0.04 m each 0.3 s), or with jump in one message, as a reset or a slip gives."""
    x0 = metres if node.position is None else node.position[0]
    n = 1 if jump else max(1, math.ceil(abs(metres - x0) / 0.04 - 1e-9))
    for k in range(1, n + 1):
        node.odometer_s = getattr(node, "odometer_s", 1.0) + 0.3
        m = Odometry()
        m.header.stamp.sec = int(node.odometer_s)
        m.header.stamp.nanosec = int((node.odometer_s % 1.0) * 1e9)
        m.pose.pose.position.x = x0 + (metres - x0) * k / n
        m.pose.pose.orientation.w = 1.0
        node.on_odom(m)


def at_the_top(node, past):
    """Backing up a flight, the last riser was read 0.3 m ahead of the camera, and the camera has
    gone on until it is past m beyond it."""
    odometer(node, 0.0)
    node.correct_ground(ground(GroundReport.STAIRS_UP, 0.3, step=0.17))
    odometer(node, 0.3 + past)


def test_the_landing_under_the_camera_is_sent_as_unknown_and_a_real_drop_as_a_drop(node):
    arms(node, 1.0)
    node.slope = -0.55  # backing up a flight
    at_the_top(node, 0.5)  # a landing there reads 0.5 * tan(0.55) = 0.31 m below the chair's plane
    m = ground(GroundReport.DROP, 0.0, step=0.3, seen=2.5)
    node.correct_ground(m)
    assert m.ground == GroundReport.UNKNOWN and m.trust == 0.0 and math.isnan(m.distance_m)
    for step in (0.5, 1.4):  # a ledge at the top reads deeper than the landing there
        m = ground(GroundReport.DROP, 0.0, step=step, seen=2.5)
        node.correct_ground(m)
        assert m.ground == GroundReport.DROP and m.distance_m == 0.0, step
    arms(node, 0.0)  # Drive mode: nothing is changed
    m = ground(GroundReport.DROP, 0.0, step=0.3, seen=2.5)
    node.correct_ground(m)
    assert (m.ground, m.distance_m, m.seen_to_m) == (GroundReport.DROP, 0.0, 2.5)


@pytest.mark.parametrize("jump", [False, True])
def test_an_odometry_jump_forgets_where_the_top_is_so_the_drop_is_sent(node, jump):
    """#401 review: every odometry step was added, so a reset or a slip near the top moved the
    top's place, and a drop there could be hidden as the landing. 0.9 m in one message is no
    travel on the tracks: the top is forgotten and the drop goes out as one."""
    arms(node, 1.0)
    node.slope = -0.55
    at_the_top(node, 0.2)
    odometer(node, 1.4, jump=jump)  # the camera 1.1 m past the riser read: a landing is 0.67 m
    m = ground(GroundReport.DROP, 0.0, step=0.6, seen=2.5)
    node.correct_ground(m)
    assert m.ground == (GroundReport.DROP if jump else GroundReport.UNKNOWN)
    odometer(node, 1.5)  # on again in steps: where the top is is still not known
    m = ground(GroundReport.DROP, 0.0, step=0.6, seen=2.5)
    node.correct_ground(m)
    assert m.ground == (GroundReport.DROP if jump else GroundReport.UNKNOWN)


def test_with_no_riser_read_there_is_no_telling_a_landing_from_a_drop(node):
    arms(node, 1.0)
    node.slope = -0.55
    odometer(node, 3.0)
    m = ground(GroundReport.DROP, 0.0, step=0.3, seen=2.5)
    node.correct_ground(m)
    assert m.ground == GroundReport.DROP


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
        self.monitor = TwoWayMonitor(Limits(climb_reverse=True), ahead, behind)
        self.core.look(True)
        self.monitor.look(True)
        self.node, self.t, self.nose_down = node, 0.0, 0.0
        self.verdict = None  # the monitor's, on the same reports as the core's

    def run(self, m, camera=Ground.FLAT, seconds=0.5):
        for _ in range(round(seconds * 10)):
            self.t += 0.1
            sent = copy.deepcopy(m)
            self.node.correct_ground(sent)
            for x in (self.core, self.monitor):
                x.on_motion(CoreMotion(self.t, 1.0, self.nose_down, 0.0))
                x.on_ground(CoreGround(self.t, 0.9, Source.CAMERA, camera), True)
                x.on_ground(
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
            self.verdict = self.monitor.check(self.t, decision.stop, decision.speed_limit)
        assert self.core.behind  # the reasons here say "ahead": core_node says them as "behind"
        return decision

    def climbing(self, uphill):
        """On the tracks, pitched on what it is backing up."""
        arms(self.node, 1.0)
        odometer(self.node, 0.0)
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
    odometer(node, 1.5)  # the riser was read 0.5 m ahead: the camera is 1.0 m past it
    d = drive.run(ground(GroundReport.DROP, 0.0, step=0.5, seen=2.5))
    assert (d.mode, d.stop) == (Mode.TRACKS, False), d.reason


@pytest.mark.parametrize("raw", [0.3, -0.05, 1.0])
def test_a_drop_that_came_into_view_is_not_taken_for_the_landing(node, raw):
    drive = Reversing(node)
    drive.climbing(0.55)
    odometer(node, 1.5)
    drive.run(ground(GroundReport.DROP, raw, step=0.5, seen=2.5))
    d = drive.run(ground(GroundReport.DROP, 0.0, step=0.5, seen=2.5), seconds=5.0)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


def test_one_frame_of_other_ground_does_not_make_a_drop_the_landing(node):
    """A drop read 1.0 m off, one frame of stairs up, then the same drop at 0 m (a landing there
    reads 0.31 m deep, the drop 0.35 m): the drop is still a drop to the core and the monitor."""
    drive = Reversing(node)
    drive.climbing(0.55)
    odometer(node, 1.5)
    drive.run(ground(GroundReport.DROP, 1.0, step=0.35, seen=2.5), seconds=0.1)
    drive.run(ground(GroundReport.STAIRS_UP, 0.4, step=0.17), Ground.STAIRS_UP, seconds=0.1)
    odometer(node, 2.4)  # 0.5 m past that riser: a landing is 0.31 m below the plane there
    for _ in range(3):
        d = drive.run(ground(GroundReport.DROP, 0.0, step=0.35, seen=2.5), seconds=0.1)
        assert (d.stop, d.reason) == (True, "Drop ahead, stopping")
        assert drive.verdict.stop


def test_a_drop_that_came_into_view_stays_one_until_stair_mode_ends_or_the_chair_is_level(node):
    def came_and_was_met_at_the_top():
        Reversing(node).climbing(0.55)
        odometer(node, 2.4)
        node.correct_ground(ground(GroundReport.DROP, 1.0, step=0.35, seen=2.5))
        node.correct_ground(ground(GroundReport.STAIRS_UP, 0.4, step=0.17))
        odometer(node, 3.3)  # 0.5 m past that riser: a landing is 0.31 m below the plane there

    def met():
        m = ground(GroundReport.DROP, 0.0, step=0.35, seen=2.5)
        node.correct_ground(m)
        return m.ground

    came_and_was_met_at_the_top()
    assert met() == GroundReport.DROP
    clock = {"now": 100.0}
    node.now_s = lambda: clock["now"]
    node.slope = 0.0  # level, but not for level_hold_s yet
    node.correct_ground(ground(GroundReport.FLAT, math.nan))
    clock["now"] += 1.0
    node.slope = -0.55
    assert met() == GroundReport.DROP  # the level spell was broken
    node.slope = 0.0
    node.correct_ground(ground(GroundReport.FLAT, math.nan))
    clock["now"] += 2.5
    node.correct_ground(ground(GroundReport.FLAT, math.nan))  # level for longer than level_hold_s
    node.slope = -0.55
    assert met() == GroundReport.UNKNOWN
    came_and_was_met_at_the_top()  # a fresh one
    assert node.drop_came
    arms(node, 0.0)  # Stair mode ends: Drive mode's frames are not the flight's
    arms(node, 1.0)
    assert not node.drop_came


# ---- a flight read as rendered frames (mana_perception.synthetic), through the reader, the node
# and the core, backing up it with the tracks' end CAM_TO_TRACKS_M in front of the camera

STAIR_READER = replace(
    dp.DEFAULTS,
    min_range_m=PARAMS["stair_min_range_m"],
    max_range_m=PARAMS["stair_max_range_m"],
)
STAIR_CAMERA = dp.Camera.from_fov(
    320, 240, 1.2, PARAMS["stair_camera_height_m"], PARAMS["stair_camera_pitch_rad"]
)
CAM_TO_TRACKS_M = (
    -sahara.stair_camera(CONFIG, "rear_depth_link")[0] - CONFIG["chair"]["rear_tracks_m"]
)


def backing_up(node, slope, rise, run, top, drop=0.0, treads=True):
    """Back up a flight that rises rise every run and ends at top with a drop of that depth to
    the floor beyond (0: a landing at its height; treads False: a plain slope), frame by frame:
    how far the tracks' end was short of the edge when the core or the monitor first stopped
    (negative: past it), and the reason; None if they never did."""
    arms(node, 1.0)
    odometer(node, 0.0)
    drive = Reversing(node)
    drive.climbing(slope)
    if not treads:
        node.top_at_m = math.nan  # no riser was read on it
    seen_as = dp.tilted(STAIR_CAMERA, -slope)
    for s in np.arange(top - 1.0, top + 1.45, 0.04):  # the camera s m along the flight
        odometer(node, s - (top - 1.0))

        def height(x, s=s):
            x = np.asarray(x, float) + s
            steps = np.floor(np.minimum(x, top) / run) * rise if treads else np.minimum(x, top)
            steps = steps if treads else steps * rise / run
            level = (np.floor(top / run) * rise if treads else top * rise / run) - s * rise / run
            return np.where(x >= top, level - drop, steps - s * rise / run)

        r = dp.read_ground(
            render(height, seen_as, rows=240, cols=320), STAIR_CAMERA, STAIR_READER, -slope
        )
        m = GroundReport(
            ground=r.ground,
            distance_m=r.distance_m,
            step_height_m=r.step_height_m,
            seen_to_m=r.seen_to_m,
            trust=0.0 if r.ground == dp.UNKNOWN else 0.9,
        )
        d = drive.run(m, Ground.STAIRS_UP, seconds=0.2)
        if d.stop or drive.verdict.stop:
            return top - (s - CAM_TO_TRACKS_M), d.reason
    return None, None


@pytest.mark.parametrize("ledge", [0.3, 0.35])
def test_a_ledge_at_the_top_of_a_flight_stops_the_chair_before_its_tracks_pass_the_edge(
    node, ledge
):
    gap, why = backing_up(node, 0.55, 0.17, 0.28, 3.08, drop=ledge)
    assert why == "Drop ahead, stopping"
    assert gap > 0.3, gap


@pytest.mark.parametrize("ledge", [0.15, 0.17, 0.2, 0.21])
def test_a_shallow_ledge_at_the_top_stops_the_chair_before_it_tips_over_the_edge(node, ledge):
    """#401 review: a ledge 0.15 to 0.21 m deep hides the top riser from the camera, and reads as
    the landing one tread nearer. Backing off it in the stair posture is not known to be safe
    (the chair would tip back past level onto the floor below), so the chair stops: once it is
    still pitched past where it would tip level at the top the risers gave, before base_link is
    over the real top nosing (the camera stair_tip_m past it), with room to brake (0.1 m)."""
    gap, why = backing_up(node, 0.55, 0.17, 0.28, 3.08, drop=ledge)
    assert why == "Drop ahead, stopping"
    past = CAM_TO_TRACKS_M - gap  # where the camera stood past the top nosing
    assert past < PARAMS["stair_tip_m"] - 0.1, past


@pytest.mark.parametrize("ledge", [0.3, 0.4, 0.5, 0.6])
def test_a_ledge_at_the_top_of_a_plain_slope_stops_the_chair_before_its_tracks_pass_the_edge(
    node, ledge
):
    gap, why = backing_up(node, 0.55, 0.17, 0.28, 3.08, drop=ledge, treads=False)
    assert why == "Drop ahead, stopping"
    assert gap > 0.3, gap


@pytest.mark.parametrize(
    "slope, rise, run, top",
    [(0.55, 0.17, 0.28, 3.08), (0.45, 0.15, 0.30, 3.0), (0.6, 0.18, 0.26, 2.86)],
)
def test_the_landing_at_the_top_of_a_flight_does_not_stop_the_climb_on_rendered_frames(
    node, slope, rise, run, top
):
    assert backing_up(node, slope, rise, run, top) == (None, None)


def test_a_drop_backed_up_to_on_wheels_stops_as_ever(node):
    drive = Reversing(node)
    drive.node.slope = -0.227
    d = drive.run(ground(GroundReport.DROP, 0.0, step=0.23, seen=0.93), seconds=1.0)
    assert (d.mode, d.stop, d.reason) == (Mode.WHEELS, True, "Drop ahead, stopping")
