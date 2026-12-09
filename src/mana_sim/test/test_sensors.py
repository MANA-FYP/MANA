"""The sensor maths and the frames. No ROS, no Gazebo."""

import math
import re
from pathlib import Path

import pytest
from mana_sim.frames import SENSORS, quaternion
from mana_sim.host import TOP_SPEED

from mana_sim import converters as c

MODEL = Path(__file__).parents[1] / "models" / "mana_chair" / "model.sdf"


def test_a_level_chair_has_no_tilt():
    assert c.tilt(0.0, 0.0, 0.0, 1.0) == pytest.approx((0.0, 0.0))


def test_nose_down_is_a_positive_pitch_and_a_tilt_to_the_left_a_positive_roll():
    pitch, roll = c.tilt(*quaternion(0.0, 0.12, 0.0))
    assert (pitch, roll) == pytest.approx((0.12, 0.0))
    pitch, roll = c.tilt(*quaternion(0.2, 0.0, 0.5))  # the heading does not matter
    assert (pitch, roll) == pytest.approx((0.0, 0.2))


def test_wheels_that_match_the_ground_speed_do_not_slip():
    assert not c.wheel_slip([4.0] * 4, 0.6)  # 4 rad/s * 0.15 m = 0.6 m/s


def test_wheels_much_faster_than_the_chair_slip():
    assert c.wheel_slip([8.0] * 4, 0.3)


def test_a_turn_on_the_spot_is_not_slip():
    # the two sides turn opposite ways at 1 rad/s of the chair: each rim moves at 0.35 m/s
    # (wheels 0.35 m from the middle, 0.15 m radius), but the chair does not move forward
    assert not c.wheel_slip([2.33, -2.33, 2.33, -2.33], 0.0)
    assert not c.wheel_slip([-2.33, 2.33, -2.33, 2.33], 0.0)


def test_reversing_at_the_ground_speed_is_not_slip():
    assert not c.wheel_slip([-4.0] * 4, -0.6)
    assert c.wheel_slip([-8.0] * 4, -0.3)


def test_only_the_four_wheel_joints_count_and_they_are_split_by_side():
    names = [
        "wheel_fl_joint",
        "wheel_fr_joint",
        "wheel_lift",
        "wheel_rl_joint",
        "wheel_rr_joint",
        "track_lift_left",
    ]
    left, right = c.wheel_sides(names, [1.0, 2.0, 99.0, 3.0, 4.0, 77.0])
    assert (left, right) == ([1.0, 3.0], [2.0, 4.0])
    assert c.wheel_sides([], []) == ([], [])


def test_a_normal_turn_on_the_spot_is_not_turn_slip():
    # left turn at 1 rad/s: right wheels forward, left back, and a skid steer chair turns 0.67 of it
    assert not c.turn_slip([-2.33] * 2, [2.33] * 2, 0.67)
    assert not c.turn_slip([-2.33] * 2, [2.33] * 2, 0.7)


def test_wheels_that_turn_twice_as_fast_in_a_turn_are_slip():
    assert c.turn_slip([-4.67] * 2, [4.67] * 2, 0.68)
    assert c.turn_slip([4.67] * 2, [-4.67] * 2, -0.68)  # to the right


def test_driving_straight_is_not_turn_slip_and_no_wheels_is_no_answer():
    assert not c.turn_slip([3.3] * 2, [3.3] * 2, 0.0)
    assert not c.turn_slip([], [3.3], 0.0)


def test_standing_still_is_not_slip():
    assert not c.wheel_slip([0.5] * 4, 0.0)
    assert not c.wheel_slip([], 1.0)


def test_the_nearest_echo_in_front_wins_and_the_ones_to_the_side_are_ignored():
    ranges = [1.0, 3.0, 2.5, 3.5, 0.5]  # at -0.4, -0.2, 0, 0.2, 0.4 rad
    assert c.nearest_ahead(ranges, -0.4, 0.2, 0.25, 4.0) == pytest.approx((2.5, 0.0))
    assert c.nearest_ahead(ranges, -0.4, 0.2, 0.5, 4.0) == pytest.approx((0.5, 0.4))


def test_echoes_that_are_far_close_or_not_finite_are_ignored():
    assert c.nearest_ahead([math.inf, 9.0, math.nan], -0.2, 0.2, 0.5, 4.0) is None
    assert c.nearest_ahead([0.1, 2.0], 0.0, 0.1, 0.5, 4.0, min_m=0.3) == pytest.approx((2.0, 0.1))


# ---- a doorway: the wall beside it is inside the lidar's cone, but not in the chair's path
# (Gazebo route check, classroom_out: the chair stopped 1.55 m from the 1 m door's wall)

CONE, HALF, PASSAGE = (
    0.6,
    0.45,
    0.25,
)  # the chair's half width (0.8 m) and a clearance; the slow band beside


def doorway(width, centre=0.0, wall_m=1.55):
    """The scan of a wall wall_m ahead with a doorway of this width, its middle centre to the left,
    from -0.7 to 0.7 rad every 0.005 (a hit is the wall's echo, open space gives none)."""
    angles = [-0.7 + i * 0.005 for i in range(281)]
    return [
        math.inf if abs(wall_m * math.tan(a) - centre) < width / 2 else wall_m / math.cos(a)
        for a in angles
    ]


def meets(ranges):
    return c.nearest_in_path(ranges, -0.7, 0.005, CONE, 4.0, 0.1, HALF, PASSAGE)


def test_a_doorway_the_chair_fits_through_is_a_passage_not_an_obstacle():
    distance, bearing, passage = meets(doorway(1.0))
    assert passage and distance == pytest.approx(1.63, abs=0.01) and abs(bearing) > 0.25
    assert c.nearest_ahead(doorway(1.0), -0.7, 0.005, 0.35, 4.0, 0.1)[0] == pytest.approx(
        distance
    )  # as it was: the wall beside the door was the nearest echo, and stopped the chair


@pytest.mark.parametrize("centre", [0.15, -0.15])
def test_a_jamb_inside_the_chairs_swept_width_still_stops_it(centre):
    assert meets(doorway(1.0, centre))[2] is False  # 0.35 m from the middle: inside the 0.4 m half


@pytest.mark.parametrize("width", [0.7, 0.6, 0.0])
def test_a_doorway_too_narrow_or_a_wall_stops_it(width):
    assert meets(doorway(width))[2] is False


def test_a_wide_opening_with_the_walls_well_beside_is_nothing():
    assert meets(doorway(1.7)) is None  # jambs 0.85 m off: beyond the passage band
    assert meets([math.inf] * 281) is None


def test_a_post_stepping_in_beside_a_door_stops_the_chair_near_the_tip():
    """A 10 cm post 0.9 m ahead of the lidar, its near side 0.35 m off the middle (inside the
    chair's width), in front of a 1 m door: with the old 0.35 rad cone it was outside the scan and
    the jamb alone was reported, as a passage (Waqas's reproduction, #308)."""
    scan = doorway(1.0, wall_m=1.4)
    for i in range(len(scan)):
        a = -0.7 + i * 0.005
        if 0.85 * math.tan(a) >= 0.35 and 0.85 * math.tan(a) <= 0.45:
            scan[i] = min(scan[i], 0.85 / math.cos(a))
    old = c.nearest_in_path(scan, -0.7, 0.005, 0.35, 4.0, 0.1, HALF, PASSAGE)
    assert old[2] is True  # the cone it was
    distance, bearing, passage = meets(scan)
    assert passage is False and distance == pytest.approx(0.92, abs=0.02) and bearing > 0.3
    from mana_core.decision import DecisionCore, ObstacleReport, Source

    core = DecisionCore()
    core.on_obstacle(ObstacleReport(1.0, 0.9, Source.LIDAR, distance - 0.7))  # to the tracks' tip
    assert core.tick(1.0).stop


def test_the_frames_in_the_code_are_the_ones_in_the_model():
    sdf = MODEL.read_text()
    for frame, pose in SENSORS.items():
        sensor = re.search(rf"<pose>([^<]*)</pose>\s*<gz_frame_id>{frame}</gz_frame_id>", sdf)
        assert sensor, f"{frame} is not in the model"
        assert [float(v) for v in sensor.group(1).split()] == pytest.approx(pose)


def test_the_cores_mount_is_the_models():
    # config/core.yaml tells the core where the chair's sensors and front are (#96)
    share = Path(__file__).resolve().parents[1]
    core = dict(
        re.findall(r"^\s+(\w+_m): ([0-9.]+)", (share / "config/core.yaml").read_text(), re.M)
    )
    for name, frame in (
        ("camera_m", "camera_link"),
        ("depth_camera_m", "depth_link"),
        ("lidar_m", "lidar_link"),
    ):
        assert float(core[name]) == SENSORS[frame][0]
    model = (share / "models/mana_chair/model.sdf").read_text()
    axle = float(re.search(r"<link name=\"wheel_fl\">\s*<pose>([0-9.]+)", model).group(1))
    radius = float(re.search(r"<cylinder><radius>([0-9.]+)", model).group(1))
    assert float(core["front_wheels_m"]) == round(axle + radius, 2)


def test_the_cores_travel_after_a_stop_is_the_hosts():
    # the host's top speed and the drive plugin's braking, as config/core.yaml tells the core
    share = Path(__file__).resolve().parents[1]
    core = dict(
        re.findall(r"^\s+(\w+): ([0-9.]+)$", (share / "config/core.yaml").read_text(), re.M)
    )
    model = (share / "models/mana_chair/model.sdf").read_text()
    braking = re.search(r"<min_linear_acceleration>-([0-9.]+)<", model).group(1)
    assert float(core["top_mps"]) == TOP_SPEED
    assert float(core["decel_mps2"]) == float(braking)
    assert float(core["reaction_s"]) > 0


def test_the_lidar_is_used_only_while_the_chair_is_about_level():
    assert c.scan_is_level(0.1, 0.0, 0.17)  # a ramp
    assert not c.scan_is_level(0.5, 0.0, 0.17)  # nose down on the stairs (#52)
    assert not c.scan_is_level(-0.5, 0.0, 0.17)  # nose up
    assert not c.scan_is_level(0.0, 0.3, 0.17)  # rolled
    assert c.scan_is_level(None, None, 0.17)  # no IMU report yet


def test_a_tilt_from_an_imu_gone_quiet_is_not_used():
    assert c.fresh_tilt((0.5, 0.0, 10.0), 10.2) == (0.5, 0.0)
    assert c.fresh_tilt((0.5, 0.0, 10.0), 11.0) == (None, None)  # the lidar is back
    assert c.fresh_tilt(None, 11.0) == (None, None)


def test_a_tilt_from_before_the_clock_went_back_is_not_used():
    """#515: after a simulation reset the clock goes back, and a tilt stamped before it had a
    negative age: it was kept as fresh until the clock passed its stamp again, and a nose-down
    tilt from the stairs kept the lidar's obstacle checks off all that time."""
    tilt = (0.5, 0.0, 300.0)
    for now in (0.5, 60.0, 299.9):
        assert c.fresh_tilt(tilt, now) == (None, None)
        assert c.scan_is_level(*c.fresh_tilt(tilt, now), 0.17)
    assert c.fresh_tilt(tilt, 300.0) == (0.5, 0.0)  # just stamped


def test_dead_reckoning_drives_straight_and_turns():
    x, y, yaw = c.dead_reckon(0.0, 0.0, 0.0, 1.0, 0.0, 2.0)
    assert (x, y, yaw) == pytest.approx((2.0, 0.0, 0.0))
    pose = (0.0, 0.0, 0.0)
    for _ in range(1000):  # a quarter circle of radius 1 m at 1 m/s
        pose = c.dead_reckon(*pose, 1.0, 1.0, math.pi / 2 / 1000)
    assert pose == pytest.approx((1.0, 1.0, math.pi / 2), abs=1e-4)
    assert c.dead_reckon(0.0, 0.0, 3.1, 0.0, 1.0, 0.1)[2] < 0  # yaw wraps to -pi..pi
