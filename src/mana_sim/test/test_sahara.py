"""MANA on SAHARA: the mounts, the overlay xacro, the test world, modes, host and worlds."""

import importlib.util
import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from mana_core.decision import ASK_DOWN, Mode, Mount
from mana_core.two_way import said_behind
from mana_sim.sahara import DOWN_REASON
from mana_sim.world_variants import for_sahara

from mana_sim import sahara

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent
CONFIG = sahara.load(str(ROOT / "config" / "sahara_mounts.yaml"))
FRAMES = ["camera_link", "depth_link", "lidar_link", "gps_link"]
REAR = ["rear_camera_link", "rear_depth_link"]


def test_there_are_sensors_ahead_and_behind():
    assert sorted(CONFIG["sensors"]) == sorted(FRAMES + REAR)
    for frame, mount in CONFIG["sensors"].items():
        looks_back = math.cos(mount["yaw"]) < -0.99
        assert looks_back == (frame in REAR), frame
        assert (mount["xyz"][0] < 0) >= looks_back, frame


def test_each_depth_reader_gets_its_camera_s_height_and_tilt():
    front = sahara.depth_settings(CONFIG, "depth_link")
    rear = sahara.depth_settings(CONFIG, "rear_depth_link")
    assert (front["camera_height_m"], front["camera_pitch_rad"]) == (1.20, 0.6)
    assert (rear["camera_height_m"], rear["camera_pitch_rad"]) == (1.55, 0.6)
    assert front["body_m"] == pytest.approx(0.74 - 0.45)
    assert rear["body_m"] == pytest.approx(0.92 - 0.45)  # its tracks in Stair mode


def test_the_core_s_mount_parameters_exist():
    names = sahara.core_mount(CONFIG)
    for name in names:
        assert hasattr(Mount(), name.removeprefix("rear.")), name
    assert names["rear.depth_camera_m"] == 0.45 and names["depth_camera_m"] == 0.45


def test_stair_mode_s_lean_is_not_a_slope():
    lean = CONFIG["chair"]["stair_lean_rad"]
    assert sahara.ground_pitch(-lean, 1.0, lean) == pytest.approx(0.0)  # level floor, Stair mode
    assert sahara.ground_pitch(0.1, 0.0, lean) == pytest.approx(0.1)  # a ramp, Drive mode
    share = sahara.climb_share(sahara.REAR_ARM_STAIR_RAD / 2)
    assert share == pytest.approx(0.5) and sahara.arms_moving(share)
    assert not sahara.arms_moving(sahara.climb_share(-0.001))
    assert not sahara.arms_moving(sahara.climb_share(2.0))
    assert sahara.rear_depth_reads(0.0) and not sahara.rear_depth_reads(0.5)
    assert not sahara.rear_depth_reads(1.0)  # a plain depth_node reads Drive mode's settings
    assert sahara.rear_depth_reads(1.0, stair_settings=True)  # sahara_depth_node: Stair mode's
    assert not sahara.rear_depth_reads(0.5, stair_settings=True)  # not on the way between


def test_the_rear_depth_camera_in_stair_mode_follows_from_its_mount_and_the_lean():
    ahead, height, pitch = sahara.stair_camera(CONFIG, "rear_depth_link")
    assert (ahead, height, pitch) == pytest.approx((-1.425, 0.551, 1.4), abs=0.002)
    params = sahara.rear_stair_settings(CONFIG)
    assert params["stair_shift_m"] == pytest.approx(0.975, abs=0.002)
    assert "stair_reach_m" not in params  # where the top is comes from the risers read, not this
    assert params["stair_pitch_offset_rad"] == -CONFIG["chair"]["stair_lean_rad"]
    assert params["stair_min_obstacle_m"] > 0.2  # a riser of the stairs is no obstacle there
    # the front one looks up there: it has no Stair settings
    assert sahara.stair_camera(CONFIG, "depth_link")[2] < 0.0


@pytest.mark.parametrize(
    "drop, distance, seen, slope, past, hidden",
    [
        # past: how far the camera is beyond the top nosing, from the last riser read and odometry
        (0.3, 0.0, 2.5, -0.55, 0.5, True),  # the landing 0.5 m past the nosing: 0.5 * tan(0.55)
        (0.4, 0.0, 2.5, -0.55, 0.5, True),  # as deep as that and the tolerance allow
        (0.5, 0.0, 2.5, -0.55, 0.5, False),  # 0.2 m deeper than the landing there: a ledge
        (0.3, 0.0, 2.5, -0.55, 0.0, False),  # at the nosing itself nothing is yet the landing
        (0.3, 0.0, 2.5, -0.55, -0.2, False),  # the camera not yet at the top
        (0.7, 0.0, 2.5, -0.55, 1.0, True),  # further on the landing is deeper under the camera
        (0.9, 0.0, 2.5, -0.55, 1.0, False),  # and a ledge there deeper still
        (0.5, 0.0, 2.5, -0.55, math.nan, False),  # no riser read: where the top is is not known
        (0.3, 0.3, 2.5, -0.55, 0.5, False),  # seen further on, not in the blind zone
        (0.3, 0.0, 0.99, -0.55, 0.5, False),  # a ledge inside the metre: no ground runs on past it
        (0.23, 0.0, 0.93, -0.227, 0.5, False),  # the platform of a curb being backed onto
        (0.2, 0.0, 2.5, -0.28, 0.5, False),  # pitched just less than on a flight
        (0.1, 0.0, 2.5, 0.0, 0.5, False),  # on level ground
        (0.3, 0.0, 2.5, 0.55, 0.5, False),  # nose up the other way: going down
        (math.nan, 0.0, 2.5, -0.55, 0.5, False),  # of unknown depth
        (0.85, 0.0, 2.5, -0.55, 1.4, True),  # just before the chair tips level onto it
        # still pitched past where it tips at the top the risers gave: a riser was not read, and
        # a ledge 0.15 to 0.27 m deep reads as that landing (#401 review)
        (0.85, 0.0, 2.5, -0.55, 1.5, False),
        (0.2, 0.0, 2.5, math.nan, 0.5, False),  # on an unknown slope
        (0.2, 0.0, math.nan, -0.55, 0.5, False),  # with no ground measured past it
    ],
)
def test_only_the_landing_at_the_top_of_a_flight_is_not_told_as_a_drop(
    drop, distance, seen, slope, past, hidden
):
    tip = sahara.rear_stair_settings(CONFIG)["stair_tip_m"]
    assert sahara.landing_under_camera(drop, distance, seen, slope, past, tip) is hidden


def test_the_chair_tips_at_the_top_with_the_camera_its_distance_behind_base_link_past_it():
    ahead = sahara.stair_camera(CONFIG, "rear_depth_link")[0]
    assert sahara.rear_stair_settings(CONFIG)["stair_tip_m"] == pytest.approx(-ahead, abs=1e-3)


def update(modes, times, request, command, speed, slope=0.0):
    return [m for t in times if (m := modes.update(t, request, command, speed, slope))]


def seconds(a, b):
    return [a + i / 20 for i in range(round((b - a) * 20))]


def test_tracks_become_stair_mode_only_once_the_chair_is_against_the_step():
    modes = sahara.ModeMap()
    assert update(modes, seconds(0, 3), Mode.TRACKS, -0.15, -0.15) == []  # still on the way there
    assert update(modes, seconds(3, 3.5), Mode.TRACKS, -0.15, 0.0) == []  # not yet for long
    assert update(modes, seconds(3.5, 5), Mode.TRACKS, -0.15, 0.0) == ["stair"]


@pytest.mark.parametrize(
    "request_, command, speed",
    [
        (Mode.WHEELS, -0.15, 0.0),  # not asked for
        (Mode.TRACKS, 0.15, 0.0),  # driving forward: SAHARA does not climb forwards
        (Mode.TRACKS, 0.0, 0.0),  # stopped: not pushing against anything
        (None, -0.15, 0.0),  # the core is quiet
        (Mode.TRACKS, -0.15, -0.1),  # moving
    ],
)
def test_otherwise_the_mode_stays(request_, command, speed):
    assert update(sahara.ModeMap(), seconds(0, 3), request_, command, speed) == []


def test_stair_mode_is_not_deployed_while_the_core_asks_for_a_stop():
    modes = sahara.ModeMap()
    pushed = lambda times, stop: [  # noqa: E731
        m for t in times if (m := modes.update(t, Mode.TRACKS, -0.15, 0.0, 0.0, stop))
    ]
    assert pushed(seconds(0, 3), True) == []  # against a wall or a person, the core says stop
    assert pushed(seconds(3, 3.5), False) == []  # and the time against starts only after it
    assert pushed(seconds(3.5, 5), False) == ["stair"]


def test_wheels_are_drive_mode_again_only_off_the_slope():
    modes = sahara.ModeMap()
    update(modes, seconds(0, 2), Mode.TRACKS, -0.15, 0.0)
    assert modes.mode == "stair"
    assert update(modes, seconds(2, 4), Mode.WHEELS, -0.15, -0.15, 0.56) == []  # on the flight
    assert update(modes, seconds(4, 5), None, 0.0, 0.0) == []  # no request: it stays
    assert update(modes, seconds(5, 6), Mode.WHEELS, 0.0, 0.0, 0.02) == ["drive"]


def test_after_the_yes_to_stairs_down_stair_mode_goes_in_going_forward():
    """The #388 review: after the yes the core asks TRACKS with the chair going forward (down
    front first); ModeMap returned None for good and the chair went down the flight on its
    wheels."""
    modes = sahara.ModeMap()
    sent = [
        m
        for t in seconds(0, 1)
        if (m := modes.update(t, Mode.TRACKS, 0.1, 0.0, 0.0, False, sahara.DOWN_REASON))
    ]
    assert sent == ["stair"]
    # not while the core asks for a stop (the question itself), nor for a step up going forward
    for stop, reason in ((True, sahara.DOWN_REASON), (False, "Stairs ahead, changing to tracks")):
        m = sahara.ModeMap()
        assert [
            x for t in seconds(0, 1) if (x := m.update(t, Mode.TRACKS, 0.1, 0.0, 0.0, stop, reason))
        ] == []


def test_the_wheels_stand_until_stair_mode_is_in_unless_climbing_up():
    """Never down a flight on the wheels: the core's TRACKS for anything but a climb up holds the
    chair until the arms are all down."""
    held = sahara.wheels_held
    assert held(Mode.TRACKS, sahara.DOWN_REASON, 0.0)
    assert held(Mode.TRACKS, sahara.DOWN_REASON, 0.5)  # the arms on the way
    assert not held(Mode.TRACKS, sahara.DOWN_REASON, 1.0)
    assert held(Mode.TRACKS, "On tracks until the ground is level", 0.0)
    for reason in sahara.UP_REASONS:  # SAHARA backs onto the step in Drive mode
        assert not held(Mode.TRACKS, reason, 0.0)
    assert not held(Mode.WHEELS, "", 0.0) and not held(None, "", 0.0)


# ---- the overlay xacro: SAHARA's model as it is, and the simulated chair's sensors on it


def expand(path: Path, mappings: dict) -> ET.Element:
    if importlib.util.find_spec("xacro") is None:
        # on a machine with ROS this must never pass by being skipped
        assert "ROS_DISTRO" not in os.environ, "ROS is set up but xacro is missing"
        pytest.skip("xacro comes with ROS")
    import xacro

    saved = os.environ.get("AMENT_PREFIX_PATH")
    with tempfile.TemporaryDirectory() as prefix:
        # $(find ...) must give the source folders, not installed copies (tools/sahara_geometry.py)
        index = Path(prefix, "share", "ament_index", "resource_index", "packages")
        index.mkdir(parents=True)
        for package in ("sahara_description", "mana_sim"):
            (index / package).touch()
            Path(prefix, "share", package).symlink_to(SRC / package, target_is_directory=True)
        os.environ["AMENT_PREFIX_PATH"] = prefix + (os.pathsep + saved if saved else "")
        try:
            text = xacro.process_file(str(path), mappings=mappings).toxml()
        finally:
            if saved is None:
                del os.environ["AMENT_PREFIX_PATH"]
            else:
                os.environ["AMENT_PREFIX_PATH"] = saved
    return ET.fromstring(text)


def overlay(**mappings):
    return expand(ROOT / "urdf" / "sahara_sensors.urdf.xacro", {"sim_mode": "gazebo", **mappings})


def canonical(e: ET.Element):
    return (
        e.tag,
        tuple(sorted(e.attrib.items())),
        (e.text or "").strip(),
        tuple(canonical(c) for c in e),
    )


def sensors(robot):
    return {s.get("name"): s for s in robot.iter("sensor") if s.find("update_rate") is not None}


def test_the_overlay_adds_to_sahara_and_changes_nothing_in_it():
    base = expand(SRC / "sahara_description" / "urdf" / "sahara.urdf.xacro", {"sim_mode": "gazebo"})
    ours = [canonical(e) for e in overlay()]
    for element in base:
        assert canonical(element) in ours, element.attrib


def test_every_sensor_is_on_a_fixed_joint_where_the_mounts_say():
    robot = overlay()
    for frame, mount in CONFIG["sensors"].items():
        joint = robot.find(f"joint[@name='{frame}_joint']")
        assert joint.get("type") == "fixed"
        assert joint.find("parent").get("link") == "base_link"
        origin = joint.find("origin")
        assert [float(v) for v in origin.get("xyz").split()] == pytest.approx(mount["xyz"])
        assert [float(v) for v in origin.get("rpy").split()] == pytest.approx(
            [0.0, mount["pitch"], mount["yaw"]]
        )


def test_another_mounts_file_moves_the_sensors(tmp_path):
    moved = yaml.safe_load((ROOT / "config" / "sahara_mounts.yaml").read_text())
    moved["sensors"]["rear_depth_link"] = {"xyz": [-0.5, 0.1, 1.4], "pitch": 0.7, "yaw": 3.1}
    path = tmp_path / "mounts.yaml"
    path.write_text(yaml.safe_dump(moved))
    origin = overlay(mounts=str(path)).find("joint[@name='rear_depth_link_joint']/origin")
    assert [float(v) for v in origin.get("xyz").split()] == pytest.approx([-0.5, 0.1, 1.4])
    assert float(origin.get("rpy").split()[1]) == pytest.approx(0.7)


def test_the_sensors_are_the_simulated_chair_s_with_the_rear_ones_under_rear():
    def plain(s, **changed):
        for tag, value in changed.items():
            s.find(tag).text = value
        return canonical(s)

    chair = sensors(expand(ROOT / "urdf" / "mana_chair.urdf.xacro", {"controllers_file": "c.yaml"}))
    ours = sensors(overlay())
    for name in ("camera", "depth_camera", "gps"):
        assert plain(ours[name]) == plain(chair[name]), name
    # the lidar but for its field: mana_chair's sees 270 degrees from 0.1 m, all round the chair
    # with its rear lidar (allround.py); SAHARA's the front half from 0.3 m
    half = {"samples": "180", "min_angle": "-1.5708", "max_angle": "1.5708"}
    half = {f"lidar/scan/horizontal/{k}": v for k, v in half.items()}
    half["lidar/range/min"] = "0.3"
    assert plain(ours["lidar"]) == plain(chair["lidar"], **half)
    for name, frame in (("camera", "rear_camera_link"), ("depth_camera", "rear_depth_link")):
        rear = ours[f"rear_{name}"]
        rear.set("name", name)
        topic = "rear/" + chair[name].find("topic").text
        front_frame = chair[name].find("gz_frame_id").text
        assert rear.find("topic").text == topic and rear.find("gz_frame_id").text == frame
        assert plain(rear, topic=chair[name].find("topic").text, gz_frame_id=front_frame) == plain(
            chair[name]
        )
    assert sorted(sensors(overlay(sensors="false"))) == ["gps", "sahara_imu"]


def test_every_gazebo_topic_of_the_sensors_is_bridged():
    bridge = yaml.safe_load((ROOT / "config" / "sahara_bridge.yaml").read_text())
    bridged = {b["gz_topic_name"] for b in bridge}
    text = (ROOT / "urdf" / "sahara_sensors.urdf.xacro").read_text()
    topics = re.findall(r'topic="([^"$]+)"', text) + ["scan_raw", "gps/fix_raw"]
    for topic in topics:
        assert f"/{topic}" in bridged, topic
        if topic.endswith("camera/image_raw") or topic.endswith("depth/image_raw"):
            assert f"/{topic.removesuffix('image_raw')}camera_info" in bridged, topic
    assert not any(b["ros_topic_name"].startswith("/") for b in bridge)  # easy to namespace


def test_the_test_world_has_sahara_s_own_stairs_and_a_gps():
    def models(path):
        world = ET.parse(path).getroot().find("world")
        return world, {m.get("name"): canonical(m) for m in world.findall("model")}

    _, theirs = models(SRC / "sahara_bringup" / "worlds" / "stairs.sdf")
    world, ours = models(ROOT / "worlds" / "sahara_sensors.sdf")
    assert ours["stairs"] == theirs["stairs"] and ours["ground_plane"] == theirs["ground_plane"]
    assert {"obstacle", "curb", "platform"} <= set(ours)
    assert any("navsat" in p.get("filename") for p in world.findall("plugin"))
    assert world.find("spherical_coordinates") is not None


# ---- SAHARA's host (issue #375): the simulated chair's gate with SAHARA's profile


UP = "Stairs behind, changing to tracks"


def request(mode=Mode.WHEELS, stop=False, limit=1.0, behind=True, reason="Level ground"):
    return (mode, stop, limit, behind, reason)


def drive(
    host, r, now=10.0, chair=sahara.DRIVE, share=0.0, asked=(-1.0, 0.0), age=0.0, slope=math.nan
):
    return host.drive(r, now - age, now, chair, share, asked, now, slope)


@pytest.mark.parametrize(
    "r, asked, forward",
    [
        (request(), (-1.0, 0.0), -0.3),  # reversing on wheels: the simulated chair's 0.3 m/s
        (request(limit=0.1), (-1.0, 0.0), -0.1),  # MANA's speed limit
        (request(), (-0.05, 0.0), -0.05),  # a driver slower than that
        (request(behind=False), (1.0, 0.0), 1.0),  # forward on wheels: 1.0 m/s
        (request(behind=False, limit=0.3), (1.0, 0.0), 0.3),
        (request(stop=True), (-1.0, 0.0), 0.0),
        (request(limit=float("nan")), (-1.0, 0.0), 0.0),
        (request(), (float("nan"), 0.0), 0.0),
        # a request decided for one way is not applied to a command the other way
        (request(), (1.0, 0.0), 0.0),
        (request(behind=False), (-1.0, 0.0), 0.0),
        # a step behind, still on wheels: on to it at the tracks' speed
        (request(Mode.TRACKS, limit=0.3, reason=UP), (-1.0, 0.0), -0.15),
        # SAHARA does not climb forwards: it does not drive at a step on its wheels
        (request(Mode.TRACKS, limit=0.3, behind=False, reason=UP), (1.0, 0.0), 0.0),
        # tracks for anything but a climb: not on its wheels (wheels_held)
        (request(Mode.TRACKS, reason="Wheel slip, changing to tracks"), (-1.0, 0.0), 0.0),
        (request(Mode.TRACKS, reason="Manual mode"), (-1.0, 0.0), 0.0),
        (None, (-1.0, 0.0), 0.0),
    ],
)
def test_the_host_puts_mana_s_request_on_what_is_asked(r, asked, forward):
    assert drive(sahara.SaharaHost(), r, asked=asked)[0] == pytest.approx(forward)


def test_the_host_stands_still_on_an_old_request_and_without_a_driver():
    host = sahara.SaharaHost()
    assert drive(host, request(), age=0.6) == (0.0, 0.0)
    assert host.drive(request(), 10.0, 10.0, sahara.DRIVE, 0.0, (-1.0, 0.5), 9.4) == (0.0, 0.0)
    assert host.drive(request(), 10.0, 10.0, sahara.DRIVE, 0.0, None, 0.0) == (0.0, 0.0)


def test_after_a_stop_it_may_turn_but_not_drive_the_way_that_was_stopped():
    assert drive(sahara.SaharaHost(), request(stop=True), asked=(-1.0, 0.5)) == (0.0, 0.5)


def test_on_tracks_it_goes_at_the_tracks_speed_whichever_way():
    host, share = sahara.SaharaHost(), 1.0
    drive(host, request(Mode.TRACKS), now=10.0, chair=sahara.STAIR, share=share)  # then 4 s
    for r, asked, forward in (
        (request(Mode.TRACKS, limit=0.3), (-1.0, 0.0), -0.15),
        (request(Mode.TRACKS, limit=0.1), (-1.0, 0.0), -0.1),
        (request(Mode.TRACKS, behind=False), (1.0, 0.0), 0.15),
        (request(Mode.WHEELS), (-1.0, 0.0), -0.15),  # still on tracks: ModeMap waits for level
    ):
        # on level ground (with the slope not known it does not go forward: #397 review)
        got = drive(host, r, now=20.0, chair=sahara.STAIR, share=share, asked=asked, slope=0.0)
        assert got[0] == pytest.approx(forward), r


def test_a_change_of_mode_holds_the_chair_for_the_arms_time_and_until_they_arrive():
    host = sahara.SaharaHost()
    drive(host, request(Mode.TRACKS), now=10.0, chair=sahara.STAIR, share=1.0)
    back = request(Mode.WHEELS)
    for now, share in ((20.0, 1.0), (23.0, 0.2), (24.1, 0.1)):
        assert drive(host, back, now=now, chair=sahara.DRIVE, share=share) == (0.0, 0.0), now
    assert drive(host, back, now=24.2, chair=sahara.DRIVE, share=0.0)[0] == pytest.approx(-0.3)


def test_a_mode_told_back_before_the_arms_arrive_holds_the_chair_until_they_are_back():
    host = sahara.SaharaHost()
    r = request(Mode.TRACKS, limit=0.3, reason=UP)
    drive(host, r, now=10.0)  # on wheels, at the step
    drive(host, r, now=11.0, chair=sahara.STAIR, share=0.3)  # the arms on the way
    back = request()
    # ModeMap has sent drive again: arms that stay at 0.3 are not in Drive mode, after 4 s too
    for now in (12.0, 16.5, 30.0):
        assert drive(host, back, now=now, chair=sahara.DRIVE, share=0.3) == (0.0, 0.0), now
    assert drive(host, back, now=31.0, chair=sahara.DRIVE, share=0.0)[0] == pytest.approx(-0.3)


def test_arms_in_stair_mode_it_was_not_told_do_not_free_the_wheels():
    r = request(Mode.TRACKS, reason="Wheel slip, changing to tracks")
    assert drive(sahara.SaharaHost(), r, chair=sahara.DRIVE, share=1.0) == (0.0, 0.0)


def test_on_tracks_it_turns_only_on_level_ground():
    """A driver's turn does not reach the tracks on a flight, after a stop either, nor while the
    slope is not known."""
    host = sahara.SaharaHost()
    drive(host, request(Mode.TRACKS, reason=UP), now=10.0, chair=sahara.STAIR, share=1.0)
    stop = request(Mode.TRACKS, stop=True, reason="Obstacle behind, stopping")
    for r in (stop, request(Mode.TRACKS, limit=0.3, reason=UP)):
        got = drive(host, r, now=20.0, chair=sahara.STAIR, share=1.0, asked=(-1.0, 0.5))
        assert got[1] == 0.0, r  # the slope not given
        for slope, turn in ((0.5, 0.0), (-0.2, 0.0), (math.nan, 0.0), (0.05, 0.5)):
            got = host.drive(r, 20.0, 20.0, sahara.STAIR, 1.0, (-1.0, 0.5), 20.0, slope)
            assert got[1] == turn, (r, slope)
    # on wheels the slope does not hold a turn
    host = sahara.SaharaHost()
    got = host.drive(request(stop=True), 1.0, 1.0, sahara.DRIVE, 0.0, (-1.0, 0.5), 1.0, 0.3)
    assert got == (0.0, 0.5)


def test_going_into_stair_mode_it_holds_the_chair_until_the_arms_are_there():
    host = sahara.SaharaHost()
    r = request(Mode.TRACKS, limit=0.3, reason=UP)
    assert drive(host, r, now=10.0)[0] == pytest.approx(-0.15)  # on to the step
    # ModeMap has sent "stair": still for 4 s whatever the arms say, and until they are there
    for now, share in ((11.0, 0.0), (12.0, 0.5), (14.9, 0.97), (15.1, 0.9)):
        got = drive(host, r, now=now, chair=sahara.STAIR, share=share, asked=(-1.0, 0.7))
        assert got == (0.0, 0.0), now
    assert drive(host, r, now=15.2, chair=sahara.STAIR, share=1.0)[0] == pytest.approx(-0.15)
    # once arrived, a joint that gives a little under load does not stop it on the flight
    assert drive(host, r, now=16.0, chair=sahara.STAIR, share=0.95)[0] == pytest.approx(-0.15)


def test_a_climb_it_is_backing_on_to_goes_on_whatever_the_core_says_on_the_way():
    host = sahara.SaharaHost()
    drive(host, request(Mode.TRACKS, limit=0.3, reason=UP), now=10.0)
    on_the_way = request(Mode.TRACKS, limit=0.3, reason="Possible step behind, slowing down")
    assert drive(host, on_the_way, now=10.1)[0] == pytest.approx(-0.15)
    # a stop on the way is a stop, and the climb is still the climb after it
    assert drive(host, request(stop=True, reason="Stopped by you"), now=10.2)[0] == 0.0
    assert drive(host, on_the_way, now=10.3)[0] == pytest.approx(-0.15)
    # wheels with no stop end it
    drive(host, request(), now=10.4)
    assert drive(host, on_the_way, now=10.5)[0] == 0.0


def test_stairs_down_are_taken_front_first_once_stair_mode_is_in():
    host = sahara.SaharaHost()
    ask = request(stop=True, behind=False, reason=ASK_DOWN)
    yes = request(Mode.TRACKS, limit=0.3, behind=False, reason=DOWN_REASON)
    on = request(Mode.TRACKS, limit=0.3, behind=False, reason="On tracks until the ground is level")
    assert drive(host, ask, now=10.0, asked=(1.0, 0.0))[0] == 0.0
    assert drive(host, yes, now=10.1, asked=(1.0, 0.0))[0] == 0.0  # still on wheels
    for now, share in ((11.0, 0.0), (13.0, 0.5), (15.1, 0.9)):
        got = drive(host, yes, now=now, chair=sahara.STAIR, share=share, asked=(1.0, 0.0))
        assert got == (0.0, 0.0), now
    for now, r in ((15.2, yes), (20.0, on)):
        got = drive(host, r, now=now, chair=sahara.STAIR, share=1.0, asked=(1.0, 0.0))
        assert got[0] == pytest.approx(0.15), r
    stop = request(Mode.TRACKS, stop=True, behind=False, reason="Stopped by you")
    assert drive(host, stop, now=21.0, chair=sahara.STAIR, share=1.0, asked=(1.0, 0.0))[0] == 0.0


def test_stairs_down_are_never_taken_on_wheels_or_backwards():
    for chair, share in ((sahara.DRIVE, 0.0), (sahara.STAIR, 1.0)):
        host = sahara.SaharaHost()
        drive(host, request(stop=True, reason=said_behind(ASK_DOWN)), now=1.0, chair=chair)
        for r in (
            request(stop=True, reason=said_behind(ASK_DOWN)),
            request(Mode.TRACKS, limit=0.3, reason=DOWN_REASON),
            request(Mode.TRACKS, reason="On tracks until the ground is level"),
        ):
            assert drive(host, r, now=10.0, chair=chair, share=share)[0] == 0.0, (chair, r)
        # back on wheels with no stop: past it, or going away from it
        drive(host, request(), now=20.0, chair=sahara.DRIVE)  # then the arms' time
        assert drive(host, request(), now=30.0, chair=sahara.DRIVE)[0] == pytest.approx(-0.3)
    host = sahara.SaharaHost()  # on wheels after the question: not forward either
    drive(host, request(stop=True, behind=False, reason=ASK_DOWN), asked=(1.0, 0.0))
    r = request(Mode.WHEELS, stop=True, behind=False, reason="Stopped by you")
    assert drive(host, r, asked=(1.0, 0.0))[0] == 0.0
    r = request(Mode.TRACKS, behind=False, reason="On tracks until the ground is level")
    assert drive(host, r, asked=(1.0, 0.0))[0] == 0.0


def test_the_words_for_going_down_are_the_core_s():
    text = (SRC / "mana_core" / "mana_core" / "decision.py").read_text()
    assert f'"{DOWN_REASON}"' in text


# ---- world.launch.py chair:=sahara


@pytest.mark.parametrize("name", ["mana_route", "mana_city", "mana_indoor", "mana_floor_hazards"])
def test_a_mana_world_for_sahara_has_its_physics_and_no_other_chair(name):
    sdf = (ROOT / "worlds" / f"{name}.sdf").read_text()
    text, (x, y, z, yaw) = for_sahara(sdf)
    world = ET.fromstring(text).find("world")
    assert not [i for i in world.findall("include") if "mana_chair" in i.findtext("uri", "")]
    theirs = ET.parse(SRC / "sahara_bringup" / "worlds" / "stairs.sdf").getroot()
    assert canonical(world.find("physics")) == canonical(theirs.find("world/physics"))
    before = ET.fromstring(sdf).find("world")
    assert [m.get("name") for m in world.findall("model")] == [
        m.get("name") for m in before.findall("model")
    ]
    chair = next(
        i for i in before.findall("include") if i.findtext("uri").strip() == "model://mana_chair"
    )
    at = [float(v) for v in chair.findtext("pose").split()]
    assert (x, y, z) == pytest.approx((at[0], at[1], at[2] - 0.35))
    assert math.cos(yaw - at[5]) == pytest.approx(-1.0, abs=1e-4)  # turned round


def test_a_world_without_the_simulated_chair_keeps_sahara_at_its_origin():
    _, pose = for_sahara((ROOT / "worlds" / "sahara_sensors.sdf").read_text())
    assert pose == (0.0, 0.0, 0.03, 0.0)


@pytest.mark.parametrize("name", ["mana_route", "mana_city", "mana_indoor", "mana_floor_hazards"])
def test_what_a_mana_world_is_made_of_gets_sahara_s_friction_where_it_sets_none(name):
    sdf = (ROOT / "worlds" / f"{name}.sdf").read_text()
    before = ET.fromstring(sdf).findall("world/model/link/collision")
    after = ET.fromstring(for_sahara(sdf)[0]).findall("world/model/link/collision")
    assert before and len(after) == len(before)
    for was, now in zip(before, after, strict=True):
        if was.find("surface") is None:
            ode = now.find("surface/friction/ode")
            assert (ode.findtext("mu"), ode.findtext("mu2")) == ("2.0", "2.0"), was.get("name")
        else:
            assert canonical(now.find("surface")) == canonical(was.find("surface"))


def test_the_world_bridge_gives_sahara_s_topics_mana_s_names():
    def bridge(path):
        return {b["gz_topic_name"]: b for b in yaml.safe_load(path.read_text())}

    ours = bridge(ROOT / "config" / "sahara_world_bridge.yaml")
    theirs = bridge(SRC / "sahara_bringup" / "config" / "gz_bridge.yaml")
    sensors_ = bridge(ROOT / "config" / "sahara_bridge.yaml")
    assert set(ours) == set(theirs) | set(sensors_)
    for topic, entry in ours.items():
        was = {**sensors_, **theirs}[topic]
        for key in ("ros_type_name", "gz_type_name", "direction"):
            assert entry[key] == was[key], (topic, key)
    names = {topic: b["ros_topic_name"] for topic, b in ours.items()}
    assert names["/sahara/odom"] == "odom" and names["/sahara/imu"] == "imu_raw"
    # what fault_node relays comes out raw, as the simulated chair's does (config/bridge.yaml)
    chair = {b["ros_topic_name"] for b in bridge(ROOT / "config" / "bridge.yaml").values()}
    raw = {n for n in names.values() if n.endswith("_raw")}
    # less the rear lidar: SAHARA has none (mana_chair's, allround.py)
    assert raw == {n for n in chair if n.endswith("_raw")} - {"joint_states_raw", "scan_rear_raw"}


def test_at_the_stairs_down_edge_on_wheels_it_does_not_turn_on_the_spot():
    """#394 review: after the question the host let a turn on the spot through on the wheels, and
    a skid-steered SAHARA sweeps its corners over the edge."""
    host = sahara.SaharaHost()
    ask = request(stop=True, behind=False, reason=ASK_DOWN)
    assert drive(host, ask, asked=(0.0, 0.5)) == (0.0, 0.0)
    # once it has backed away from the edge for real (0.3 m), it turns again
    back = request(behind=True)
    for k in range(12):
        t = 10.1 + 0.1 * k
        host.drive(back, t, t, sahara.DRIVE, 0.0, (-0.3, 0.0), t, 0.0, -0.3)
    got = host.drive(back, 11.4, 11.4, sahara.DRIVE, 0.0, (0.0, 0.5), 11.4, 0.0, 0.0)
    assert got == (0.0, 0.5)


def test_a_new_start_ends_the_edge_turn_hold_and_an_edge_brings_it_back():
    """Gazebo, 9 Dec (c2: the edge run, then a start at the crossing, then the lobby): the host
    kept the stairs-down edge's turn hold across the game's new starts, and in the lobby no turn
    on the spot went through for 95 s until the chair had backed 0.8 m."""
    host = sahara.SaharaHost()
    ask = request(stop=True, behind=False, reason=ASK_DOWN)
    assert host.drive(ask, 10.0, 10.0, sahara.DRIVE, 0.0, (0.0, 0.5), 10.0, 0.0, 0.0) == (0.0, 0.0)
    ahead = request(stop=True, behind=False, reason="Obstacle ahead, stopping")
    # elsewhere, no new start: still held
    got = host.drive(ahead, 20.0, 20.0, sahara.DRIVE, 0.0, (0.0, 0.5), 20.0, 0.0, 0.0)
    assert got == (0.0, 0.0)
    # the game's new start: a stop lets the turn on the spot through again
    host.new_start()
    got = host.drive(ahead, 30.0, 30.0, sahara.DRIVE, 0.0, (0.0, 0.5), 30.0, 0.0, 0.0)
    assert got == (0.0, 0.5)
    # a new start at an edge: the core stops for the stairs there, then asks: the turn is held
    host.new_start()
    stops = request(stop=True, behind=False, reason="Stairs down ahead, stopping")
    host.drive(stops, 40.0, 40.0, sahara.DRIVE, 0.0, (0.0, 0.0), 40.0, 0.0, 0.0)
    got = host.drive(ask, 40.1, 40.1, sahara.DRIVE, 0.0, (0.0, 0.5), 40.1, 0.0, 0.0)
    assert got == (0.0, 0.0)
    # and the hold ends only by backing away, as before
    got = host.drive(ahead, 40.2, 40.2, sahara.DRIVE, 0.0, (0.0, 0.5), 40.2, 0.0, 0.0)
    assert got == (0.0, 0.0)


def _turned(host, r, t):
    return host.drive(r, t, t, sahara.DRIVE, 0.0, (0.0, 0.5), t, 0.0, 0.0)[1]


def test_the_core_still_asking_from_before_the_start_does_not_hold_the_turn_at_the_new_place():
    """Gazebo, 9 Dec (edge_turn on build D): the edge run's question was still the core's 0.5 s
    after the new start on floor 3; taken for a new one, it held every turn there (0.0 rad
    turned in 10 s). Until the core says something else it is the old place's question."""
    host = sahara.SaharaHost()
    ask = request(stop=True, behind=False, reason=ASK_DOWN)
    assert _turned(host, ask, 10.0) == 0.0  # at the edge: held
    host.new_start()
    for k in range(5):  # 0.5 s of the old question at the new place
        _turned(host, ask, 20.0 + 0.1 * k)
    level = request(behind=False, reason="Level ground")
    assert _turned(host, level, 20.6) == 0.5
    assert not (host.down or host.edge)


def test_still_asked_after_a_new_start_the_turn_is_held_after_stale_s():
    """A new start at a stairs-down edge with the core's question unchanged from before: held
    once STALE_S has gone by (the question is the new place's too), until backed away."""
    host = sahara.SaharaHost()
    ask = request(stop=True, behind=False, reason=ASK_DOWN)
    _turned(host, ask, 10.0)
    host.new_start()
    _turned(host, ask, 20.0)
    assert _turned(host, ask, 20.0 + sahara.STALE_S - 0.1) == 0.5
    assert _turned(host, ask, 20.0 + sahara.STALE_S + 0.1) == 0.0
    ahead = request(stop=True, behind=False, reason="Obstacle ahead, stopping")
    assert _turned(host, ahead, 30.0) == 0.0  # the edge's hold: until backed 0.3 m


def test_without_a_new_start_the_question_holds_the_turn_at_once():
    """Within one run nothing changes: the first ask holds the turn (#394)."""
    host = sahara.SaharaHost()
    ask = request(stop=True, behind=False, reason=ASK_DOWN)
    assert _turned(host, ask, 10.0) == 0.0


def test_a_new_start_keeps_the_arms_and_the_mode():
    """The arms are where they are: a start on the tracks stays on the tracks until told."""
    host = sahara.SaharaHost()
    up = request(Mode.TRACKS, limit=0.3, reason=UP)
    drive(host, up, now=10.0, chair=sahara.STAIR, share=1.0)
    there, mode = host.there, host.mode
    host.new_start()
    assert (host.there, host.mode) == (there, mode) == (sahara.STAIR, Mode.TRACKS)
    assert not (host.down or host.edge or host.climbing or host.descended)


def test_on_a_flight_after_a_climb_it_does_not_go_down_without_the_yes():
    """#394 review: on the tracks after a climb (nose down: the front faces down the flight), a
    request with no stop decided for forward took it front first down the flight at 0.15 m/s."""
    host = sahara.SaharaHost()
    up = request(Mode.TRACKS, limit=0.3, reason=UP)
    drive(host, up, now=10.0, chair=sahara.STAIR, share=1.0)
    forward = request(Mode.WHEELS, behind=False, reason="On tracks until the ground is level")
    got = host.drive(forward, 20.0, 20.0, sahara.STAIR, 1.0, (1.0, 0.0), 20.0, 0.25)
    assert got[0] == 0.0
    # backing on up the flight it climbs, and on level ground it goes forward
    got = host.drive(up, 20.0, 20.0, sahara.STAIR, 1.0, (-1.0, 0.0), 20.0, 0.25)
    assert got[0] == pytest.approx(-0.15)
    got = host.drive(forward, 21.0, 21.0, sahara.STAIR, 1.0, (1.0, 0.0), 21.0, 0.02)
    assert got[0] == pytest.approx(0.15)
    # after the yes, down front first
    down = request(Mode.TRACKS, behind=False, limit=0.3, reason=sahara.DOWN_REASON)
    got = host.drive(down, 22.0, 22.0, sahara.STAIR, 1.0, (1.0, 0.0), 22.0, 0.25)
    assert got[0] == pytest.approx(0.15)


def test_with_the_slope_unknown_it_does_not_go_forward_on_the_tracks_without_the_yes():
    """#397 review (komail0): on the tracks after the 4 s hold, WHEELS with no stop, the driver
    pushing forward: slope 0.5 gave 0.00 but a quiet IMU (slope NaN) gave +0.15."""
    host = sahara.SaharaHost()
    up = request(Mode.TRACKS, limit=0.3, reason=UP)
    drive(host, up, now=10.0, chair=sahara.STAIR, share=1.0)
    forward = request(Mode.WHEELS, behind=False, reason="On tracks until the ground is level")
    got = host.drive(forward, 20.0, 20.0, sahara.STAIR, 1.0, (1.0, 0.0), 20.0, math.nan)
    assert got[0] == 0.0
    # backing on up the step it is climbing goes on
    got = host.drive(up, 21.0, 21.0, sahara.STAIR, 1.0, (-1.0, 0.0), 21.0, math.nan)
    assert got[0] == pytest.approx(-0.15)


def test_the_edge_turn_hold_lasts_until_the_chair_has_backed_away():
    """#397 review (komail0): at a stairs-down edge one 0.1 s tick of reverse made the core look
    behind ("Level ground"), the question ended, and a turn on the spot got +0.50 with the chair
    about 1 cm from the edge."""
    host = sahara.SaharaHost()
    ask = request(stop=True, behind=False, reason=ASK_DOWN)
    assert host.drive(ask, 10.0, 10.0, sahara.DRIVE, 0.0, (0.0, 0.5), 10.0, 0.0, 0.0) == (0.0, 0.0)
    level = request(behind=True, reason="Level ground")
    # one tick backing (1 cm), then a turn: still held
    host.drive(level, 10.1, 10.1, sahara.DRIVE, 0.0, (-0.3, 0.0), 10.1, 0.0, -0.1)
    got = host.drive(level, 10.2, 10.2, sahara.DRIVE, 0.0, (0.0, 0.5), 10.2, 0.0, 0.0)
    assert got[1] == 0.0
    # backed 0.3 m for real: it turns
    t = 10.2
    for _ in range(12):
        t += 0.1
        host.drive(level, t, t, sahara.DRIVE, 0.0, (-0.3, 0.0), t, 0.0, -0.3)
    got = host.drive(level, t + 0.1, t + 0.1, sahara.DRIVE, 0.0, (0.0, 0.5), t + 0.1, 0.0, 0.0)
    assert got[1] == 0.5


def _on_tracks_at_a_stairs_down_edge():
    """After the question on wheels and the yes: Stair mode all in, on level tracks at the edge."""
    host = sahara.SaharaHost()
    host.drive(request(stop=True, behind=False, reason=ASK_DOWN), 10.0, 10.0, sahara.DRIVE, 0.0,
               (0.0, 0.0), 10.0, 0.0, 0.0)  # fmt: skip
    yes = request(Mode.TRACKS, limit=0.3, behind=False, reason=DOWN_REASON)
    for t in (10.1, 11.0, 15.2):
        host.drive(yes, t, t, sahara.STAIR, 1.0, (0.0, 0.0), t, 0.0, 0.0)
    return host


@pytest.mark.parametrize(
    "reason", [ASK_DOWN, "Stairs down ahead, stopping", "Drop ahead, stopping"]
)
def test_on_level_tracks_at_a_stairs_down_edge_a_stop_holds_the_turn(reason):
    """#401 review: after the yes, with a stop in force, a turn on the spot got (0.0, 0.5): the
    tracks' corners sweep over the edge as the wheels' do."""
    host = _on_tracks_at_a_stairs_down_edge()
    stop = request(Mode.TRACKS, stop=True, behind=False, reason=reason)
    assert host.drive(stop, 16.0, 16.0, sahara.STAIR, 1.0, (0.0, 0.5), 16.0, 0.0, 0.0) == (0.0, 0.0)
    # no stop now, still at the edge and not yet gone down: held as well
    on = request(Mode.TRACKS, limit=0.3, behind=False, reason=DOWN_REASON)
    got = host.drive(on, 16.1, 16.1, sahara.STAIR, 1.0, (0.0, 0.5), 16.1, 0.0, 0.0)
    assert got[1] == 0.0


def test_after_going_down_a_flight_it_may_turn_at_the_foot():
    """#401 review: down stays set at the foot, so the hold is only before the chair goes down."""
    host = _on_tracks_at_a_stairs_down_edge()
    on = request(Mode.TRACKS, limit=0.3, behind=False, reason=DOWN_REASON)
    t = 16.0
    for slope in (0.0, 0.3, 0.55, 0.55, 0.3, 0.0):  # on to the flight, down it, on to the floor
        t += 0.1
        got = host.drive(on, t, t, sahara.STAIR, 1.0, (1.0, 0.0), t, slope, 0.15)
        assert got[0] == pytest.approx(0.15), slope
    stop = request(Mode.TRACKS, stop=True, behind=False, reason="Stopped by you")  # not a new edge
    got = host.drive(stop, t + 0.1, t + 0.1, sahara.STAIR, 1.0, (0.0, 0.5), t + 0.1, 0.0, 0.0)
    assert got == (0.0, 0.5)


def test_back_on_wheels_away_from_the_edge_the_tracks_hold_ends_once_backed_away():
    """The tracks' hold has the wheels' form: backing EDGE_AWAY_M for real ends it."""
    host = _on_tracks_at_a_stairs_down_edge()
    stop = request(Mode.TRACKS, stop=True, behind=False, reason=ASK_DOWN)
    host.drive(stop, 16.0, 16.0, sahara.STAIR, 1.0, (0.0, 0.5), 16.0, 0.0, 0.0)
    wheels = request(behind=True, reason="Level ground")  # the user says no: back on wheels
    for t in (16.1, 17.0, 20.2):
        host.drive(wheels, t, t, sahara.DRIVE, 0.0, (0.0, 0.0), t, 0.0, 0.0)
    got = host.drive(wheels, 20.3, 20.3, sahara.DRIVE, 0.0, (0.0, 0.5), 20.3, 0.0, 0.0)
    assert got[1] == 0.0
    t = 20.3
    for _ in range(12):
        t += 0.1
        host.drive(wheels, t, t, sahara.DRIVE, 0.0, (-0.3, 0.0), t, 0.0, -0.3)
    got = host.drive(wheels, t + 0.1, t + 0.1, sahara.DRIVE, 0.0, (0.0, 0.5), t + 0.1, 0.0, 0.0)
    assert got[1] == 0.5


def _down_a_flight(host, t):
    """Front first down a flight from level tracks, on to the level below it."""
    on = request(Mode.TRACKS, limit=0.3, behind=False, reason=DOWN_REASON)
    for slope in (0.0, 0.3, 0.55, 0.55, 0.3, 0.0):
        t += 0.1
        got = host.drive(on, t, t, sahara.STAIR, 1.0, (1.0, 0.0), t, slope, 0.15)
        assert got[0] == pytest.approx(0.15), slope
    return t


def test_at_the_next_flight_s_edge_after_a_landing_a_stop_holds_the_turn_again():
    """#402 review: the way down belongs to one question; level on the tracks for LANDING_M, the
    second flight's edge holds the turn as the first did."""
    host = _on_tracks_at_a_stairs_down_edge()
    t = _down_a_flight(host, 16.0)
    on = request(Mode.TRACKS, limit=0.3, behind=False, reason=DOWN_REASON)
    for _ in range(8):  # 0.6 m across the landing
        t += 0.5
        host.drive(on, t, t, sahara.STAIR, 1.0, (1.0, 0.0), t, 0.0, 0.15)
    stop = request(Mode.TRACKS, stop=True, behind=False, reason="Drop ahead, stopping")
    got = host.drive(stop, t + 0.1, t + 0.1, sahara.STAIR, 1.0, (0.0, 0.5), t + 0.1, 0.0, 0.0)
    assert got == (0.0, 0.0)


@pytest.mark.parametrize("ask", [ASK_DOWN, "Stairs down ahead, stopping"])
def test_a_new_question_after_a_flight_holds_the_turn_again(ask):
    """#402 review: asked again on a short landing, the edge is a new one."""
    host = _on_tracks_at_a_stairs_down_edge()
    t = _down_a_flight(host, 16.0)
    stop = request(Mode.TRACKS, stop=True, behind=False, reason=ask)
    got = host.drive(stop, t + 0.1, t + 0.1, sahara.STAIR, 1.0, (0.0, 0.5), t + 0.1, 0.0, 0.0)
    assert got == (0.0, 0.0)


def test_a_stop_for_something_beside_or_behind_holds_the_turn_too():
    """#395: DriveRequest.still, with its stop, holds the turn on the spot a host allows after a
    stop; without it the turn goes through, as after any stop (D3). SaharaHost reverses only on a
    request decided for behind, which a stop holds already."""
    for still, want in ((False, (0.0, 0.5)), (True, (0.0, 0.0))):
        host = sahara.SaharaHost()
        stop = request(stop=True, behind=False, reason="Obstacle beside, stopping")
        got = host.drive(stop, 10.0, 10.0, sahara.DRIVE, 0.0, (0.0, 0.5), 10.0, 0.0, 0.0, still)
        assert got == want, still
