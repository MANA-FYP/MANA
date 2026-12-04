"""MANA's sensors on SAHARA: the mounts, the overlay xacro, the test world and the modes."""

import importlib.util
import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from mana_core.decision import Mode, Mount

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
    assert not sahara.rear_depth_reads(1.0)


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
    for name in ("camera", "depth_camera", "lidar", "gps"):
        assert plain(ours[name]) == plain(chair[name]), name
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
