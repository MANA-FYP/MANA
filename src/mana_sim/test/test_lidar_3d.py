"""The 3D lidar option: the level frame's rotation and the model variant. No ROS, no Gazebo."""

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from mana_sim.frames import level_rotation, quaternion
from mana_sim.world_variants import with_3d_lidar

SIM = Path(__file__).parents[1]
MODEL = (SIM / "models" / "mana_chair" / "model.sdf").read_text()


def rotate(q, v):
    """v turned by the quaternion q (x, y, z, w)."""
    x, y, z, w = q
    t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])]
    return (
        v[0] + w * t[0] + y * t[2] - z * t[1],
        v[1] + w * t[1] + z * t[0] - x * t[2],
        v[2] + w * t[2] + x * t[1] - y * t[0],
    )


@pytest.mark.parametrize("roll", [0.0, 0.1, -0.2])
@pytest.mark.parametrize("pitch", [0.0, 0.25, -0.4])
@pytest.mark.parametrize("yaw", [0.0, 1.0, -2.5])
def test_the_level_frame_is_flat_and_keeps_the_heading(roll, pitch, yaw):
    chair = quaternion(roll, pitch, yaw)
    level = level_rotation(*chair)
    # base_level in the world = the chair's orientation, then the level rotation
    ex, ey, ez = rotate(chair, rotate(level, (1.0, 0.0, 0.0)))
    assert ez == pytest.approx(0.0, abs=1e-9)  # its forward axis is horizontal
    assert math.atan2(ey, ex) == pytest.approx(yaw, abs=1e-9)  # towards where the chair heads
    ux, uy, uz = rotate(chair, rotate(level, (0.0, 0.0, 1.0)))
    assert uz == pytest.approx(1.0, abs=1e-9)  # its up is up


def test_a_chair_already_flat_needs_no_rotation():
    assert level_rotation(*quaternion(0.0, 0.0, 0.7)) == pytest.approx((0, 0, 0, 1), abs=1e-12)


def test_the_3d_model_swaps_the_lidar_and_keeps_the_rest():
    out = with_3d_lidar(MODEL)
    sensors = ET.fromstring(out).iter("sensor")
    names = {s.get("name"): s for s in sensors}
    assert set(names) == {s.get("name") for s in ET.fromstring(MODEL).iter("sensor")}
    lidar = names["lidar"]
    assert lidar.findtext("topic") == "lidar3d"
    assert lidar.findtext("gz_frame_id") == "lidar_link"  # frames.SENSORS still holds
    assert lidar.findtext("pose") == "0.4 0 0.25 0 0 0"
    assert lidar.findtext("lidar/scan/vertical/samples") == "16"
    assert out.count("<link ") == MODEL.count("<link ")


def test_the_2d_model_is_unchanged_and_has_no_vertical_samples():
    assert "<vertical>" not in MODEL and "<topic>scan_raw</topic>" in MODEL


def test_a_model_with_no_lidar_is_refused():
    with pytest.raises(ValueError):
        with_3d_lidar(re.sub(r'name="lidar"', 'name="other"', MODEL))


def test_the_cloud_is_bridged_and_the_slice_is_cut_in_the_level_frame():
    bridge = yaml.safe_load((SIM / "config" / "bridge.yaml").read_text())
    cloud = next(b for b in bridge if b["ros_topic_name"] == "points")
    assert cloud["gz_topic_name"] == "/lidar3d/points"
    assert cloud["ros_type_name"] == "sensor_msgs/msg/PointCloud2"
    slice_ = yaml.safe_load((SIM / "config" / "level_scan.yaml").read_text())
    p = slice_["pointcloud_to_laserscan"]["ros__parameters"]
    assert p["target_frame"] == "base_level"
    assert p["min_height"] < p["max_height"]
