"""Camera-only mode end to end, with a stand-in for the depth model (no torch): a colour frame
goes into mono_depth_node, its depth image goes into depth_node, and the ground report comes out
as from a 3D camera."""

import time

import numpy as np
import pytest
import rclpy
from mana_perception.depth_node import DepthNode
from mana_perception.mono_depth_node import MonoDepthNode, scaled_info, to_rgb
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo, Image

from mana_msgs.msg import GroundReport
from mana_perception import depth as dp
from mana_perception import mono_depth as md
from mana_perception import synthetic as syn

COLS, ROWS = 640, 480
CAM = dp.Camera.from_fov(COLS, ROWS, 1.2, 1.20, 0.6)  # the 3D camera's mount and lens


@pytest.fixture
def ros():
    rclpy.init(args=["--ros-args", "-r", "__ns:=/mono_depth_node_test"])
    yield
    rclpy.shutdown()


def info_msg() -> CameraInfo:
    info = CameraInfo(width=COLS, height=ROWS)
    info.k = [CAM.fx, 0.0, CAM.cx, 0.0, CAM.fy, CAM.cy, 0.0, 0.0, 1.0]
    info.p = [CAM.fx, 0.0, CAM.cx, 0.0, 0.0, CAM.fy, CAM.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return info


def colour_msg(stamp=(1_700_000_000, 5)) -> Image:
    m = Image(height=ROWS, width=COLS, encoding="rgb8", is_bigendian=0, step=COLS * 3)
    m.data = np.zeros((ROWS, COLS, 3), np.uint8).tobytes()
    m.header.frame_id = "camera_link"
    m.header.stamp.sec, m.header.stamp.nanosec = stamp
    return m


def test_bgr_is_turned_round_and_padding_dropped():
    m = Image(height=1, width=2, encoding="bgr8", step=8)
    m.data = bytes([1, 2, 3, 4, 5, 6, 0, 0])
    assert to_rgb(m).tolist() == [[[3, 2, 1], [6, 5, 4]]]
    m.encoding = "mono8"
    assert to_rgb(m) is None


def test_camera_info_is_scaled_to_the_depth_image():
    half = scaled_info(info_msg(), COLS // 2, ROWS // 2)
    assert (half.width, half.height) == (320, 240)
    assert half.k[0] == pytest.approx(CAM.fx / 2) and half.k[4] == pytest.approx(CAM.fy / 2)
    assert half.k[2] == pytest.approx(159.5) and half.k[5] == pytest.approx(119.5)


def test_stairs_seen_by_the_colour_camera_reach_the_core_as_3d_camera_stairs(ros):
    seen_fx = []

    def model(rgb, fx):  # what a perfect model would give: the rendered stairs
        seen_fx.append(fx)
        return syn.render(syn.stairs(1.5, 0.17), CAM, rows=ROWS, cols=COLS)

    mono = MonoDepthNode(estimator=md.Estimator("fake", model, True, "cpu"))
    reader = DepthNode(parameter_overrides=[
        Parameter("camera_height_m", value=CAM.height_m),
        Parameter("camera_pitch_rad", value=CAM.pitch_rad),
    ])  # fmt: skip
    probe = rclpy.create_node("probe")
    reports, depths = [], []
    probe.create_subscription(GroundReport, "ground", reports.append, 10)
    probe.create_subscription(Image, "depth/image", depths.append, 10)
    info_pub = probe.create_publisher(CameraInfo, "camera_info", 10)
    image_pub = probe.create_publisher(Image, "image", 10)
    ex = SingleThreadedExecutor()
    for n in (mono, reader, probe):
        ex.add_node(n)
    end = time.monotonic() + 8.0
    while not reports and time.monotonic() < end:
        info_pub.publish(info_msg())
        image_pub.publish(colour_msg())
        ex.spin_once(timeout_sec=0.05)
    for n in (mono, reader, probe):
        n.destroy_node()

    assert depths, "no depth image was published"
    d = depths[0]
    assert (d.width, d.height, d.encoding) == (320, 240, "32FC1")
    assert d.header.frame_id == "camera_link"
    assert (d.header.stamp.sec, d.header.stamp.nanosec) == (1_700_000_000, 5)
    assert seen_fx[0] == pytest.approx(CAM.fx)
    assert reports, "no ground report was published"
    r = reports[0]
    assert r.source == GroundReport.DEPTH_CAMERA
    assert r.ground == GroundReport.STAIRS_UP
    assert abs(r.distance_m - 1.5) < 0.15


def test_a_frame_the_model_fails_on_is_skipped_and_the_node_runs_on(ros):
    """Out of memory on a shared GPU: that frame gives no depth, the next one does."""
    calls = []

    def model(rgb, fx):
        calls.append(fx)
        if len(calls) == 1:
            raise RuntimeError("CUDA error: out of memory")
        return np.full(rgb.shape[:2], 2.0, np.float32)

    mono = MonoDepthNode(estimator=md.Estimator("fake", model, True, "cpu"), parameter_overrides=[
        Parameter("rate_hz", value=100.0), Parameter("scale", value="none")])  # fmt: skip
    probe = rclpy.create_node("probe")
    depths = []
    probe.create_subscription(Image, "depth/image", depths.append, 10)
    info_pub = probe.create_publisher(CameraInfo, "camera_info", 10)
    image_pub = probe.create_publisher(Image, "image", 10)
    ex = SingleThreadedExecutor()
    for n in (mono, probe):
        ex.add_node(n)
    end, sec = time.monotonic() + 5.0, 1_700_000_000
    while not depths and time.monotonic() < end:
        sec += 1  # each frame a second later, so every one is due
        info_pub.publish(info_msg())
        image_pub.publish(colour_msg((sec, 0)))
        ex.spin_once(timeout_sec=0.05)
    for n in (mono, probe):
        n.destroy_node()
    assert len(calls) >= 2, "the node stopped after the failed frame"
    assert depths and np.allclose(np.frombuffer(bytes(depths[0].data), "<f4"), 2.0)


def test_a_model_without_metres_sends_nothing_until_its_scale_is_learned(ros):
    """Waqas's review of #412: a relative model's depth went out in its own units."""
    floor = syn.render(syn.flat, CAM, rows=ROWS, cols=COLS)
    wall = np.full((ROWS, COLS), 1.5, np.float32)
    wall[400:, :320] = 3.0  # no floor at the bottom: nothing to learn from
    frames = [wall, wall, floor * 3.0, floor * 3.0, floor * 3.0]  # relative units: 3 x metres
    mono = MonoDepthNode(estimator=md.Estimator("rel", lambda rgb, fx: frames.pop(0), False, "cpu"),
                         parameter_overrides=[Parameter("rate_hz", value=100.0)])  # fmt: skip
    probe = rclpy.create_node("probe")
    depths = []
    probe.create_subscription(Image, "depth/image", depths.append, 10)
    info_pub = probe.create_publisher(CameraInfo, "camera_info", 10)
    image_pub = probe.create_publisher(Image, "image", 10)
    ex = SingleThreadedExecutor()
    for n in (mono, probe):
        ex.add_node(n)
    sec, end = 1_700_000_000, time.monotonic() + 8.0
    while frames and time.monotonic() < end:
        sec += 1
        info_pub.publish(info_msg())
        image_pub.publish(colour_msg((sec, 0)))
        ex.spin_once(timeout_sec=0.05)
    for _ in range(20):
        ex.spin_once(timeout_sec=0.02)
    for n in (mono, probe):
        n.destroy_node()
    assert not frames, "the model was not run on every frame"
    assert len(depths) == 3  # none for the two walls; the floor frames in metres
    d = np.frombuffer(bytes(depths[-1].data), "<f4").reshape(240, 320)
    metres = md.resize(floor, 240, 320)
    assert np.nanmedian(d[200:] / metres[200:]) == pytest.approx(1.0, rel=0.02)
