"""End to end: a camera frame reaches the core's topic as a GroundReport from the CLASSIFIER source.
A stand-in model gives a fixed class, since CI has no trained model; the class, the trust and the
stamp go through the same code as the real one."""

import math
import time

import numpy as np
import pytest
import rclpy
from mana_perception.classifier_node import ClassifierNode
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image

from mana_msgs.msg import GroundReport
from mana_perception import detection

COLS, ROWS = 320, 240


class FixedModel:
    """Answers every frame with the same class, and remembers the frame it was given."""

    def __init__(self, label, probability):
        self.answer, self.frames = (label, probability), []

    def classify(self, rgb):
        self.frames.append(rgb)
        return self.answer


@pytest.fixture
def ros():
    # its own namespace: colcon runs the packages' tests side by side
    rclpy.init(args=["--ros-args", "-r", "__ns:=/classifier_node_test"])
    yield
    rclpy.shutdown()


def run(label, probability, encoding="bgr8", seconds=3.0, bgr=(200, 200, 255)):
    fake = FixedModel(label, probability)
    node, probe = ClassifierNode(model=fake), rclpy.create_node("probe")
    reports = []
    probe.create_subscription(GroundReport, "ground", reports.append, 10)
    image_pub = probe.create_publisher(Image, "camera/image", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)

    frame = np.zeros((ROWS, COLS, 3), dtype=np.uint8)
    frame[...] = bgr  # bright by default; as bgr8 the last channel is red
    image = Image(height=ROWS, width=COLS, encoding=encoding, is_bigendian=0, step=COLS * 3)
    image.data = frame.tobytes()
    image.header.frame_id = "camera"

    end = time.monotonic() + seconds
    while time.monotonic() < end and not (reports and fake.frames):
        image_pub.publish(image)
        executor.spin_once(timeout_sec=0.05)
    for n in (node, probe):
        n.destroy_node()
    return reports, fake


@pytest.mark.parametrize("label", ["to_stairs", "stairs", "to_level"])
def test_stairs_ahead_on_or_at_the_top_reach_the_core_as_stairs_up(ros, label):
    reports, fake = run(label, 0.9)
    assert reports, "no ground report was published"
    r = reports[0]
    assert r.source == GroundReport.CLASSIFIER
    assert r.ground == GroundReport.STAIRS_UP
    assert r.trust == pytest.approx(0.9)  # good light: the class's probability as it is
    assert math.isnan(r.distance_m) and math.isnan(r.step_height_m)  # not measured
    assert r.header.frame_id == "camera" and r.header.stamp.sec > 0  # a 0 stamp is replaced
    # the model saw the frame as RGB
    assert fake.frames[0].shape == (ROWS, COLS, 3) and tuple(fake.frames[0][0, 0]) == (
        255,
        200,
        200,
    )


def test_level_ground_reaches_the_core_as_flat(ros):
    reports, _ = run("level", 0.97)
    assert reports[0].ground == GroundReport.FLAT
    assert reports[0].trust == pytest.approx(0.97)


def test_in_the_dark_the_report_is_trusted_less_as_for_the_detector(ros):
    reports, _ = run("stairs", 0.9, bgr=(30, 30, 30))  # mean luminance 30 / 255
    light = detection.camera_trust_factor(30 / 255)
    assert 0 < light < 1
    assert reports[0].trust == pytest.approx(0.9 * light, abs=1e-3)


def test_an_unsupported_encoding_sends_nothing(ros):
    reports, fake = run("stairs", 0.9, encoding="mono8", seconds=1.0)
    assert reports == [] and fake.frames == []


# ---- backend lines: a stair-lines model that reads the 3D camera's depth as well


class DepthModel(FixedModel):
    """Remembers the depth it was given with each frame."""

    def __init__(self, label, probability):
        super().__init__(label, probability)
        self.depths = []

    def classify(self, rgb, *depth):
        self.depths.append(depth[0] if depth else "none given")
        return super().classify(rgb)


def run_lines(backend, seconds=3.0):
    from rclpy.parameter import Parameter

    fake = DepthModel("stairs", 0.9)
    prm = [
        Parameter("backend", value=backend),
        Parameter("camera_height_m", value=1.25),
        Parameter("camera_pitch_rad", value=0.3),
        Parameter("depth_height_m", value=1.20),
        Parameter("depth_pitch_rad", value=0.6),
    ]
    node = ClassifierNode(model=fake, parameter_overrides=prm)
    probe = rclpy.create_node("probe")
    reports = []
    probe.create_subscription(GroundReport, "ground", reports.append, 10)
    image_pub = probe.create_publisher(Image, "camera/image", 10)
    depth_pub = probe.create_publisher(Image, "depth/image", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)
    image = Image(height=ROWS, width=COLS, encoding="rgb8", is_bigendian=0, step=COLS * 3)
    image.data = np.full((ROWS, COLS, 3), 200, np.uint8).tobytes()
    depth = Image(height=120, width=160, encoding="32FC1", is_bigendian=0, step=160 * 4)
    depth.data = np.full((120, 160), 2.0, np.float32).tobytes()
    end = time.monotonic() + seconds
    while time.monotonic() < end and not any(isinstance(d, np.ndarray) for d in fake.depths):
        depth_pub.publish(depth)
        executor.spin_once(timeout_sec=0.02)
        image_pub.publish(image)
        executor.spin_once(timeout_sec=0.05)
    for n in (node, probe):
        n.destroy_node()
    return reports, fake


def test_backend_lines_gives_the_model_the_3d_cameras_depth_in_this_cameras_view(ros):
    reports, fake = run_lines("lines")
    assert reports and reports[0].ground == GroundReport.STAIRS_UP
    seen = [d for d in fake.depths if isinstance(d, np.ndarray)]
    assert seen, "the model never got the depth"
    assert seen[0].shape == (ROWS // 2, COLS // 2)  # the colour frame's view, at half its size
    # pitched 0.3 rad more down, the 3D camera covers the lower part of this camera's view only
    assert (seen[0][-1] > 0).mean() > 0.9 and (seen[0][0] == 0).all()


def test_the_default_backend_reads_no_depth(ros):
    _, fake = run_lines("seg", seconds=1.0)
    assert fake.frames and set(fake.depths) == {"none given"}  # classify(rgb) alone, as before
