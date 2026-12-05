"""detector_frame: one report for every frame the detector looked at, for the core's close approach
to walls (#398): the nearest thing whose name is not a fixed thing, or nothing found. The obstacle
topic is as before: nothing is sent there for a frame with nothing in it."""

import math
import time

import numpy as np
import pytest
import rclpy
from mana_perception.detector_node import DetectorNode
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import CameraInfo, Image

from mana_msgs.msg import ObstacleReport
from mana_perception import detection

COLS, ROWS = 640, 480
F = 500.0
PERSON = detection.Detection("person", 0.9, 500, 100, 540, 225)  # 6.8 m away


class FixedDetector:
    def __init__(self, boxes):
        self.boxes, self.frames = boxes, []

    def detect_image(self, image, conf=0.3):
        self.frames.append(image)
        return list(self.boxes)


@pytest.fixture
def ros():
    rclpy.init(args=["--ros-args", "-r", "__ns:=/detector_frame_test"])
    yield
    rclpy.shutdown()


def run(boxes, seconds=3.0):
    fake = FixedDetector(boxes)
    node = DetectorNode(detector=fake)
    node.path_half_m = None
    probe = rclpy.create_node("probe")
    frames, obstacles = [], []
    probe.create_subscription(ObstacleReport, "detector_frame", frames.append, 10)
    probe.create_subscription(ObstacleReport, "obstacle", obstacles.append, 10)
    info_pub = probe.create_publisher(CameraInfo, "camera/camera_info", 10)
    image_pub = probe.create_publisher(Image, "camera/image", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)
    info = CameraInfo(width=COLS, height=ROWS)
    info.k = [F, 0.0, COLS / 2.0, 0.0, F, ROWS / 2.0, 0.0, 0.0, 1.0]
    frame = np.full((ROWS, COLS, 3), 200, dtype=np.uint8)
    image = Image(height=ROWS, width=COLS, encoding="bgr8", is_bigendian=0, step=COLS * 3)
    image.data = frame.tobytes()
    image.header.frame_id = "camera"
    end = time.monotonic() + seconds
    while time.monotonic() < end and len(frames) < 3:  # a few, so the obstacle topic has its own
        info_pub.publish(info)
        image_pub.publish(image)
        executor.spin_once(timeout_sec=0.05)
    for n in (node, probe):
        n.destroy_node()
    return frames, obstacles


def test_a_frame_with_nothing_in_it_is_sent_as_looked_at_and_not_as_an_obstacle(ros):
    frames, obstacles = run([])
    assert frames and obstacles == []
    f = frames[0]
    assert f.source == ObstacleReport.DETECTOR and f.label == ""
    assert not math.isfinite(f.distance_m) and f.trust > 0.5


def test_a_person_in_the_frame_is_named_on_it(ros):
    frames, obstacles = run([PERSON])
    assert frames and frames[0].label == "person" and math.isfinite(frames[0].distance_m)
    assert obstacles and obstacles[0].label == "person"  # the obstacle topic as before
