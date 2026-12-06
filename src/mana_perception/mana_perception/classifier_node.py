"""ROS 2 node for the camera's ground classifier (M1 Vision, #38).

Runs the StairNet classifier (mana_perception.ground_classifier) on camera frames and publishes a
GroundReport from the CLASSIFIER source: FLAT for level ground, STAIRS_UP for stairs ahead, on
them, or at their top. It is the camera's half of the two-source rule for stairs; the 3D camera
(depth_node) is the other half. The classifier and the object detector both look through the
camera, so the core counts them as one sensor. The classifier cannot tell how far the stairs are,
so distance_m and step_height_m are NaN.

Topics (remap them to the camera's):
  camera/image  sensor_msgs/Image, rgb8, bgr8, rgba8 or bgra8; a frame stamped 0 gets the time it
                arrived, or the core would see it as stale
  ground        mana_msgs/GroundReport, source CLASSIFIER; trust is the class's probability times
                camera_trust_factor of the frame's brightness, as for the detector, so the camera
                is trusted less in the dark

Parameters:
  model      ONNX file from tools/train_ground.py (default ground.onnx)
  segmenter  instead, stairs segmentation weights (tools/train_stair_seg.py; several separated by
             commas), as the phone demo runs them: "stairs" when at least 2 percent of the picture
             is stairs (mana_perception.stair_seg). Needs torch.
  threads    CPU threads for the segmenter (default 2): torch takes every core it sees, and beside
             a simulation that left its reports too late for the core (older than 0.5 s)
  rate_hz  most frames per second; frames in between are skipped (default 5.0)
  ground_max_m  with segmenter: only stairs on the ground within this many metres count, from
             camera_height_m, camera_pitch_rad and camera_hfov_rad (mana_perception.stair_roi);
             0 (default): the whole picture, as on the phone
"""

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image

from mana_msgs.msg import GroundReport
from mana_perception import detection, ground_classifier


class ClassifierNode(Node):
    def __init__(self, model=None):
        super().__init__("mana_ground_classifier")
        path = self.declare_parameter("model", "ground.onnx").value
        seg = self.declare_parameter("segmenter", "").value
        threads = self.declare_parameter("threads", 2).value
        self.period_s = 1.0 / self.declare_parameter("rate_hz", 5.0).value
        log = self.get_logger().error
        if model is None and seg:
            import torch

            from mana_perception.stair_seg import StairSegModel

            torch.set_num_threads(int(threads))
            model, path = StairSegModel.load(seg, log=log), seg
        self.model = model or ground_classifier.GroundModel.load(path, log=log)
        roi = [
            self.declare_parameter(k, v).value
            for k, v in (
                ("camera_height_m", 1.0),
                ("camera_pitch_rad", 0.3),
                ("camera_hfov_rad", 1.2),
                ("ground_max_m", 0.0),
            )
        ]
        if roi[3] > 0.0 and hasattr(self.model, "ground_roi"):
            self.model.ground_roi = tuple(float(v) for v in roi)
        if self.model is None:
            log(f"no ground classifier: install onnxruntime and check the model {path!r}")
        self.last: Time | None = None
        self.warned: set[str] = set()
        # only the newest frame: a slower model left frames waiting, and its reports came older
        # than the core's 0.5 s, so the camera never confirmed the stairs (Gazebo, campus flight)
        self.create_subscription(Image, "camera/image", self.on_image, 1)
        self.ground = self.create_publisher(GroundReport, "ground", 10)

    def warn_once(self, text: str) -> None:
        if text not in self.warned:
            self.warned.add(text)
            self.get_logger().warning(text)

    def on_image(self, m: Image) -> None:
        if self.model is None:
            return
        now = self.get_clock().now()
        if self.last is not None and (now - self.last).nanoseconds / 1e9 < self.period_s:
            return
        image = detection.to_rgb(m.encoding, m.height, m.width, m.step, m.data)
        if image is None:
            self.warn_once(f"image encoding {m.encoding!r} is not supported; use rgb8 or bgr8")
            return
        self.last = now
        label, probability = self.model.classify(image)
        light = detection.camera_trust_factor(detection.brightness(image))
        msg = GroundReport(
            trust=float(probability * light),
            source=GroundReport.CLASSIFIER,
            ground=ground_classifier.to_ground(label),
            distance_m=math.nan,
            step_height_m=math.nan,
        )
        msg.header.frame_id = m.header.frame_id
        stamped = m.header.stamp.sec or m.header.stamp.nanosec
        msg.header.stamp = m.header.stamp if stamped else now.to_msg()
        self.ground.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ClassifierNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
