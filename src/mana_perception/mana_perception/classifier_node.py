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
  ground_max_m  with backend seg: only stairs on the ground within this many metres count, from
             camera_height_m, camera_pitch_rad and camera_hfov_rad (mana_perception.stair_roi);
             0 (default): the whole picture, as on the phone
  backend    seg (default): segmenter is a stairs segmentation model, as above; lines: it is a
             stair-lines model (mana_perception.stair_lines, tools/train_stair_lines.py): stairs
             when at least 3 parallel step edges at a regular spacing are seen in the colour frame
             and the depth image, which it reads on depth/image (32FC1 or 16UC1) from a 3D camera
             at the same place on the chair, depth_height_m high, pitched depth_pitch_rad down,
             depth_hfov_rad wide (defaults: this camera's own defaults), moved into this camera's
             view. The 3D camera's own reader
             measures steps from that depth's geometry; this is a learnt model of how step edges
             look in colour and depth: the two share the depth, not the method.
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
    def __init__(self, model=None, **node_args):
        super().__init__("mana_ground_classifier", **node_args)
        path = self.declare_parameter("model", "ground.onnx").value
        seg = self.declare_parameter("segmenter", "").value
        threads = self.declare_parameter("threads", 2).value
        self.period_s = 1.0 / self.declare_parameter("rate_hz", 5.0).value
        backend = self.declare_parameter("backend", "seg").value
        self.lines = backend == "lines"
        log = self.get_logger().error
        if backend not in ("seg", "lines"):
            log(f"backend {backend!r} is neither seg nor lines; seg it is")
        if model is None and seg:
            import torch

            from mana_perception.stair_lines import StairLineModel
            from mana_perception.stair_seg import StairSegModel

            torch.set_num_threads(int(threads))
            kind = StairLineModel if self.lines else StairSegModel
            model, path = kind.load(seg, log=log), seg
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
        self.mount = [float(v) for v in roi[:3]]  # this camera's height, pitch, hfov
        self.depth_mount = [
            float(self.declare_parameter(k, v).value)
            for k, v in (("depth_height_m", 1.0), ("depth_pitch_rad", 0.3), ("depth_hfov_rad", 1.2))
        ]
        self.depth = None  # (metres, the time it came) of the newest depth image
        if self.lines:
            self.create_subscription(Image, "depth/image", self.on_depth, 1)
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

    def on_depth(self, m: Image) -> None:
        from mana_perception import depth

        metres = depth.to_metres(m.encoding, m.height, m.width, m.step, m.data, m.is_bigendian)
        if metres is None:
            self.warn_once(f"depth encoding {m.encoding!r} is not supported; use 32FC1 or 16UC1")
            return
        self.depth = (metres, self.get_clock().now())

    def depth_view(self, shape, now: Time):
        """The newest depth image (at most 1 s old) in this camera's view, at half its size; None
        without one (the model then reads the colour alone)."""
        if self.depth is None or (now - self.depth[1]).nanoseconds / 1e9 > 1.0:
            return None
        from mana_perception.stair_lines import reproject

        h, pitch, hfov = self.mount
        dh, dpitch, dhfov = self.depth_mount
        out = (shape[0] // 2, shape[1] // 2)
        return reproject(self.depth[0], dhfov, dh, dpitch, out, hfov, h, pitch)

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
        if self.lines:
            label, probability = self.model.classify(image, self.depth_view(image.shape, now))
        else:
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
