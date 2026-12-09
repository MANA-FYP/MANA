"""ROS 2 node for MANA's camera-only mode: a colour camera's image in, a metric depth image out.

A monocular depth model (mana_perception.mono_depth; the default and why: docs/depth_models.md)
turns each colour image into depth in metres along the optical axis, published as a 3D camera
publishes it, so depth_node reads the ground and what stands in the path from it unchanged. MANA
then runs with a colour camera where its 3D camera was, as the phone demo does with the phone's.

The depth is the camera's, not a second sensor: for the core it is still the one 3D camera
reading (source DEPTH_CAMERA), and the core's two-sensor rules hold as they did.

Topics (remap them to the camera's):
  image              sensor_msgs/Image, rgb8 or bgr8 (the newest only: a frame that waits is old)
  camera_info        sensor_msgs/CameraInfo of that camera
  depth/image        sensor_msgs/Image, 32FC1 in metres, out_width wide, the colour frame's
                     header (stamp and frame), so the core ages it from when it was taken
  depth/camera_info  sensor_msgs/CameraInfo for it: the colour camera's, scaled to out_width
  odom               nav_msgs/Odometry, optional: how far the chair travels between frames, which
                     lets the held scale be learned again downwards (mono_depth.Scale)

Parameters:
  model        a name in mono_depth.MODELS (default da3-metric-l)
  weights      a local folder or a Hugging Face id for it (default: the model's own id)
  device       cuda or cpu (default: cuda when torch has a GPU)
  fp16         half precision on the GPU (default true)
  res          the long side of the image the network sees (default 0: the model's own)
  rate_hz      most depth images per second (default 5.0); frames in between are skipped
  out_width    the depth image's width (default 320, the simulated 3D camera's); 0: the colour
               image's own
  scale        held (default): each frame scaled so the floor at the bottom of the image lies
               camera_height_m below the camera, but only within about 5 % below a held scale
               and 15 % above it (mono_depth.Scale, gated: lower ground under the camera still
               reads as a drop). A model without metres of its own (da3-s) sends nothing until
               the scale is learned. frame: each frame's own floor scale always (less noise, but
               a drop under the camera is scaled away: for comparison only,
               docs/depth_models.md); none: the model's own metres
  camera_height_m, camera_pitch_rad  the camera's mount, for the scale (defaults 1.2, 0.6: the
               SAHARA chair's front 3D camera's place)
"""

from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image

from mana_perception import depth as dp
from mana_perception import mono_depth


def to_rgb(m: Image) -> np.ndarray | None:
    """An rgb8 or bgr8 image as (rows, cols, 3) RGB; None for other encodings."""
    if m.encoding not in ("rgb8", "bgr8"):
        return None
    a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, : m.width * 3]
    a = a.reshape(m.height, m.width, 3)
    return a[:, :, ::-1] if m.encoding == "bgr8" else a


def scaled_info(info: CameraInfo, cols: int, rows: int) -> CameraInfo:
    """The camera info for the same lens at cols x rows (the depth image's size)."""
    sx, sy = cols / info.width, rows / info.height
    out = CameraInfo(width=cols, height=rows, distortion_model=info.distortion_model)
    out.header = info.header
    k = list(info.k)
    k[0], k[2], k[4], k[5] = k[0] * sx, (k[2] + 0.5) * sx - 0.5, k[4] * sy, (k[5] + 0.5) * sy - 0.5
    out.k = k
    p = list(info.p)
    p[0], p[2], p[5], p[6] = p[0] * sx, (p[2] + 0.5) * sx - 0.5, p[5] * sy, (p[6] + 0.5) * sy - 0.5
    out.p, out.r, out.d = p, list(info.r), list(info.d)
    return out


class MonoDepthNode(Node):
    def __init__(self, estimator=None, **kwargs):
        """estimator: (rgb, fx) -> metres, in place of loading the model (the tests)."""
        super().__init__("mana_mono_depth", **kwargs)
        spec = self.declare_parameter("model", "da3-metric-l").value
        weights = self.declare_parameter("weights", "").value
        device = self.declare_parameter("device", "").value
        fp16 = self.declare_parameter("fp16", True).value
        res = self.declare_parameter("res", 0).value
        self.period_s = 1.0 / self.declare_parameter("rate_hz", 5.0).value
        self.out_width = self.declare_parameter("out_width", 320).value
        how = self.declare_parameter("scale", "held").value
        if how not in ("held", "frame", "none"):
            raise ValueError(f"scale {how!r} is not held, frame or none")
        self.mount = (
            self.declare_parameter("camera_height_m", 1.2).value,
            self.declare_parameter("camera_pitch_rad", 0.6).value,
        )
        if estimator is None:
            t = time.monotonic()
            estimator = mono_depth.load(spec, weights, device, fp16, res)
            self.get_logger().info(
                f"depth model {spec} on {estimator.device} in {time.monotonic() - t:.1f} s"
            )
        self.estimator = estimator
        self.scale = None
        if how != "none":
            self.scale = mono_depth.Scale(self.mount[0], metric=estimator.metric)
            if how == "frame":
                self.scale.down = self.scale.up = float("inf")
        self.at: tuple[float, float] | None = None  # the chair's x, y at the last frame read
        self.pos: tuple[float, float] | None = None  # and now (odom)
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.info: CameraInfo | None = None
        self.last: Time | None = None
        self.warned: set[str] = set()
        self.create_subscription(CameraInfo, "camera_info", self.on_info, 10)
        self.create_subscription(Image, "image", self.on_image, 1)
        self.depth = self.create_publisher(Image, "depth/image", 10)
        self.depth_info = self.create_publisher(CameraInfo, "depth/camera_info", 10)

    def warn_once(self, text: str) -> None:
        if text not in self.warned:
            self.warned.add(text)
            self.get_logger().warning(text)

    def on_odom(self, m: Odometry) -> None:
        self.pos = (m.pose.pose.position.x, m.pose.pose.position.y)

    def travelled(self) -> float:
        """How far the chair went since the last frame read (0 without odometry)."""
        went = 0.0 if self.at is None or self.pos is None else math.dist(self.at, self.pos)
        self.at = self.pos
        return went

    def on_info(self, m: CameraInfo) -> None:
        if m.k[0] > 0 and m.width > 0:
            self.info = m

    def due(self, at: Time) -> bool:
        """As depth_node: nine tenths of a period since the last frame read, or time went back."""
        if self.last is None:
            return True
        passed = (at - self.last).nanoseconds / 1e9
        return passed >= 0.9 * self.period_s or passed < 0.0

    def on_image(self, m: Image) -> None:
        if self.info is None:
            self.warn_once("no camera info yet on camera_info; skipping images")
            return
        stamped = m.header.stamp.sec or m.header.stamp.nanosec
        now = self.get_clock().now()
        at = Time.from_msg(m.header.stamp) if stamped else now
        if not self.due(at):
            return
        rgb = to_rgb(m)
        if rgb is None:
            self.warn_once(f"image encoding {m.encoding!r} is not supported; use rgb8 or bgr8")
            return
        self.last = at
        fx = self.info.k[0] * m.width / self.info.width  # the info may be for another size
        try:
            depth = np.asarray(self.estimator(rgb, fx), dtype=np.float32)
        except Exception as e:  # out of GPU memory on a shared GPU, most often: skip the frame
            # and keep running. No depth goes out, so the core sees the 3D camera's report go
            # stale; on the lab GPU (another user's job beside it) the node died on one, and a
            # dead node sends nothing again
            self.get_logger().error(f"depth model failed: {e!r}", throttle_duration_sec=5.0)
            mono_depth.free_gpu()
            return
        cols = self.out_width or m.width
        rows = round(m.height * cols / m.width)
        depth = mono_depth.resize(depth, rows, cols)
        info = scaled_info(self.info, cols, rows)
        if self.scale is not None:
            k = info.k
            cam = dp.Camera(k[0], k[4], k[2], k[5], *self.mount)
            factor = self.scale.factor(depth, cam, self.travelled())
            if factor is None:  # a model without metres, its scale not learned yet: nothing
                self.warn_once("learning the depth model's scale: point at level floor")
                return
            depth = depth * factor
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype("<f4")
        out = Image(height=rows, width=cols, encoding="32FC1", is_bigendian=0, step=cols * 4)
        out.header = m.header
        if not stamped:
            out.header.stamp = now.to_msg()
        out.data = depth.tobytes()
        info.header = out.header
        self.depth_info.publish(info)
        self.depth.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = MonoDepthNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
