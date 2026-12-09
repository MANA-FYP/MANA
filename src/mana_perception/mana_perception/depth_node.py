"""ROS 2 node for the 3D camera ground reader (M1 Vision).

Reads the depth image and its camera info, and publishes one GroundReport per frame from the 3D
camera: flat, ramp, curb, stairs up, stairs down or a drop, with the distance to where the ground
changes and the step height. From the same frame it also publishes what blocks the device's path,
if anything: a wall, an object, an overhang or an opening too narrow for the device. The work is
in mana_perception.depth and mana_perception.structure; this node only moves messages.

Topics (remap them to the camera's):
  depth/image        sensor_msgs/Image, 32FC1 in metres or 16UC1 in millimetres (REP 118); a
                     frame stamped 0 gets the time it arrived, or the core would see it as stale
  depth/camera_info  sensor_msgs/CameraInfo, for the focal lengths and the principal point
  motion             mana_msgs/MotionReport, the chair's pitch, added to the camera's tilt: on a
                     ramp or on the stairs the mounting tilt alone reads level ground as a step;
                     and how fast it changes: a chair tipping over the top step reads a drop at
                     0 m as UNKNOWN (depth.read_ground)
  ground             mana_msgs/GroundReport, source DEPTH_CAMERA
  obstacle           mana_msgs/ObstacleReport, source DEPTH_CAMERA, the nearest thing in the path
                     with its label ("wall", "obstacle", "overhang", "narrow opening", or "something
                     on the floor" for a low thing lying in the path: a cable, a bottle, litter,
                     seen in 3 of the last 5 frames, mana_perception.floor_hazard); nothing is
                     sent when the path is clear, and the core lets the last report age out

Parameters:
  camera_height_m   optical centre above the ground (default 1.0)
  camera_pitch_rad  tilt below level, positive looking down (default 0.6)
                    Both may be set while the node runs (a host whose posture moves the camera,
                    the SAHARA chair in stair mode); they hold from the next camera info
  max_range_m       farthest ground read, in metres (default 3.0)
  rate_hz           most reports per second; extra frames are skipped (default 10.0)
  trust             trust given to a reading (default 0.9); UNKNOWN is always sent with trust 0
  device_width_m    the device's width, for the corridor checked for obstacles (default 0.7)
  body_m            the device's own front, ahead of the camera along the device: nearer, the
                    camera sees the device itself (default 0.0; the simulated chair's tracks: 0.75).
                    Settable at run time, kept within 0-BODY_MAX_M (1 m): nearer than body_m the
                    reader drops everything, the ground and obstacles both
  pass_margin_m     the clearance each side that a move round something must leave, when more
                    than the corridor's own 0.05 m (default 0.0: that margin)
  ground_before_obstacle  read the ground only up to what stands in the path (depth.ground_before;
                    default false: the ground as read, sent before the obstacle reading)
  motion_max_age_s  a motion report older than this (by its header stamp, as the core ages it) is
                    not used (default 0.5, as max_age_s); an untrusted or NaN report clears the
                    pitch. Without a pitch from motion (the IMU lost), the chair's pitch comes
                    from the floor plane under the camera when the bottom rows are one, at about
                    the mounting height (#156); else the climbing pitch found within pitch_hold_s
                    (default 0.45 s, #171); else the tilt is the mounting's alone
  floor_noise_per_m2  the depth sensor's noise, sigma per square metre of range, for the lowest
                    thing on the floor reported (3 sigma; default 0.0035, a D435-class stereo
                    camera); the noise measured in each frame raises it when larger
  floor_min_height_m  the lowest thing on the floor reported however clean the depth (default
                    0.007: above the 6.4 mm change in level a floor may have, ADA 303.2)
  cloud_frame       a frame on the device: publish the low things on the floor, out to the side
                    corridors, as floor_cloud (sensor_msgs/PointCloud2) in it, for a planner's
                    costmap (the simulated chair's Nav2, config/nav2.yaml floor_layer); only once
                    seen in 3 of the last 5 frames, and only while something subscribes. Default
                    "": no cloud
  cloud_x_m, cloud_z_m  where the camera is in cloud_frame: ahead of its origin and above it
                    (default 0.0 and 0.0; the simulated chair's depth_link on base_link: 0.35, 0.6)
"""

import math
from dataclasses import replace

import rclpy
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField

from mana_msgs.msg import DriveRequest, GroundReport, MotionReport, ObstacleReport, WayReport
from mana_perception import depth as dp
from mana_perception import floor_hazard, stairs_geometry, structure

BODY_MAX_M = 1.0  # the most body_m may be set to while running (on_params)


class DepthNode(Node):
    def __init__(self, **kwargs):  # kwargs: Node's (parameter_overrides in the tests)
        super().__init__("mana_depth_ground", **kwargs)
        self.height_m = self.declare_parameter("camera_height_m", 1.0).value
        self.pitch_rad = self.declare_parameter("camera_pitch_rad", 0.6).value
        self.add_on_set_parameters_callback(self.on_params)
        self.settings = dp.Settings(max_range_m=self.declare_parameter("max_range_m", 3.0).value)
        self.period_s = 1.0 / self.declare_parameter("rate_hz", 10.0).value
        self.trust = self.declare_parameter("trust", 0.9).value
        self.motion_max_age_s = self.declare_parameter("motion_max_age_s", 0.5).value
        self.structure = structure.Settings(
            device_width_m=self.declare_parameter("device_width_m", 0.7).value,
            body_m=self.declare_parameter("body_m", 0.0).value,
            max_range_m=self.settings.max_range_m,
            # the clearance each side a move round something must leave (structure.lanes)
            pass_margin_m=self.declare_parameter("pass_margin_m", 0.0).value,
        )
        self.ground_before = self.declare_parameter("ground_before_obstacle", False).value
        self.floor = floor_hazard.Settings(
            device_width_m=self.structure.device_width_m,
            body_m=self.structure.body_m,
            noise_per_m2=self.declare_parameter("floor_noise_per_m2", 0.0035).value,
            min_height_m=self.declare_parameter("floor_min_height_m", 0.007).value,
        )
        self.floor_seen = floor_hazard.Persist()
        self.floor_wide = floor_hazard.Persist()  # out to the side corridors
        self.floor_hits = floor_hazard.PersistHits()  # and each of their points, for the cloud
        self.steering, self.stopped, self.yaw = False, False, None
        self.route = structure.RouteHeading()
        self.chair_pitch: tuple[float, Time] | None = None  # (pitch, when it arrived)
        self.hold = dp.PitchHold(self.declare_parameter("pitch_hold_s", 0.45).value)
        self.rate = dp.PitchRate()  # from the motion reports
        self.chair_roll = 0.0  # with the pitch, from the same report
        self.cam: dp.Camera | None = None
        self.flight = dp.FlightMemory()  # stairs down read just before: the top of a flight
        self.last: Time | None = None
        self.warned: set[str] = set()
        self.create_subscription(CameraInfo, "depth/camera_info", self.on_info, 10)
        # only the newest frame: with the camera's classifier beside it in Gazebo, frames waited
        # and its reports grew older than the core's 0.5 s, so the ground sensors went missing
        self.create_subscription(Image, "depth/image", self.on_image, 1)
        self.create_subscription(MotionReport, "motion", self.on_motion, 10)
        # on tracks the chair's own tracks lie on the ground ahead, out to body_m: the ground is
        # read from there, or the tracks coming down read as a step at 0 m and stopped the chair
        self.on_tracks = False
        # the slides move this long: keep equal to Mount.switch_s in mana_core.decision
        self.switch_s = self.declare_parameter("switch_s", 2.5).value
        self.switched_at: Time | None = None  # the mode last changed: tracks still moving
        self.create_subscription(DriveRequest, "drive_request", self.on_drive, 10)
        # the heading, so that while the device goes round something the way is read along the
        # way it was going (structure.RouteHeading); none: along its own heading, as before
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.ground = self.create_publisher(GroundReport, "ground", 10)
        self.obstacle = self.create_publisher(ObstacleReport, "obstacle", 10)
        self.way = self.create_publisher(WayReport, "way", 10)  # which way is open
        self.cloud_frame = self.declare_parameter("cloud_frame", "").value
        self.cloud_at = (
            self.declare_parameter("cloud_x_m", 0.0).value,
            self.declare_parameter("cloud_z_m", 0.0).value,
        )
        self.cloud = (
            self.create_publisher(PointCloud2, "floor_cloud", 10) if self.cloud_frame else None
        )

    def publish_cloud(self, a, y, b, stamp) -> None:
        """The low things on the floor as floor_cloud, for a planner's costmap."""
        if self.cloud is None or not a.size or not self.cloud.get_subscription_count():
            return
        pts = floor_hazard.cloud(a, y, b, self.height_m, *self.cloud_at)
        m = PointCloud2(height=1, width=len(pts), is_bigendian=False, is_dense=True)
        m.header.stamp, m.header.frame_id = stamp, self.cloud_frame
        m.fields = [
            PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, n in enumerate("xyz")
        ]
        m.point_step, m.row_step = 12, 12 * len(pts)
        m.data = pts.astype("<f4").tobytes()
        self.cloud.publish(m)

    def on_params(self, params) -> SetParametersResult:
        """The camera's height and tilt, set while running: used from the next camera info; and
        body_m, the device's own front (a posture that brings it into view: SAHARA's stair mode)."""
        for prm in params:
            if prm.name == "camera_height_m":
                self.height_m = float(prm.value)
            elif prm.name == "camera_pitch_rad":
                self.pitch_rad = float(prm.value)
            elif prm.name == "body_m" and hasattr(self, "floor"):  # (declared: set up below)
                body = min(max(float(prm.value), 0.0), BODY_MAX_M)
                self.structure = replace(self.structure, body_m=body)
                self.floor = replace(self.floor, body_m=body)
        return SetParametersResult(successful=True)

    def on_info(self, m: CameraInfo) -> None:
        fx, fy, cx, cy = m.k[0], m.k[4], m.k[2], m.k[5]
        if fx > 0 and fy > 0:
            self.cam = dp.Camera(fx, fy, cx, cy, self.height_m, self.pitch_rad)

    def on_motion(self, m: MotionReport) -> None:
        if m.trust < 0.5 or m.pitch_rad != m.pitch_rad:  # untrusted, or NaN: no pitch to go by
            self.chair_pitch, self.chair_roll = None, 0.0
            self.rate.seen.clear()
            return
        stamped = m.header.stamp.sec or m.header.stamp.nanosec  # aged as the core ages it
        at = Time.from_msg(m.header.stamp) if stamped else self.get_clock().now()
        self.chair_pitch = (float(m.pitch_rad), at)
        self.rate.add(at.nanoseconds / 1e9, float(m.pitch_rad))
        self.chair_roll = float(m.roll_rad) if m.roll_rad == m.roll_rad else 0.0

    def on_drive(self, m: DriveRequest) -> None:
        tracks = m.mode == DriveRequest.TRACKS
        if tracks != self.on_tracks:
            self.switched_at = self.get_clock().now()
        self.on_tracks = tracks
        self.steering, self.stopped = bool(m.steer), bool(m.stop)

    def on_odom(self, m: Odometry) -> None:
        q = m.pose.pose.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def ground_settings(self, now: Time | None = None) -> dp.Settings:
        """The ground reader's settings now: on tracks, and while the slides still move after a
        change of mode (switch_s), it starts past the tracks' front end."""
        now = self.get_clock().now() if now is None else now
        moving = (
            self.switched_at is not None
            and (now - self.switched_at).nanoseconds / 1e9 < self.switch_s
        )
        if not (self.on_tracks or moving) or self.structure.body_m <= self.settings.min_range_m:
            return self.settings
        return replace(self.settings, min_range_m=self.structure.body_m)

    def pitch_now(self, now: Time, image=None) -> float:
        """The chair's pitch if a recent motion report gave it. Else, with the IMU lost, from the
        floor plane in the depth image itself: on the stairs a pitched chair with the mounting
        tilt alone read the level top as a drop under it, and stopped there for good (#156).
        Else, when the floor is not one plane either (the steepest stairs), the climbing pitch
        found a moment ago (dp.PitchHold, #171): pitch 0 there read a drop at 0 m. Else 0: the
        mounting tilt alone."""
        found = None
        if self.chair_pitch is not None:
            pitch, at = self.chair_pitch
            if (now - at).nanoseconds / 1e9 <= self.motion_max_age_s:
                found = pitch
        if found is None and image is not None:
            found = dp.floor_pitch(image, self.cam)
        return self.hold.pitch(now.nanoseconds / 1e9, found)

    def rate_now(self, now: Time) -> float:
        """How fast the chair's pitch changes, from the recent motion reports; 0 (steady) when
        none is fresh: the pitch then comes from the floor plane or the hold, and has no rate."""
        if self.chair_pitch is None:
            return 0.0
        fresh = (now - self.chair_pitch[1]).nanoseconds / 1e9 <= self.motion_max_age_s
        return self.rate.rad_s() if fresh else 0.0

    def roll_now(self, now: Time) -> float:
        """The chair's roll from the same recent motion report as its pitch; else 0."""
        if self.chair_pitch is None:
            return 0.0
        fresh = (now - self.chair_pitch[1]).nanoseconds / 1e9 <= self.motion_max_age_s
        return self.chair_roll if fresh else 0.0

    def warn_once(self, text: str) -> None:
        if text not in self.warned:
            self.warned.add(text)
            self.get_logger().warning(text)

    def due(self, at: Time) -> bool:
        """A frame taken at this time is read when nine tenths of a period (1 / rate_hz) have
        passed since the last one read (or the time went back: a new simulation). By the node's
        own clock with a whole period, the node read every other frame of the 10 Hz camera in
        Gazebo (5.0 a second with nothing ahead, lab, 2 Dec); by that clock frames still came
        0.09 to 0.13 s apart, so the frame's own stamp is used when it has one (on_image). A camera
        faster than rate_hz is still read at about rate_hz.
        """
        if self.last is None:
            return True
        passed = (at - self.last).nanoseconds / 1e9
        return passed >= 0.9 * self.period_s or passed < 0.0

    def on_image(self, m: Image) -> None:
        if self.cam is None:
            self.warn_once("no camera info yet on depth/camera_info; skipping depth frames")
            return
        now = self.get_clock().now()  # not the frame's stamp, which some cameras leave at 0
        stamp = m.header.stamp
        at = Time.from_msg(stamp) if stamp.sec or stamp.nanosec else now
        if not self.due(at):
            return
        image = dp.to_metres(m.encoding, m.height, m.width, m.step, m.data, bool(m.is_bigendian))
        if image is None:
            self.warn_once(f"depth encoding {m.encoding!r} is not supported; use 32FC1 or 16UC1")
            return
        self.last = at
        pitch = self.pitch_now(now, image)
        r = self.flight.read(
            image,
            self.cam,
            self.ground_settings(now),
            pitch,
            now.nanoseconds / 1e9,
            self.hold.after_climb,
            self.rate_now(now),
        )
        roll = self.roll_now(now)
        pts = structure.way_points(image, self.cam, pitch, roll)  # once, for all that reads them
        found = None
        if self.ground_before:
            # the ground up to what stands in the path (dp.ground_before); not under an overhang.
            # Off by default: the ground report then goes out before the obstacle reading, as
            # always (komail0's review of #371)
            found = structure.find(image, self.cam, self.structure, pitch, roll, pts=pts)
            face = found.distance_m if found is not None and found.label != "overhang" else math.inf
            r = dp.ground_before(r, face, self.settings)
        msg = GroundReport(
            trust=0.0 if r.ground == dp.UNKNOWN else self.trust,
            source=GroundReport.DEPTH_CAMERA,
            ground=r.ground,
            distance_m=r.distance_m,
            step_height_m=r.step_height_m,
            seen_to_m=r.seen_to_m,
        )
        # the device's whole width seen clear, not the ground through a narrower gap (core:
        # a held face let go)
        msg.clear_m = structure.clear_m(pts, self.structure)
        msg.header.frame_id = m.header.frame_id
        stamped = m.header.stamp.sec or m.header.stamp.nanosec
        # a frame stamped 0 (1970) would make the core drop every report as stale
        msg.header.stamp = m.header.stamp if stamped else now.to_msg()
        self.ground.publish(msg)
        if not self.ground_before:
            found = structure.find(image, self.cam, self.structure, pitch, roll, pts=pts)
        # low things on the floor out to the side corridors: they block a corridor as anything
        # standing does, once seen in 3 of the last 5 frames (floor_hazard.Persist)
        # as far out as the furthest corridor lanes() looks at: a cable seen only part of the way
        # out read a move past its seen end as free (Gazebo, 2 Dec)
        side_m = structure.side_reach_m(self.structure)
        a, y, b = floor_hazard.hits(image, self.cam, self.floor, pitch, roll, side_m)
        seen = self.floor_wide.see(floor_hazard.nearest(a, y, b, self.floor, side_m))
        # only the points seen in 3 of the last 5 frames too: the costmap's floor layer never
        # clears, and a thing seen in one frame stayed in it for good (review of #369)
        ha, hy, hb = self.floor_hits.see(a, y, b)
        if seen is not None:
            self.publish_cloud(ha, hy, hb, msg.header.stamp)
        turned = self.route.turned(self.steering, self.yaw, now.nanoseconds / 1e9, self.stopped)
        low_pts = None if seen is None or not ha.size else (ha, hy)
        w = structure.lanes(
            image, self.cam, self.structure, pitch, roll, low=low_pts, yaw_rad=turned, pts=pts
        )
        way = WayReport(trust=self.trust, left_m=w.left_m, ahead_m=w.ahead_m, right_m=w.right_m)
        way.left_shift_m, way.right_shift_m = w.left_shift_m, w.right_shift_m
        way.header = msg.header
        self.way.publish(way)
        low = self.floor_seen.see(floor_hazard.nearest(a, y, b, self.floor))
        if low is not None and (found is None or low.distance_m < found.distance_m):
            # across the whole corridor, no move to either side gets round it and every move looked
            # at was seen blocked: a cable or a hose across the path, said as such (the stop is the
            # core's, as for anything else; floor_hazard.label)
            across = floor_hazard.spans(y[a <= low.distance_m + 0.3], self.floor)
            label = floor_hazard.label(across, w)
            found = structure.Obstacle(low.distance_m, label, low.height_m, low.bearing_rad)
        if found is not None:  # the core keeps one report per source: the nearer of the two
            block = ObstacleReport(
                trust=self.trust,
                source=ObstacleReport.DEPTH_CAMERA,
                label=found.label,
                distance_m=float(found.distance_m),
                bearing_rad=float(found.bearing_rad),
            )
            block.header = msg.header
            # the straight face it lies on: a wall rather than a person (core: static_clear_m)
            block.surface_m = structure.face_m(pts, found.distance_m, self.structure, self.cam)
            self.obstacle.publish(block)
        if r.ground in (dp.STAIRS_UP, dp.STAIRS_DOWN):  # log only, after the reports that matter
            try:
                g = stairs_geometry.stair_geometry(image, self.cam, self.settings, pitch)
                if g is not None:
                    self.get_logger().info(
                        f"stairs {'up' if g.up else 'down'}: riser {g.riser_height_m:.3f} m, "
                        f"tread {g.tread_depth_m:.3f} m, {g.steps} steps, first at "
                        f"{g.distance_m:.2f} m, confidence {g.confidence:.2f}",
                        throttle_duration_sec=2.0,
                    )
            except Exception as e:  # a log line must never cost a frame's reports
                self.get_logger().warning(
                    f"stair geometry failed: {e!r}", throttle_duration_sec=10.0
                )


def main(args=None):
    rclpy.init(args=args)
    node = DepthNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
