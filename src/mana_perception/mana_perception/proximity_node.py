"""ROS 2 node: the cliff sensors and the ultrasonic ring at each end of the device, as MANA reports
(mana_perception.proximity has the rules).

Subscribes (LaserScan, each sensor standing in for its hardware; empty topic name: not fitted):
  cliff/front/scan, cliff/rear/scan   the downward lines of time-of-flight beams
  ring/front/scan, ring/rear/scan     a fan over each end's ultrasonic transducers (each cone's
                                      nearest echo is what its transducer gives)
  scan                                the planar lidar ahead: echoes it explains are its own
  odom                                nav_msgs/Odometry, optional: the device's travel and heading,
                                      for the ring's near echoes (proximity.Ring), and where the
                                      cliff beams' spot is, so that a ramp down is told from a drop
                                      (proximity.RampWatch); without it every fall is a drop
  gate                                std_msgs/String, optional: the host's phase; reports are
                                      sent only in active_phases (SAHARA: "drive", on its wheels;
                                      on a flight the cliff beams look at the steps it is on)
Publishes:
  ground    mana_msgs/GroundReport, source CLIFF: FLAT, RAMP (a fall that grew as a ramp's, with
            odom) or DROP (the floor lower than level, with its depth), distance from the cliff
            sensor; behind for the rear one
  obstacle  mana_msgs/ObstacleReport, source ULTRASONIC: the nearest echo in the path, distance
            from the ring; inf when none; behind for the rear one, with surface_m the width of a
            straight face across its three cones (proximity.ring_face, D21), and such a face
            alone up to ring_rear_face_m off

Parameters: cliff_height_m, cliff_pitch_rad (the line's mount: the same at both ends),
cliff_drop_min_m, cliff_trust; cliff_front_x_m, cliff_rear_x_m (each line along the device from
its odometry's frame, the rear one negative); ring_front_centres_rad, ring_rear_centres_rad,
ring_half_rad (the cones), ring_half_width_m (half the device's width), ring_front_report_m,
ring_rear_report_m, ring_front_min_m, ring_rear_min_m, ring_explain_m (ahead only: no lidar
looks behind), ring_trust; ring_rear_face_centres_rad, ring_rear_face_m (behind: the face);
lidar_offset_xy (the lidar in the front ring's frame), lidar_max_age_s; gate topic phases.
"""

import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from mana_msgs.msg import GroundReport, ObstacleReport
from mana_perception import proximity as px


def _layers(m: LaserScan) -> int:
    """Gazebo's gpu_lidar with vertical samples bridges them one row after another."""
    n = int(round((m.angle_max - m.angle_min) / m.angle_increment)) + 1 if m.angle_increment else 1
    return max(1, len(m.ranges) // max(1, n))


def _stamp_s(m) -> float:
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


class ProximityNode(Node):
    def __init__(self, **node_args):  # for example parameter_overrides, in tests
        super().__init__("mana_proximity", **node_args)
        p = self.declare_parameter
        self.cliff = px.CliffSettings(
            height_m=p("cliff_height_m", 0.25).value,
            pitch_rad=p("cliff_pitch_rad", 0.6).value,
            drop_min_m=p("cliff_drop_min_m", 0.06).value,
        )
        half = p("ring_half_rad", 0.3).value
        width = p("ring_half_width_m", 0.4).value
        # ahead: three cones, with the lidar to explain the walls, and none nearer than the
        # lidar's blind range; behind, where no lidar looks, the middle one only and not as far,
        # or a wall beside the chair was "in the path" of a side cone while it reversed
        self.rings = {
            end: px.Ring(
                px.RingSettings(
                    cones=tuple(
                        px.Cone(c, half) for c in p(f"ring_{end}_centres_rad", cones).value
                    ),
                    half_width_m=width,
                    report_m=p(f"ring_{end}_report_m", far).value,
                    min_m=p(f"ring_{end}_min_m", near).value,
                    explain_m=p("ring_explain_m", 0.25).value if end == "front" else 0.0,
                )
            )
            for end, cones, far, near in (
                ("front", [-0.55, 0.0, 0.55], 2.5, 0.35),
                ("rear", [0.0], 1.0, 0.0),
            )
        }
        # behind, a straight face across all three cones (proximity.ring_face, D21): its width
        # rides on the report, and a face up to ring_rear_face_m off is reported on its own
        centres = p("ring_rear_face_centres_rad", [-0.55, 0.0, 0.55]).value
        self.rear_face = tuple(px.Cone(c, half) for c in centres)
        self.rear_face_m = p("ring_rear_face_m", 1.6).value
        self.cliff_trust = p("cliff_trust", 0.9).value
        # where each line's beams meet level floor, along the device from its odometry's frame
        ahead = px.floor_ahead_m(self.cliff)
        self.reach = {
            False: p("cliff_front_x_m", 0.0).value + ahead,
            True: p("cliff_rear_x_m", 0.0).value - ahead,
        }
        self.ramps = {False: px.RampWatch(), True: px.RampWatch()}
        self.ring_trust = p("ring_trust", 0.8).value
        self.lidar_offset = tuple(p("lidar_offset_xy", [0.02, 0.0]).value)
        self.lidar_max_age_s = p("lidar_max_age_s", 0.5).value
        self.phases = set(p("phases", ["drive"]).value)
        self.gate = p("gate", "").value
        self.phase = None
        self.lidar = None  # (stamp, LaserScan)
        self.ground = self.create_publisher(GroundReport, "ground", 10)
        self.obstacle = self.create_publisher(ObstacleReport, "obstacle", 10)
        sub = self.create_subscription
        for topic, behind in (("cliff/front/scan", False), ("cliff/rear/scan", True)):
            sub(LaserScan, topic, lambda m, b=behind: self.on_cliff(m, b), 10)
        for topic, behind in (("ring/front/scan", False), ("ring/rear/scan", True)):
            sub(LaserScan, topic, lambda m, b=behind: self.on_ring(m, b), 10)
        sub(LaserScan, "scan", lambda m: setattr(self, "lidar", m), 10)
        # the device's travel and heading for the ring's near echoes (px.Ring); optional
        self.pose = None  # (x, y, yaw) from odom
        self.ring_pose = {}  # end: the pose at its last scan
        sub(Odometry, "odom", self.on_odom, 10)
        if self.gate:
            sub(String, self.gate, lambda m: setattr(self, "phase", m.data), 10)

    def spot(self, behind: bool) -> tuple[float, float] | None:
        """Where the line's beams meet the floor, in the odometry's frame; None without it."""
        if self.pose is None:
            return None
        x, y, yaw = self.pose
        r = self.reach[behind]
        return x + r * math.cos(yaw), y + r * math.sin(yaw)

    def active(self) -> bool:
        return not self.gate or self.phase in self.phases

    def on_cliff(self, m: LaserScan, behind: bool) -> None:
        if not self.active():
            return
        r = px.cliff_read(
            list(m.ranges), m.angle_min, m.angle_increment, m.range_max, self.cliff, _layers(m)
        )
        if r is None:
            return
        r = self.ramps[behind].read(r, self.spot(behind))
        out = GroundReport(
            trust=float(self.cliff_trust),
            source=GroundReport.CLIFF,
            ground=r.ground,
            distance_m=float(r.distance_m),
            step_height_m=float(r.step_height_m),
            seen_to_m=float(px.floor_ahead_m(self.cliff)),
            behind=behind,
        )
        out.header = m.header
        self.ground.publish(out)

    def lidar_seen(self, stamp: float) -> list | None:
        """The front lidar's returns from the front ring, or None when it is not fresh."""
        li = self.lidar
        if li is None or abs(stamp - _stamp_s(li)) > self.lidar_max_age_s:
            return None
        return px.lidar_from(
            list(li.ranges),
            li.angle_min,
            li.angle_increment,
            li.range_min,
            li.range_max,
            self.lidar_offset,
        )

    def on_odom(self, m: Odometry) -> None:
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, yaw)

    def travel(self, end: str) -> tuple[float, float]:
        """How far the device went since that end's last scan, and its heading (0, 0 without
        odometry: the ring then reports more near echoes, never fewer)."""
        if self.pose is None:
            return 0.0, 0.0
        last = self.ring_pose.get(end, self.pose)
        self.ring_pose[end] = self.pose
        return math.dist(last[:2], self.pose[:2]), self.pose[2]

    def on_ring(self, m: LaserScan, behind: bool) -> None:
        if not self.active():
            return
        ring = self.rings["rear" if behind else "front"]
        echoes = px.cone_echoes(
            list(m.ranges), m.angle_min, m.angle_increment, m.range_min, ring.s.cones, _layers(m)
        )
        lidar = None if behind else self.lidar_seen(_stamp_s(m))
        travel, yaw = self.travel("rear" if behind else "front")
        r = ring.read(echoes, _stamp_s(m), lidar, travel, yaw)
        distance, bearing, surface = r.distance_m, r.bearing_rad, 0.0
        if behind:
            fan = (list(m.ranges), m.angle_min, m.angle_increment, m.range_min)
            sides = px.cone_echoes(*fan, self.rear_face, _layers(m))
            face = px.ring_face(sides, self.rear_face)
            broken = px.broken_by(sides, self.rear_face, ring.s.half_width_m)
            distance, bearing, surface = px.with_face(r, face, self.rear_face_m, broken=broken)
        out = ObstacleReport(
            trust=float(self.ring_trust),
            source=ObstacleReport.ULTRASONIC,
            distance_m=float(distance),
            bearing_rad=float(bearing),
            surface_m=float(surface),
            behind=behind,
        )
        out.header = m.header
        self.obstacle.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ProximityNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
