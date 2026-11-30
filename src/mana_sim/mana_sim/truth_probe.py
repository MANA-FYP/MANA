"""ROS 2 node: logs every ground and obstacle report beside the true distance, in Gazebo.

    ros2 run mana_sim truth_probe --ros-args -p use_sim_time:=true -p out:=truth_0.csv -p run:=0

Subscribes to ground and obstacle (all the sources) and the chair's true pose
(/model/mana_chair/ground_truth, bridged by config/bridge.yaml). A report's distance is from its
SENSOR (the core subtracts Mount.ahead_of_sensor), so for each report it finds the true distance
from that sensor's origin (the chair's centre plus camera_m, depth_camera_m or lidar_m of
config/core.yaml, keyed by the report's source) to the hazard the report names
(mana_sim.truth_geometry, the world's hazard table) and writes a row
run,t,sensor,kind,reported_m,true_m,trust, the columns tools/calibrate.py reads. A report with no
compatible hazard within the gate (6 m of the reported distance) is a false report: its true_m is
empty. One with a hazard inside the gate is logged with its error, however large; the table of
matched, large-error (over 2 m) and false reports per sensor and kind is printed at the end. Ground
reports with no distance (the ground does not change) and level ground are not logged. A ground
report at 0 means the chair is on the hazard (or its edge is in the blind zone): it is matched to
the hazard it stands on, true distance 0 (truth_geometry.match_ground).

Parameters: out (CSV path), run (the integer run id: calibrate.py holds out whole runs), world
(campus, route or indoor), seed (campus variation, -1 for the default), gate_m, skip_sensors (for
example CAMERA, the stand-in of tools/route_check.py, which is made from the world itself).

Only the campus has an obstacle table: on other worlds obstacle reports are not logged. A report is
measured from the latest pose, not the pose at its stamp, so with latency true_m is a little short.
"""

import csv
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node

from mana_msgs.msg import GroundReport, ObstacleReport
from mana_sim import campus as cp
from mana_sim.truth_geometry import (
    GATE_M,
    SETTLED_M,
    Tally,
    has_obstacle_truth,
    match_ground,
    match_obstacle,
    obstacle_rects,
    sensor_xy,
    world_hazards,
)

SENSORS = {0: "CAMERA", 1: "DEPTH_CAMERA", 2: "LIDAR", 3: "CLASSIFIER", 4: "DETECTOR"}
GROUNDS = {1: "RAMP", 2: "STAIRS_UP", 3: "STAIRS_DOWN", 4: "CURB", 5: "DROP"}  # not FLAT, UNKNOWN
COLUMNS = ("run", "t", "sensor", "kind", "reported_m", "true_m", "trust")


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class TruthProbe(Node):
    def __init__(self) -> None:
        super().__init__("truth_probe")
        p = self.declare_parameter
        out = p("out", "truth.csv").value
        self.run_id = int(p("run", 0).value)
        self.world = p("world", "campus").value
        seed = int(p("seed", -1).value)
        self.gate = float(p("gate_m", GATE_M).value)
        self.skip = set(p("skip_sensors", [""]).value)
        self.campus = cp.build(cp.Variation.from_seed(seed) if seed >= 0 else None)
        self.hazards = world_hazards(self.world, self.campus)
        self.pose: tuple[float, float, float, float] | None = None  # x, y, z, yaw
        self.file = open(out, "w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(COLUMNS)
        self.tally = Tally()
        self.create_subscription(Odometry, "/model/mana_chair/ground_truth", self.on_pose, 10)
        self.create_subscription(GroundReport, "ground", self.on_ground, 50)
        self.create_subscription(ObstacleReport, "obstacle", self.on_obstacle, 50)
        self.get_logger().info(
            f"truth_probe: world {self.world}, {len(self.hazards)} hazards, run {self.run_id}, "
            f"writing {out}"
        )

    def on_pose(self, m: Odometry) -> None:
        q, o = m.pose.pose.orientation, m.pose.pose.position
        self.pose = (o.x, o.y, o.z, yaw_of(q))

    def stamp(self, m) -> float:
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        return t if t > 0 else self.get_clock().now().nanoseconds * 1e-9

    def write(self, m, sensor, kind, reported, true, trust) -> None:
        self.csv.writerow(
            [
                self.run_id,
                f"{self.stamp(m):.3f}",
                sensor,
                kind,
                f"{reported:.3f}",
                "" if true is None else f"{true:.3f}",
                f"{trust:.3f}",
            ]
        )
        self.file.flush()
        self.tally.add(sensor, kind, reported, true)

    def on_ground(self, m: GroundReport) -> None:
        kind, sensor = GROUNDS.get(m.ground), SENSORS.get(m.source)
        if kind is None or sensor is None or sensor in self.skip or self.pose is None:
            return
        if not math.isfinite(m.distance_m):
            return
        x, y, _, yaw = self.pose
        fx, fy = sensor_xy(x, y, yaw, sensor)  # a report's distance is from its sensor
        hit = match_ground(self.hazards, fx, fy, yaw, kind, m.distance_m, self.gate)
        self.write(m, sensor, kind, m.distance_m, hit[1] if hit else None, m.trust)

    def on_obstacle(self, m: ObstacleReport) -> None:
        sensor = SENSORS.get(m.source)
        if sensor is None or sensor in self.skip or self.pose is None or m.label == "person":
            return  # people move: see truth_geometry.TODO
        if not math.isfinite(m.distance_m) or not has_obstacle_truth(self.world):
            return  # no obstacle table for this world: no truth, not a false report
        x, y, z, yaw = self.pose
        fx, fy = sensor_xy(x, y, yaw, sensor)
        rects = obstacle_rects(self.campus, z - SETTLED_M, sensor)
        hit = match_obstacle(rects, fx, fy, yaw, m.bearing_rad, m.distance_m, self.gate)
        self.write(m, sensor, "OBSTACLE", m.distance_m, hit[1] if hit else None, m.trust)

    def close(self) -> None:
        report = "\n".join(self.tally.lines())
        self.get_logger().info(f"truth_probe: reports per sensor and kind\n{report}")
        self.file.close()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TruthProbe()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
