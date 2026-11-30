"""The lidar scan as a point cloud, for a lidar odometry that reads PointCloud2 (KISS-ICP).

ros2 run mana_sim scan_cloud --ros-args -p use_sim_time:=true -p scan:=scan -p cloud:=scan_cloud
"""

from array import array

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, PointCloud2, PointField

from mana_sim.odom_logic import scan_points


class ScanCloud(Node):
    def __init__(self) -> None:
        super().__init__("scan_cloud")
        scan = self.declare_parameter("scan", "scan").value
        cloud = self.declare_parameter("cloud", "scan_cloud").value
        self.pub = self.create_publisher(PointCloud2, cloud, 5)
        self.create_subscription(LaserScan, scan, self.on_scan, 5)

    def on_scan(self, m: LaserScan) -> None:
        xyz = array("f")
        for p in scan_points(m):
            if p is not None:
                xyz.extend((p[0], p[1], 0.0))
        c = PointCloud2()
        c.header = m.header
        c.height, c.width = 1, len(xyz) // 3
        c.fields = [
            PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, n in enumerate("xyz")
        ]
        c.is_bigendian, c.point_step, c.is_dense = False, 12, True
        c.row_step = c.point_step * c.width
        c.data = xyz.tobytes()
        self.pub.publish(c)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ScanCloud()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
