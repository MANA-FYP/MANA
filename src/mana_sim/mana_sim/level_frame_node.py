"""ROS 2 node: base_level, the chair's frame with its roll and pitch taken out (3D lidar option).

    ros2 run mana_sim level_frame_node --ros-args -p use_sim_time:=true

Publishes base_link > base_level at the IMU's rate: same place, same heading, but flat. The 3D
lidar's cloud is cut into a 2D scan in this frame (pointcloud_to_laserscan), not in base_link:
on a ramp or on stairs a slice taken in the chair's own frame tilts and meets the floor or the
ceiling (docs/decisions.md, D2). Only the IMU's roll and pitch are taken out, so the heading is
still the chair's and the scan stays where the chair looks.
"""

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster

from mana_sim.frames import BASE, LEVEL, level_rotation


class LevelFrameNode(Node):
    def __init__(self) -> None:
        super().__init__("level_frame_node")
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Imu, "imu", self.on_imu, 10)

    def on_imu(self, m: Imu) -> None:
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = m.header.stamp, BASE, LEVEL
        q = m.orientation
        r = t.transform.rotation
        r.x, r.y, r.z, r.w = level_rotation(q.x, q.y, q.z, q.w)
        self.tf.sendTransform(t)


def main() -> None:
    rclpy.init()
    rclpy.spin(LevelFrameNode())


if __name__ == "__main__":
    main()
