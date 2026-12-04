"""MANA as the safety layer of another robot: its 3D camera and lidar in, its cmd_vel gated.

Start the robot as usual (its Gazebo world, bridge, odometry), then:

    ros2 launch mana_sim robot_gate.launch.py   # params:=<file>, default robot_gate_megabot.yaml

and drive it on cmd_in, not on the robot's own cmd_vel, for example:

    ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/cmd_vel_driver

Three nodes: the core (decision and monitor), the 3D camera's ground and obstacle reader
(depth_node) on the robot's depth camera, and robot_gate_node, which sends the robot the driver's
command capped by the core's drive request and turns the robot's lidar and IMU into reports. With
3D cameras all round the robot (the params file's surround_cameras, on
<surround_prefix>/<name>/depth and camera_info), the gate also tells the core what is beside
and close round the footprint and holds back a turn or a speed that would touch something. The
robot's size, speed and sensor mounting are in the params file (one section per node); a
camera mounted otherwise than the file says: camera_pitch_rad:=<rad> (the megabot's own level
mount: camera_pitch_rad:=0.0).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def depth_reader(context, params, remappings):
    """depth_node, with camera_pitch_rad from the launch argument when one is given."""
    pitch = LaunchConfiguration("camera_pitch_rad").perform(context)
    extra = [{"camera_pitch_rad": float(pitch)}] if pitch else []
    return [
        Node(
            package="mana_perception",
            executable="depth_node",
            output="screen",
            parameters=params + extra,
            remappings=remappings,
        )
    ]


def generate_launch_description():
    default = os.path.join(
        get_package_share_directory("mana_sim"), "config", "robot_gate_megabot.yaml"
    )
    args = {
        "params": (default, "one params file: mana_core, mana_depth_ground and mana_gate"),
        "cmd_in": ("/cmd_vel_driver", "where the driver publishes (remap the driver to it)"),
        "cmd_out": ("/cmd_vel", "what the robot follows"),
        "depth_image": ("/camera/depth/image_rect_raw", "depth image, 32FC1 m or 16UC1 mm"),
        "camera_info": ("/camera/color/camera_info", "the depth image's camera info"),
        "scan": ("/scan", "the robot's 2D lidar"),
        "imu": ("/imu", "the robot's IMU (nothing on it: no motion reports)"),
        "odom": ("/odom", "the robot's odometry"),
        "camera_pitch_rad": (
            "",
            "the depth camera's tilt below level, in place of the params file's",
        ),
    }
    c = {k: LaunchConfiguration(k) for k in args}
    params = [c["params"]]
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in args.items()]
        + [
            Node(package="mana_core", executable="core_node", output="screen", parameters=params),
            OpaqueFunction(
                function=depth_reader,
                args=[
                    params,
                    [
                        ("depth/image", c["depth_image"]),
                        ("depth/camera_info", c["camera_info"]),
                        ("odom", c["odom"]),
                    ],
                ],
            ),
            Node(
                package="mana_sim",
                executable="robot_gate",
                output="screen",
                parameters=params,
                remappings=[
                    ("cmd_vel_in", c["cmd_in"]),
                    ("cmd_vel_out", c["cmd_out"]),
                    ("scan", c["scan"]),
                    ("imu", c["imu"]),
                    ("odom", c["odom"]),
                ],
            ),
        ]
    )
