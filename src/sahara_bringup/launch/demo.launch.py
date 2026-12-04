"""SAHARA kinematic demo in RViz (no physics): ros2_control with mock hardware + the mode controller.

    ros2 launch sahara_bringup demo.launch.py
"""
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    desc = get_package_share_directory("sahara_description")
    bring = get_package_share_directory("sahara_bringup")
    controllers = os.path.join(bring, "config", "controllers.yaml")
    robot_description = xacro.process_file(os.path.join(desc, "urdf", "sahara.urdf.xacro"),
                                           mappings={"sim_mode": "mock"}).toxml()

    # one spawner for all three: parallel spawners queue on a shared lock and time each other out
    spawners = [Node(package="controller_manager", executable="spawner",
                     arguments=["joint_state_broadcaster", "body_controller", "wheel_controller"])]
    return LaunchDescription([
        DeclareLaunchArgument("panel", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="true"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": robot_description}]),
        Node(package="controller_manager", executable="ros2_control_node", output="screen",
             parameters=[controllers], remappings=[("~/robot_description", "/robot_description")]),
        *spawners,
        Node(package="sahara_bringup", executable="sahara_controller", output="screen"),
        Node(package="sahara_bringup", executable="joystick_gui", condition=IfCondition(LaunchConfiguration("panel"))),
        Node(package="rviz2", executable="rviz2", condition=IfCondition(LaunchConfiguration("rviz")),
             arguments=["-d", os.path.join(desc, "rviz", "sahara.rviz")]),
    ])
