"""Quick look at the model: robot_state_publisher + joint_state_publisher_gui + RViz.

    ros2 launch sahara_description display.launch.py
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("sahara_description")
    xacro_file = PathJoinSubstitution([pkg, "urdf", "sahara.urdf.xacro"])
    robot_description = ParameterValue(Command(["xacro ", xacro_file, " sim_mode:=none"]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true", description="Show joint_state_publisher_gui sliders"),
        DeclareLaunchArgument("rviz", default_value="true"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": robot_description}]),
        Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui",
             condition=IfCondition(LaunchConfiguration("gui"))),
        Node(package="rviz2", executable="rviz2", arguments=["-d", PathJoinSubstitution([pkg, "rviz", "sahara.rviz"])],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
