"""SAHARA in Gazebo Harmonic.

    ros2 launch sahara_bringup sim.launch.py                 # Gazebo GUI + control panel
    ros2 launch sahara_bringup sim.launch.py rviz:=true
    ros2 launch sahara_bringup sim.launch.py headless:=true  # physics only (no Gazebo window)
    ros2 launch sahara_bringup sim.launch.py demo:=true      # automatic stair-climbing demo
"""
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context):
    desc = get_package_share_directory("sahara_description")
    bring = get_package_share_directory("sahara_bringup")
    controllers = os.path.join(bring, "config", "controllers.yaml")
    world = LaunchConfiguration("world").perform(context)
    if not os.path.isabs(world):
        world = os.path.join(bring, "worlds", world)
    headless = LaunchConfiguration("headless").perform(context).lower() == "true"

    robot_description = xacro.process_file(
        os.path.join(desc, "urdf", "sahara.urdf.xacro"),
        mappings={"sim_mode": "gazebo", "controllers": controllers}).toxml()

    gz_args = f"-r -v 2 {world}" if not headless else f"-r -s -v 2 --headless-rendering {world}"
    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items())

    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
               parameters=[{"robot_description": robot_description, "use_sim_time": True}])

    spawn = Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-topic", "robot_description", "-name", "sahara",
                            "-x", LaunchConfiguration("x").perform(context), "-y", "0", "-z", "0.03",
                            "-Y", LaunchConfiguration("yaw").perform(context)])

    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
                  parameters=[{"config_file": os.path.join(bring, "config", "gz_bridge.yaml"), "use_sim_time": True}])

    # one spawner for all three: parallel spawners queue on a shared lock and time each other out
    spawners = [Node(package="controller_manager", executable="spawner", output="screen",
                     arguments=["joint_state_broadcaster", "body_controller", "wheel_controller",
                                "--controller-manager-timeout", "120"], parameters=[{"use_sim_time": True}])]

    ctrl = Node(package="sahara_bringup", executable="sahara_controller", output="screen",
                parameters=[{"use_sim_time": True}])
    panel = Node(package="sahara_bringup", executable="joystick_gui", condition=IfCondition(LaunchConfiguration("panel")))
    demo = Node(package="sahara_bringup", executable="stair_demo", output="screen",
                parameters=[{"use_sim_time": True}], condition=IfCondition(LaunchConfiguration("demo")))
    rviz = Node(package="rviz2", executable="rviz2", condition=IfCondition(LaunchConfiguration("rviz")),
                arguments=["-d", os.path.join(bring, "rviz", "sim.rviz")], parameters=[{"use_sim_time": True}])

    # Gazebo transport is not separated by ROS_DOMAIN_ID: give every launch its own partition, otherwise a
    # second simulation running on the machine receives this robot / sends its odometry here
    partition = os.environ.get("GZ_PARTITION") or f"sahara_{os.getpid()}"
    return [
        SetEnvironmentVariable("GZ_PARTITION", partition),
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.dirname(desc)),
        gz, rsp, spawn, bridge,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=spawners + [ctrl, panel, rviz, demo])),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value="stairs.sdf"),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("panel", default_value="true", description="SAHARA control panel window"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("demo", default_value="false", description="Run the automatic stair-climbing demo"),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        OpaqueFunction(function=launch_setup),
    ])
