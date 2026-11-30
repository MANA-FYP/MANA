"""The chair from its URDF, with ros2_control, in Gazebo. world.launch.py is unchanged and still
uses models/mana_chair/model.sdf.

    ros2 launch mana_sim chair_control.launch.py                 # with the Gazebo window
    ros2 launch mana_sim chair_control.launch.py headless:=true  # server only
    ros2 launch mana_sim chair_control.launch.py gz:=false       # a Gazebo that is already running
    ros2 launch mana_sim chair_control.launch.py world:=/path/to/world.sdf world_name:=my_world

It runs xacro on urdf/mana_chair.urdf.xacro, starts robot_state_publisher, starts Gazebo on a flat
world with no chair, spawns the chair from robot_description, bridges the clock and the sensors
(config/bridge.yaml), and starts the controllers of config/chair_controllers.yaml:

    joint_state_broadcaster   /joint_states
    diff_drive_controller     the wheels: /diff_drive_controller/cmd_vel*, .../odom
    lift_pid                  the slides: control_msgs/MultiDOFCommand on /lift_pid/reference

The chair starts in wheels mode (wheels down, tracks lifted), as the SDF does.
"""

import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
    RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

MODEL_NAME = "mana_chair"
# wheels mode: wheel_lift, track_lift_left, track_lift_right (m)
WHEELS_MODE = "[0.0, 0.15, 0.15]"


def robot(context):
    """robot_state_publisher, the spawn into Gazebo and the controllers, one after the other."""
    share = get_package_share_directory("mana_sim")
    description = xacro.process_file(
        os.path.join(share, "urdf", "mana_chair.urdf.xacro"),
        mappings={
            "controllers_file": os.path.join(share, "config", "chair_controllers.yaml"),
            "model_name": MODEL_NAME,
            "sensors": LaunchConfiguration("sensors").perform(context),
        },
    ).toxml()

    state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": description, "use_sim_time": True}],
        output="screen",
    )
    # the world needs a moment to come up before it takes a model
    create = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-world",
            LaunchConfiguration("world_name").perform(context),
            "-name",
            MODEL_NAME,
            "-topic",
            "robot_description",
            "-x",
            "0",
            "-y",
            "0",
            "-z",
            "0.38",  # the SDF's pose
        ],
        output="screen",
    )
    spawn = TimerAction(
        period=float(LaunchConfiguration("spawn_delay").perform(context)), actions=[create]
    )

    def spawner(name):
        return Node(
            package="controller_manager",
            executable="spawner",
            arguments=[name, "--controller-manager-timeout", "120"],
            parameters=[{"use_sim_time": True}],
            output="screen",
        )

    broadcaster = spawner("joint_state_broadcaster")
    drive = spawner("diff_drive_controller")
    lift = spawner("lift_pid")
    # the PID holds nothing until it has a reference: ask for wheels mode at once
    hold = ExecuteProcess(
        cmd=[
            *["ros2", "topic", "pub", "--once", "-w", "1", "/lift_pid/reference"],
            *["control_msgs/msg/MultiDOFCommand"],
            "{dof_names: [wheel_lift, track_lift_left, track_lift_right], values: "
            + WHEELS_MODE
            + "}",
        ],
        output="screen",
    )

    # the controllers start once the chair is in the world (the controller manager is inside it)
    return [
        state_publisher,
        spawn,
        RegisterEventHandler(OnProcessExit(target_action=create, on_exit=[broadcaster])),
        RegisterEventHandler(OnProcessExit(target_action=broadcaster, on_exit=[lift, drive])),
        RegisterEventHandler(OnProcessExit(target_action=lift, on_exit=[hold])),
    ]


def gazebo(context):
    if LaunchConfiguration("gz").perform(context) != "true":
        return []
    world = LaunchConfiguration("world").perform(context) or os.path.join(
        get_package_share_directory("mana_sim"), "worlds", "chair_control_empty.sdf"
    )
    headless = LaunchConfiguration("headless").perform(context) == "true"
    server = ["-s", "--headless-rendering"] if headless else []
    return [ExecuteProcess(cmd=["gz", "sim", "-r", *server, world], output="screen")]


def generate_launch_description():
    share = get_package_share_directory("mana_sim")
    return LaunchDescription(
        [
            DeclareLaunchArgument("headless", default_value="false", description="no window"),
            DeclareLaunchArgument("gz", default_value="true", description="start Gazebo here"),
            DeclareLaunchArgument(
                "world", default_value="", description="a world file with no chair in it"
            ),
            DeclareLaunchArgument(
                "world_name",
                default_value="chair_control_empty",
                description="the name of that world, as in its <world name>",
            ),
            DeclareLaunchArgument(
                "sensors",
                default_value="true",
                description="false: no cameras and no lidar (a machine with no GPU)",
            ),
            DeclareLaunchArgument(
                "spawn_delay", default_value="8.0", description="s to wait for Gazebo"
            ),
            OpaqueFunction(function=gazebo),
            # started again if it dies, as in world.launch.py
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                parameters=[{"config_file": os.path.join(share, "config", "bridge.yaml")}],
                output="screen",
                respawn=True,
                respawn_delay=0.5,
            ),
            OpaqueFunction(function=robot),
        ]
    )
