"""The chair from its URDF, with ros2_control, in Gazebo. world.launch.py is unchanged and still
uses models/mana_chair/model.sdf.

    ros2 launch mana_sim chair_control.launch.py                 # with the Gazebo window
    ros2 launch mana_sim chair_control.launch.py headless:=true  # server only
    ros2 launch mana_sim chair_control.launch.py gz:=false       # a Gazebo that is already running
    ros2 launch mana_sim chair_control.launch.py world:=/path/to/world.sdf world_name:=my_world
    ros2 launch mana_sim chair_control.launch.py mana:=true      # also the test host, MANA nodes

A chair in the world file (an <include> of model://mana_chair, as in the campus) is taken out and
the chair is spawned from the URDF at that include's pose; with no chair in the file, at
spawn_x/y/z/yaw. mana:=true starts host_node, the sensors, position, link and depth nodes as
world.launch.py does, and chair_control_adapter, which turns the host's wheel and slide commands
into the diff drive controller's and the PID's. The core is started separately, as there.

It runs xacro on urdf/mana_chair.urdf.xacro, starts robot_state_publisher, starts Gazebo on a flat
world with no chair, spawns the chair from robot_description, bridges the clock and the sensors
(config/bridge.yaml), and starts the controllers of config/chair_controllers.yaml:

    joint_state_broadcaster   /joint_states
    diff_drive_controller     the wheels: /diff_drive_controller/cmd_vel*, .../odom
    lift_pid                  the slides: control_msgs/MultiDOFCommand on /lift_pid/reference

The chair starts in wheels mode (wheels down, tracks lifted), as the SDF does.
"""

import math
import os
import tempfile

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
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from mana_sim.frames import depth_mount
from mana_sim.world_variants import without_chair

MODEL_NAME = "mana_chair"
# wheels mode: wheel_lift, track_lift_left, track_lift_right (m)
WHEELS_MODE = "[0.0, 0.15, 0.15]"


def chairless_world(context):
    """(the world file to start, the chair's pose in it or None): the world with its chair taken
    out, in a file of this user's temp folder."""
    world = LaunchConfiguration("world").perform(context) or os.path.join(
        get_package_share_directory("mana_sim"), "worlds", "chair_control_empty.sdf"
    )
    with open(world) as f:
        text, pose = without_chair(f.read())
    if pose is None:
        return world, None
    folder = os.path.join(tempfile.gettempdir(), f"mana_sim_{os.getuid()}")
    os.makedirs(folder, mode=0o700, exist_ok=True)
    path = os.path.join(folder, "chair_control_world.sdf")
    with open(path, "w") as out:
        out.write(text)
    return path, pose


def spawn_pose(context):
    """x, y, z, yaw: where the world's own chair stood, else the spawn_* arguments."""
    _, pose = chairless_world(context)
    if pose is not None:
        return pose[0], pose[1], pose[2], pose[5]
    args = [LaunchConfiguration(f"spawn_{n}").perform(context) for n in ("x", "y", "z", "yaw")]
    x, y, z, yaw = (float(a) for a in args)
    return x, y, z, yaw if math.isfinite(yaw) else 0.0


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
    x, y, z, yaw = spawn_pose(context)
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
            *["-x", str(x), "-y", str(y), "-z", str(z), "-Y", str(yaw)],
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
    world, _ = chairless_world(context)
    headless = LaunchConfiguration("headless").perform(context) == "true"
    server = ["-s", "--headless-rendering"] if headless else []
    return [ExecuteProcess(cmd=["gz", "sim", "-r", *server, world], output="screen")]


def mana_nodes():
    """The test host and MANA's nodes of world.launch.py, with its defaults (ground truth odom,
    no driver, no tracker), and the adapter from the host's commands to the controllers."""
    sim = {"use_sim_time": True}
    depth_height_m, depth_pitch_rad = depth_mount()

    def node(package, executable, parameters=None):
        return Node(
            package=package,
            executable=executable,
            output="screen",
            parameters=[{**sim, **(parameters or {})}],
            condition=IfCondition(LaunchConfiguration("mana")),
        )

    return [
        node("mana_sim", "host_node", {"follow_driver": ParameterValue(False, value_type=bool)}),
        node("mana_sim", "chair_control_adapter"),
        node("mana_sim", "fault_node"),
        node("mana_sim", "sensors_node", {"odom_from": "ground_truth"}),
        node("mana_position", "position_node", {"unknown_error_m": 1.5}),
        node("mana_connectivity", "link_node"),
        node(
            "mana_perception",
            "depth_node",
            {
                "camera_height_m": depth_height_m,
                "camera_pitch_rad": depth_pitch_rad,
                "body_m": 0.75,
                "device_width_m": 0.8,
            },
        ),
    ]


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
            *[
                DeclareLaunchArgument(f"spawn_{n}", default_value=v, description=f"spawn {n}")
                for n, v in (("x", "0.0"), ("y", "0.0"), ("z", "0.38"), ("yaw", "0.0"))
            ],
            DeclareLaunchArgument(
                "mana", default_value="false", description="also the test host and MANA's nodes"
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
            *mana_nodes(),
        ]
    )
