"""SAHARA in Gazebo with MANA's sensors, front and rear, and what reads them (issue #374).

    ros2 launch mana_sim sahara.launch.py                      # Gazebo window
    ros2 launch mana_sim sahara.launch.py headless:=true
    ros2 launch mana_sim sahara.launch.py x:=0 y:=6            # start on another lane of the world

It starts SAHARA's own simulation (its model with the sensor overlay, its controllers and its mode
controller), a 3D camera ground reader (depth_node) for the front and one for the rear, the SAHARA
node (mana_sim/sahara_node.py: motion, the lidar's obstacle, MANA's mode requests as SAHARA's
modes), MANA's position node and the core with rear_sensors on. The cameras' ground classifiers
run only with stairs_weights; without them the core has one ground sensor and waits for the other
(it needs two to change to Stair mode).

By default nothing here drives or stops the chair: command it on /cmd_vel. MANA's stop and speed
limit are not put on that command. With drive:=true the SAHARA node is also its host (issue
#375): sahara_controller follows sahara/cmd_vel, which the node makes from the core's drive
request, and cmd_vel is what a driver asks (follow_driver:=true). world.launch.py chair:=sahara
starts this launch that way, in MANA's worlds. Do not run it on the ROS_DOMAIN_ID of the other
MANA simulation: SAHARA uses /cmd_vel, /odom, /tf and /clock.
"""

import os

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from mana_sim import sahara


def launch_setup(context):
    def arg(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    share = get_package_share_directory("mana_sim")
    desc = get_package_share_directory("sahara_description")
    bring = get_package_share_directory("sahara_bringup")
    mounts = arg("mounts") or os.path.join(share, "config", "sahara_mounts.yaml")
    config = sahara.load(mounts)
    with open(os.path.join(share, "config", "sahara_core.yaml")) as f:  # the core's own setting
        climbs = yaml.safe_load(f)["mana_core"]["ros__parameters"].get("climb_reverse", False)
    world = arg("world")
    if not os.path.isabs(world):
        world = os.path.join(share, "worlds", world)
    robot = xacro.process_file(
        os.path.join(share, "urdf", "sahara_sensors.urdf.xacro"),
        mappings={
            "sim_mode": "gazebo",
            "controllers": os.path.join(bring, "config", "controllers.yaml"),
            "mounts": mounts,
            "sensors": arg("sensors"),
        },
    ).toxml()
    server = "-s --headless-rendering " if arg("headless") == "true" else ""
    sim = {"use_sim_time": True}

    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")
        ),
        launch_arguments={
            "gz_args": f"-r {server}-v 2 {world}",
            "on_exit_shutdown": "true",
        }.items(),
    )
    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot, **sim}],
    )
    spawn = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=["-topic", "robot_description", "-name", "sahara"]
        + ["-x", arg("x"), "-y", arg("y"), "-z", arg("z"), "-Y", arg("yaw")],
    )
    drive = arg("drive") == "true"
    raw = arg("raw_sensors") == "true"  # the sensors come out as *_raw, for fault_node
    files = (
        [("sahara_world_bridge", os.path.join(share, "config", "sahara_world_bridge.yaml"))]
        if raw
        else [
            ("sahara_bridge", os.path.join(bring, "config", "gz_bridge.yaml")),
            ("sahara_sensor_bridge", os.path.join(share, "config", "sahara_bridge.yaml")),
        ]
    )
    bridges = [
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name=name,
            output="screen",
            parameters=[{"config_file": path, **sim}],
            # started again if it dies: the tracks keep the last speed they got (#85)
            respawn=drive,
            respawn_delay=0.5,
        )
        for name, path in files
    ]
    spawners = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=["joint_state_broadcaster", "body_controller", "wheel_controller"]
        + ["--controller-manager-timeout", "120"],
        parameters=[sim],
    )
    controller = Node(
        package="sahara_bringup",
        executable="sahara_controller",
        output="screen",
        parameters=[sim],
        # driven by MANA's host: nothing a driver says on cmd_vel reaches the chair but through it
        remappings=[("/cmd_vel", "/sahara/cmd_vel")] if drive else [],
    )
    host = Node(
        package="mana_sim",
        executable="sahara_node",
        output="screen",
        parameters=[
            {
                "mounts": mounts,
                "drive": drive,
                "follow_driver": arg("follow_driver") == "true",
                "rear_stair_settings": True,  # the rear reader is sahara_depth_node
                **sim,
            }
        ],
        remappings=[("sahara/imu", "imu")] if raw else [],
    )
    front = Node(
        package="mana_perception",
        executable="depth_node",
        name="mana_depth_ground",
        output="screen",
        remappings=[("motion", "front/motion")],
        # Gazebo's depth camera has no noise; the slides' time is the arms' (3.5 s)
        parameters=[
            {
                **sahara.depth_settings(config, "depth_link"),
                "floor_noise_per_m2": 0.0,
                "switch_s": 4.0,
                # the low things on the floor as floor_cloud for a planner's costmap (the floor
                # layer of config/nav2_sahara.yaml, #382), as the simulated chair's depth_node in
                # world.launch.py; published only while something subscribes
                "cloud_frame": "base_link",
                "cloud_x_m": float(config["sensors"]["depth_link"]["xyz"][0]),
                "cloud_z_m": float(config["sensors"]["depth_link"]["xyz"][2]),
                **sim,
            }
        ],
    )
    rear = Node(
        package="mana_sim",
        executable="sahara_depth_node",
        name="mana_depth_ground_rear",
        output="screen",
        # the same reader, with a second set of settings for Stair mode (sahara_depth_node); the
        # SAHARA node marks its reports as seen behind and passes them on.
        # Which way is open is only asked about the way ahead
        remappings=[
            ("depth/image", "rear/depth/image"),
            ("depth/camera_info", "rear/depth/camera_info"),
            ("motion", "rear/motion"),
            ("ground", "rear/ground"),
            ("obstacle", "rear/obstacle"),
            ("way", "rear/way"),
        ],
        parameters=[
            {
                **sahara.depth_settings(config, "rear_depth_link"),
                **sahara.rear_stair_settings(config),
                "climb_reverse": climbs,
                "floor_noise_per_m2": 0.0,
                "switch_s": 4.0,
                **sim,
            }
        ],
    )
    position = Node(
        package="mana_position",
        executable="position_node",
        output="screen",
        parameters=[{"unknown_error_m": 1.5, **sim}],
    )
    core = Node(
        package="mana_core",
        executable="core_node",
        output="screen",
        parameters=[os.path.join(share, "config", "sahara_core.yaml"), sahara.core_mount(config)],
        remappings=[("cmd_vel", arg("asked_topic"))],
    )
    nodes = [rsp, spawn, *bridges, host, front, rear, position]
    if arg("core") == "true":
        nodes.append(core)
    if arg("stairs_weights"):
        for name, image, ground in (
            ("mana_ground_classifier", "camera/image", "ground"),
            ("mana_ground_classifier_rear", "rear/camera/image", "rear/ground"),
        ):
            nodes.append(
                Node(
                    package="mana_perception",
                    executable="classifier_node",
                    name=name,
                    output="screen",
                    remappings=[("camera/image", image), ("ground", ground)],
                    parameters=[{"segmenter": arg("stairs_weights"), **sim}],
                )
            )
    partition = os.environ.get("GZ_PARTITION") or f"sahara_{os.getpid()}"
    return [
        SetEnvironmentVariable("GZ_PARTITION", partition),
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.dirname(desc)),
        gz,
        *nodes,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[spawners, controller])),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("headless", default_value="false", description="no window"),
            DeclareLaunchArgument("world", default_value="sahara_sensors.sdf"),
            DeclareLaunchArgument("x", default_value="0.0"),
            DeclareLaunchArgument("y", default_value="0.0"),
            DeclareLaunchArgument("z", default_value="0.03"),
            DeclareLaunchArgument("yaw", default_value="0.0"),
            DeclareLaunchArgument(
                "mounts",
                default_value="",
                description="where the sensors sit; empty: config/sahara_mounts.yaml (assumed)",
            ),
            DeclareLaunchArgument(
                "sensors", default_value="true", description="false: no cameras and no lidar"
            ),
            DeclareLaunchArgument("core", default_value="true", description="start the core"),
            DeclareLaunchArgument(
                "drive",
                default_value="false",
                description="MANA drives the chair: the SAHARA node is its host",
            ),
            DeclareLaunchArgument(
                "follow_driver",
                default_value="false",
                description="with drive: follow cmd_vel, capped by MANA; false: reverse at MANA's "
                "speed limit",
            ),
            DeclareLaunchArgument(
                "raw_sensors",
                default_value="false",
                description="the front sensors and the IMU come out as *_raw, for a fault_node "
                "that the caller starts",
            ),
            DeclareLaunchArgument(
                "asked_topic",
                default_value="cmd_vel",
                description="the Twist whose sign tells the core which way to look: what the user "
                "or driver asks",
            ),
            DeclareLaunchArgument(
                "stairs_weights",
                default_value="",
                description="stairs segmentation weights (tools/train_stair_seg.py) for the front "
                "and rear cameras' ground classifiers; empty: none",
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
