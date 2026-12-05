"""The browser game: the SAHARA chair under MANA in the campus5 world, played from a web page.

    python3 -m mana_sim.campus_world --models <models> --out /tmp/campus5
    ros2 launch mana_sim game.launch.py world:=/tmp/campus5/campus5.sdf \\
        resources:=<models>:/tmp/campus5 key_file:=<file with the access key>

Gazebo (server only, rendering headless: on the GPU where EGL finds one), the chair from
urdf/sahara_mana.urdf.xacro with its controllers and sahara_controller, the bridge, MANA
(robot_gate.launch.py with config/robot_gate_sahara.yaml: the driver on /cmd_vel_driver, the
gate's output on /mana/cmd_vel), the cars (campus_traffic), optionally the object detector, and
game_node, which serves the page on host:port. The chair follows /cmd_vel, which game_node
writes: MANA's output with MANA on, the driver's command with it off.

ROS stays on this machine (ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST) and Gazebo in a partition of
its own (GZ_PARTITION, as sahara_bringup's sim.launch.py), so that the page cannot drive another
robot on the network or mix with another simulation. Do not run it near a real robot all the same.
"""

import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from mana_sim import game as g

SIM = {"use_sim_time": True}


def isolation() -> list:
    """ROS on this machine only; Gazebo in a partition of its own (one per launch unless set)."""
    partition = os.environ.get("GZ_PARTITION") or f"mana_game_{os.getpid()}"
    return [
        SetEnvironmentVariable("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST"),
        SetEnvironmentVariable("GZ_PARTITION", partition),
    ]


def nodes(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    share = get_package_share_directory("mana_sim")
    desc = get_package_share_directory("sahara_description")
    bring = get_package_share_directory("sahara_bringup")
    robot = xacro.process_file(
        os.path.join(share, "urdf", "sahara_mana.urdf.xacro"),
        mappings={
            "sim_mode": "gazebo",
            "controllers": os.path.join(bring, "config", "controllers.yaml"),
        },
    ).toxml()
    _, x, y, z, yaw = g.STARTS[a["start"]]
    resources = ":".join(p for p in (a["resources"], os.path.dirname(desc)) if p)
    gz = ExecuteProcess(
        cmd=["gz", "sim", "-s", "-r", "--headless-rendering", a["world"]],
        output="screen",
        additional_env={"GZ_SIM_RESOURCE_PATH": resources},
    )
    spawn = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=["-topic", "robot_description", "-name", "sahara", "-x", str(x), "-y", str(y),
                   "-z", str(z + 0.05), "-Y", str(yaw)],
    )  # fmt: skip
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        output="screen",
        parameters=[SIM],
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/sahara/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
            "/sahara/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            "/sahara/track_left/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double",
            "/sahara/track_right/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double",
            "/camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
            "/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
            "/depth/image@sensor_msgs/msg/Image[gz.msgs.Image",
            "/depth/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
            "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
        ],
        remappings=[("/sahara/odom", "/odom")],
    )
    after_spawn = [
        Node(
            package="controller_manager",
            executable="spawner",
            output="screen",
            parameters=[SIM],
            arguments=[
                "joint_state_broadcaster",
                "body_controller",
                "wheel_controller",
                "--controller-manager-timeout",
                "120",
                "--switch-timeout",
                "60",
            ],
        ),  # fmt: skip
        Node(
            package="sahara_bringup",
            executable="sahara_controller",
            output="screen",
            parameters=[SIM],
        ),
    ]
    mana = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, "launch", "robot_gate.launch.py")),
        launch_arguments={
            "params": os.path.join(share, "config", "robot_gate_sahara.yaml"),
            "cmd_in": "/cmd_vel_driver",
            "cmd_out": "/mana/cmd_vel",
            "depth_image": "/depth/image",
            "camera_info": "/depth/camera_info",
            "scan": "/scan",
            "imu": "/sahara/imu",
            "odom": "/odom",
        }.items(),
    )
    game = Node(
        package="mana_sim",
        executable="game_node",
        output="screen",
        parameters=[
            {
                "port": int(a["port"]),
                "host": a["host"],
                "key_file": a["key_file"],
                "maps_dir": os.path.join(share, "config", "campus5"),
                "web_dir": os.path.join(share, "web"),
                "start": a["start"],
                "chase_width": int(a["chase_width"]),
                "chase_height": int(a["chase_height"]),
                "chase_hz": int(a["chase_hz"]),
                "jpeg_quality": int(a["jpeg_quality"]),
                "log_file": a["log_file"],
            }
        ],
        remappings=[("gate_out", "/mana/cmd_vel"), ("sahara/mode", "/sahara/mode"),
                    ("sahara/status", "/sahara/status")],
    )  # fmt: skip
    out = isolation() + [
        gz,
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot}, SIM],
        ),
        spawn,
        bridge,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=after_spawn)),
        mana,
        game,
    ]
    if a["traffic"] == "true":
        out.append(
            ExecuteProcess(
                cmd=["python3", "-m", "mana_sim.campus_traffic", "sahara"], output="screen"
            )
        )
    if a["detector_weights"]:  # names what the 3D camera finds ("person"), on the colour camera
        out.append(
            Node(
                package="mana_perception",
                executable="detector_node",
                output="screen",
                parameters=[
                    SIM,
                    {
                        "weights": a["detector_weights"],
                        "rate_hz": 4.0,
                        "camera_height_m": 0.55,
                        "camera_pitch_rad": 0.45,
                        "path_half_m": 0.5,
                    },
                ],  # fmt: skip
                # on the CPU: the GPU's memory is shared with other users' jobs
                additional_env={"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"},
                remappings=[
                    ("camera/image", "/camera/image"),
                    ("camera/camera_info", "/camera/camera_info"),
                ],  # fmt: skip
            )
        )
    return out


ARGS = {
    "world": ("", "the campus5 world's SDF (mana_sim.campus_world)"),
    "resources": ("", "GZ_SIM_RESOURCE_PATH: the models and the world's folder"),
    "start": ("plaza", f"where the chair starts: {', '.join(g.STARTS)}"),
    "port": ("8450", "the page's port"),
    "host": ("127.0.0.1", "the address the page listens on"),
    "key_file": ("", "a file holding the access key (no key: every request is refused)"),
    "traffic": ("true", "the cars and the cyclist"),
    "detector_weights": ("", "YOLO weights for the object detector (none: no detector)"),
    "chase_width": ("800", "the chase view's size in pixels (1280 x 720 for recordings)"),
    "chase_height": ("450", "the chase view's height in pixels"),
    "chase_hz": ("30", "the chase view's frames per second of simulated time"),
    "jpeg_quality": ("60", "JPEG quality of the frames sent to the page (85 for recordings)"),
    "log_file": ("", "a JSON-lines file (appended): keys, commands and set-up actions, every tick"),
}


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in ARGS.items()]
        + [OpaqueFunction(function=nodes)]
    )
