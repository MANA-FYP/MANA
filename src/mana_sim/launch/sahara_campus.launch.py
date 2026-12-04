"""The SAHARA chair with MANA in Gazebo: its world, the chair (urdf/sahara_mana.urdf.xacro: the
delivered model and MANA's sensors), its controllers and controller node, and MANA in the loop.

    ros2 launch mana_sim sahara_campus.launch.py                       # stairs.sdf (sahara_bringup)
    ros2 launch mana_sim sahara_campus.launch.py world:=campus5 start:=lobby
    ros2 launch mana_sim sahara_campus.launch.py world:=campus5 start:=room_305 with_mana:=false

Arguments:
  world       stairs (sahara_bringup's 8 steps), campus5 (written by mana_sim.campus_world into
              /tmp/mana_campus5_<uid>, from the models in models:= or $CAMPUS5_MODELS; without
              them plain boxes), or a path to an SDF world
  start       campus5: a name in config/campus5/destinations.yaml; x, y, z, yaw override it
  with_mana   true: MANA between the driver and the chair; false: the driver drives the chair
              directly (MANA still runs unconnected with shadow:=true, its gate writing to
              /mana_shadow/cmd_vel and /mana_shadow/mode, so that its decisions can be logged)
  headless    true (default): Gazebo's server only, rendering for the sensors
  traffic     campus5: the moving cars and the cyclist (mana_sim.campus_traffic)
  rate        the RGB-D cameras' frame rate (default 15)
  stairs_weights  stairs segmentation weights for the RGB cameras' ground classifier
              (mana_perception classifier_node, needs torch): the camera's half of the core's
              two-sensor rule for stairs. Without them the core has the 3D camera alone, stops
              at a step and never asks for the tracks by itself
  torch_path  a folder of Python packages with torch, added to the classifiers' path only
  detector_weights, glass_weights  the RGB object detector on the front camera (people named as
              people, mana_perception detector_node) and its glass model (a closed glass door,
              which the 3D cameras and the lidar see through); needs ultralytics and torch

Topics (the chair's own are under /sahara, so they do not meet MANA's chair's /cmd_vel and /odom):
  /cmd_vel_driver    geometry_msgs/Twist   the driver (keyboard, Nav2, a script): forward is the
                                           way the chair faces when driving
  /user_command      mana_msgs/UserCommand the user's answers (YES before stairs down)
  /sahara/cmd_vel    the chair's command (from MANA's gate, or the driver with_mana:=false)
  /sahara/mode       std_msgs/String       drive | stair (from MANA's gate, or the driver)
  /sahara/status, /sahara/odom, /sahara/imu, /joint_states, /tf: the chair's
  /sahara/flight     std_msgs/String       the gate's flight phase: drive, turn, back, deploy,
                                           climb, top, face, deploy down, descend, foot
  /drive_request, /user_message, /ground, /obstacle, /motion ...: MANA's core, as on its chair
  /camera/..., /camera_rear/..., /surround/<name>/..., /scan: the sensors
"""

import os
import tempfile

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

SURROUND = (
    "left",
    "right",
    "front_left",
    "front_right",
    "rear_left",
    "rear_right",
    "front_low",
    "rear_low",
)
TOPICS = ("ground", "obstacle", "way", "motion")  # each 3D camera reader's, through the gate
STAIRS_START = (0.0, 0.0, 0.03, 0.0)  # sahara_bringup's own start, its back to the stairs


def bridge_args() -> list[str]:
    """The Gazebo topics bridged, as ros_gz_bridge arguments."""
    out = [
        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        "/sahara/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
        "/sahara/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        "/sahara/odom/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
        "/sahara/track_left/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double",
        "/sahara/track_right/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double",
        "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
    ]
    for cam in ("camera", "camera_rear"):
        out += [
            f"/{cam}/image@sensor_msgs/msg/Image[gz.msgs.Image",
            f"/{cam}/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
            f"/{cam}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        ]
    for n in SURROUND:
        out += [
            f"/surround/{n}/depth@sensor_msgs/msg/Image[gz.msgs.Image",
            f"/surround/{n}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        ]
    return out


BRIDGE_REMAP = [
    ("/sahara/odom/tf", "/tf"),
    ("/camera/image", "/camera/color/image_raw"),
    ("/camera/depth_image", "/camera/depth/image_rect_raw"),
    ("/camera/camera_info", "/camera/color/camera_info"),
    ("/camera_rear/image", "/camera_rear/color/image_raw"),
    ("/camera_rear/depth_image", "/camera_rear/depth/image_rect_raw"),
    ("/camera_rear/camera_info", "/camera_rear/color/camera_info"),
]


def start_pose(world: str, start: str, given: dict) -> tuple[float, float, float, float]:
    """(x, y, z, yaw) to spawn at: the given ones over the destination's, over the world's own."""
    x, y, z, yaw = STAIRS_START if world == "stairs" else (0.0, 0.0, 0.15, 0.0)
    if start:
        share = get_package_share_directory("mana_sim")
        with open(os.path.join(share, "config", "campus5", "destinations.yaml")) as f:
            places = yaml.safe_load(f)["destinations"]
        if start not in places:
            raise RuntimeError(f"start:={start} is not in campus5/destinations.yaml")
        p = places[start]
        x, y, z, yaw = p["x"], p["y"], p["z"] + 0.03, p["yaw"]
    vals = [x, y, z, yaw]
    for i, k in enumerate(("x", "y", "z", "yaw")):
        if given[k]:
            vals[i] = float(given[k])
    return tuple(vals)


def world_file(world: str, models: str) -> str:
    if world == "stairs":
        return os.path.join(get_package_share_directory("sahara_bringup"), "worlds", "stairs.sdf")
    if world != "campus5":
        return world
    out = os.path.join(tempfile.gettempdir(), f"mana_campus5_{os.getuid()}")
    from mana_sim import campus_world

    args = ["--out", out] + (["--models", models] if models else [])
    campus_world.main(args)
    return os.path.join(out, "campus5.sdf")


def setup(context):
    a = {
        k: LaunchConfiguration(k).perform(context)
        for k in ("world", "start", "with_mana", "shadow", "headless", "traffic", "rate", "models")
        + ("x", "y", "z", "yaw", "stairs_weights", "torch_path")
        + ("detector_weights", "glass_weights")
    }
    share = get_package_share_directory("mana_sim")
    bring = get_package_share_directory("sahara_bringup")
    desc = get_package_share_directory("sahara_description")
    params = os.path.join(share, "config", "sahara_mana.yaml")
    with_mana = a["with_mana"].lower() == "true"
    shadow = not with_mana and a["shadow"].lower() == "true"
    models = a["models"] or os.environ.get("CAMPUS5_MODELS", "")
    world = world_file(a["world"], models)
    x, y, z, yaw = start_pose(a["world"], a["start"], a)
    robot = xacro.process_file(
        os.path.join(share, "urdf", "sahara_mana.urdf.xacro"),
        mappings={
            "controllers": os.path.join(bring, "config", "controllers.yaml"),
            "rate": a["rate"],
        },
    ).toxml()
    sim = {"use_sim_time": True}
    headless = a["headless"].lower() == "true"
    gz_args = ("-r -s --headless-rendering -v 2 " if headless else "-r -v 2 ") + world
    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")
        ),
        launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items(),
    )
    spawn = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=["-topic", "robot_description", "-name", "sahara"]
        + ["-x", str(x), "-y", str(y), "-z", str(z), "-Y", str(yaw)],
    )
    chair_cmd = "/sahara/cmd_vel" if with_mana else "/cmd_vel_driver"
    after_spawn = [
        Node(
            package="controller_manager",
            executable="spawner",
            output="screen",
            arguments=["joint_state_broadcaster", "body_controller", "wheel_controller"]
            # the switch waits for the controller manager's next cycles: in the campus world, at
            # a third of real time, the default 5 s timed out and the wheels never got their
            # controller (Gazebo, 5 Dec: the chair stood with its wheels commanded)
            + ["--controller-manager-timeout", "120", "--switch-timeout", "60"]
            + ["--service-call-timeout", "60"],
            parameters=[sim],
        ),
        Node(
            package="sahara_bringup",
            executable="sahara_controller",
            output="screen",
            parameters=[sim],
            remappings=[("/cmd_vel", chair_cmd)],
        ),
    ]
    out = [
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.dirname(desc)),
        gz,
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot}, sim],
        ),
        spawn,
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            output="screen",
            arguments=bridge_args(),
            remappings=BRIDGE_REMAP,
            parameters=[sim],
        ),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=after_spawn)),
    ]
    if models:
        out.insert(0, AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", models))
    if a["world"] == "campus5":
        out.insert(0, AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.dirname(world)))
        if a["traffic"].lower() == "true":
            out.append(
                ExecuteProcess(
                    cmd=["python3", "-m", "mana_sim.campus_traffic", "sahara"], output="screen"
                )
            )
    if with_mana or shadow:
        out += mana_nodes(params, shadow, a["stairs_weights"], a["torch_path"])
        out += detector(a["detector_weights"], a["glass_weights"], a["torch_path"])
    return out


def detector(weights: str, glass: str, torch_path: str) -> list:
    """The object detector on the front camera, its reports through the gate (the front
    camera's, passed on while the chair goes forwards)."""
    if not weights:
        return []
    path = os.pathsep.join(p for p in (os.environ.get("PYTHONPATH", ""), torch_path) if p)
    prm = {"use_sim_time": True, "weights": weights, "rate_hz": 5.0, "glass_weights": glass}
    prm.update(camera_height_m=0.95, camera_pitch_rad=0.4, path_half_m=0.62)
    return [
        Node(
            package="mana_perception",
            executable="detector_node",
            output="screen",
            parameters=[prm],
            additional_env={"PYTHONPATH": path, "OMP_NUM_THREADS": "2"},
            remappings=[
                ("camera/image", "/camera/color/image_raw"),
                ("camera/camera_info", "/camera/color/camera_info"),
                ("obstacle", "/mana_front/obstacle"),
            ],
        )
    ]


def mana_nodes(params: str, shadow: bool, weights: str, torch_path: str = "") -> list:
    """The core, the two 3D camera readers, the two RGB stairs classifiers (with weights) and
    the SAHARA gate."""
    pre = "/mana_shadow" if shadow else ""
    path = os.pathsep.join(p for p in (os.environ.get("PYTHONPATH", ""), torch_path) if p)
    classifiers = [
        Node(
            package="mana_perception",
            executable="classifier_node",
            name=f"mana_ground_classifier_{side}",
            output="screen",
            parameters=[{"use_sim_time": True, "segmenter": weights, "rate_hz": 4.0}],
            additional_env={"PYTHONPATH": path, "OMP_NUM_THREADS": "2"},
            remappings=[
                ("camera/image", f"/{cam}/color/image_raw"),
                ("ground", f"/mana_{side}/ground"),
            ],
        )
        for side, cam in (("front", "camera"), ("rear", "camera_rear"))
        if weights
    ]
    readers = [
        Node(
            package="mana_perception",
            executable="depth_node",
            name=f"mana_depth_ground_{side}",
            output="screen",
            parameters=[params],
            remappings=[
                ("depth/image", f"/{cam}/depth/image_rect_raw"),
                ("depth/camera_info", f"/{cam}/color/camera_info"),
                ("odom", "/sahara/odom"),
                ("motion", f"/mana_{side}/motion"),
                ("ground", f"/mana_{side}/ground"),
                ("obstacle", f"/mana_{side}/obstacle"),
                ("way", f"/mana_{side}/way"),
            ],
        )
        for side, cam in (("front", "camera"), ("rear", "camera_rear"))
    ]
    gate = Node(
        package="mana_sim",
        executable="sahara_gate",
        output="screen",
        parameters=[params],
        remappings=[
            ("cmd_vel_in", "/cmd_vel_driver"),
            ("cmd_vel_out", f"{pre}/sahara/cmd_vel"),
            ("sahara_mode", f"{pre}/sahara/mode"),
            ("sahara_status", "/sahara/status"),
            ("flight", f"{pre}/sahara/flight"),
            ("scan", "/scan"),
            ("imu", "/sahara/imu"),
            ("odom", "/sahara/odom"),
            ("joint_states", "/joint_states"),
        ]
        + [(f"{s}/{t}", f"/mana_{s}/{t}") for s in ("front", "rear") for t in TOPICS],
    )
    # two ground sensors (the camera and the 3D camera) with the classifiers, as on MANA's chair
    sensors = {"ground_sensors": 2 if weights else 1}
    core = Node(
        package="mana_core", executable="core_node", output="screen", parameters=[params, sensors]
    )
    return [core, *readers, *classifiers, gate]


def generate_launch_description():
    args = {
        "world": "stairs",
        "start": "",
        "with_mana": "true",
        "shadow": "false",
        "headless": "true",
        "traffic": "true",
        "rate": "15",
        "models": "",
        "x": "",
        "y": "",
        "z": "",
        "yaw": "",
        "stairs_weights": "",
        "torch_path": "",
        "detector_weights": "",
        "glass_weights": "",
    }
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
        + [OpaqueFunction(function=setup)]
    )
