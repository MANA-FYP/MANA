"""The SAHARA chair with MANA in Gazebo: its world, the chair (urdf/sahara_campus.urdf.xacro:
urdf/sahara_sensors.urdf.xacro and the all-round view), its controllers and controller node, and
MANA in the loop: launch/sahara.launch.py's readers, SAHARA node (its mode left to the gate) and
core with rear_sensors, and the SAHARA gate between the driver and the chair.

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
  stairs_roi_m  the RGB stairs classifiers' ground reach (default 5; 0: the whole picture)
  stairs_backend  seg (default): stairs_weights is a stairs segmentation model; lines: a stair-lines
              model (tools/train_stair_lines.py), which also reads the 3D camera beside each camera
  stairs_weights  stairs segmentation weights for the RGB cameras' ground classifier
              (mana_perception classifier_node, needs torch): the camera's half of the core's
              two-sensor rule for stairs. Without them the core has the 3D camera alone, stops
              at a step and never asks for the tracks by itself
  torch_path  a folder of Python packages with torch, added to the classifiers' path only
  detector_weights, glass_weights  the RGB object detector on the front camera (people named as
              people, mana_perception detector_node) and its glass model (a closed glass door,
              which the 3D cameras and the lidar see through); needs ultralytics and torch
  mounts      where the sensors sit; empty: config/sahara_mounts.yaml
  chair_cmd, chair_mode  the topics sahara_controller follows instead of /sahara/cmd_vel and
              /sahara/mode (the game: its node passes MANA's on, or with MANA off the driver's)
  extras      true (default): the cliff sensors and the ultrasonic ring at each end
              (urdf/sahara_extras.urdf.xacro), bridged, and read by mana_perception
              proximity_node into the core's reports (sources CLIFF and ULTRASONIC)
  headlights  true (default): the chair's lamps, for its cameras in the dark
  light       campus5: day (default), dusk or night (mana_campus5 --time-of-day: the sun and
              the sky, street and corridor lamps; at night the rooms and the stairwell are dark)
  depth       camera (default): the front 3D camera's own depth; mono: camera-only mode, a colour
              camera where the front 3D camera is (urdf mono_rgb) and its depth from a monocular
              model (mana_perception mono_depth_node) read by the front reader in its place
  depth_model, depth_weights, depth_device, depth_scale  mono_depth_node's model, weights,
              device, scale (its defaults when empty; docs/depth_models.md); depth_path: folders
              of Python packages for the model (added to its path with torch_path)

Topics (the chair's own are under /sahara, so they do not meet MANA's chair's /cmd_vel and /odom):
  /cmd_vel_driver    geometry_msgs/Twist   the driver (keyboard, Nav2, a script): forward is the
                                           way the chair faces when driving
  /user_command      mana_msgs/UserCommand the user's answers (YES before stairs down)
  /sahara/cmd_vel    the chair's command (from MANA's gate, or the driver with_mana:=false)
  /sahara/mode       std_msgs/String       drive | stair (from MANA's gate, or the driver)
  /sahara/status, /sahara/odom, /sahara/imu, /joint_states, /tf: the chair's
  /sahara/flight     std_msgs/String       the gate's flight phase: drive, turn, back, deploy,
                                           climb, top, face, deploy down, descend, foot
  /sahara/asked      geometry_msgs/Twist   what the gate asks of the chair, in the chair's frame:
                                           its sign tells the core which way to look
  /drive_request, /user_message, /ground, /obstacle, /motion ...: MANA's core, as on its chair
  /camera/..., /depth/..., /rear/..., /surround/<name>/..., /scan: the sensors
  /cliff/front/scan, /cliff/rear/scan, /ring/front/scan, /ring/rear/scan: with extras:=true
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

from mana_sim import sahara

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
# the chair's speeding up and braking on its wheels (sahara_controller; the team's model sets
# none, and its wheels then stop from 1 m/s within 0.04 m). Powered wheelchairs with a rider:
# from 1 m/s stopped in 0.63 m, 1.1 s, on dry ground (Comparison of braking performance between
# mechanical and dynamic braking for Electric Powered Wheelchair, researchgate 330423808), and
# from 6 km/h within 0.89 to 1.72 m with a 0.2 s delay (Mechatronic Anticollision System for
# Electric Wheelchairs, Electronics 2025, 14, 2307): 0.8 to 2.5 m/s2 braking
BRAKING = {"max_linear_decel": 1.5, "max_linear_accel": 1.0}
STAIRS_START = (0.0, 0.0, 0.03, 0.0)  # sahara_bringup's own start, its back to the stairs


EXTRAS = ("cliff/front", "cliff/rear", "ring/front", "ring/rear")  # sahara_extras.urdf.xacro


def bridge_args(extras: bool = False) -> list[str]:
    """The Gazebo topics bridged, as ros_gz_bridge arguments."""
    out = [
        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        "/sahara/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
        "/sahara/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        "/sahara/odom/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
        "/sahara/track_left/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double",
        "/sahara/track_right/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double",
    ]
    out += [  # behind in Stair mode (urdf/sahara_campus.urdf.xacro)
        "/stair_rear/depth@sensor_msgs/msg/Image[gz.msgs.Image",
        "/stair_rear/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        "/stair_rear/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
    ]
    for n in SURROUND:
        out += [
            f"/surround/{n}/depth@sensor_msgs/msg/Image[gz.msgs.Image",
            f"/surround/{n}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        ]
    if extras:
        out += [f"/{n}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan" for n in EXTRAS]
    return out


BRIDGE_REMAP = [("/sahara/odom/tf", "/tf")]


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


def world_file(world: str, models: str, light: str = "day") -> str:
    if world == "stairs":
        return os.path.join(get_package_share_directory("sahara_bringup"), "worlds", "stairs.sdf")
    if world != "campus5":
        return world
    out = os.path.join(tempfile.gettempdir(), f"mana_campus5_{os.getuid()}")
    from mana_sim import campus_world

    args = ["--out", out, "--time-of-day", light] + (["--models", models] if models else [])
    campus_world.main(args)
    return os.path.join(out, "campus5.sdf")


def setup(context):
    a = {
        k: LaunchConfiguration(k).perform(context)
        for k in ("world", "start", "with_mana", "shadow", "headless", "traffic", "models")
        + ("x", "y", "z", "yaw", "stairs_weights", "torch_path")
        + ("detector_weights", "glass_weights", "mounts", "report_log")
        + ("chair_cmd", "chair_mode", "extras", "headlights", "light", "stairs_roi_m")
        + ("stairs_backend",)
        + ("depth", "depth_model", "depth_weights", "depth_device", "depth_scale", "depth_path")
    }
    if a["depth"] not in ("camera", "mono"):
        raise RuntimeError(f"depth:={a['depth']} is neither camera nor mono")
    mono = a["depth"] == "mono"
    share = get_package_share_directory("mana_sim")
    bring = get_package_share_directory("sahara_bringup")
    desc = get_package_share_directory("sahara_description")
    params = os.path.join(share, "config", "sahara_mana.yaml")
    mounts = a["mounts"] or os.path.join(share, "config", "sahara_mounts.yaml")
    with_mana = a["with_mana"].lower() == "true"
    shadow = not with_mana and a["shadow"].lower() == "true"
    models = a["models"] or os.environ.get("CAMPUS5_MODELS", "")
    extras = a["extras"].lower() == "true"
    world = world_file(a["world"], models, a["light"])
    x, y, z, yaw = start_pose(a["world"], a["start"], a)
    robot = xacro.process_file(
        os.path.join(share, "urdf", "sahara_campus.urdf.xacro"),
        mappings={
            "sim_mode": "gazebo",
            "controllers": os.path.join(bring, "config", "controllers.yaml"),
            "mounts": mounts,
            "extras": str(extras).lower(),
            "headlights": a["headlights"].lower(),
            "mono_rgb": str(mono).lower(),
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
    chair_cmd = a["chair_cmd"] or ("/sahara/cmd_vel" if with_mana else "/cmd_vel_driver")
    to_chair = [("/cmd_vel", chair_cmd)]
    if a["chair_mode"]:
        to_chair.append(("/sahara/mode", a["chair_mode"]))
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
            parameters=[sim, BRAKING],
            remappings=to_chair,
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
            arguments=bridge_args(extras),
            remappings=BRIDGE_REMAP,
            parameters=[sim],
        ),
        Node(  # the sensors of sahara_sensors.urdf.xacro, as launch/sahara.launch.py
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="sahara_sensor_bridge",
            output="screen",
            parameters=[{"config_file": os.path.join(share, "config", "sahara_bridge.yaml")}, sim],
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
        config = sahara.load(mounts)
        # camera-only mode: the front reader takes a real sensor's floor noise (depth_node's own
        # default, a D435-class camera's) rather than Gazebo's none; with none, a monocular
        # model's bumpy floor read as "something low across the path" and the chair never moved
        front = {"floor_noise_per_m2": 0.0035} if mono else None
        out += mana_nodes(
            params,
            mounts,
            config,
            shadow,
            a["stairs_weights"],
            a["torch_path"],
            a["report_log"],
            extras,
            front,
            float(a["stairs_roi_m"]),
            stairs_backend=a["stairs_backend"],
        )
        if mono:
            out += mono_depth(a, config)
        out += detector(config, a["detector_weights"], a["glass_weights"], a["torch_path"])
        if extras:
            out.append(proximity(config, "/mana_shadow" if shadow else ""))
    return out


def proximity(config: dict, pre: str) -> Node:
    """The cliff sensors and the ultrasonic ring into the core's ground and obstacle reports,
    sent while the chair drives on its wheels (the gate's flight phase "drive"): on a flight
    their beams look at the steps it stands on."""
    return Node(
        package="mana_perception",
        executable="proximity_node",
        output="screen",
        parameters=[
            {"use_sim_time": True, "gate": f"{pre}/sahara/flight"},
            sahara.proximity_settings(config),
        ],
        remappings=[
            ("ground", "/ground"),
            ("obstacle", "/obstacle"),
            ("scan", "/scan"),
            ("odom", "/sahara/odom"),  # the ring's near echoes: the chair's travel and heading
            *((f"{n}/scan", f"/{n}/scan") for n in EXTRAS),
        ],
    )


def mono_depth(a: dict, config: dict) -> list:
    """Camera-only mode: mono_depth_node turns the colour camera in the front 3D camera's place
    (urdf mono_rgb) into the depth image the front reader reads, on /depth/image and its info."""
    mount = config["sensors"]["depth_link"]
    prm = {
        "use_sim_time": True,
        "camera_height_m": mount["xyz"][2],
        "camera_pitch_rad": mount["pitch"],
    }
    for k in ("model", "weights", "device", "scale"):
        if a[f"depth_{k}"]:
            prm[k] = a[f"depth_{k}"]
    path = os.pathsep.join(
        p for p in (os.environ.get("PYTHONPATH", ""), a["depth_path"], a["torch_path"]) if p
    )
    return [
        Node(
            package="mana_perception",
            executable="mono_depth_node",
            output="screen",
            parameters=[prm],
            additional_env={"PYTHONPATH": path, "OMP_NUM_THREADS": "4", "HF_HUB_OFFLINE": "1"},
            remappings=[
                ("image", "/mono/image"),
                ("camera_info", "/mono/camera_info"),
                ("depth/image", "/depth/image"),
                ("depth/camera_info", "/depth/camera_info"),
                ("odom", "/sahara/odom"),  # how far the chair went: the scale's relearning
            ],
        )
    ]


def detector(config: dict, weights: str, glass: str, torch_path: str) -> list:
    """The object detector on the front camera, its reports through the gate (passed on while
    the chair goes forwards, when a 3D sensor bears them out)."""
    if not weights:
        return []
    path = os.pathsep.join(p for p in (os.environ.get("PYTHONPATH", ""), torch_path) if p)
    cam = config["sensors"]["camera_link"]
    prm = {"use_sim_time": True, "weights": weights, "rate_hz": 5.0, "glass_weights": glass}
    prm.update(camera_height_m=cam["xyz"][2], camera_pitch_rad=cam["pitch"], path_half_m=0.62)
    prm["box_on_floor"] = True  # a person cut by the frame's top is where their feet are
    return [
        Node(
            package="mana_perception",
            executable="detector_node",
            output="screen",
            parameters=[prm],
            additional_env={"PYTHONPATH": path, "OMP_NUM_THREADS": "2"},
            remappings=[
                ("camera/image", "/camera/image"),
                ("camera/camera_info", "/camera/camera_info"),
                ("obstacle", "/mana_detector/obstacle"),
            ],
        )
    ]


def mana_nodes(
    params: str,
    mounts: str,
    config: dict,
    shadow: bool,
    weights: str,
    torch_path: str = "",
    report_log: str = "",
    extras: bool = False,
    front: dict | None = None,
    stairs_roi_m: float = 5.0,
    stairs_backend: str = "seg",
) -> list:
    """launch/sahara.launch.py's MANA (the two 3D camera readers, the SAHARA node, the core with
    rear_sensors, the RGB stairs classifiers with weights) and the SAHARA gate. The core looks the
    way the gate asks the chair to go (/sahara/asked), not the way the driver asks."""
    pre = "/mana_shadow" if shadow else ""
    asked = f"{pre}/sahara/asked"
    sim = {"use_sim_time": True}
    share = get_package_share_directory("mana_sim")
    with open(os.path.join(share, "config", "sahara_core.yaml")) as f:  # the core's own setting
        climbs = yaml.safe_load(f)["mana_core"]["ros__parameters"].get("climb_reverse", False)
    path = os.pathsep.join(p for p in (os.environ.get("PYTHONPATH", ""), torch_path) if p)
    classifiers = [
        Node(
            package="mana_perception",
            executable="classifier_node",
            name=name,
            output="screen",
            # only stairs on the ground within 5 m count (mana_perception.stair_roi): a plain
            # corridor's far end and ceiling were "stairs" and the core slowed all along it
            parameters=[
                {
                    "segmenter": weights,
                    "rate_hz": 4.0,
                    "camera_height_m": config["sensors"][frame]["xyz"][2],
                    "camera_pitch_rad": config["sensors"][frame]["pitch"],
                    "camera_hfov_rad": 1.2,  # sahara_sensors.urdf.xacro's cameras
                    "ground_max_m": stairs_roi_m,
                    # lines: a stair-lines model that reads the 3D camera beside this camera too
                    "backend": stairs_backend,
                    "depth_height_m": config["sensors"][depth_frame]["xyz"][2],
                    "depth_pitch_rad": config["sensors"][depth_frame]["pitch"],
                    "depth_hfov_rad": 1.2,
                    **sim,
                }
            ],
            additional_env={"PYTHONPATH": path, "OMP_NUM_THREADS": "2"},
            remappings=[("camera/image", image), ("ground", ground), ("depth/image", depth)],
        )
        for name, image, ground, frame, depth, depth_frame in (
            (
                "mana_ground_classifier",
                "/camera/image",
                "/ground",
                "camera_link",
                "/depth/image",
                "depth_link",
            ),
            (
                "mana_ground_classifier_rear",
                "/rear/camera/image",
                "/rear/ground",
                "rear_camera_link",
                "/rear/depth/image",
                "rear_depth_link",
            ),
        )
        if weights
    ]
    reader = {"floor_noise_per_m2": 0.0, "switch_s": 4.0, **sim}  # as launch/sahara.launch.py
    readers = [
        Node(
            package="mana_perception",
            executable="depth_node",
            name="mana_depth_ground",
            output="screen",
            parameters=[
                {**sahara.depth_settings(config, "depth_link"), **reader},
                params,
                front or {},
            ],
            # its ground goes to the core through the SAHARA node (front_ground_in): the drop
            # under it on a flight going down front first (sahara.descent_drop)
            remappings=[
                ("motion", "/front/motion"),
                ("odom", "/sahara/odom"),
                ("ground", "/front/ground_raw"),
            ],
        ),
        Node(  # with Stair mode's settings of its own and the landing rule (#401)
            package="mana_sim",
            executable="sahara_depth_node",
            name="mana_depth_ground_rear",
            output="screen",
            parameters=[
                {
                    **sahara.depth_settings(config, "rear_depth_link"),
                    **sahara.rear_stair_settings(config),
                    "climb_reverse": climbs,
                    **reader,
                },
                params,
            ],
            remappings=[
                ("depth/image", "/rear/depth/image"),
                ("depth/camera_info", "/rear/depth/camera_info"),
                ("motion", "/rear/motion"),
                ("ground", "/rear/ground"),
                ("obstacle", "/rear/obstacle"),
                ("way", "/rear/way"),
                ("odom", "/sahara/odom"),
            ],
        ),
    ]
    # behind in Stair mode: the backrest's 3D camera, read as it is in that posture (0.51 m above
    # the landing, 0.2 rad down); the gate passes its obstacles on while the chair is atop a flight
    stair_rear = Node(
        package="mana_perception",
        executable="depth_node",
        name="mana_depth_stair_rear",
        output="screen",
        parameters=[
            {
                "camera_height_m": 0.51,
                "camera_pitch_rad": 0.2,
                "body_m": 0.09,  # the backrest's top, 1.34 m behind base_link in Stair mode
                "device_width_m": config["chair"]["width_m"],
                **reader,
            }
        ],
        remappings=[
            ("depth/image", "/stair_rear/depth"),
            ("depth/camera_info", "/stair_rear/camera_info"),
            ("motion", "/stair_rear/motion"),  # none: the reader's pitch is the posture's
            ("ground", "/stair_rear/ground"),
            ("obstacle", "/stair_rear/obstacle"),
            ("way", "/stair_rear/way"),
            ("odom", "/sahara/odom"),
        ],
    )
    # motion, the rear readers' reports marked behind, the lidar; and SAHARA's host
    # (sahara.SaharaHost), the last gate before the chair: it follows the SAHARA gate's command
    # (cmd_vel) and the mode the gate's flight sends (mode_map false)
    host = Node(
        package="mana_sim",
        executable="sahara_node",
        output="screen",
        parameters=[
            {
                "mounts": mounts,
                "drive": True,
                "follow_driver": True,
                "mode_map": False,
                "rear_stair_settings": True,  # the rear reader is sahara_depth_node
                "front_ground_in": "/front/ground_raw",  # the front reader's, passed on
                **sim,
            }
        ],
        remappings=[
            ("odom", "/sahara/odom"),
            ("cmd_vel", f"{pre}/sahara/gate_cmd"),
            ("sahara/cmd_vel", f"{pre}/sahara/cmd_vel"),
            ("sahara/mode", f"{pre}/sahara/mode"),
        ],
    )
    s = config["sensors"]
    gate = Node(
        package="mana_sim",
        executable="sahara_gate",
        output="screen",
        parameters=[
            params,
            {
                "front_camera_xz": [s["depth_link"]["xyz"][0], s["depth_link"]["xyz"][2]],
                "rear_camera_xz": [s["rear_depth_link"]["xyz"][0], s["rear_depth_link"]["xyz"][2]],
                "lidar_pose": [*s["lidar_link"]["xyz"], s["lidar_link"]["yaw"]],
            },
        ],
        remappings=[
            ("cmd_vel_in", "/cmd_vel_driver"),
            ("cmd_vel_out", f"{pre}/sahara/gate_cmd"),  # to the host
            ("sahara_mode", f"{pre}/sahara/mode"),
            ("sahara_status", "/sahara/status"),
            ("flight", f"{pre}/sahara/flight"),
            ("reset_flight", f"{pre}/sahara/reset_flight"),
            ("asked", asked),
            ("detector", "/mana_detector/obstacle"),
            ("motion", "/mana_gate/motion"),  # the core's motion is the SAHARA node's
            ("scan", "/scan"),
            ("stair_rear/scan", "/stair_rear/scan"),
            ("stair_rear/obstacle", "/stair_rear/obstacle"),
            ("imu", "/sahara/imu"),
            ("odom", "/sahara/odom"),
            ("joint_states", "/joint_states"),
        ],
    )
    # two ground sensors (the camera and the 3D camera) with the classifiers, as on MANA's chair
    # and the cliff sensors with extras: the core waits for each to have reported once, so that
    # the cliff and the 3D camera, up first, do not set full speed before the camera is up
    count = (2 if weights else 1) + (1 if extras else 0)
    sensors = {"ground_sensors": count, "report_log": report_log}
    core_node = Node(
        package="mana_core",
        executable="core_node",
        output="screen",
        parameters=[
            os.path.join(share, "config", "sahara_core.yaml"),
            sahara.core_mount(config),
            params,
            sensors,
        ],
        # odom: how far the chair really went, for the close approach (#398)
        remappings=[("cmd_vel", asked), ("odom", "/sahara/odom")],
    )
    return [core_node, *readers, stair_rear, host, *classifiers, gate]


def generate_launch_description():
    args = {
        "world": "stairs",
        "start": "",
        "with_mana": "true",
        "shadow": "false",
        "headless": "true",
        "traffic": "true",
        "models": "",
        "x": "",
        "y": "",
        "z": "",
        "yaw": "",
        "stairs_weights": "",
        "torch_path": "",
        "detector_weights": "",
        "glass_weights": "",
        "mounts": "",
        "report_log": "",  # a file: the core writes every ground and obstacle report to it (CSV)
        # the RGB stairs classifiers count stairs on the ground within this many metres only
        # (mana_perception.stair_roi; 0: the whole picture). 5 m kept a corridor's far end from
        # reading as stairs, but a flight going up lies above that ground (Gazebo, 9 Dec: the
        # campus stairwell's flight read "level", so MANA never took it)
        "stairs_roi_m": "5.0",
        "stairs_backend": "seg",  # lines: stairs_weights is a stair-lines model (with depth)
        "chair_cmd": "",
        "chair_mode": "",
        "extras": "true",
        "headlights": "true",
        "light": "day",
        "depth": "camera",  # mono: camera-only mode
        "depth_model": "",
        "depth_weights": "",
        "depth_device": "",
        "depth_scale": "",
        "depth_path": "",
    }
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
        + [OpaqueFunction(function=setup)]
    )
