"""Start the MANA test route in Gazebo with the test host, and the host node that follows the core.

    ros2 launch mana_sim world.launch.py              # with the Gazebo window
    ros2 launch mana_sim world.launch.py headless:=true   # no window (server only), for CI
    ros2 launch mana_sim world.launch.py stub:=true       # also the scripted perception stub
    ros2 launch mana_sim world.launch.py detector:=true   # also the object detector on the camera
    ros2 launch mana_sim world.launch.py world:=/path/to/world.sdf   # another world, for a scenario
    ros2 launch mana_sim world.launch.py world:=mana_city   # one of the package's worlds, by name
    ros2 launch mana_sim world.launch.py world:=mana_city walkers:=true  # people, with boxes
    ros2 launch mana_sim world.launch.py sensors:=false   # no cameras and lidar (no GPU, as in CI)
    ros2 launch mana_sim world.launch.py driver:=true     # steer with cmd_vel, capped by MANA
    ros2 launch mana_sim world.launch.py panel:=true      # the supervisor's panel, localhost:8090
    ros2 launch mana_sim world.launch.py odom:=wheels     # odom from the wheels and gyro (drifts)
    ros2 launch mana_sim world.launch.py imu_yaw:=-1.5708 # the spawn faces -90 deg in the map frame
    ros2 launch mana_sim world.launch.py payload_kg:=100  # a rider at the seat
    ros2 launch mana_sim world.launch.py lidar:=3d        # a 16-beam lidar, cut into a level scan
    ros2 launch mana_sim world.launch.py steer:=true      # no driver: go round as the core asks
    ros2 launch mana_sim world.launch.py chair:=sahara    # the SAHARA wheelchair (sahara_chair)

The launch file sets the model path, starts Gazebo, bridges the chair's topics to ROS 2
(config/bridge.yaml) and starts the host node, the sensors node, MANA's position and link nodes
and the depth node (the ground reports from the 3D camera, told where the camera is mounted).
With detector:=true it also starts the object detector on the RGB camera, which needs
`pip install ultralytics`. The core node is started separately, on the same clock:
ros2 run mana_core core_node --ros-args --params-file <mana_sim share>/config/core.yaml
(config/core.yaml: the simulation clock, and where the chair's front and sensors are, #96)
"""

import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from mana_sim.frames import BASE, MAP, ODOM, SENSORS, depth_mount
from mana_sim.payload import MODEL, params_yaml, with_rider
from mana_sim.walker_boxes import with_walkers
from mana_sim.world_variants import for_sahara, with_3d_lidar, without_rendering_sensors

from mana_sim import sahara


def bare_world(world: str) -> str:
    """A copy of the world with no cameras and no lidar, in a folder of this user. It is written to
    a file of its own and moved into place, so a launch at the same time never reads half of it."""
    with open(world) as f:
        text = without_rendering_sensors(f.read())
    folder = os.path.join(tempfile.gettempdir(), f"mana_sim_{os.getuid()}")
    os.makedirs(folder, mode=0o700, exist_ok=True)
    fd, part = tempfile.mkstemp(dir=folder, suffix=".sdf")
    with os.fdopen(fd, "w") as out:
        out.write(text)
    path = os.path.join(folder, "mana_route_no_rendering.sdf")
    os.replace(part, path)
    return path


def with_people(world: str) -> str:
    """A copy of the world with people walking and a box with each (mana_sim.walker_boxes), in a
    folder of this user; written as bare_world's."""
    with open(world) as f:
        text = with_walkers(f.read())
    folder = os.path.join(tempfile.gettempdir(), f"mana_sim_{os.getuid()}")
    os.makedirs(folder, mode=0o700, exist_ok=True)
    fd, part = tempfile.mkstemp(dir=folder, suffix=".sdf")
    with os.fdopen(fd, "w") as out:
        out.write(text)
    path = os.path.join(folder, "mana_walkers.sdf")
    os.replace(part, path)
    return path


def with_payload(world: str, payload_kg: float) -> str:
    """A copy of the world with a rider on the chair, and next to it the core's parameters for
    that rider (core_payload.yaml: a second --params-file for core_node). Paths as in bare_world."""
    with open(world) as f:
        text = with_rider(f.read(), MODEL.read_text(), payload_kg)
    folder = os.path.join(tempfile.gettempdir(), f"mana_sim_{os.getuid()}")
    os.makedirs(folder, mode=0o700, exist_ok=True)
    with open(os.path.join(folder, "core_payload.yaml"), "w") as out:
        out.write(params_yaml(payload_kg))
    path = os.path.join(folder, "mana_route_payload.sdf")
    with open(path, "w") as out:
        out.write(text)
    return path


def chair_with_3d_lidar(models: str) -> str:
    """A folder of this user holding the chair's model with the 3D lidar in place of the 2D one,
    to go first on the model path: the worlds still say model://mana_chair."""
    with open(os.path.join(models, "mana_chair", "model.sdf")) as f:
        text = with_3d_lidar(f.read())
    folder = os.path.join(tempfile.gettempdir(), f"mana_sim_{os.getuid()}", "lidar3d")
    model = os.path.join(folder, "mana_chair")
    os.makedirs(model, mode=0o700, exist_ok=True)
    shutil.copy(os.path.join(models, "mana_chair", "model.config"), model)
    fd, part = tempfile.mkstemp(dir=model, suffix=".sdf")
    with os.fdopen(fd, "w") as out:
        out.write(text)
    os.replace(part, os.path.join(model, "model.sdf"))
    return folder


def world_file(world: str, share: str) -> str:
    """world:= as a path, as it is; or the name of one of the package's worlds (mana_city)."""
    named = os.path.join(share, "worlds", f"{world}.sdf")
    plain = os.sep not in world and not world.endswith(".sdf") and not os.path.exists(world)
    return named if plain and os.path.isfile(named) else world


def world_name(world: str) -> str:
    """The name inside the world file, which Gazebo's services are under (/world/<name>/...). A
    world that cannot be read here (one Gazebo finds on its own path) keeps the route's name."""
    try:
        found = ET.parse(world).getroot().find("world")
    except (OSError, ET.ParseError):
        found = None
    return found.get("name", "mana_route") if found is not None else "mana_route"


def unpause(world: str) -> TimerAction:
    """The window sometimes starts paused: make sure the simulation runs."""
    service = f"/world/{world_name(world)}/control"
    cmd = ["gz", "service", "-s", service, "--reqtype", "gz.msgs.WorldControl"]
    cmd += ["--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", "pause: false"]
    return TimerAction(period=8.0, actions=[ExecuteProcess(cmd=cmd)])


def gazebo(context):
    """Gazebo, with the window or headless. sensors:=false starts it on the world with no cameras
    and no lidar (a machine with no GPU), which is made only then."""
    share = get_package_share_directory("mana_sim")
    world = LaunchConfiguration("world").perform(context) or os.path.join(
        share, "worlds", "mana_route.sdf"
    )
    world = world_file(world, share)
    people = []
    if LaunchConfiguration("walkers").perform(context) == "true":
        world = with_people(world)
        mover = [sys.executable, "-m", "mana_sim.walker_boxes", world]
        people = [ExecuteProcess(cmd=mover, output="screen")]
    payload_kg = float(LaunchConfiguration("payload_kg").perform(context))
    if payload_kg > 0:
        world = with_payload(world, payload_kg)
    if LaunchConfiguration("sensors").perform(context) == "false":
        world = bare_world(world)
    headless = LaunchConfiguration("headless").perform(context) == "true"
    server = ["-s", "--headless-rendering"] if headless else []
    env = {}
    if LaunchConfiguration("lidar").perform(context) == "3d":
        models = os.path.join(share, "models")
        env["GZ_SIM_RESOURCE_PATH"] = (
            chair_with_3d_lidar(models)
            + os.pathsep
            + models
            + os.pathsep
            + os.environ.get("GZ_SIM_RESOURCE_PATH", "")
        )
    return [
        ExecuteProcess(
            cmd=["gz", "sim", "-r", *server, world], output="screen", additional_env=env
        ),
        unpause(world),
        *people,
    ]


# what chair:=sahara has no part for yet: left at anything else, the launch stops
SIM_CHAIR_ONLY = {
    "payload_kg": "0",
    "lidar": "2d",
    "odom": "ground_truth",
    "wheel_gain": "1.0",
    "wheel_gain_from_s": "0.0",
    "tracker": "none",
    "steer": "false",
    "walkers": "false",
}


def sahara_chair(context):
    """chair:=sahara: SAHARA with MANA's sensors in the same world (world_variants.for_sahara),
    through launch/sahara.launch.py with the SAHARA node as its host, and the nodes that serve
    either chair. The core is started separately, as for the simulated chair, with the parameters
    written to core_sahara.yaml in this user's folder (config/sahara_core.yaml and where SAHARA's
    ends and sensors are)."""

    def arg(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    for name, usual in SIM_CHAIR_ONLY.items():
        if arg(name) != usual:
            raise RuntimeError(f"chair:=sahara has no {name}:={arg(name)} yet")
    share = get_package_share_directory("mana_sim")
    world = world_file(arg("world") or os.path.join(share, "worlds", "mana_route.sdf"), share)
    with open(world) as f:
        text, (x, y, z, yaw) = for_sahara(f.read())
    if arg("sensors") == "false":
        text = without_rendering_sensors(text)
    folder = os.path.join(tempfile.gettempdir(), f"mana_sim_{os.getuid()}")
    os.makedirs(folder, mode=0o700, exist_ok=True)
    fd, path = tempfile.mkstemp(dir=folder, prefix="sahara_", suffix=".sdf")
    with os.fdopen(fd, "w") as out:
        out.write(text)
    params = os.path.join(folder, "core_sahara.yaml")
    with open(params, "w") as out:
        out.write(core_params(share))
    sim = {"use_sim_time": True}

    def node(executable: str, package: str = "mana_sim", when: bool = True, **more):
        more.setdefault("parameters", [sim])
        made = Node(package=package, executable=executable, output="screen", **more)
        return [made] if when else []

    chair = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, "launch", "sahara.launch.py")),
        launch_arguments={
            "headless": arg("headless"),
            "world": path,
            "x": str(x),
            "y": str(y),
            "z": str(z),
            "yaw": str(yaw),
            "sensors": arg("sensors"),
            "core": "false",
            "asked_topic": "cmd_vel",
            "stairs_weights": arg("stairs_weights"),
            "drive": "true",
            "follow_driver": arg("driver"),
            "raw_sensors": "true",
        }.items(),
    )
    return [
        LogInfo(msg=f"chair:=sahara: start the core with --params-file {params}"),
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.join(share, "models")),
        chair,
        # SAHARA's ground truth is odom > base_footprint (its own bridge's tf), and the map is odom
        *node(
            "static_transform_publisher",
            "tf2_ros",
            arguments=["--frame-id", MAP, "--child-frame-id", ODOM],
        ),
        *node(
            "fault_node",
            parameters=[{"imu_yaw": float(arg("imu_yaw")), **sim}],
        ),
        *node("link_node", "mana_connectivity"),
        *node("driver_select", when=arg("driver") == "true"),
        *node("panel_node", when=arg("panel") == "true"),
        *node(
            "detector_node",
            "mana_perception",
            when=arg("detector") == "true",
            parameters=[{"weights": arg("weights"), **sim}],
        ),
        *node("stub_node", "mana_perception", when=arg("stub") == "true"),
    ]


def core_params(share: str) -> str:
    """core_node's parameters on SAHARA: config/sahara_core.yaml, with its ends and sensors from
    config/sahara_mounts.yaml, as one params file."""
    with open(os.path.join(share, "config", "sahara_core.yaml")) as f:
        params = yaml.safe_load(f)
    mounts = sahara.load(os.path.join(share, "config", "sahara_mounts.yaml"))
    params["mana_core"]["ros__parameters"].update(sahara.core_mount(mounts))
    return yaml.safe_dump(params)


def mana_chair_launch():
    share = get_package_share_directory("mana_sim")
    models = os.path.join(share, "models")
    depth_height_m, depth_pitch_rad = depth_mount()
    is_3d = PythonExpression(["'", LaunchConfiguration("lidar"), "' == '3d'"])
    return LaunchDescription(
        [
            DeclareLaunchArgument("headless", default_value="false", description="no window"),
            DeclareLaunchArgument(
                "sensors",
                default_value="true",
                description="false: no cameras and no lidar (a machine with no GPU)",
            ),
            DeclareLaunchArgument(
                "payload_kg",
                default_value="0",
                description="a rider's mass at the seat, in kg (0: none)",
            ),
            DeclareLaunchArgument(
                "lidar",
                default_value="2d",
                description="2d, or 3d: a 16-beam lidar, cut into the same level scan (needs "
                "pointcloud_to_laserscan)",
            ),
            DeclareLaunchArgument(
                "stub", default_value="false", description="also start the scripted perception stub"
            ),
            DeclareLaunchArgument(
                "detector", default_value="false", description="also start the object detector"
            ),
            DeclareLaunchArgument(
                "world", default_value="", description="a world file to use instead of the route"
            ),
            DeclareLaunchArgument(
                "walkers",
                default_value="false",
                description="true: people walking in the city world (world:=mana_city), each "
                "with a collision box that walks with them",
            ),
            DeclareLaunchArgument(
                "weights", default_value="yolo26n.pt", description="the object detector's weights"
            ),
            DeclareLaunchArgument(
                "stairs_weights",
                default_value="",
                description="stairs segmentation weights for the camera's ground classifier "
                "(tools/train_stair_seg.py): the chair's second ground sensor; empty: none",
            ),
            DeclareLaunchArgument(
                "odom",
                default_value="ground_truth",
                description="ground_truth, or wheels: from the wheels and the gyro (#43)",
            ),
            DeclareLaunchArgument(
                "imu_yaw",
                default_value="0.0",
                description="the spawn's heading in the map frame (rad), added to the IMU's",
            ),
            DeclareLaunchArgument(
                "wheel_gain",
                default_value="1.0",
                description="odom:=wheels: the wheels read this times the real speed (slip)",
            ),
            DeclareLaunchArgument(
                "wheel_gain_from_s",
                default_value="0.0",
                description="simulation time from which wheel_gain applies",
            ),
            DeclareLaunchArgument(
                "tracker",
                default_value="none",
                description="none, pid or mpc: a speed tracker between the request and the drives",
            ),
            DeclareLaunchArgument(
                "driver",
                default_value="false",
                description="follow cmd_vel (forward and turn) from a driver, capped by MANA",
            ),
            DeclareLaunchArgument(
                "steer",
                default_value="false",
                description="with no driver, go round what is in the way to the side the core "
                "asks (DriveRequest.steer)",
            ),
            DeclareLaunchArgument(
                "panel",
                default_value="false",
                description="the supervisor's panel on http://localhost:8090",
            ),
            SetEnvironmentVariable(
                "GZ_SIM_RESOURCE_PATH",
                models + os.pathsep + os.environ.get("GZ_SIM_RESOURCE_PATH", ""),
            ),
            OpaqueFunction(function=gazebo),
            # started again if it dies: the drive plugins keep the last command they got, so
            # without the bridge the host cannot stop the chair (#85)
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                parameters=[{"config_file": os.path.join(share, "config", "bridge.yaml")}],
                output="screen",
                respawn=True,
                respawn_delay=0.5,
            ),
            # lidar:=3d: the cloud is cut into scan_raw, in a frame without the chair's roll and
            # pitch, so the scan stays level on ramps and stairs (config/level_scan.yaml)
            Node(
                package="mana_sim",
                executable="level_frame_node",
                output="screen",
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(is_3d),
            ),
            Node(
                package="pointcloud_to_laserscan",
                executable="pointcloud_to_laserscan_node",
                output="screen",
                parameters=[os.path.join(share, "config", "level_scan.yaml")],
                remappings=[("cloud_in", "points"), ("scan", "scan_raw")],
                condition=IfCondition(is_3d),
            ),
            # with a driver: who drives (supervisor or autopilot) is chosen here, then capped by
            # MANA in the host. The supervisor's keyboard runs in its own terminal.
            Node(
                package="mana_sim",
                executable="driver_select",
                output="screen",
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(LaunchConfiguration("driver")),
            ),
            # on the simulation clock: the 2.5 s slide switch and the watchdog count its seconds
            Node(
                package="mana_sim",
                executable="host_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": True,
                        "tracker": LaunchConfiguration("tracker"),
                        "follow_driver": ParameterValue(
                            LaunchConfiguration("driver"), value_type=bool
                        ),
                        "steer": ParameterValue(LaunchConfiguration("steer"), value_type=bool),
                    }
                ],
            ),
            # the sensor faults sit between the bridge and the others (see docs/faults.md)
            Node(
                package="mana_sim",
                executable="fault_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": True,
                        "imu_yaw": ParameterValue(LaunchConfiguration("imu_yaw"), value_type=float),
                    }
                ],
            ),
            Node(
                package="mana_sim",
                executable="sensors_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": True,
                        "odom_from": LaunchConfiguration("odom"),
                        "wheel_gain": ParameterValue(
                            LaunchConfiguration("wheel_gain"), value_type=float
                        ),
                        "wheel_gain_from_s": ParameterValue(
                            LaunchConfiguration("wheel_gain_from_s"), value_type=float
                        ),
                    }
                ],
            ),
            # MANA's own position source (GPS, then the lidar map) and alert link. The simulated GPS
            # gives no covariance, so its error is the 1.5 m of a good fix
            Node(
                package="mana_position",
                executable="position_node",
                output="screen",
                parameters=[{"use_sim_time": True, "unknown_error_m": 1.5}],
            ),
            Node(
                package="mana_connectivity",
                executable="link_node",
                output="screen",
                parameters=[{"use_sim_time": True}],
            ),
            # ground reports from the simulated 3D camera (depth/image, depth/camera_info), told
            # where the camera is: the reading compares the nearest ground with the mounting height
            Node(
                package="mana_perception",
                executable="depth_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": True,
                        "camera_height_m": depth_height_m,
                        "camera_pitch_rad": depth_pitch_rad,
                        # the tracks reach this far ahead of the camera (config/core.yaml:
                        # front_tracks_m less depth_camera_m): nearer, it sees the chair itself
                        "body_m": 0.75,
                        # the chair is 0.8 m wide (its footprint, config/nav2.yaml), not the
                        # node's default of a manual wheelchair's 0.7 m
                        "device_width_m": 0.8,
                        # Gazebo's depth camera has no noise (its floor strays less than 1 mm
                        # from flat): no sensor noise floor for the low things on the floor. The
                        # noise measured in each frame still raises the threshold if there is any
                        "floor_noise_per_m2": 0.0,
                        # the low things on the floor for Nav2's costmaps (config/nav2.yaml
                        # floor_layer), published only while Nav2 (autopilot.launch.py) listens
                        "cloud_frame": BASE,
                        "cloud_x_m": SENSORS["depth_link"][0],
                        "cloud_z_m": SENSORS["depth_link"][2],
                    }
                ],
            ),
            # the supervisor's panel: MANA's decision live, and the fault and command switches
            Node(
                package="mana_sim",
                executable="panel_node",
                output="screen",
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(LaunchConfiguration("panel")),
            ),
            # stairs from the simulated RGB camera: the camera's half of the two-sensor rule for
            # stairs, with the same segmentation models as the phone demo
            Node(
                package="mana_perception",
                executable="classifier_node",
                output="screen",
                parameters=[
                    {"use_sim_time": True, "segmenter": LaunchConfiguration("stairs_weights")}
                ],
                condition=IfCondition(
                    PythonExpression(["'", LaunchConfiguration("stairs_weights"), "' != ''"])
                ),
            ),
            # obstacles from the simulated RGB camera (camera/image, camera/camera_info)
            Node(
                package="mana_perception",
                executable="detector_node",
                output="screen",
                parameters=[{"use_sim_time": True, "weights": LaunchConfiguration("weights")}],
                condition=IfCondition(LaunchConfiguration("detector")),
            ),
            Node(
                package="mana_perception",
                executable="stub_node",
                output="screen",
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(LaunchConfiguration("stub")),
            ),
        ]
    )


def generate_launch_description():
    """chair:=sim, the default: the launch as it was (mana_chair_launch). chair:=sahara:
    sahara_chair. Both take the same arguments."""
    actions = mana_chair_launch().entities
    arguments = [a for a in actions if isinstance(a, DeclareLaunchArgument)]
    sim_chair = [a for a in actions if not isinstance(a, DeclareLaunchArgument)]

    def start(context):
        chair = LaunchConfiguration("chair").perform(context)
        if chair == "sim":
            return sim_chair
        if chair == "sahara":
            return sahara_chair(context)
        raise RuntimeError(f"chair is sim or sahara, not {chair!r}")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "chair",
                default_value="sim",
                description="sim: the simulated chair mana_chair; sahara: the SAHARA wheelchair",
            ),
            *arguments,
            OpaqueFunction(function=start),
        ]
    )
