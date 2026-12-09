"""The browser game: the SAHARA chair under MANA in the campus5 world, played from a web page.

    ros2 launch mana_sim game.launch.py models:=<campus5 models> key_file:=<file with the key>

It starts three things:

- launch/sahara_campus.launch.py: Gazebo (server, rendering headless: on the GPU where EGL finds
  one) with the campus5 world and its cars, the SAHARA chair with its front and rear cameras and
  3D cameras, lidar and all-round view, its controllers, and MANA as on that chair: the readers,
  the RGB stairs classifiers (stairs_weights), the object detector and its glass model
  (detector_weights, glass_weights), the core with the rear sensors and the backward climb, the
  SAHARA node as the chair's host and the SAHARA gate with its flight phases. Here the chair's
  controller follows /game/chair_cmd and /game/chair_mode, which game_node writes: MANA's
  (/sahara/cmd_vel, /sahara/mode) with MANA on, the driver's command with it off;
- launch/multifloor.launch.py, after nav_delay_s: Nav2 on the level's map with AMCL, and go_to,
  which takes the chair to a place on any floor by the lift or the stairs. Its commands (Nav2's
  and its own short moves) go to /game/auto_cmd, which game_node passes on as the driver's
  (/cmd_vel_driver, the SAHARA gate's input) while the autopilot drives: through MANA like a
  player's keys;
- game_node, which serves the page on host:port (game.py has the rules).

ROS stays on this machine (ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST) and Gazebo in a partition of
its own (GZ_PARTITION, as sahara_bringup's sim.launch.py), so that the page cannot drive another
robot on the network or mix with another simulation. Do not run it near a real robot all the same.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from mana_sim import game as g

SIM = {"use_sim_time": True}
DEPTH_ARGS = ("depth", "depth_model", "depth_weights", "depth_device", "depth_scale", "depth_path")
CHAIR_CMD, CHAIR_MODE, AUTO_CMD = "/game/chair_cmd", "/game/chair_mode", "/game/auto_cmd"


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
    launch = os.path.join(share, "launch")
    level, x, y, z, yaw = g.STARTS[a["start"]]
    sahara = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(launch, "sahara_campus.launch.py")),
        launch_arguments={
            "world": "campus5",
            "models": a["models"],
            "x": str(x),
            "y": str(y),
            "z": str(z + 0.05),
            "yaw": str(yaw),
            "with_mana": "true",
            "traffic": a["traffic"],
            "stairs_weights": a["stairs_weights"],
            "rear_stairs_weights": a["rear_stairs_weights"],
            "torch_path": a["torch_path"],
            "detector_weights": a["detector_weights"],
            "glass_weights": a["glass_weights"],
            "report_log": a["report_log"],
            "chair_cmd": CHAIR_CMD,
            "chair_mode": CHAIR_MODE,
            "extras": a["extras"],
            "headlights": a["headlights"],
            "light": a["light"],
            "stairs_roi_m": a["stairs_roi_m"],
            **{k: a[k] for k in DEPTH_ARGS},
        }.items(),
    )
    nav = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(launch, "multifloor.launch.py")),
        launch_arguments={
            "level": str(level),
            "x": str(x),
            "y": str(y),
            "yaw": str(yaw),
            "cmd_topic": AUTO_CMD,
            "web_port": "0",
            "wait_s": a["wait_s"],
            # SAHARA turns on the spot about a point 0.22 m ahead of base_footprint (its drive
            # axle: median of 39 turns in the odometry, Gazebo, 9 Dec): AMCL's base frame
            "turn_centre_x": "0.22",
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
        remappings=[
            ("gate_out", "/sahara/cmd_vel"),  # the SAHARA host's command: MANA's, to the chair
            ("mana_mode", "/sahara/mode"),  # the SAHARA gate's mode for the chair
            ("flight", "/sahara/flight"),
            ("reset_flight", "/sahara/reset_flight"),  # a new start: the gate drives again
            ("chair_cmd", CHAIR_CMD),
            ("chair_mode", CHAIR_MODE),
            ("auto_cmd", AUTO_CMD),
        ],
    )
    out = isolation() + [sahara, game]
    if a["nav"] == "true":
        out.append(TimerAction(period=float(a["nav_delay_s"]), actions=[nav]))
    return out


ARGS = {
    "models": ("", "the campus5 models (GZ_SIM_RESOURCE_PATH; none: plain boxes)"),
    "start": ("plaza", f"where the chair starts: {', '.join(g.STARTS)}"),
    "port": ("8450", "the page's port"),
    "host": ("127.0.0.1", "the address the page listens on"),
    "key_file": ("", "a file holding the access key (no key: every request is refused)"),
    "traffic": ("true", "the cars and the cyclist"),
    "stairs_weights": ("", "stairs segmentation weights for the RGB cameras (needs torch)"),
    "rear_stairs_weights": ("", "the rear camera's own stairs weights (none: stairs_weights)"),
    "torch_path": ("", "a folder of Python packages with torch, for the classifiers"),
    "detector_weights": ("", "YOLO weights for the object detector (none: no detector)"),
    "glass_weights": ("", "the detector's glass model (a closed glass door)"),
    "report_log": ("", "a CSV file: the core writes every ground and obstacle report to it"),
    "extras": ("true", "the cliff sensors and ultrasonic ring at each end (proximity_node)"),
    "headlights": ("true", "the chair's lamps"),
    "light": ("day", "day, dusk or night: the campus's sun, sky and lamps"),
    "depth": (
        "camera",
        "camera: the front 3D camera; mono: camera-only mode (g3, mono_depth_node)",
    ),
    "depth_model": ("", "camera-only mode: mono_depth_node's model"),
    "depth_weights": ("", "camera-only mode: the model's weights folder"),
    "depth_device": ("", "camera-only mode: cpu or cuda"),
    "depth_scale": ("", "camera-only mode: how its depth is scaled"),
    "depth_path": ("", "camera-only mode: folders of Python packages for the model"),
    "stairs_roi_m": (
        "0",
        "the stairs classifiers' ground reach (0: the whole picture, so that "
        "a flight going up counts; 5 keeps a corridor's far end out)",
    ),
    "nav": ("true", "Nav2 and go_to: the autopilot"),
    "nav_delay_s": ("30.0", "start Nav2 this long after the simulation (a loaded machine)"),
    "wait_s": ("25.0", "the autopilot waits out a stop of MANA's this long, then another way"),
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
