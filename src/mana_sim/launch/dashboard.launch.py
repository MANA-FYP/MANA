"""One command: Gazebo, core_node and the demo dashboard on the simulation, with the team's
fine-tuned models (#381).

    source install/setup.bash
    ros2 launch mana_sim dashboard.launch.py                    # then open the address it prints
    ros2 launch mana_sim dashboard.launch.py world:=mana_city walkers:=true headless:=false

It changes nothing that runs today: world.launch.py is included as it is, core_node is started on
the chair's parameters (config/core.yaml), and `python3 -m demo.server --source sim` runs from the
repo with the model files found under models:= (default ~/mana_models):

    yoloe-26n-mana.pt            the open-vocabulary detector told MANA's 52 classes (--weights)
    yolo26n_best.pt              YOLO26 fine-tuned on SANPO, run beside it (--also-weights)
    kws8-gpu100/model.pt         the trained command words (--kws)

plus the camera depth model (depth:=true, cached by Hugging Face after its first download), door
signs (door_signs:=true, needs rapidocr), and sirens and horns from an EfficientAT checkout
(sounds:=, default ~/EfficientAT). A model file that is not there is said plainly and left out:
the server starts without that model and says so itself. The frame rate (frame_ms:=) is set for a
CPU-only laptop; the measured numbers behind the default are in demo/README.md.
"""

import os
from pathlib import Path

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# the server's model arguments: the launch argument, and the server flag its file goes to
MODEL_FLAGS = (
    ("weights", "--weights"),
    ("also_weights", "--also-weights"),
    ("kws", "--kws"),
    ("vosk", "--vosk-model"),
    ("sounds", "--sounds"),
)
ARGUMENTS = (
    "python", "models", "weights", "also_weights", "kws", "vosk", "sounds",
    "depth", "depth_size", "door_signs", "imgsz", "frame_ms", "sim_mic", "port", "threads",
)  # fmt: skip


def repo_root() -> Path | None:
    """The MANA repo this workspace is built from: the first parent (of this file, or of the
    installed share) that holds demo/server.py."""
    bases = [Path(__file__).resolve()]
    try:
        bases.append(Path(get_package_share_directory("mana_sim")).resolve())
    except PackageNotFoundError:  # not built yet: this file's own repo still answers
        pass
    for base in bases:
        for parent in base.parents:
            if (parent / "demo" / "server.py").exists():
                return parent
    return None


def server_command(root: Path, models: Path, values: dict) -> tuple[list[str], list[str]]:
    """The demo server's command from the launch arguments, and which model files were not found
    (each as "flag value"), so the launch can say plainly what it runs without."""
    # python:= because ros2 launch itself runs on the system python, while the server's model
    # packages (ultralytics, torch, vosk) often live in a virtualenv
    python = str(Path(values["python"]).expanduser())
    cmd = [
        python, "-m", "demo.server", "--source", "sim",
        "--imgsz", values["imgsz"], "--frame-ms", values["frame_ms"],
        "--port", values["port"], "--sim-mic", values["sim_mic"],
    ]  # fmt: skip
    missing = []
    for name, flag in MODEL_FLAGS:
        given = values[name]
        if not given:  # emptied: that model is off
            continue
        p = Path(given).expanduser()
        where = [p] if p.is_absolute() else [models / p, root / p]
        found = next((c for c in where if c.exists()), None)
        if found is None:
            missing.append(f"{flag} {given}")
        else:
            cmd += [flag, str(found)]
    if values["depth"] == "true":
        cmd += ["--depth", "--depth-size", values["depth_size"]]
    if values["door_signs"] == "true":
        cmd.append("--door-signs")
    return cmd, missing


def start_server(context):
    values = {name: LaunchConfiguration(name).perform(context) for name in ARGUMENTS}
    root = repo_root()
    if root is None:
        raise RuntimeError("demo/server.py not found above this workspace: build in the MANA repo")
    cmd, missing = server_command(root, Path(values["models"]).expanduser(), values)
    # on a CPU-only laptop every model otherwise starts one thread per hardware thread, and the
    # models, Gazebo and the nodes together starve the server's own loop (demo/README.md)
    threads = values["threads"]
    env = {"OMP_NUM_THREADS": threads} if threads not in ("", "0") else None
    return [
        *(LogInfo(msg=f"dashboard: running without {m}: the file is not there") for m in missing),
        ExecuteProcess(cmd=cmd, cwd=str(root), output="screen", additional_env=env),
    ]


def generate_launch_description():
    share = get_package_share_directory("mana_sim")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "world", default_value="", description="a world file or name; empty: the route"
            ),
            DeclareLaunchArgument(
                "headless", default_value="true", description="false: also the Gazebo window"
            ),
            DeclareLaunchArgument(
                "walkers",
                default_value="false",
                description="true: people walking in the city world (world:=mana_city)",
            ),  # fmt: skip
            DeclareLaunchArgument(
                "python",
                default_value="python3",
                description="the python the server runs on: a virtualenv's with the model "
                "packages (ultralytics, torch, vosk), as ros2 launch itself runs on the system's",
            ),  # fmt: skip
            DeclareLaunchArgument(
                "models",
                default_value="~/mana_models",
                description="the folder the model files below are looked for in",
            ),  # fmt: skip
            DeclareLaunchArgument(
                "weights",
                default_value="yoloe-26n-mana.pt",
                description="the detector: YOLOE-26 told MANA's classes (demo/build_detector.py)",
            ),  # fmt: skip
            DeclareLaunchArgument(
                "also_weights",
                default_value="yolo26n_best.pt",
                description="a second detector beside it: YOLO26 fine-tuned on SANPO (release "
                "models-yolo26-sanpo-gpu640; yolo26s_best.pt finds more and costs three times "
                "the time on a CPU); empty: none",
            ),  # fmt: skip
            DeclareLaunchArgument(
                "kws",
                default_value="kws8-gpu100/model.pt",
                description="the trained command words (release models-kws8-gpu100); empty: none",
            ),  # fmt: skip
            DeclareLaunchArgument(
                "vosk",
                default_value="",
                description="a Vosk model folder for the spoken phrases; with kws:= too, the "
                "command words use kws",
            ),  # fmt: skip
            DeclareLaunchArgument(
                "sounds",
                default_value="~/EfficientAT",
                description="an EfficientAT checkout, for sirens and horns; empty: none",
            ),  # fmt: skip
            DeclareLaunchArgument(
                "depth", default_value="true", description="depth from the camera image (--depth)"
            ),
            DeclareLaunchArgument(
                "depth_size",
                default_value="224",
                description="the depth model's input size: the server's own default is 266, "
                "224 costs about 30 percent less on a CPU-only laptop",
            ),
            DeclareLaunchArgument(
                "door_signs",
                default_value="true",
                description="read PUSH or PULL on a door seen (--door-signs)",
            ),  # fmt: skip
            DeclareLaunchArgument(
                "imgsz", default_value="480", description="the detectors' input size"
            ),
            DeclareLaunchArgument(
                "frame_ms",
                default_value="250",
                description="how often the simulation sends a camera frame, for a CPU-only laptop",
            ),  # fmt: skip
            DeclareLaunchArgument(
                "sim_mic",
                default_value="laptop",
                description="the microphone for command words and sirens: laptop, off, or a WAV",
            ),  # fmt: skip
            DeclareLaunchArgument("port", default_value="8000", description="the server's port"),
            DeclareLaunchArgument(
                "threads",
                default_value="3",
                description="OMP_NUM_THREADS for the server's models, so they leave Gazebo and "
                "the nodes their share of a small CPU; 0: leave it alone",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(share, "launch", "world.launch.py")),
                launch_arguments={
                    "world": LaunchConfiguration("world"),
                    "headless": LaunchConfiguration("headless"),
                    "walkers": LaunchConfiguration("walkers"),
                }.items(),
            ),
            Node(
                package="mana_core",
                executable="core_node",
                output="screen",
                parameters=[os.path.join(share, "config", "core.yaml")],
            ),
            OpaqueFunction(function=start_server),
        ]
    )
