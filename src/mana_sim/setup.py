import os
from glob import glob

from setuptools import setup

package_name = "mana_sim"


def tree(source: str, target: str):
    """Every file under source, installed under share/<package>/<target>, folders kept."""
    out = {}
    for root, _, files in os.walk(source):
        if files:
            dest = os.path.normpath(
                os.path.join("share", package_name, target, os.path.relpath(root, source))
            )
            out[dest] = [os.path.join(root, f) for f in files]
    return list(out.items())


setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/worlds", glob("worlds/*.sdf")),
        ("share/" + package_name + "/urdf", glob("urdf/*.xacro")),
        (
            "share/" + package_name + "/config",
            glob("config/*.yaml") + glob("config/*.rviz") + glob("config/*.xml"),
        ),
        ("share/" + package_name + "/config/campus5", glob("config/campus5/*")),
        ("share/" + package_name + "/web", glob("web/*.html") + glob("web/*.[jc]s*")),
        *tree("models", "models"),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},  # tells colcon to run the tests with pytest
    zip_safe=True,
    maintainer="Komail Raza",
    maintainer_email="komail0@users.noreply.github.com",
    description="MANA simulation (SIM): the Gazebo test route and the wheel-and-track test host.",
    license="AGPL-3.0-only",
    entry_points={
        "console_scripts": [
            "host_node = mana_sim.host_node:main",
            "chair_control_adapter = mana_sim.chair_control_adapter:main",
            "sensors_node = mana_sim.sensors_node:main",
            "fault_node = mana_sim.fault_node:main",
            "fault_script = mana_sim.fault_script:main",
            "scenario_runner = mana_sim.scenario_runner:main",
            "steer_runner = mana_sim.steer_runner:main",
            "driver_select = mana_sim.driver_select_node:main",
            "keyboard = mana_sim.keyboard_node:main",
            "panel_node = mana_sim.panel_node:main",
            "loop_driver = mana_sim.loop_driver_node:main",
            "zone_node = mana_sim.zone_node:main",
            "odom_check = mana_sim.odom_check:main",
            "scan_cloud = mana_sim.scan_cloud:main",
            "health_sim = mana_sim.health_sim:main",
            "truth_probe = mana_sim.truth_probe:main",
            "hil_bridge = mana_sim.hil_bridge:main",
            "level_frame_node = mana_sim.level_frame_node:main",
            "go_to_node = mana_sim.go_to_node:main",
            "go_to = mana_sim.go_to_cli:main",
            "robot_gate = mana_sim.robot_gate_node:main",
            "sahara_gate = mana_sim.sahara_gate_node:main",
            "sahara_node = mana_sim.sahara_node:main",
            "sahara_depth_node = mana_sim.sahara_depth_node:main",
            "sahara_runner = mana_sim.sahara_runner:main",
            "game_node = mana_sim.game_node:main",
        ]
    },
)
