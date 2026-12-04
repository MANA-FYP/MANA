from glob import glob
from setuptools import setup

package_name = "sahara_bringup"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/worlds", glob("worlds/*.sdf")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},  # tells colcon to run the tests with pytest
    zip_safe=True,
    maintainer="SAHARA team",
    maintainer_email="sahara@example.com",
    description="Gazebo simulation, ros2_control setup and mode controller for the SAHARA wheelchair",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "sahara_controller = sahara_bringup.sahara_controller:main",
            "joystick_gui = sahara_bringup.joystick_gui:main",
            "stair_demo = sahara_bringup.stair_demo:main",
        ],
    },
)
