"""Make a map of the campus with slam_toolbox, from the level scan of the 3D lidar.

    ros2 launch mana_sim world.launch.py lidar:=3d odom:=wheels driver:=true world:=campus.sdf
    ros2 launch mana_position slam.launch.py use_sim_time:=true

slam_toolbox is a lifecycle node on Jazzy: this configures and activates it. Save the map with
    ros2 service call /slam_toolbox/serialize_map slam_toolbox/srv/SerializePoseGraph \
        "{filename: '/path/campus'}"
which makes campus.posegraph and campus.data, the files its localisation mode (D1) loads.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.events import matches_action
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition


def generate_launch_description():
    config = str(Path(get_package_share_directory("mana_position")) / "config" / "slam.yaml")
    slam = LifecycleNode(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        namespace="",
        parameters=[config, {"use_sim_time": LaunchConfiguration("use_sim_time")}],
        output="screen",
    )
    configure = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=matches_action(slam),
            transition_id=Transition.TRANSITION_CONFIGURE,
        )
    )
    activate = RegisterEventHandler(
        OnStateTransition(
            target_lifecycle_node=slam,
            start_state="configuring",
            goal_state="inactive",
            entities=[
                EmitEvent(
                    event=ChangeState(
                        lifecycle_node_matcher=matches_action(slam),
                        transition_id=Transition.TRANSITION_ACTIVATE,
                    )
                )
            ],
        )
    )
    return LaunchDescription(
        [DeclareLaunchArgument("use_sim_time", default_value="false"), slam, activate, configure]
    )
