"""go_to in a building of several floors: Nav2 on the level's map, through MANA, and go_to_node.

Start the world, the chair and MANA first (the SAHARA chair: sahara_campus.launch.py), then:

    ros2 launch mana_sim multifloor.launch.py level:=0 x:=20.5 y:=10.0 yaw:=1.571
    ros2 run mana_sim go_to room 305        # or http://localhost:8095

It starts a map server on the start level's map and AMCL (go_to_node gives both the next level
on arrival there), Nav2's planner, controller and navigator (config/nav2_multifloor.yaml), the
bridge for the lift's two Gazebo topics, and go_to_node. Nav2's controller publishes on cmd_topic
(default /cmd_vel_driver, the input of MANA's gate), and so does go_to_node for its own short
moves: nothing started here publishes the chair's own command.

Arguments: graph_dir (destinations.yaml, floor_graph.yaml and the level maps; default campus5's),
level, x, y, yaw (where the chair starts; x and y not given: where its odometry says), cmd_topic,
params, use (lift,stairs), auto_yes (answers the question before stairs down by itself: test
runs only), web_port (0: no page), lift (false: the lift's topics are bridged elsewhere), wait_s
(how long go_to waits out a stop of MANA's before it takes another way; default 90).
"""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def lattice_file():
    """The lattice planner's primitives (0.5 m turning radius, diff drive), from its package."""
    share = get_package_share_directory("nav2_smac_planner")
    return os.path.join(
        share, "sample_primitives", "5cm_resolution", "0.5m_turning_radius", "diff", "output.json"
    )


def lift_topics(graph_dir: str) -> list[str]:
    """ros_gz_bridge arguments for each lift's command and state (std_msgs/Int32)."""
    with open(os.path.join(graph_dir, "floor_graph.yaml")) as f:
        connectors = yaml.safe_load(f).get("connectors", {})
    out = []
    for c in connectors.values():
        if c["kind"] == "lift":
            out += [
                f"{c['cmd']}@std_msgs/msg/Int32]gz.msgs.Int32",
                f"{c['state']}@std_msgs/msg/Int32[gz.msgs.Int32",
            ]
    return out


def level_map(graph_dir: str, level: int) -> str:
    with open(os.path.join(graph_dir, "destinations.yaml")) as f:
        levels = yaml.safe_load(f)["levels"]
    return os.path.join(graph_dir, levels[level]["map"])


def setup(context):
    a = {
        k: LaunchConfiguration(k).perform(context)
        for k in ("graph_dir", "level", "x", "y", "yaw", "cmd_topic", "params", "use")
        + ("auto_yes", "web_port", "lift", "wait_s", "turn_centre_x")
    }
    config = os.path.join(get_package_share_directory("mana_sim"), "config")
    graph_dir = a["graph_dir"] or os.path.join(config, "campus5")
    params = a["params"] or os.path.join(config, "nav2_multifloor.yaml")
    tree = {"default_nav_to_pose_bt_xml": os.path.join(config, "navigate_no_recovery.xml")}
    to_mana = [("cmd_vel", a["cmd_topic"])]
    sim = {"use_sim_time": True}
    start = {"x": float(a["x"]), "y": float(a["y"])} if a["x"] and a["y"] else {}
    # AMCL's motion model takes its base frame for the point the robot turns about: on the spot a
    # chair turns about its drive axle, not base_footprint. Given base_footprint, every 0.1 rad
    # of a turn on the spot was a 2 cm move sideways to AMCL, read as a bearing 90 degrees off and
    # rotation noise of sqrt(alpha1) x 1.57 rad: its heading fell 0.36 rad behind one turn
    # (alpha 0.01) or its particles spread 2 m (0.15) (Gazebo, 9 Dec). turn_centre_x: that point
    # ahead of base_footprint (0: base_footprint itself). base_footprint is not at the turn centre
    # (REP 105 has the base frame there for a differential drive): this works round it for AMCL
    # only; the URDF's mounts all hang from base_footprint
    centre = float(a["turn_centre_x"])
    amcl = [params, {"base_frame_id": "turn_centre"}] if centre else [params]
    nodes = [
        Node(
            package="nav2_map_server",
            executable="map_server",
            output="screen",
            parameters=[params, {"yaml_filename": level_map(graph_dir, int(a["level"]))}],
        ),
        Node(package="nav2_amcl", executable="amcl", output="screen", parameters=amcl),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_localisation",
            output="screen",
            parameters=[params],
        ),
        Node(
            package="nav2_controller",
            executable="controller_server",
            output="screen",
            parameters=[params],
            remappings=to_mana,
        ),
        Node(
            package="nav2_planner",
            executable="planner_server",
            name="planner_server",
            output="screen",
            parameters=[params, {"GridBased": {"lattice_filepath": lattice_file()}}],
        ),
        Node(
            package="nav2_behaviors",
            executable="behavior_server",
            name="behavior_server",
            output="screen",
            parameters=[params],
            remappings=to_mana,
        ),
        Node(
            package="nav2_bt_navigator",
            executable="bt_navigator",
            name="bt_navigator",
            output="screen",
            parameters=[params, tree],
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_navigation",
            output="screen",
            parameters=[params],
        ),
        Node(
            package="mana_sim",
            executable="go_to_node",
            output="screen",
            parameters=[
                sim,
                start,
                {
                    "graph_dir": graph_dir,
                    "level": int(a["level"]),
                    "yaw": float(a["yaw"]),
                    "cmd_topic": a["cmd_topic"],
                    "use": a["use"],
                    "auto_yes": ParameterValue(a["auto_yes"].lower() == "true", value_type=bool),
                    "web_port": int(a["web_port"]),
                    "wait_s": float(a["wait_s"]),
                    "amcl_base_x_m": centre,
                    # go_to's own turns on the spot are about the same point (Profile.pivot_m;
                    # it had 0.19 of its own while AMCL had 0.22)
                    "pivot_m": centre,
                },
            ],
        ),
    ]
    if centre:
        nodes.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="turn_centre_tf",
                arguments=["--x", str(centre), "--frame-id", "base_footprint"]
                + ["--child-frame-id", "turn_centre"],
                parameters=[sim],
            )
        )
    if a["lift"].lower() == "true" and lift_topics(graph_dir):
        nodes.append(
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                name="lift_bridge",
                output="screen",
                arguments=lift_topics(graph_dir),
                parameters=[sim],
            )
        )
    return nodes


def generate_launch_description():
    args = {
        "graph_dir": "",
        "level": "0",
        "x": "",
        "y": "",
        "yaw": "0.0",
        "cmd_topic": "/cmd_vel_driver",
        "params": "",
        "use": "lift,stairs",
        "auto_yes": "false",
        "web_port": "8095",
        "lift": "true",
        "wait_s": "90.0",
        # SAHARA's (config/nav2_multifloor.yaml is its Nav2 config): 0.22 m ahead of base_footprint,
        # its drive axle (median of 39 turns on the spot in the odometry, Gazebo, 9 Dec). The game's
        # lab scripts start this launch on its own, so the default is the chair's; 0 for a robot
        # whose base_footprint is its turn centre
        "turn_centre_x": "0.22",
    }
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
        + [OpaqueFunction(function=setup)]
    )
