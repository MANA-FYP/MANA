"""The slam_toolbox mapping config for the levelled 3D lidar scan (no ROS)."""

from pathlib import Path

import yaml

PKG = Path(__file__).parents[1]


def test_slam_maps_the_levelled_scan_in_the_standard_frames():
    p = yaml.safe_load((PKG / "config" / "slam.yaml").read_text())["slam_toolbox"][
        "ros__parameters"
    ]
    assert p["mode"] == "mapping"
    assert p["scan_topic"] == "/scan"  # the same topic as the 2D lidar's
    assert (p["map_frame"], p["odom_frame"], p["base_frame"]) == ("map", "odom", "base_link")
    assert p["max_laser_range"] < 12.0  # the slice's range_max
