"""Nav2's settings for go_to (config/nav2_multifloor.yaml) against what MANA does. No ROS."""

import math
from pathlib import Path

import pytest
import yaml

CONFIG = yaml.safe_load((Path(__file__).parents[1] / "config" / "nav2_multifloor.yaml").read_text())
HALF_WIDTH_M = 0.371  # the SAHARA chair
MANA_SIDE_M = 0.25  # MANA slows for a thing this near the chair's side (passage_m, pass_margin_m)


@pytest.mark.parametrize("costmap", ["local_costmap", "global_costmap"])
def test_nav2_keeps_as_clear_of_things_as_mana_slows_for(costmap):
    """Nav2 planned 0.3 m past the reception counter's corner and MANA slowed the chair there
    (Gazebo, 5 Dec). Where MANA would slow, a cell costs Nav2 at least half the lethal cost;
    the middle of a 3 m corridor costs nothing."""
    params = CONFIG[costmap][costmap]["ros__parameters"]
    layer = params["inflation_layer"]
    inscribed = min(abs(y) for _x, y in yaml.safe_load(params["footprint"]))

    def cost(distance_m):  # nav2_costmap_2d's inflation, 252 at the inscribed radius
        if distance_m > layer["inflation_radius"]:
            return 0.0
        return 252.0 * math.exp(-layer["cost_scaling_factor"] * (distance_m - inscribed))

    assert cost(HALF_WIDTH_M + MANA_SIDE_M + 0.05) >= 126.0
    assert cost(1.5) == 0.0


def test_amcl_keeps_some_doubt_about_the_odometry():
    """Gazebo, 9 Dec: with alpha1-4 at 0.01 a quick turn on the spot left AMCL's heading 0.36 rad
    behind the odometry and further turns 1.3 rad, with no particle spread to come back by."""
    params = CONFIG["amcl"]["ros__parameters"]
    assert all(params[f"alpha{i}"] >= 0.1 for i in range(1, 5))
