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


def _turn_centres(launch: str) -> list[str]:
    """The values given turn_centre_x in a launch file's dict literals."""
    import ast

    tree = ast.parse((Path(__file__).parents[1] / "launch" / launch).read_text())
    return [
        v.value
        for d in ast.walk(tree)
        if isinstance(d, ast.Dict)
        for k, v in zip(d.keys, d.values, strict=True)
        if isinstance(k, ast.Constant)
        and k.value == "turn_centre_x"
        and isinstance(v, ast.Constant)
    ]


def test_sahara_s_amcl_base_frame_is_its_turn_centre_on_every_path():
    """SAHARA turns on the spot 0.22 m ahead of base_footprint (Gazebo, 9 Dec). multifloor.launch.py
    is started on its own by the lab's game and b14n scripts, and from game.launch.py: both give
    AMCL that point. Every caller of multifloor.launch.py is a SAHARA one."""
    assert _turn_centres("multifloor.launch.py") == ["0.22"]  # the default
    assert _turn_centres("game.launch.py") == ["0.22"]
