"""world.launch.py chair:=sahara, and the default chair left as it was (issue #375)."""

import importlib.util
from pathlib import Path

import pytest
import yaml

pytest.importorskip("launch_ros")
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch_ros.actions import Node

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def world(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "world_launch", ROOT / "launch" / "world.launch.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "get_package_share_directory", lambda name: str(ROOT))
    monkeypatch.setattr(mod.tempfile, "gettempdir", lambda: str(tmp_path))
    return mod


def start(world, **given):
    """What the launch starts with these arguments."""
    actions = world.generate_launch_description().entities
    context = LaunchContext()
    for a in actions:
        if isinstance(a, DeclareLaunchArgument):
            if a.name in given:
                context.launch_configurations[a.name] = given[a.name]
            a.execute(context)
    (choose,) = [a for a in actions if isinstance(a, OpaqueFunction)]
    return choose.execute(context)


def test_the_default_chair_is_the_simulated_one_and_starts_what_it_did(world):
    before = world.mana_chair_launch().entities
    arguments = [a.name for a in before if isinstance(a, DeclareLaunchArgument)]
    now = world.generate_launch_description().entities
    assert [a.name for a in now if isinstance(a, DeclareLaunchArgument)] == ["chair", *arguments]
    assert [type(a) for a in start(world)] == [
        type(a) for a in before if not isinstance(a, DeclareLaunchArgument)
    ]


def test_chair_sahara_starts_sahara_with_mana_as_its_host(world, tmp_path):
    started = start(world, chair="sahara", headless="true")
    (include,) = [a for a in started if isinstance(a, IncludeLaunchDescription)]
    given = dict(include.launch_arguments)
    assert given["drive"] == "true" and given["follow_driver"] == "false"
    assert given["raw_sensors"] == "true" and given["core"] == "false"
    assert (given["x"], given["yaw"]) == ("1.0", "3.1416")  # at the route's start, its back to it
    assert "mana_chair" not in Path(given["world"]).read_text().split("</model>")[-1]
    assert not [a for a in started if isinstance(a, Node) and "host_node" in repr(vars(a))]
    (params,) = tmp_path.glob("mana_sim_*/core_sahara.yaml")
    core = yaml.safe_load(params.read_text())["mana_core"]["ros__parameters"]
    assert core["rear_sensors"] and core["top_mps"] == 1.0
    assert core["rear.depth_camera_m"] == 0.45 and core["front_wheels_m"] == 0.74


@pytest.mark.parametrize(
    "given",
    [{"payload_kg": "100"}, {"lidar": "3d"}, {"steer": "true"}, {"tracker": "pid"}],
)
def test_what_sahara_has_no_part_for_stops_the_launch(world, given):
    with pytest.raises(RuntimeError, match="chair:=sahara has no"):
        start(world, chair="sahara", **given)


def test_a_chair_that_is_neither_stops_the_launch(world):
    with pytest.raises(RuntimeError, match="chair is sim or sahara"):
        start(world, chair="sahra")
