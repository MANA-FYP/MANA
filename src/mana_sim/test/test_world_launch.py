import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("launch")
SIM = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("world_launch", SIM / "launch" / "world.launch.py")
world_launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(world_launch)


@pytest.mark.parametrize("name", ["mana_route", "mana_city", "mana_campus"])
def test_a_paused_window_is_started_in_the_world_that_was_loaded(name):
    world = str(SIM / "worlds" / f"{name}.sdf")
    assert world_launch.world_name(world) == name
    cmd = world_launch.unpause(world).actions[0].process_description.cmd
    assert any(f"/world/{name}/control" in getattr(c[0], "text", "") for c in cmd)


def test_a_world_gazebo_finds_for_itself_keeps_the_route_name(tmp_path):
    assert world_launch.world_name("empty.sdf") == "mana_route"
    (tmp_path / "bad.sdf").write_text("<sdf><model/></sdf>")
    assert world_launch.world_name(str(tmp_path / "bad.sdf")) == "mana_route"
