"""The autopilot launch file finds the lattice planner's primitives in the package's share (#78)."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("launch_ros")
LAUNCH = Path(__file__).resolve().parents[1] / "launch" / "autopilot.launch.py"


def _module():
    spec = importlib.util.spec_from_file_location("autopilot_launch", LAUNCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_lattice_file_comes_from_the_package_share(monkeypatch):
    mod = _module()
    monkeypatch.setattr(mod, "get_package_share_directory", lambda name: f"/share/{name}")
    path = mod.lattice_file().replace("\\", "/")
    assert path.startswith("/share/nav2_smac_planner/")
    assert path.endswith("0.5m_turning_radius/diff/output.json")


class _Context:
    """Enough of a launch context for map_server: it only performs the map substitution."""

    def __init__(self, value):
        self.value = value


def test_without_a_map_nothing_new_starts(monkeypatch):
    """map:= left empty is today's behaviour: no map_server, /map from slam_toolbox (#382)."""
    mod = _module()
    monkeypatch.setattr(
        mod, "LaunchConfiguration", lambda name: type("C", (), {"perform": lambda s, c: c.value})()
    )
    assert mod.map_server(_Context("")) == []
    started = mod.map_server(_Context("/maps/city.yaml"))
    assert [n.node_executable for n in started] == ["map_server", "lifecycle_manager"]
