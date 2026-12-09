"""Every chair's core holds "Way clear, go ahead." while a stop holds (review of #364).

With steer_quiet_under_stop off, the steer guide reads the corridors along the route heading
while going round, and a box straight ahead of where the chair now faces is outside that
corridor: the guide said "Way clear, go ahead." while the core's stop held for that same box.
"""

from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parents[1] / "config"

# the files that give core_node its parameters on a chair or robot, as the launch files load them
HOSTS = ["core.yaml", "sahara_core.yaml", "robot_gate_sahara.yaml", "robot_gate_megabot.yaml"]


@pytest.mark.parametrize("name", HOSTS)
def test_every_host_s_core_keeps_the_go_ahead_quiet_under_a_stop(name):
    params = yaml.safe_load((CONFIG / name).read_text())["mana_core"]["ros__parameters"]
    assert params.get("steer_quiet_under_stop") is True, name


def test_every_config_that_sets_the_core_s_mounts_is_in_the_list():
    """A new host's core config must make the same choice: any file here that gives mana_core
    its own front is a host."""
    for path in sorted(CONFIG.glob("*.yaml")):
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict):  # the bridges' lists of topics
            continue
        params = (data.get("mana_core") or {}).get("ros__parameters") or {}
        if any(k.startswith("front_") for k in params) or "climb_reverse" in params:
            assert path.name in HOSTS, path.name
