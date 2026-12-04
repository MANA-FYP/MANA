"""The host's slide positions as the PID's reference. Needs control_msgs (a ROS install)."""

import importlib.util

import pytest

HAVE = importlib.util.find_spec("control_msgs") is not None


@pytest.mark.skipif(not HAVE, reason="control_msgs is not installed")
def test_only_the_slides_asked_for_are_in_the_reference_in_the_pids_order():
    from mana_sim.chair_control_adapter import lift_command

    m = lift_command({"track_lift_right": 0.15, "wheel_lift": 0.35})
    assert list(m.dof_names) == ["wheel_lift", "track_lift_right"]
    assert list(m.values) == [0.35, 0.15]
