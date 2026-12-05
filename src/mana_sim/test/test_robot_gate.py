"""The gate between any driver and a robot on cmd_vel (robot_gate.py). No ROS, no Gazebo."""

import math

import pytest
from mana_sim.robot_gate import GateLimits, gate

LIM = GateLimits(top_mps=1.0, reverse_mps=0.3, watchdog_s=0.5)
GO = (0, False, 1.0)  # wheels, no stop, full speed


def run(driver, request, driver_at=10.0, request_at=10.0, now=10.1):
    return gate(driver, driver_at, request, request_at, now, LIM)


def test_a_clear_way_passes_the_driver_as_it_is():
    assert run((0.5, 0.3), GO) == (0.5, 0.3)


def test_the_speed_limit_caps_forward_only():
    fwd, turn = run((0.9, -0.4), (0, False, 0.3))
    assert fwd == pytest.approx(0.3)
    assert turn == -0.4


def test_a_stop_is_no_forward_speed_but_the_driver_may_turn_or_back_off():
    assert run((0.5, 0.0), (0, True, 1.0)) == (0.0, 0.0)
    assert run((0.5, 0.7), (0, True, 1.0)) == (0.0, 0.7)
    assert run((-1.0, 0.0), (0, True, 1.0)) == (-0.3, 0.0)


def test_tracks_asked_for_is_a_stop_on_a_robot_with_wheels_only():
    assert run((0.5, 0.0), (1, False, 1.0)) == (0.0, 0.0)


@pytest.mark.parametrize(
    "driver_at, request_at, now",
    [(9.0, 10.0, 10.1), (10.0, 9.0, 10.1), (10.0, 10.0, 9.0)],  # old driver, request; clock back
)
def test_anything_stale_stands_the_robot_still(driver_at, request_at, now):
    assert run((0.5, 0.5), GO, driver_at, request_at, now) == (0.0, 0.0)


def test_nothing_heard_yet_stands_still():
    assert run(None, GO) == (0.0, 0.0)
    assert run((0.5, 0.0), None) == (0.0, 0.0)


def test_not_a_number_is_no_speed():
    assert run((math.nan, math.inf), GO) == (0.0, 0.0)
    assert run((0.5, 0.0), (0, False, math.nan)) == (0.0, 0.0)
    assert run((2.0, 0.0), (0, False, 7.0)) == (1.0, 0.0)  # a limit above 1 is 1


def test_the_megabot_params_agree_between_the_nodes():
    """One robot, one size and one top speed: the core, the 3D camera's reader and the gate."""
    from pathlib import Path

    import yaml

    path = Path(__file__).parents[1] / "config" / "robot_gate_megabot.yaml"
    p = {k: v["ros__parameters"] for k, v in yaml.safe_load(path.read_text()).items()}
    assert set(p) == {"mana_core", "mana_depth_ground", "mana_gate"}
    assert p["mana_core"]["top_mps"] == p["mana_gate"]["top_mps"]
    assert p["mana_depth_ground"]["device_width_m"] == p["mana_gate"]["device_width_m"]
    # the body's front, ahead of the camera, as the core has it
    core = p["mana_core"]
    assert p["mana_depth_ground"]["body_m"] == pytest.approx(
        core["front_wheels_m"] - core["depth_camera_m"]
    )
    assert all(v["use_sim_time"] for v in p.values())


def test_the_megabot_all_round_view_is_complete_and_the_core_knows_of_it():
    """Each all-round camera has a mount; they look every way out from the footprint; the core
    holds its obstacle stops for them (Mount.surround), and the footprint's front is the core's."""
    from pathlib import Path

    import yaml

    path = Path(__file__).parents[1] / "config" / "robot_gate_megabot.yaml"
    p = {k: v["ros__parameters"] for k, v in yaml.safe_load(path.read_text()).items()}
    gate_p, core = p["mana_gate"], p["mana_core"]
    names = gate_p["surround_cameras"]
    assert core["surround"] is True and names
    yaws = []
    for name in names:
        x, y, z, yaw, pitch = gate_p[f"surround_{name}_pose"]
        assert 0.0 < z < 1.0 and 0.0 < pitch < math.pi / 2  # on the body, looking down
        yaws.append(yaw)
    # out to the left, the right, the front corners and the back
    for want in (0.0, math.pi / 2, -math.pi / 2, math.pi / 4, -math.pi / 4, math.pi):
        assert any(abs(math.remainder(y - want, 2 * math.pi)) < 0.1 for y in yaws), want
    assert gate_p["front_m"] == core["front_wheels_m"]
