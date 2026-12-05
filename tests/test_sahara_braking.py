"""sahara_controller's speed ramp (max_linear_accel / max_linear_decel): the mode's cap first, the
ramp last, so the speed it ramps from is the one it sent. Review of #392, finding 2: ramped first
and capped after, a 1.0 m/s command on the tracks (cap 0.15 m/s) kept the ramp at 1.0 and a stop
took 0.66 s and 0.09 m instead of 0.1 s."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "sahara_bringup"))

from sahara_bringup.kinematics import ramp  # noqa: E402

DT, UP, DOWN, STAIR = 0.02, 1.0, 1.5, 0.15  # launch/sahara_campus.launch.py BRAKING; stair cap


def drive(asked, ticks, last=0.0, cap=STAIR):
    out = []
    for _ in range(ticks):
        last = ramp(asked, last, UP, DOWN, DT, cap)
        out.append(last)
    return out


def test_a_command_above_the_cap_is_ramped_from_the_capped_speed():
    up = drive(1.0, 50)
    assert max(up) == STAIR and up[-1] == STAIR
    down = drive(0.0, 10, last=up[-1])
    assert down[0] == pytest.approx(0.12) and down[4] == pytest.approx(0.0)  # 0.1 s at 1.5 m/s2


def test_the_ramp_speeds_up_and_slows_down_at_its_limits():
    assert drive(1.0, 1, cap=1.0)[0] == pytest.approx(0.02)
    down = drive(0.0, 40, last=1.0, cap=1.0)
    assert down[0] == pytest.approx(0.97) and down[-1] == 0.0
    assert drive(-1.0, 1, last=0.5, cap=1.0)[0] == pytest.approx(0.47)  # reversing slows first
    assert ramp(0.0, 1.0, 0.0, 0.0, DT) == 0.0  # no limits: at once
    assert ramp(-2.0, 0.0, 0.0, 0.0, DT, 0.15) == -0.15
