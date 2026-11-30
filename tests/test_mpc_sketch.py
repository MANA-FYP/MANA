"""The MPC sketch keeps the core's limits (tools/mpc_sketch.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from mpc_sketch import SpeedMpc, simulate  # noqa: E402


def test_respects_speed_limit_and_accel():
    mpc = SpeedMpc()
    out = simulate(mpc, v_ref=1.5, limits=[0.6] * 80)
    us = [u for u, _ in out]
    assert max(us) <= 0.6 + 1e-9
    steps = [abs(b - a) for a, b in zip([0.0, *us], us, strict=False)]
    assert max(steps) <= mpc.accel * mpc.dt + 1e-9
    assert abs(out[-1][1] - 0.6) < 0.05  # it does reach the limit


def test_stop_wins_and_chair_halts():
    mpc = SpeedMpc()
    out = simulate(mpc, v_ref=1.0, limits=[1.0] * 40 + [0.0] * 40)
    assert out[39][1] > 0.5
    assert all(u == 0.0 for u, _ in out[40:])
    assert out[-1][1] < 0.01


def test_a_limit_that_drops_cuts_the_command_at_once():
    mpc = SpeedMpc()
    out = simulate(mpc, v_ref=1.0, limits=[1.0] * 40 + [0.3] * 10)
    assert out[39][0] > 0.8  # it was running near 1.0
    assert all(u <= 0.3 + 1e-9 for u, _ in out[40:])  # no ramp down: the very next command
