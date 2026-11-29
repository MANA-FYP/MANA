"""The decision tree's priority invariants, checked over a sample of an abstract input space.

tools/verify_tree.py walks the space (about 43,000 combinations in a full run); this runs a small
part of it, so a branch moved or a condition loosened shows up in the test run. Each violation the
full run found on main is a strict-free xfail below, with a reproducer, for the team to fix.
"""

import math

import pytest
from mana_core.decision import (
    Command,
    DecisionCore,
    Ground,
    GroundReport,
    Mode,
    MotionReport,
    Mount,
    Source,
)

from mana_core import decision as d
from tools import verify_tree as vt

# violations known on main, (mount, invariant): each has an xfail test below.
# TODO: remove KNOWN and make the xfail a plain test once #304 merges
KNOWN = {
    ("chair", "no fresh trusted 3D-camera ground report (chair) => not faster than slow"),
}


def test_the_sampled_space_has_no_new_violation():
    total, violations, _ = vt.verify(cap_per_layer=250, random_n=400, cap_all=True)
    new = {k[:2] for k in violations} - KNOWN
    assert total > 3000
    assert not new, "\n".join(f"{m}: {inv}" for m, inv in sorted(new))


def test_the_checker_sees_a_tree_with_a_branch_broken(monkeypatch):
    """The checker is no use if it cannot fail: with the drop branch's test taken out, a drop at
    the edge must be reported."""
    monkeypatch.setattr(DecisionCore, "_drop_at_edge", lambda self, edge_m=None: False)
    spec = vt.Spec(grounds=((Source.DEPTH_CAMERA, Ground.DROP, 0.3, 1.0, vt.GOOD),))
    found = vt.check(spec, vt.make_mount("default"), vt.run(spec, vt.make_mount("default")))
    assert any("drop" in inv for inv, *_ in found)


@pytest.mark.xfail(
    reason=(
        "on the chair in manual mode with the 3D camera not yet heard from, the manual branch "
        "(above 'waiting' and 'no depth') drives at the user's full speed on the camera's level "
        "ground alone; _depth_missing is false until the 3D camera has reported once"
    ),
    strict=False,
)
def test_manual_chair_with_no_3d_camera_yet_is_slowed():
    chair = vt.make_mount("chair")
    c = DecisionCore(mount=chair)
    c.on_command(Command.MANUAL, 0.9)
    c.on_ground(GroundReport(10.0, 0.9, Source.CAMERA, Ground.FLAT, math.nan, math.nan))
    c.on_motion(MotionReport(10.0, 0.9))
    dec = c.tick(10.0)
    assert dec.speed_limit <= d.Limits().slow, dec
    assert isinstance(chair, Mount) and dec.mode in Mode


def test_the_oracle_knows_the_waiting_and_bump_reasons():
    """#304 makes the manual branch say "Waiting for ..."; #307 adds the bump slow-down."""
    waiting = "Waiting for the ground sensors (1 of 2 up: the camera), slowing down"
    assert vt.reason_owners(waiting) == {"manual", "waiting"}
    assert vt.reason_names_one_branch(waiting)
    bump = "Bumped something, slowing down"
    assert vt.reason_owners(bump) == {"slow"}
    assert vt.reason_names_one_branch(bump)
    assert not vt.reason_names_one_branch("Manual mode, and something else")
