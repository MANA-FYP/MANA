"""The decision tree's priority invariants, checked over a sample of an abstract input space.

tools/verify_tree.py walks the space (about 43,000 combinations in a full run); this runs a small
part of it, so a branch moved or a condition loosened shows up in the test run. Each violation the
full run found on main has a test below, with a reproducer.
"""

import math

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

# violations known on main, (mount, invariant): none since #304 (manual mode waits for the ground
# sensors) merged
KNOWN: set[tuple[str, str]] = set()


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


def test_the_oracle_lets_the_lidar_off_only_at_the_step(monkeypatch):
    """A lidar obstacle 0.3 m ahead still stops with a step up seen 3 m off: the core's rule skips
    the lidar only at or past the step, so a core that skips it for any step is reported."""
    spec = vt.Spec(
        grounds=(
            (Source.CAMERA, Ground.FLAT, math.inf, math.nan, vt.GOOD),
            (Source.DEPTH_CAMERA, Ground.STAIRS_UP, 3.0, 0.15, vt.GOOD),
        ),
        obstacles=((Source.LIDAR, 0.3, vt.GOOD),),
    )

    def violations():
        m = vt.make_mount("default")
        return [i for i, *_ in vt.check(spec, m, vt.run(spec, m)) if "obstacle" in i]

    assert not violations()
    monkeypatch.setattr(
        DecisionCore,
        "_lidar_on_steps",
        lambda self, report: any(
            g.ground in (Ground.STAIRS_UP, Ground.CURB)
            for g in self._grounds()
            if g.source == Source.DEPTH_CAMERA
        ),
    )
    assert violations()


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


def test_the_checker_sees_a_chair_that_drives_on_without_its_3d_camera(monkeypatch):
    """D20: the camera's level ground alone, the 3D camera never up, on the chair: a stop. With
    the blind branch taken out (the core as before D20) the checker reports it."""
    spec = vt.Spec(grounds=((Source.CAMERA, Ground.FLAT, math.nan, math.nan, vt.GOOD),))
    chair = vt.make_mount("chair")
    assert not [i for i, *_ in vt.check(spec, chair, vt.run(spec, chair)) if i == vt.INV_BLIND]
    monkeypatch.setattr(DecisionCore, "_blind", lambda self: False)
    assert vt.INV_BLIND in [i for i, *_ in vt.check(spec, chair, vt.run(spec, chair))]


def test_the_blind_invariant_leaves_out_the_way_down_after_a_yes():
    """Review of #414: stairs down that the camera and a lidar ground report confirm, and a yes:
    "going down" sits above "blind", so the chair goes down on tracks without the 3D camera. No
    node sends lidar ground reports today, so on the chair this needs the 3D camera (D20)."""
    spec = vt.Spec(
        grounds=(
            (Source.CAMERA, Ground.STAIRS_DOWN, 1.0, 0.17, vt.GOOD),
            (Source.LIDAR, Ground.STAIRS_DOWN, 1.0, 0.17, vt.GOOD),
        ),
        yes=True,
    )
    chair = vt.make_mount("chair")
    core, ticks = vt.run(spec, chair)
    assert ticks[1][1] == ["going down"]
    assert vt.INV_BLIND not in [i for i, *_ in vt.check(spec, chair, (core, ticks))]
