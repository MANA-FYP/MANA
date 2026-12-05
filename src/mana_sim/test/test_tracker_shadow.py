"""The tracker's shadow filter looks only at the neighbouring beam (komail0's review of #371): a
nearer thing many beams away, past beams with no return, does not hide a person."""

import math

import numpy as np

from mana_sim import surround as sr

LIDAR = sr.Mount(0.0, 0.0, 0.3)  # at the robot's centre, facing +x
BEAMS = 360
STEP = 2 * math.pi / BEAMS
PERSON_R = 0.25


def cast(circles=(), segments=()):
    """Ranges from the lidar to circles ((x, y, r)) and segments (((x0, y0), (x1, y1))); inf where
    a beam meets nothing."""
    out = []
    for i in range(BEAMS):
        a = -math.pi + i * STEP
        dx, dy = math.cos(a), math.sin(a)
        best = math.inf
        for cx, cy, r in circles:
            along = cx * dx + cy * dy
            miss2 = cx * cx + cy * cy - along * along
            if miss2 < r * r and along > 0:
                best = min(best, along - math.sqrt(r * r - miss2))
        for (x0, y0), (x1, y1) in segments:
            ex, ey = x1 - x0, y1 - y0
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            t = (x0 * ey - y0 * ex) / den
            u = (x0 * dy - y0 * dx) / den
            if t > 0 and 0.0 <= u <= 1.0:
                best = min(best, t)
        out.append(best)
    return out


def scan(tracker, t, ranges):
    pts = sr.scan_points(ranges, -math.pi, STEP, LIDAR, 0.1, 10.0)
    beams = sr.scan_beams(ranges, 0.1, 10.0)
    rng = np.hypot(pts[:, 0], pts[:, 1])
    tracker.update(t, pts[:, :2], rng, beams)


def near(tracker, x, y):
    return any(math.hypot(k.x - x, k.y - y) < 0.3 for k in tracker.tracks)


def test_a_thin_post_on_the_other_side_does_not_hide_a_person_walking_to_the_path():
    """komail0's case: a person walking to the robot's path at 0.6 m/s from the left, a thin post
    1.0 m from the lidar on the right; the beams between see nothing. On 9fbc407 the person was
    in no scan's clusters (the post's return was "the point before" them)."""
    post = (0.0, -1.0, 0.03)
    tr, seen = sr.Tracker(), 0
    for k in range(40):  # 4 s at 0.1 s
        t = 0.1 * k
        person = (2.5, 2.4 - 0.6 * t, PERSON_R)
        scan(tr, t, cast(circles=(post, person)))
        seen += near(tr, person[0], person[1])
    assert seen >= 38, f"the person was tracked in {seen} of 40 scans"
    assert any(abs(w.vy + 0.6) < 0.1 for w in tr.moving())


def test_a_piece_of_wall_on_the_beam_next_to_a_nearer_person_is_still_left_out():
    """The filter still works on neighbouring beams: a short piece of wall seen just past a
    person's edge, in their shadow, is no cluster."""
    person = (1.5, 0.0, PERSON_R)
    wall = ((3.0, -0.6), (3.0, 0.6))  # behind them, its ends showing beside them
    ranges = cast(circles=(person,), segments=(wall,))
    pts = sr.scan_points(ranges, -math.pi, STEP, LIDAR, 0.1, 10.0)
    beams = sr.scan_beams(ranges, 0.1, 10.0)
    found = sr.Tracker().clusters(pts[:, :2], np.hypot(pts[:, 0], pts[:, 1]), beams)
    assert [c for c in found if c[0] > 2.5] == []  # the wall's pieces: in the person's shadow
    assert any(abs(c[0] - 1.5) < 0.3 for c in found)  # the person


def test_a_person_coming_out_from_behind_a_corner_is_tracked_once_a_beam_passes_between():
    """A wall on the left runs ahead from (0.5, 0.8) to its corner at (2.0, 0.8) and then away from
    the path to (2.0, 5.0); a person 3.0 m ahead walks out from behind it towards the path at
    0.6 m/s. They come into sight past the corner at y 1.2; while their edge is on the beam next
    to the corner they are in its shadow and left out, and once a beam passes between they are
    tracked, still clear of the path."""
    wall = (((0.5, 0.8), (2.0, 0.8)), ((2.0, 0.8), (2.0, 5.0)))
    tr = sr.Tracker()
    first = None
    for k in range(50):
        t = 0.1 * k
        person = (3.0, 3.0 - 0.6 * t, PERSON_R)
        scan(tr, t, cast(circles=(person,), segments=wall))
        if first is None and near(tr, person[0], person[1]):
            first = person[1]
    assert first is not None, "never tracked"
    # their centre's line of sight clears the corner at y 1.2; they are tracked by then (their
    # far edge shows first) and still beside the path (half-width 0.37 m plus their radius)
    assert 0.37 + PERSON_R < first <= 1.2 + PERSON_R, f"first tracked at y {first:.2f}"


def ring(x, y, r=PERSON_R, n=12):
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1)


def told_after(v: float) -> float | None:
    """Seconds from setting off until the tracker has them as a walker going to the path: a
    person stands 2 s at (3.0, 1.8), then walks to the robot's path at v."""
    tr = sr.Tracker()
    for k in range(60):
        t = 0.1 * k
        tr.update(t, ring(3.0, 1.8 - v * max(0.0, t - 2.0)))
        if t > 2.0 and any(w.vy < -0.2 for w in tr.moving()):
            return round(t - 2.0, 1)
    return None


def test_a_person_who_stood_and_sets_off_is_told_soon():
    """komail0's review of #371 (point 18): the window's line still held their standing places,
    and one setting off at 0.6 m/s was told 0.7 s after (1.0 and 1.4 m/s: 0.4 s). The last
    0.4 s's line counts once they have gone 0.15 m: 0.3 s and 0.2 s. At 0.4 m/s, the slowest a
    walker counts (TrackSettings.min_mps), it stays 0.9 s; such a person is still the path's
    obstacle (test_gate_walker_lidar's slow approacher). The wall's end and the door jamb stay
    standing (test_tracker_still)."""
    assert told_after(0.6) <= 0.3
    assert told_after(1.0) <= 0.2 and told_after(1.4) <= 0.2
    assert told_after(0.4) <= 1.0
