"""What go_to reads from the 2D lidar: whether the way ahead is clear (a lift's doorway), and
where the chair is in a room with straight walls (the stairwell's landings). No ROS.

A scan here is two arrays in the chair's own frame (x ahead, y to the left, from base_link):
the bearing of each ray, and the point it hit (NaN where it hit nothing within range).
"""

from __future__ import annotations

import math

import numpy as np


def to_base(ranges, angle_min: float, angle_step: float, range_max: float, mount=(0.0, 0.0, 0.0)):
    """A LaserScan's rays as (bearings from base_link, points in base_link's frame). mount:
    the lidar's x, y and yaw on the chair. A ray with no return is a point at NaN."""
    r = np.asarray(ranges, dtype=float)
    a = angle_min + angle_step * np.arange(r.size) + mount[2]
    hit = np.isfinite(r) & (r > 0.02) & (r < range_max)
    r = np.where(hit, r, np.nan)
    pts = np.stack([mount[0] + r * np.cos(a), mount[1] + r * np.sin(a)], axis=1)
    return a, pts


def way_clear(
    bearings, points, depth_m: float, half_width_m: float, front_m: float = 0.0, left_m: float = 0.0
):
    """True: nothing between the chair's front end (front_m ahead of base_link) and depth_m,
    within half_width_m of the line left_m to the left of its own (parallel to it). None: the
    lidar does not look that way (fewer than three rays in the lane's far end), so nothing can
    be said."""
    b = np.arctan2(np.sin(bearings), np.cos(bearings))
    lo, hi = math.atan2(left_m - half_width_m, depth_m), math.atan2(left_m + half_width_m, depth_m)
    looking = (b > lo) & (b < hi)
    if int(looking.sum()) < 3:
        return None
    x, y = points[:, 0], points[:, 1]
    inside = (x > front_m) & (x < depth_m) & (np.abs(y - left_m) < half_width_m)
    return not bool(np.any(inside))


def wall_beside(
    points, left: bool, near_m: float, far_m: float, out_m: float = 1.6, rms_m: float = 0.03
):
    """The straight wall beside the chair, on its left (or right), between near_m and far_m
    ahead of base_link and within out_m of its line: (its direction from the chair's heading,
    rad, left positive; how far its face is from the chair's line, m, left positive). None:
    fewer than 20 points, less than 1 m of it, or not one straight line (a planter, a person)."""
    pts = points[np.isfinite(points).all(axis=1)]
    s = 1.0 if left else -1.0
    x, y = pts[:, 0], pts[:, 1]
    pts = pts[(x > near_m) & (x < far_m) & (s * y > 0.3) & (s * y < out_m)]
    if len(pts) < 20 or np.ptp(pts[:, 0]) < 1.0:
        return None
    a, b = np.polyfit(pts[:, 0], pts[:, 1], 1)
    if float(np.sqrt(np.mean((pts[:, 1] - (a * pts[:, 0] + b)) ** 2))) > rms_m:
        return None
    return math.atan(a), b / math.sqrt(1.0 + a * a)


def sees_past(points, depth_m: float, half_width_m: float, least: int = 5) -> bool:
    """Whether the lidar sees anything further than depth_m ahead of base_link within
    half_width_m of the chair's line: past the plane of an open door, what is behind it. A shut
    door lets nothing through; somebody standing in an open doorway hides only part of it."""
    pts = points[np.isfinite(points).all(axis=1)]
    return int(((pts[:, 0] > depth_m) & (np.abs(pts[:, 1]) < half_width_m)).sum()) >= least


def wall_angle(points, near_m: float, far_m: float, half_width_m: float, piece_m: float = 0.3):
    """How far the chair is turned (rad, left positive) from square to the wall ahead of it,
    from the lidar's points (in scan order) between near_m and far_m ahead of base_link and
    within half_width_m of its line: the median direction of the pieces, about piece_m long,
    between one point and a later one, that run across the chair's line. A door set back in
    the wall is a second, parallel line and changes nothing. None when too few pieces run
    across (no wall ahead, or less than 1 m of it), or when they do not agree (a person, a
    curved thing)."""
    pts = points[np.isfinite(points[:, 0])]
    pts = pts[(pts[:, 0] > near_m) & (pts[:, 0] < far_m) & (np.abs(pts[:, 1]) < half_width_m)]
    if len(pts) < 30:
        return None
    spacing = float(np.median(np.hypot(*np.diff(pts, axis=0).T)))
    step = max(4, min(len(pts) // 4, round(piece_m / max(spacing, 1e-3))))
    d = pts[step:] - pts[:-step]
    length = np.hypot(d[:, 0], d[:, 1])
    one = (length > 0.5 * piece_m) & (length < 2.0 * piece_m)  # on one surface, not across a gap
    d, mid = d[one], (pts[step:] + pts[:-step])[one] / 2
    d = np.where(d[:, 1:2] < 0, -d, d)
    angle = np.arctan2(d[:, 0], d[:, 1])  # 0: across the chair's line
    across = np.abs(angle) < 0.6
    if int(across.sum()) < 12:
        return None
    angle, mid = angle[across], mid[across]
    agree = np.abs(angle - float(np.median(angle))) < 0.08
    if agree.mean() < 0.7 or np.ptp(mid[agree][:, 1]) < 1.0:
        return None
    return float(np.mean(angle[agree]))


def door_ahead(points, near_m: float, far_m: float, min_m: float = 0.7, max_m: float = 2.2):
    """The doorway in the wall ahead of the chair, from the lidar's points (scan order):
    (turn, centre, width): how far the chair is turned from square to that wall (rad, left
    positive, as wall_angle), where the opening's middle lies to the left of base_link
    measured along the wall (m), and how wide it is. The opening is the gap in the wall's own
    points (those within 0.1 m of its line) that is nearest the chair's line and between min_m
    and max_m wide. None: no one wall ahead, or no such gap in it."""
    turn = wall_angle(points, near_m, far_m, 2.5)
    if turn is None:
        return None
    pts = points[np.isfinite(points[:, 0])]
    c, s = math.cos(turn), math.sin(turn)
    x = c * pts[:, 0] - s * pts[:, 1]  # square to the wall: x towards it, y along it
    y = s * pts[:, 0] + c * pts[:, 1]
    ahead = (x > near_m) & (x < far_m) & (np.abs(y) < 3.0)
    if int(ahead.sum()) < 20:
        return None
    hist, edges = np.histogram(x[ahead], bins=np.arange(near_m, far_m + 0.05, 0.05))
    k = int(np.argmax(hist))
    wall = ahead & (x > edges[k] - 0.1) & (x < edges[k + 1] + 0.1)
    along = np.sort(y[wall])
    gaps = np.diff(along)
    best = None
    for i in np.flatnonzero((gaps >= min_m) & (gaps <= max_m)):
        lo, hi = float(along[i]), float(along[i + 1])
        off = 0.0 if lo < 0.0 < hi else min(abs(lo), abs(hi))
        if best is None or off < best[0]:
            best = (off, (lo + hi) / 2, hi - lo)
    if best is None or best[0] > 0.6:
        return None
    return turn, best[1], best[2]


def box_fix(points, guess, box, search_m: float = 0.6, search_rad: float = 0.35):
    """The chair's (x, y, yaw) in a room whose walls are the rectangle box = [x0, x1, y0, y1],
    from the lidar's points and a guess good to search_m and search_rad (the odometry). The
    heading is the one that makes the points fall into the straightest lines along x and y; the
    position, the one that puts most points on the walls. x or y is None where neither wall
    across that way is in the scan (a lidar that looks ahead, nose to a flight, sees the side
    walls and not the end wall behind it); None: too few points on any wall to say (a flight's
    risers and an open door are in the scan too, so the walls must win)."""
    pts = points[np.isfinite(points).all(axis=1)]
    if len(pts) < 40:
        return None
    gx, gy, gyaw = guess
    x0, x1, y0, y1 = box

    def turned(yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]

    def lines(yaw):  # how peaked the two histograms are: walls along the axes give tall bins
        score = 0.0
        for v in turned(yaw):
            counts = np.bincount(((v + 20.0) / 0.04).astype(int).clip(0, 999), minlength=1000)
            score += float((counts.astype(float) ** 2).sum())
        return score

    yaws = gyaw + np.arange(-search_rad, search_rad + 1e-9, 0.01)
    best = max(yaws, key=lines)
    fine = best + np.arange(-0.01, 0.0101, 0.002)
    yaw = float(max(fine, key=lines))
    px, py = turned(yaw)

    def along(values, low, high, at):
        """The offset that puts most points on the two walls at `low` and `high`."""
        tries = at + np.arange(-search_m, search_m + 1e-9, 0.02)
        on = [int(((np.abs(values + t - low) < 0.04) | (np.abs(values + t - high) < 0.04)).sum())
              for t in tries]  # fmt: skip
        t = float(tries[int(np.argmax(on))])
        near_low, near_high = np.abs(values + t - low) < 0.06, np.abs(values + t - high) < 0.06
        fits = [low - float(np.median(values[near_low]))] if near_low.sum() >= 8 else []
        fits += [high - float(np.median(values[near_high]))] if near_high.sum() >= 8 else []
        return (sum(fits) / len(fits) if fits else None), max(on)

    x, nx = along(px, x0, x1, gx)
    y, ny = along(py, y0, y1, gy)
    x = x if nx >= 15 else None
    y = y if ny >= 10 else None
    if x is None and y is None:
        return None
    return x, y, math.atan2(math.sin(yaw), math.cos(yaw))


PEOPLE = ("person", "walk", "cycl", "rider")  # labels of things that move: MANA waits for them


def mana_marks(
    depth: bool,
    label: str,
    distance_m: float,
    bearing_rad: float,
    origin_m: float,
    half_m: float,
    points=None,
    line_m: float = 0.15,
    seen_m: float = 0.3,
) -> list[tuple[float, float]] | None:
    """Where in the chair's frame (x ahead, y left, from base_link) a report of MANA's 3D camera
    (depth) or of its detector puts something for Nav2's costmap (go_to_node mana_cloud): a
    short line across its bearing, distance_m ahead of its sensor, origin_m ahead of base_link,
    and as far to the side as the bearing from the sensor says. None: nothing to mark.

    - People: never (they move, MANA waits for them).
    - The 3D camera: anything whose place lies within the chair's half width half_m and 0.1 m of
      its line (the reader checks a corridor that wide: near the body a thing at its edge is more
      than 0.4 rad off; review of #415). Its "wall" is any blocked bin the whole corridor across,
      a box as wide as the chair too, so it is marked unless the lidar (points, base frame) has a
      return within seen_m of it: then it is the lidar's, in the map or the lidar's own layer.
    - The detector: what lies within 0.4 rad of straight ahead, and not its class "wall".
    The all-round view is never marked: its nearest point round the front, marked along its
    bearing, laid lethal cells across floor 3's corridor while the chair turned (Gazebo, 9 Dec)."""
    low = label.lower()
    if any(w in low for w in PEOPLE):
        return None
    if not (math.isfinite(distance_m) and distance_m >= 0.0 and math.isfinite(bearing_rad)):
        return None
    if abs(bearing_rad) >= 1.4:
        return None
    # the distance is ahead of the sensor and the bearing from it (structure.find: the nearest
    # blocked bin, the middle of its blocked cells)
    x, y = origin_m + distance_m, distance_m * math.tan(bearing_rad)
    c, s = math.cos(bearing_rad), math.sin(bearing_rad)
    if depth:
        if abs(y) > half_m + 0.1:
            return None
        if low == "wall" and points is not None:
            p = points[np.isfinite(points).all(axis=1)]
            if len(p) and float(np.min(np.hypot(p[:, 0] - x, p[:, 1] - y))) <= seen_m:
                return None
    elif low == "wall" or abs(bearing_rad) > 0.4:
        return None
    ks = np.linspace(-line_m, line_m, 4)
    return [(x - k * s, y + k * c) for k in ks]


def clear_band(
    distance_m: float,
    origin_m: float,
    half_m: float,
    held_x: float | None = None,
    glass: bool = False,
    short_m: float = 0.2,
    step_m: float = 0.05,
    near_m: float = 0.3,
    side_m: float = 0.05,
) -> list[tuple[float, float]]:
    """Points in the chair's frame (x ahead, y left, from base_link) whose rays from the chair
    clear Nav2's costmap where MANA's 3D camera reads nothing: its nearest thing in the way is
    distance_m ahead of the sensor (origin_m ahead of base_link), so the corridor it reads, the
    chair's half width half_m and side_m a side (the reader's own margin: 0.421 m for SAHARA,
    review of #415), from its nearest reading near_m on, is free up to
    short_m before it. Sent on a source that only clears (mana_clear): what the camera marked and
    has gone (someone walking past) does not stay. A camera reading nothing (fan past its reach,
    go_to_node) clears only in open ground: in a lobby the counter or a wall is always within its
    reach, and the marks a walker left there stayed lethal until Nav2 had no way (Gazebo, 9 Dec).

    Nav2 clears only the cells each ray crosses: the points lie one cell (step_m) apart along the
    band's far edge and along both its sides, so every cell of the corridor is under a ray
    (review of #415). The detector's thing is not the camera's to clear: held_x, where its last
    thing in the corridor lies (base frame), ends the band short of it too; glass, which the
    camera reads through, clears nothing. Empty: nothing before the thing to clear."""
    if glass or not math.isfinite(distance_m):
        return []
    x = origin_m + distance_m - short_m
    if held_x is not None:
        x = min(x, held_x - short_m)
    x0, w = origin_m + near_m, half_m + side_m
    if x <= x0:
        return []
    far = [(x, float(y)) for y in np.linspace(-w, w, int(round(2 * w / step_m)) + 1)]
    return far + [(float(a), side) for a in np.arange(x0, x, step_m) for side in (-w, w)]
