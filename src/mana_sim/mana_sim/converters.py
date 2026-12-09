"""What the simulated sensors say, turned into what the core reads. Pure Python, no ROS: the node in
sensors_node.py only moves the numbers in and out of messages.
"""

import math
import re

import numpy as np

WHEEL_RADIUS_M = 0.15

# How far to trust the wheel odometry's speeds: variances, in the 6x6 twist covariance's order (vx,
# vy, vz, then the turn rates). vy and vz are 0 by construction (no side slip, no climbing in its
# own frame); a filter that fuses them must still be told they are not exact (#43).
WHEEL_TWIST_COVARIANCE = [0.0] * 36
for _i, _var in ((0, 0.02**2), (7, 0.01**2), (14, 0.01**2), (21, 1e6), (28, 1e6), (35, 0.02**2)):
    WHEEL_TWIST_COVARIANCE[_i] = _var
TRACK_M = 0.7  # between the left and the right wheels
WHEEL_JOINT = re.compile(r"wheel_[fr][lr]_joint")


def tilt(x: float, y: float, z: float, w: float) -> tuple[float, float]:
    """(pitch, roll) in radians from an orientation quaternion. REP 103: pitch > 0 is nose down."""
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    return pitch, roll


def wheel_sides(names: list[str], velocities: list[float]) -> tuple[list[float], list[float]]:
    """The speeds in rad/s of the left and of the right wheels from a joint state. Only the four
    wheel joints (wheel_fl_joint ...) count: the slides and anything else are left out."""
    left, right = [], []
    for name, v in zip(names, velocities, strict=False):
        if WHEEL_JOINT.fullmatch(name):
            (left if name[7] == "l" else right).append(v)
    return left, right


def wheel_slip(
    wheel_rad_s: list[float],
    ground_mps: float,
    limit_mps: float = 0.3,
    min_mps: float = 0.2,
) -> bool:
    """The wheels turn much faster (or slower) than the chair moves: they slip. The mean of the
    wheel speeds is signed, so on a turn on the spot, when the two sides turn opposite ways, it
    cancels and is not read as slip (turn_slip looks at the turn). Below min_mps there is too little
    movement to tell. Wheels that turn forward while the chair slides back are not seen: only the
    size of the ground speed is compared."""
    if not wheel_rad_s:
        return False
    wheels_mps = abs(sum(wheel_rad_s) / len(wheel_rad_s)) * WHEEL_RADIUS_M
    if max(wheels_mps, abs(ground_mps)) < min_mps:
        return False
    return abs(wheels_mps - abs(ground_mps)) > limit_mps


def turn_slip(
    left_rad_s: list[float], right_rad_s: list[float], gyro_rad_s: float, limit_rad_s: float = 0.6
) -> bool:
    """The wheels say the chair turns much faster than its gyro says: they slip in the turn. The
    wheels give a yaw rate of (right - left) * radius / track. A skid steer chair turns less than
    the wheels say (about 0.67 of it, in the simulation), so the limit leaves room for that: at the
    1 rad/s the host allows, a normal turn differs by 0.33 rad/s, a slip of twice by 1.3."""
    if not left_rad_s or not right_rad_s:
        return False
    left = sum(left_rad_s) / len(left_rad_s)
    right = sum(right_rad_s) / len(right_rad_s)
    wheels_yaw = (right - left) * WHEEL_RADIUS_M / TRACK_M
    return abs(wheels_yaw - gyro_rad_s) > limit_rad_s


def nearest_ahead(
    ranges: list[float],
    angle_min: float,
    angle_increment: float,
    cone_rad: float,
    max_m: float,
    min_m: float = 0.0,
    half_m: float | None = None,
) -> tuple[float, float] | None:
    """(distance, bearing) of the nearest echo within cone_rad of straight ahead, or None. Bearing
    is positive to the left. Echoes that are not finite, closer than min_m or farther than max_m are
    ignored. With half_m, so are echoes more than half_m to either side of the line straight ahead:
    a wall beside a doorway is inside the cone a few metres out, and is not in the way."""
    best = None
    for i, r in enumerate(ranges):
        bearing = angle_min + i * angle_increment
        if abs(bearing) > cone_rad or not math.isfinite(r) or not min_m <= r <= max_m:
            continue
        if half_m is not None and abs(r * math.sin(bearing)) > half_m:
            continue
        if best is None or r < best[0]:
            best = (r, bearing)
    return best


def nearest_in_path(
    ranges: list[float],
    angle_min: float,
    angle_increment: float,
    cone_rad: float,
    max_m: float,
    min_m: float,
    half_m: float,
    passage_m: float,
) -> tuple[float, float, bool] | None:
    """(distance, bearing, passage) of what the device meets: the nearest echo within half_m of the
    line straight ahead (the device's half width and a clearance), which stops it. With none, the
    nearest within passage_m more (passage True): a door jamb a hand from the chair, which only
    slows it. None when neither."""
    args = (ranges, angle_min, angle_increment, cone_rad, max_m, min_m)
    found = nearest_ahead(*args, half_m=half_m)
    if found is not None:
        return (*found, False)
    found = nearest_ahead(*args, half_m=half_m + passage_m)
    return None if found is None else (*found, True)


def surface_m(
    ranges: list[float],
    angle_min: float,
    angle_increment: float,
    bearing_rad: float,
    min_m: float = 0.0,
    gap_m: float = 0.15,
    tol_m: float = 0.05,
    corner_m: float = 0.1,
) -> float:
    """How long the straight face is that the echo at bearing_rad lies on: from it, the echoes next
    to it one by one, while each is within gap_m of the last and all of them lie within tol_m of one
    straight line (fitted by total least squares). The distance between its two ends, in metres;
    the longest of that face and those from the echoes corner_m off along the scan either way, so
    that the inside of a door jamb is the wall it is set in. A wall, or the wall beside a door
    frame, is a long face; a person, a pair of legs or a pole is a short one, and a person against
    a wall stands out of the wall's line. 0 for no echo there."""
    n = len(ranges)
    r = np.asarray(ranges, dtype=float)
    ok = np.isfinite(r) & (r >= min_m)
    ang = angle_min + np.arange(n) * angle_increment
    x, y = np.where(ok, r * np.cos(ang), np.nan), np.where(ok, r * np.sin(ang), np.nan)
    i = round((bearing_rad - angle_min) / angle_increment)
    if not 0 <= i < n or not ok[i]:
        return 0.0

    def fits(lo: int, hi: int) -> bool:
        px, py = x[lo : hi + 1] - x[lo : hi + 1].mean(), y[lo : hi + 1] - y[lo : hi + 1].mean()
        theta = 0.5 * math.atan2(2.0 * (px @ py), px @ px - py @ py)  # the line's direction
        return bool(np.all(np.abs(py * math.cos(theta) - px * math.sin(theta)) <= tol_m))

    def next_to(j: int, k: int) -> bool:
        return 0 <= j < n and ok[j] and math.hypot(x[j] - x[k], y[j] - y[k]) <= gap_m

    def face(start: int) -> tuple[int, int]:
        lo = hi = start
        grown = True
        while grown:
            grown = False
            if next_to(lo - 1, lo) and fits(lo - 1, hi):
                lo, grown = lo - 1, True
            if next_to(hi + 1, hi) and fits(lo, hi + 1):
                hi, grown = hi + 1, True
        return lo, hi

    def length(run: tuple[int, int]) -> float:
        return math.hypot(x[run[1]] - x[run[0]], y[run[1]] - y[run[0]])

    def on_line(run: tuple[int, int]) -> bool:
        """The echo itself lies within tol_m of the run's line: round a jamb's corner, not from a
        leg or a person standing in front of a wall onto the wall."""
        lo, hi = run
        px, py = x[lo : hi + 1] - x[lo : hi + 1].mean(), y[lo : hi + 1] - y[lo : hi + 1].mean()
        theta = 0.5 * math.atan2(2.0 * (px @ py), px @ px - py @ py)
        ex, ey = x[i] - x[lo : hi + 1].mean(), y[i] - y[lo : hi + 1].mean()
        return abs(ey * math.cos(theta) - ex * math.sin(theta)) <= tol_m

    def within(j: int) -> bool:
        return 0 <= j < n and ok[j] and math.hypot(x[j] - x[i], y[j] - y[i]) <= corner_m

    ends = []  # the last echoes either way along the scan still within corner_m: round a corner
    for step in (-1, 1):
        j = i
        while within(j + step):
            j += step
        ends.append(j)
    runs = [face(j) for j in (i, *ends)]
    return max(length(run) for run in runs if run[0] <= i <= run[1] or on_line(run))


def scan_is_level(pitch_rad: float | None, roll_rad: float | None, max_rad: float) -> bool:
    """Whether the lidar's scan plane is level enough for its echoes to be obstacles. A 2D lidar on
    a chair pitched nose down on stairs sweeps a plane that runs into the steps or the floor ahead,
    and every echo then looks like an obstacle: going down the stairs in Gazebo, the chair stopped
    for one for good (#52). True while the tilt is not known yet."""
    tilt = max(abs(pitch_rad or 0.0), abs(roll_rad or 0.0))
    return tilt <= max_rad


def fresh_tilt(tilt, now_s: float, max_age_s: float = 0.5) -> tuple[float | None, float | None]:
    """(pitch, roll) from a (pitch, roll, time) kept from the IMU, or (None, None) once it is older
    than max_age_s: a tilt from before the IMU went quiet must not turn the lidar off for good.
    One stamped after now is not fresh either: the clock went back (a simulation reset), and the
    tilt from before it would otherwise be kept until the clock passed its stamp again (#515)."""
    if tilt is None or not 0.0 <= now_s - tilt[2] <= max_age_s:
        return None, None
    return tilt[0], tilt[1]


def dead_reckon(
    x: float, y: float, yaw: float, speed_mps: float, yaw_rate: float, dt: float
) -> tuple[float, float, float]:
    """The pose after dt seconds at this forward speed and turn rate, from (x, y, yaw): odometry
    from the wheels and the gyro, which drifts, unlike the simulation's ground truth (#43)."""
    mid = yaw + yaw_rate * dt / 2  # the heading halfway through the step
    return (
        x + speed_mps * dt * math.cos(mid),
        y + speed_mps * dt * math.sin(mid),
        math.atan2(math.sin(yaw + yaw_rate * dt), math.cos(yaw + yaw_rate * dt)),
    )
