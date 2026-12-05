"""All round the simulated chair (allround.py): its two lidars' returns, what moves, and what the
core is told. Scans are cast here from circles (a person) and walls in the world. No ROS, no Gazebo.
"""

import math

import pytest
from mana_core.decision import BEHIND, BESIDE, DecisionCore, Limits, Mount, ObstacleReport, Source
from mana_sim.frames import SENSORS
from mana_sim.host import TOP_SPEED

from mana_sim import allround as ar
from mana_sim import converters as c

N, A_MIN = 270, -2.3562  # the model's lidars: 270 returns over 270 degrees
INC = 2 * -A_MIN / (N - 1)
# config/core.yaml's; with no ground reports the core goes at the slow speed, as in the runs
SIM = Mount(front_wheels_m=0.47, front_tracks_m=1.1, lidar_m=0.4, top_mps=1.2, reaction_s=0.5,
            decel_mps2=3.0, ground_sensors=2)  # fmt: skip
PERSON_M = 0.2  # what the lidar sees of a person: about a 0.4 m round


def cast(frame, chair, circles=(), walls=()):
    """The ranges of the lidar on `frame` of a chair at (x, y, yaw), of circles (x, y, r) and
    walls ((x1, y1), (x2, y2)) in the world."""
    x0, y0, _z, _r, _p, yaw0 = SENSORS[frame]
    cx, cy, cyaw = chair
    lx = cx + math.cos(cyaw) * x0 - math.sin(cyaw) * y0
    ly = cy + math.sin(cyaw) * x0 + math.cos(cyaw) * y0
    out = []
    for i in range(N):
        a = cyaw + yaw0 + A_MIN + i * INC
        dx, dy = math.cos(a), math.sin(a)
        best = math.inf
        for px, py, r in circles:
            fx, fy = lx - px, ly - py
            b = fx * dx + fy * dy
            disc = b * b - (fx * fx + fy * fy - r * r)
            if disc >= 0 and -b - math.sqrt(disc) > 0:
                best = min(best, -b - math.sqrt(disc))
        for (ax, ay), (bx, by) in walls:
            ex, ey = bx - ax, by - ay
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            t = ((ax - lx) * ey - (ay - ly) * ex) / den
            u = ((ax - lx) * dy - (ay - ly) * dx) / den
            if t > 0 and 0 <= u <= 1:
                best = min(best, t)
        out.append(best if best <= 12.0 else math.inf)
    return out


class Chair:
    """The sensors node's work for one front scan and the rear one, without ROS."""

    def __init__(self):
        self.tracker = ar.Tracker()
        self.core = DecisionCore(Limits(), SIM)

    def scan(self, t, chair, forward, turn=0.0, driven=False, circles=(), walls=()):
        front = cast("lidar_link", chair, circles, walls)
        rear = cast("lidar_rear_link", chair, circles, walls)
        band = c.nearest_in_path(front, A_MIN, INC, 0.6, 4.0, 0.1, 0.45, 0.25)
        parts = [ar.points(front, A_MIN, INC, 0.1, 12.0, "lidar_link")]
        parts.append(ar.points(rear, A_MIN, INC, 0.3, 12.0, "lidar_rear_link"))
        x, y, yaw = chair
        found = [
            (
                x + math.cos(yaw) * px - math.sin(yaw) * py,
                y + math.sin(yaw) * px + math.cos(yaw) * py,
                r,
            )  # fmt: skip
            for xy, ranges in parts
            for px, py, r in self.tracker.clusters(xy, ranges)
        ]
        self.tracker.update(t, found)
        xy = ar.np.concatenate([p[0] for p in parts])
        got = ar.report(band, xy, self.tracker.walkers(), chair, forward, turn, driven)
        if got is not None:
            self.core.on_obstacle(ObstacleReport(t, 0.9, Source.LIDAR, got[0], got[2]))
        return got, self.core.tick(t)


def test_a_person_crossing_from_the_side_is_stopped_for_before_they_step_in():
    """The crossing in the city world (review of #390), as measured on main: the chair going north
    at 0.36 m/s along x -2, centre at y 4.101 at 21.0 s; the person walking east at 1 m/s along y
    5.5 from x -6 at 18 s. The front lidar's band first had them at 21.32 s, 0.19 m ahead of the
    tracks' ends; the chair stopped at 21.4 s with the ends at y 5.38, in the person's way. Seen
    coming, the chair stops with its ends at least 0.5 m short of the person's line."""
    chair = Chair()
    stopped = None
    for k in range(36):
        t = 18.0 + 0.1 * k
        y = 4.101 + 0.36 * (t - 21.0)
        person = (-6.0 + (t - 18.0), 5.5, PERSON_M)
        _, dec = chair.scan(t, (-2.0, y, math.pi / 2), 0.3 * TOP_SPEED, circles=[person])
        if dec.stop:
            stopped = (t, y)
            break
    assert stopped is not None
    tips_at_rest = stopped[1] + 1.1 + SIM.travel_m(0.3)
    assert tips_at_rest <= 5.5 - 0.5
    assert dec.reason == "Obstacle ahead, stopping" and not chair.core.still()


def test_a_person_walking_at_the_chairs_side_stops_it_and_holds_the_turn_too():
    """The chair across the person's line (its centre on it) as they come back west at 1 m/s
    along it: on main the core did not slow or stop. Seen coming, it stops while they are still
    more than 1.5 m off its side, and the host is told to hold its turn and reverse too."""
    chair = Chair()
    for k in range(40):
        t = 0.1 * k
        y = 5.0 + 0.36 * t
        person = (3.0 - t, 5.5, PERSON_M)
        _, dec = chair.scan(t, (-2.0, y, math.pi / 2), 0.3 * TOP_SPEED, circles=[person])
        if dec.stop:
            break
    assert dec.stop and chair.core.still() and dec.reason == "Obstacle beside, stopping"
    assert person[0] - (-2.0 + 0.41) > 1.5


def test_a_person_walking_past_alongside_or_away_is_no_stop():
    chair = Chair()
    for k in range(40):  # 0.7 m off the chair's side, going the other way at 1 m/s
        t = 0.1 * k
        y = 2.0 + 0.36 * t
        got, dec = chair.scan(t, (0.0, y, math.pi / 2), 0.36, circles=[(-1.1, 6.0 - t, PERSON_M)])
        assert not dec.stop
    chair = Chair()
    for k in range(40):  # crossing behind the chair, away from it
        t = 0.1 * k
        y = 2.0 + 0.36 * t
        got, dec = chair.scan(t, (0.0, y, math.pi / 2), 0.36, circles=[(-3 + t, 0.0, PERSON_M)])
        assert not dec.stop


def test_driving_through_a_doorway_and_along_a_wall_is_no_stop():
    """Still things never walk: a 1 m doorway 3 m ahead, walls along both sides of the way in, a
    post beside it. The jambs are a narrow passage, never a stop (#308)."""
    walls = [((-3.0, 4.0), (-0.5, 4.0)), ((0.5, 4.0), (3.0, 4.0)),
             ((-0.75, -2.0), (-0.75, 3.0)), ((0.75, 4.0), (0.75, 9.0))]  # fmt: skip
    chair = Chair()
    for k in range(80):
        t = 0.1 * k
        got, dec = chair.scan(t, (0.0, 0.36 * t, math.pi / 2), 0.36, circles=[(1.4, 2.0, 0.1)],
                              walls=walls)  # fmt: skip
        assert not dec.stop, (t, got)
    assert not chair.tracker.walkers()


def test_a_turn_on_the_spot_that_would_swing_a_corner_into_someone_is_held():
    person = [(0.9, 0.75, PERSON_M)]  # standing by the front left corner, the chair facing +x
    left, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.5, True, circles=person)
    assert left[2] == BESIDE and left[0] == pytest.approx(ar.LIDAR_TO_FRONT_M)  # 0 m from the front
    chair = Chair()
    chair.scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.5, True, circles=person)
    _, dec = chair.scan(0.1, (0.0, 0.0, 0.0), 0.0, 0.5, True, circles=person)
    assert dec.stop and chair.core.still()
    right, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, -0.5, True, circles=person)
    assert right is None  # the other way swings the front corner away
    assert Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.5, False, circles=person)[0] is None


def test_a_reverse_into_someone_behind_is_held_and_driving_on_is_not():
    person = [(-1.7, 0.0, PERSON_M)]  # 0.4 m behind the tracks' rear ends
    back, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), -0.3, 0.0, True, circles=person)
    assert back[2] == BEHIND
    chair = Chair()
    chair.scan(0.0, (0.0, 0.0, 0.0), -0.3, 0.0, True, circles=person)
    _, dec = chair.scan(0.1, (0.0, 0.0, 0.0), -0.3, 0.0, True, circles=person)
    assert dec.stop and chair.core.still() and dec.reason == "Obstacle behind, stopping"
    assert Chair().scan(0.0, (0.0, 0.0, 0.0), 0.3, 0.0, True, circles=person)[0] is None


def test_someone_against_the_chairs_side_holds_it_while_they_are_there():
    """Beside the seat, inside the footprint (the wheels reach 0.41 m out): a person pressed
    against the chair, or the drawn person walking through it in Gazebo. Standing still, with no
    driver: still a stop, and the turn and the reverse held."""
    chair = Chair()
    for k in range(10):
        got, dec = chair.scan(0.1 * k, (0.0, 0.0, 0.0), 0.0, circles=[(0.0, 0.5, PERSON_M)])
    assert got[2] == BESIDE and dec.stop and chair.core.still()
    got, dec = chair.scan(1.0, (0.0, 0.0, 0.0), 0.0)
    assert got is None


def test_stairs_reaching_in_between_the_tracks_are_not_someone_beside():
    """At the foot of a flight the tracks' ends reach under it, and the risers at the lidars'
    height are inside the footprint ahead: the band and the core's step rules read them (in
    Gazebo the route's stairs held the chair there for good when they counted)."""
    risers = [((0.8 + 0.3 * k, -1.0), (0.8 + 0.3 * k, 1.0)) for k in range(6)]
    got, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), 0.36, walls=risers)
    assert got is not None and got[2] == ""


def test_someone_walking_through_the_front_of_the_footprint_holds_the_stop():
    """The drawn person in Gazebo walking through the chair 0.41 m ahead of its centre, across
    it, after the chair stopped for them: the stop held until they were out of it."""
    chair = Chair()
    for k in range(1, 12):  # 1 m/s across, from the right side to the left
        got, dec = chair.scan(0.1 * k, (0.0, 0.0, 0.0), 0.0, circles=[(0.41, -0.6 + 0.1 * k, 0.15)])
        assert dec.stop, k  # the front lidar sees from 0.1 m: blind only 0.2 s of the way


def test_the_wheels_lifted_on_tracks_are_the_chair_not_someone_beside():
    """On tracks the wheels rise into the lidars' plane, inside the footprint beside the seat: in
    Gazebo the chair stopped for them for good ("Obstacle beside") on the route's stairs."""

    def wheel(x, y):  # the slice of a wheel 0.03 m under its top: 0.18 m long, 0.06 m wide
        a, b, c, d = (
            (x - 0.09, y - 0.03),
            (x + 0.09, y - 0.03),
            (x + 0.09, y + 0.03),
            (x - 0.09, y + 0.03),
        )
        return [(a, b), (b, c), (c, d), (d, a)]

    chair = Chair()
    for k in range(10):
        dx = 0.036 * k
        sides = [s for x in (0.32, -0.32) for y in (0.35, -0.35) for s in wheel(x + dx, y)]
        got, dec = chair.scan(0.1 * k, (dx, 0.0, 0.0), 0.36, walls=sides)
    assert got is None and not dec.stop


def test_the_seat_between_the_lidars_is_never_a_return():
    # the rear lidar looking forward (pi from its own straight ahead): 0.31 and 0.5 m are over the
    # seat, 2 m is past the chair's front
    xy, _ = ar.points([0.31, 0.5, 2.0], math.pi, 0.0, 0.3, 12.0, "lidar_rear_link")
    assert len(xy) == 1 and xy[0][0] == pytest.approx(1.55)
