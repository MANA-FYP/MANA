"""All round the simulated chair (allround.py): its two lidars' returns, what moves, and what the
core is told. Scans are cast here from circles (a person) and walls in the world. No ROS, no Gazebo.
"""

import math
import random

import pytest
from mana_core.decision import BEHIND, BESIDE, DecisionCore, Limits, Mount, ObstacleReport, Source
from mana_sim.frames import SENSORS
from mana_sim.host import TOP_SPEED, Host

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
    """The sensors node's work for one front scan and the rear one, without ROS: the two reports
    to the core, its decision, and what the host then does with a driver's command."""

    def __init__(self):
        self.tracker = ar.Tracker()
        self.core = DecisionCore(Limits(), SIM)
        self.host = Host()

    def scan(self, t, chair, forward, turn=0.0, driven=False, circles=(), walls=(), **kw):
        """(ahead, still, decision). kw: wheels_up, rear_seen (the rear lidar heard, default)."""
        wheels_up, rear_seen = kw.get("wheels_up", False), kw.get("rear_seen", True)
        front = cast("lidar_link", chair, circles, walls)
        band = c.nearest_in_path(front, A_MIN, INC, 0.6, 4.0, 0.1, 0.45, 0.25)
        parts = [ar.points(front, A_MIN, INC, 0.1, 12.0, "lidar_link", wheels_up)]
        if rear_seen:
            rear = cast("lidar_rear_link", chair, circles, walls)
            parts.append(ar.points(rear, A_MIN, INC, 0.3, 12.0, "lidar_rear_link", wheels_up))
        x, y, yaw = chair
        found = [
            (
                x + math.cos(yaw) * px - math.sin(yaw) * py,
                y + math.sin(yaw) * px + math.cos(yaw) * py,
                r,
            )  # fmt: skip
            for seen in parts
            for px, py, r in self.tracker.clusters(seen)
        ]
        self.tracker.update(t, found)
        xy = ar.np.concatenate([p.xy for p in parts])
        walkers = self.tracker.walkers()
        ahead, still = ar.report(band, xy, walkers, chair, forward, turn, driven, rear_seen)
        if ahead is not None:
            self.core.on_obstacle(ObstacleReport(t, 0.9, Source.LIDAR, ahead[0], ahead[2]))
        clear = (math.inf, BESIDE)  # as sensors_node sends when nothing is beside or behind
        d, label = still or clear
        self.core.on_obstacle(ObstacleReport(t, 0.9, Source.LIDAR, d, label))
        return ahead, still, self.core.tick(t)

    def drives(self, t, forward, turn):
        """What the host sends the wheels for a driver's (forward, turn) after this decision."""
        dec = self.core.decision
        c_ = self.host.update(0, dec.stop, dec.speed_limit, t, (forward, turn), self.core.still())
        return c_.wheels_mps, c_.wheels_turn


def leg(x, y, r=0.07):
    return (x, y, r)


# ---- the failures in Gazebo (review of #390)


def test_a_person_crossing_from_the_side_is_stopped_for_before_they_step_in():
    """The crossing in the city world, as measured on main: the chair going north at 0.36 m/s
    along x -2, centre at y 4.101 at 21.0 s; the person walking east at 1 m/s along y 5.5 from x
    -6 at 18 s. The front lidar's band first had them at 21.32 s, 0.19 m ahead of the tracks'
    ends; the chair stopped at 21.4 s with the ends at y 5.38, in the person's way. Seen coming,
    the chair stops with its ends at least 0.5 m short of the person's line."""
    chair = Chair()
    stopped = None
    for k in range(36):
        t = 18.0 + 0.1 * k
        y = 4.101 + 0.36 * (t - 21.0)
        person = (-6.0 + (t - 18.0), 5.5, PERSON_M)
        *_, dec = chair.scan(t, (-2.0, y, math.pi / 2), 0.3 * TOP_SPEED, circles=[person])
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
        *_, dec = chair.scan(t, (-2.0, y, math.pi / 2), 0.3 * TOP_SPEED, circles=[person])
        if dec.stop:
            break
    assert dec.stop and chair.core.still() and dec.reason == "Obstacle beside, stopping"
    assert person[0] - (-2.0 + 0.41) > 1.5


def test_someone_walking_through_the_front_of_the_footprint_holds_the_stop():
    """The drawn person in Gazebo walking through the chair 0.41 m ahead of its centre, across
    it, after the chair stopped for them: the stop held until they were out of it."""
    chair = Chair()
    for k in range(1, 12):  # 1 m/s across, from the right side to the left
        *_, dec = chair.scan(0.1 * k, (0.0, 0.0, 0.0), 0.0, circles=[(0.41, -0.6 + 0.1 * k, 0.15)])
        assert dec.stop, k  # the front lidar sees from 0.1 m: blind only 0.2 s of the way


# ---- no stop for what is not in the way


def test_a_person_walking_past_alongside_or_away_is_no_stop():
    chair = Chair()
    for k in range(40):  # 0.7 m off the chair's side, going the other way at 1 m/s
        t = 0.1 * k
        y = 2.0 + 0.36 * t
        *_, dec = chair.scan(t, (0.0, y, math.pi / 2), 0.36, circles=[(-1.1, 6.0 - t, PERSON_M)])
        assert not dec.stop
    chair = Chair()
    for k in range(40):  # crossing behind the chair, away from it
        t = 0.1 * k
        y = 2.0 + 0.36 * t
        *_, dec = chair.scan(t, (0.0, y, math.pi / 2), 0.36, circles=[(-3 + t, 0.0, PERSON_M)])
        assert not dec.stop


def test_driving_through_a_doorway_and_along_a_wall_is_no_stop():
    """Still things never walk: a 1 m doorway 3 m ahead, walls along both sides of the way in, a
    post beside it. The jambs are a narrow passage, never a stop (#308)."""
    walls = [((-3.0, 4.0), (-0.5, 4.0)), ((0.5, 4.0), (3.0, 4.0)),
             ((-0.75, -2.0), (-0.75, 3.0)), ((0.75, 4.0), (0.75, 9.0))]  # fmt: skip
    chair = Chair()
    for k in range(80):
        t = 0.1 * k
        ahead, still, dec = chair.scan(
            t, (0.0, 0.36 * t, math.pi / 2), 0.36, circles=[(1.4, 2.0, 0.1)], walls=walls
        )
        assert not dec.stop, (t, ahead, still)
    assert not chair.tracker.walkers()


def test_still_walls_are_no_walkers_while_the_chair_turns_on_the_spot():
    """Review of #395, finding 7: turning, the end of a scan swept over still walls, the piece in
    view grew, its middle moved, and it met the chair as a walker. A room, the chair turning on
    the spot at 0.5 rad/s for 6 s: no walker, no stop."""
    corners = [(-3.0, -2.0), (4.0, -2.0), (4.0, 3.0), (-3.0, 3.0)]
    room = list(zip(corners, corners[1:] + corners[:1], strict=True))
    room += [((1.5, 1.2), (2.4, 1.2)), ((-2.0, -1.0), (-2.0, 0.2))]
    for x0, y0 in ((0.0, 0.0), (0.5, 0.4), (-0.6, 0.3)):
        chair = Chair()
        for k in range(60):
            t = 0.1 * k
            ahead, still, dec = chair.scan(
                t, (x0, y0, 0.5 * t), 0.0, circles=[(1.8, -1.2, 0.1)], walls=room
            )
            assert not chair.tracker.walkers(), (x0, y0, t)


def random_walls(seed):
    """3 to 7 still walls, 0.5 to 4 m long, none nearer the chair's centre than 1.9 m."""
    rng = random.Random(seed)
    walls = []
    for _ in range(rng.randint(3, 7)):
        while True:
            x, y, a = rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(0, math.pi)
            n = rng.uniform(0.5, 4.0)
            p, q = (x, y), (x + n * math.cos(a), y + n * math.sin(a))
            along = [
                (p[0] + (q[0] - p[0]) * i / 20, p[1] + (q[1] - p[1]) * i / 20) for i in range(21)
            ]
            if min(math.hypot(*xy) for xy in along) > 1.9:
                break
        walls.append((p, q))
    return walls


@pytest.mark.parametrize("seed, rate", [(12, 0.5), (15, 0.5), (25, 0.5), (12, 1.0), (25, 1.0)])
def test_a_wall_seen_at_a_slant_is_no_walker_while_turning(seed, rate):
    """Review of #395, the rest of finding 7: a wall seen at a slant gives returns more than
    0.2 m apart, each its own one-return cluster, and as the chair turned they slid along it at
    0.3 to 0.6 m/s. In these scenes (of 30) there were 4 to 29 scans with such a walker."""
    walls = random_walls(seed)
    chair = Chair()
    for k in range(40):
        chair.scan(0.1 * k, (0.0, 0.0, rate * 0.1 * k), 0.0, walls=walls)
        assert not chair.tracker.walkers(), k


# ---- a turn or a reverse that would meet something


def test_a_turn_on_the_spot_that_would_swing_a_corner_into_someone_is_held():
    person = [(0.9, 0.75, PERSON_M)]  # standing by the front left corner, the chair facing +x
    _, still, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.5, True, circles=person)
    assert still == (pytest.approx(ar.LIDAR_TO_FRONT_M), BESIDE)  # 0 m from the front
    chair = Chair()
    chair.scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.5, True, circles=person)
    *_, dec = chair.scan(0.1, (0.0, 0.0, 0.0), 0.0, 0.5, True, circles=person)
    assert dec.stop and chair.core.still() and chair.drives(0.1, 0.0, 0.5) == (0.0, 0.0)
    assert Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, -0.5, True, circles=person)[1] is None
    assert Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.5, False, circles=person)[1] is None


def test_a_reverse_into_someone_behind_is_held_and_driving_on_is_not():
    person = [(-1.7, 0.0, PERSON_M)]  # 0.4 m behind the tracks' rear ends
    _, still, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), -0.3, 0.0, True, circles=person)
    assert still[1] == BEHIND
    chair = Chair()
    chair.scan(0.0, (0.0, 0.0, 0.0), -0.3, 0.0, True, circles=person)
    *_, dec = chair.scan(0.1, (0.0, 0.0, 0.0), -0.3, 0.0, True, circles=person)
    assert dec.stop and chair.core.still() and dec.reason == "Obstacle behind, stopping"
    assert Chair().scan(0.0, (0.0, 0.0, 0.0), 0.3, 0.0, True, circles=person)[1] is None


def test_something_close_ahead_does_not_hide_someone_behind():
    """Finding 1: a person behind at (-1.5, 0) while reversing, and a thing at (0.9, 0) ahead
    inside the tracks' length. On c6977d3 the one report was "Obstacle ahead", still false, and
    the host reversed at 0.3 m/s into the person. Kept apart: still, and the host stands."""
    things = [(-1.5, 0.0, PERSON_M), (0.9, 0.0, 0.1)]
    chair = Chair()
    for k in range(2):
        ahead, still, dec = chair.scan(0.1 * k, (0.0, 0.0, 0.0), -0.3, 0.0, True, circles=things)
    assert ahead[2] == "" and still[1] == BEHIND
    assert dec.stop and chair.core.still()
    assert chair.drives(0.2, -0.3, 0.0) == (0.0, 0.0)


def test_a_walker_ahead_does_not_hide_one_coming_at_the_side():
    """Finding 1, second form: meeting() gave only the first walker. One crossing ahead and one
    walking at the left side of a chair turning on the spot: the side one is told, beside."""
    chair = Chair()
    for k in range(20):
        t = 0.1 * k
        people = [(3.0, -2.0 + t, PERSON_M), (0.0, 3.5 - t, PERSON_M)]
        ahead, still, dec = chair.scan(t, (0.0, 0.0, 0.0), 0.0, 0.3, True, circles=people)
        if still is not None and still[1] == BESIDE:
            break
    assert still is not None and still[1] == BESIDE and chair.core.still()


@pytest.mark.parametrize(
    "thing", [leg(-0.95, 0.0), leg(-0.9, 0.25), leg(-0.8, 0.3), (-1.0, 0.0, 0.1)]
)
def test_inside_the_footprint_behind_the_rear_lidar_holds_the_reverse(thing):
    """Finding 2: a leg between the rear tracks gave no report, standing or reversing."""
    for forward in (0.0, -0.3):
        _, still, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), forward, 0.0, True, circles=[thing])
        assert still is not None and still[1] == BEHIND, forward


@pytest.mark.parametrize("x", [-1.0, -0.85, -0.7])
def test_someone_pressed_against_the_rear_tracks_holds_a_standing_chair(x):
    _, still, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.0, True, circles=[(x, 0.5, 0.1)])
    assert still is not None and still[1] == BEHIND


@pytest.mark.parametrize("x", [0.32, -0.32])
def test_a_leg_where_a_wheel_is_on_tracks_is_kept_on_wheels(x):
    """Finding 2: the wheel filter took a 0.05 m leg at a wheel's place in wheels mode too."""
    thing = [leg(x, 0.35, 0.025)]
    _, still, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.0, True, circles=thing)
    assert still is not None and still[1] == BESIDE
    _, still, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.0, True, circles=thing, wheels_up=True)
    assert still is None


def test_a_turn_further_into_someone_against_the_front_is_held():
    """Finding 3: a leg inside the footprint at (0.65, 0.38), or a 0.2 m round pressed into the
    left side at (0.8, 0.45) or (0.5, 0.5): the turn to the left took the corner further in."""
    for thing in (leg(0.65, 0.38), (0.8, 0.45, 0.1), (0.5, 0.5, 0.1)):
        chair = Chair()
        _, still, dec = chair.scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.5, True, circles=[thing])
        assert still is not None and still[1] == BESIDE, thing
        assert dec.stop and chair.drives(0.0, 0.0, 0.5) == (0.0, 0.0), thing


def test_beside_a_wall_or_in_a_doorway_the_chair_can_still_back_out():
    """Finding 4: along a wall 0.14 m from the wheels, or in a 1.0 or 1.1 m doorway, a straight
    reverse was held, and with a post ahead the chair could not move at all. A straight reverse is
    free; a turn on the spot in the doorway would swing the ends into the jambs and is held."""
    one_wall = [((-3.0, 0.55), (3.0, 0.55))]
    for width in (1.0, 1.1):
        door = [((-3.0, width / 2), (3.0, width / 2)), ((-3.0, -width / 2), (3.0, -width / 2))]
        for walls in (one_wall, door):
            post = [(1.6, 0.0, 0.1)]
            chair = Chair()
            ahead, still, dec = chair.scan(0.0, (0.0, 0.0, 0.0), -0.3, 0.0, True, post, walls)
            assert still is None and dec.stop and not chair.core.still(), (width, walls)
            assert chair.drives(0.0, -0.3, 0.0) == (-0.3, 0.0)
        _, still, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.5, True, walls=door)
        assert still is not None and still[1] == BESIDE


def test_a_slight_turn_while_driving_on_leaves_things_ahead_to_the_band():
    """Finding 5: the forward part of a turn's arc made a wall 0.65 m past the front tracks, a
    1.0 m doorway and the first risers of a flight "beside" at 0 m, which took them from the step
    rules. Only the turn on the spot and the reverse are swept."""
    wall = [((1.75, -2.0), (1.75, 2.0))]
    ahead, still, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), 0.36, 0.02, True, walls=wall)
    assert (
        still is None
        and ahead[2] == ""
        and ahead[0] - ar.LIDAR_TO_FRONT_M == pytest.approx(0.65, abs=0.02)
    )
    # stopped 0.5 m from a wall, turning with the stick also forward: stopped, the host drives no
    # forward, and sensors_node sweeps the turn alone (forward 0)
    near = [((1.6, -2.0), (1.6, 2.0))]
    assert Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.3, True, walls=near)[1] is None
    door = [((-3.0, 0.5), (3.0, 0.5)), ((-3.0, -0.5), (3.0, -0.5))]
    assert Chair().scan(0.0, (0.0, 0.0, 0.0), 0.36, 0.02, True, walls=door)[1] is None
    risers = [((1.2 + 0.1 * k, -1.0), (1.2 + 0.1 * k, 1.0)) for k in range(5)]
    assert Chair().scan(0.0, (0.0, 0.0, 0.0), 0.36, 0.05, True, walls=risers)[1] is None


def test_turning_away_from_a_wall_while_driving_on_is_free():
    """Re-review of #395, C: a wall 0.45 m off the right wheels, forward 0.36 m/s and turning left
    at 0.3 rad/s, away from it, was held as beside: the turn was swept as if on the spot, which
    swings the rear out, while the arc driven leaves about 0.13 m. The arc asked for is swept now;
    turning on the spot there, or driving on with a turn into a post at the front corner, is
    still held."""
    wall = [((-3.0, -0.86), (3.0, -0.86))]
    assert Chair().scan(0.0, (0.0, 0.0, 0.0), 0.36, 0.3, True, walls=wall)[1] is None
    assert Chair().scan(0.0, (0.0, 0.0, 0.0), 0.0, 0.3, True, walls=wall)[1][1] == BESIDE
    post = [(1.2, 0.6, 0.1)]
    assert Chair().scan(0.0, (0.0, 0.0, 0.0), 0.36, 0.5, True, circles=post)[1][1] == BESIDE


def test_a_silent_rear_lidar_holds_the_reverse_and_the_turn():
    """Finding 8: with no fresh rear scan, the reverse was allowed as if nothing were behind."""
    for forward, turn in ((-0.3, 0.0), (0.0, 0.5)):
        _, still, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), forward, turn, True, rear_seen=False)
        assert still is not None and still[1] == BEHIND
    _, still, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), 0.3, 0.0, True, rear_seen=False)
    assert still is None  # straight on: the front lidar sees the way


# ---- the chair's own parts


def test_someone_against_the_chairs_side_holds_it_while_they_are_there():
    """Beside the seat, inside the footprint (the wheels reach 0.41 m out): a person pressed
    against the chair, or the drawn person walking through it in Gazebo. Standing still, with no
    driver: still a stop, and the turn and the reverse held."""
    chair = Chair()
    for k in range(10):
        _, still, dec = chair.scan(0.1 * k, (0.0, 0.0, 0.0), 0.0, circles=[(0.0, 0.5, PERSON_M)])
    assert still[1] == BESIDE and dec.stop and chair.core.still()
    assert chair.scan(1.0, (0.0, 0.0, 0.0), 0.0)[:2] == (None, None)


def test_stairs_reaching_in_between_the_tracks_are_not_someone_beside():
    """At the foot of a flight the tracks' ends reach under it, and the risers at the lidars'
    height are inside the footprint ahead: unlabelled, for the band and the core's step rules."""
    risers = [((0.8 + 0.3 * k, -1.0), (0.8 + 0.3 * k, 1.0)) for k in range(6)]
    ahead, still, _ = Chair().scan(0.0, (0.0, 0.0, 0.0), 0.36, walls=risers)
    assert ahead is not None and ahead[2] == "" and still is None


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
        ahead, still, dec = chair.scan(0.1 * k, (dx, 0.0, 0.0), 0.36, walls=sides, wheels_up=True)
    assert (ahead, still) == (None, None) and not dec.stop


def test_the_seat_between_the_lidars_is_never_a_return():
    # the rear lidar looking forward (pi from its own straight ahead): 0.31 and 0.5 m are over the
    # seat, 2 m is past the chair's front
    seen = ar.points([0.31, 0.5, 2.0], math.pi, 0.0, 0.3, 12.0, "lidar_rear_link")
    assert len(seen.xy) == 1 and seen.xy[0][0] == pytest.approx(1.55)
    assert seen.cut[0]  # next to the seat's cut and the end of the scan
