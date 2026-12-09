"""The SAHARA chair's flights as MANA decides them (mana_sim.sahara_flight), step by step."""

import math

from mana_sim import sahara_flight as fl

UP = fl.UP_REASONS[0]
ST = fl.FlightSettings()


class Chair:
    """Feeds a Flight with a chair that does what it is asked, in one plane."""

    def __init__(self, flight=None):
        self.f = flight or fl.Flight()
        self.t, self.x, self.yaw, self.pitch, self.status = 0.0, 0.0, 0.0, 0.0, "DRIVE"
        self.speed = 0.0
        self.plan = None

    def step(self, driver=(0.3, 0.0), request=(fl.WHEELS, False, "Level"), held=False, dt=0.1):
        s = fl.Sensed(
            now=self.t,
            driver=driver,
            request=request,
            status=self.status,
            pitch=self.pitch,
            yaw=self.yaw,
            xy=(self.x, 0.0),
            speed=self.speed,
            held=held,
            sent=self.plan.forward if self.plan else 0.0,
        )
        p = self.f.step(s)
        self.plan = p
        v = -p.forward if p.reversed else p.forward
        self.speed = v
        self.x += v * math.cos(self.yaw) * dt
        self.yaw = math.atan2(math.sin(self.yaw + p.turn * dt), math.cos(self.yaw + p.turn * dt))
        self.t += dt
        return p


def run_until(c, phase, n=2000, **kw):
    for _ in range(n):
        if c.step(**kw).phase == phase:
            return c.plan
    raise AssertionError(f"never reached {phase}, at {c.f.phase}")


def test_driving_passes_the_driver_through():
    p = Chair().step(driver=(0.5, 0.2))
    assert (p.forward, p.turn, p.mode, p.reversed, p.phase) == (0.5, 0.2, "drive", False, "drive")


def test_stairs_up_turns_round_backs_to_the_riser_and_climbs_backwards():
    c = Chair()
    tracks = (fl.TRACKS, False, UP)
    p = c.step(request=tracks)
    assert p.phase == fl.TURN and p.forward == 0.0 and p.turn != 0.0 and p.mode == "drive"
    p = run_until(c, fl.BACK, request=tracks)
    assert abs(abs(c.yaw) - math.pi) < 0.1  # turned round
    assert p.reversed and p.forward > 0.0 and p.mode == "drive"
    # the rear wheels meet the riser: the chair stops moving although asked
    for _ in range(20):
        c.step(request=tracks)
    c.speed = 0.0
    c.x_lock = c.x
    for _ in range(40):
        p = c.step(request=tracks)
        c.speed, c.x = 0.0, c.x_lock
        if p.phase == fl.DEPLOY_UP:
            break
    assert p.phase == fl.DEPLOY_UP and p.mode == "stair" and p.reversed
    c.status = "STAIR"
    p = run_until(c, fl.CLIMB, request=tracks)
    assert p.mode == "stair" and p.reversed and p.turn == 0.0
    # on the flight (14 degrees back), then level on the landing (46 back) for park_m
    c.pitch = math.radians(-14.0)
    for _ in range(30):
        p = c.step(request=tracks)
        assert p.phase == fl.CLIMB and p.forward == 0.3
    c.pitch = ST.flat_pitch_rad
    p = run_until(c, fl.TOP, request=tracks)
    assert p.mode == "drive" and p.forward == 0.0
    c.status, c.pitch = "DRIVE", 0.0
    p = run_until(c, fl.FACE)
    yaw0 = c.yaw
    p = run_until(c, fl.DRIVE)
    assert abs(abs(c.yaw - yaw0) - math.pi) < 0.15  # faces the way it was going again
    assert not p.reversed


def test_stairs_down_front_first_after_the_yes():
    c = Chair()
    down = (fl.TRACKS, False, fl.DOWN_REASON)
    p = c.step(request=down)
    assert p.phase == fl.DEPLOY_DOWN and p.mode == "stair" and p.forward == 0.0
    c.status = "STAIR"
    p = run_until(c, fl.DESCEND, request=down)
    assert not p.reversed and p.forward == 0.3 and p.turn == 0.0
    c.pitch = math.radians(-14.0)
    p = c.step(request=down)
    assert p.phase == fl.DESCEND  # the tracks still settling where it stands: not the flight yet
    c.pitch = ST.flat_pitch_rad
    for _ in range(20):
        assert c.step(request=down).phase == fl.DESCEND
    c.pitch = math.radians(-14.0)  # on, over the top edge
    c.step(request=down)
    c.pitch = ST.flat_pitch_rad
    p = run_until(c, fl.FOOT, request=down)
    assert p.mode == "drive"
    c.status, c.pitch = "DRIVE", 0.0
    p = run_until(c, fl.DRIVE)
    assert p.mode == "drive" and not p.reversed


def test_no_flight_without_the_driver_going_on_or_with_a_stop():
    assert Chair().step(driver=(0.0, 0.0), request=(fl.TRACKS, False, UP)).phase == fl.DRIVE
    assert Chair().step(request=(fl.TRACKS, True, UP)).phase == fl.DRIVE
    assert Chair().step(driver=None, request=(fl.TRACKS, False, UP)).phase == fl.DRIVE
    # wheel slip asks for tracks too, but is not a flight
    slip = (fl.TRACKS, False, "Wheel slip, changing to tracks")
    assert Chair().step(request=slip).phase == fl.DRIVE


def test_the_driver_letting_go_pauses_and_backing_away_ends_the_turn():
    c = Chair()
    c.step(request=(fl.TRACKS, False, UP))
    p = c.step(driver=(0.0, 0.0))
    assert p.phase == fl.TURN and (p.forward, p.turn) == (0.0, 0.0)
    for _ in range(int(ST.flip_s / 0.1) + 2):  # kept to, not one tick
        p = c.step(driver=(-0.2, 0.0))
    assert p.phase == fl.DRIVE and p.forward == -0.2


def test_a_held_turn_goes_round_the_other_way():
    c = Chair()
    p = c.step(request=(fl.TRACKS, False, UP))
    first = math.copysign(1.0, p.turn)
    for _ in range(int(ST.held_s / 0.1) + 2):
        p = c.step(request=(fl.TRACKS, False, UP), held=True)
    assert math.copysign(1.0, p.turn) == -first


def test_no_riser_within_back_max_turns_back_round():
    c = Chair()
    run_until(c, fl.BACK, request=(fl.TRACKS, False, UP))
    p = run_until(c, fl.FACE, request=(fl.TRACKS, False, UP))
    assert not p.reversed


def test_pitched_only_in_stair_mode_off_the_level():
    f = fl.Flight()
    assert f.pitched(math.radians(-14.0), True)
    assert not f.pitched(ST.flat_pitch_rad, True)
    assert not f.pitched(math.radians(-14.0), False)


def test_flat_on_the_landing_and_stopped_by_the_core_parks_there():
    """A short landing: the core stops the chair for its far edge before park_m; standing flat
    on the tracks it parks there (else the flight waited for distance it could not go)."""
    c = Chair()
    c.f.phase, c.status = fl.CLIMB, "STAIR"
    c.x = 1.0  # up the flight from where the climb began
    c.pitch = math.radians(-14.0)
    c.step(request=(fl.TRACKS, False, UP))
    c.pitch = ST.flat_pitch_rad
    for _ in range(5):
        c.step(request=(fl.TRACKS, False, UP))
    p = None
    for _ in range(int(ST.park_still_s / 0.1) + 3):
        p = c.step(driver=(0.3, 0.0), request=(fl.TRACKS, True, "Drop ahead, stopping"))
        c.speed = 0.0
        c.x -= 0.0
    assert p.phase == fl.TOP and p.mode == "drive"


def test_a_turn_held_both_ways_backs_away_and_tries_again():
    c = Chair()
    c.step(request=(fl.TRACKS, False, UP))
    plans = [c.step(request=(fl.TRACKS, False, UP), held=True) for _ in range(60)]
    assert any(p.forward < 0.0 and p.turn == 0.0 for p in plans)  # backed away
    assert plans[-1].phase == fl.TURN


def test_tracks_the_user_chose_follow_the_driver_both_ways():
    """The user's TRACKS (the core's manual mode): stair mode, the driver's command, MANA looking
    the way the chair goes (backwards: reversed, once asked for flip_s standing); wheels when the
    core says wheels again."""
    c = Chair()
    manual = (fl.TRACKS, False, fl.MANUAL_REASON)
    p = c.step(driver=(-0.1, 0.0), request=manual)
    assert (p.phase, p.mode, p.reversed, p.forward) == (fl.MANUAL, "stair", False, 0.0)
    for _ in range(int(ST.flip_s / 0.1) + 2):
        p = c.step(driver=(-0.1, 0.0), request=manual)
    assert (p.reversed, p.forward) == (True, 0.1)
    p = c.step(driver=(0.0, 0.0), request=manual)
    assert p.reversed and p.forward == 0.0  # standing: still looking back
    p = c.step(driver=(0.2, 0.0), request=(fl.WHEELS, False, fl.MANUAL_REASON))
    assert (p.phase, p.mode) == (fl.DRIVE, "drive")


def test_one_tick_the_other_way_does_not_turn_the_view_round():
    """Review of #388: one tick backwards, with a 0.01 m/s dead band, switched the core's direction
    and on a flight dropped the user's yes. On the tracks the view turns round only when the
    other way is asked for flip_s, the chair standing; in the gate's own flight, never."""
    c = Chair()
    manual = (fl.TRACKS, False, fl.MANUAL_REASON)
    for _ in range(int(ST.flip_s / 0.1) + 2):
        c.step(driver=(-0.1, 0.0), request=manual)
    c.speed = -0.1
    for drv in ((0.05, 0.0), (-0.1, 0.0), (0.04, 0.0), (-0.1, 0.0)):  # moving, jitter forward
        p = c.step(driver=drv, request=manual)
        c.speed = -0.1
        assert p.reversed
    # the flight the gate takes: a tick backwards only pauses it
    c = Chair()
    c.f.phase, c.status, c.pitch = fl.CLIMB, "STAIR", math.radians(-14.0)
    p = c.step(driver=(-0.2, 0.0), request=(fl.TRACKS, False, UP))
    assert (p.phase, p.reversed, p.forward) == (fl.CLIMB, True, 0.0)
    p = c.step(request=(fl.TRACKS, False, UP))
    assert (p.phase, p.reversed, p.forward) == (fl.CLIMB, True, 0.3)


def test_no_stair_mode_while_the_core_stops_or_the_gate_holds_the_chair_back():
    """Review of #388: "pushed back and not moving" is also true against a wall or a person, and
    the chair changed to stair mode while the core asked for a stop. Backing to the riser, a
    chair standing because MANA stops it, or because the gate holds it, stays on its wheels."""
    c = Chair()
    run_until(c, fl.BACK, request=(fl.TRACKS, False, UP))
    stop = (fl.TRACKS, True, "Obstacle ahead, stopping")
    for _ in range(50):
        p = c.step(request=stop)
        c.speed = 0.0
        assert p.phase == fl.BACK and p.mode == "drive"
    # the core lets it go but the gate holds it (something behind): sent 0, still no tracks
    for _ in range(50):
        c.plan = fl.Plan(0.0, 0.0, "drive", True, fl.BACK)  # what the gate sent last
        p = c.f.step(
            fl.Sensed(
                c.t,
                (0.3, 0.0),
                (fl.TRACKS, False, UP),
                "DRIVE",
                0.0,
                c.yaw,
                (c.x, 0.0),
                0.0,
                False,
                0.0,
            )
        )
        c.t += 0.1
        assert p.mode == "drive"


def test_an_edge_holds_the_forward_speed_except_on_a_flight_or_going_down():
    """Gazebo, stairs.sdf, 5 Dec: 0.4 m below the top the climb stood for good: in the frame of
    the nosings the level landing lay below the line, an edge ahead to the gate's edge check."""
    hold = fl.Flight.edge_holds_forward
    assert hold(fl.DRIVE, False) and hold(fl.FACE, False) and hold(fl.CLIMB, False)
    assert not hold(fl.CLIMB, True)  # pitched on the flight
    assert not hold(fl.DESCEND, False) and not hold(fl.DEPLOY_DOWN, False)


def test_a_turn_held_by_an_edge_moves_to_the_middle_first():
    """Gazebo, stairs.sdf, 5 Dec (v13): parked 0.2 m short of the landing's middle, turning round
    swung a corner over the top step both ways round, and it stood half turned for 220 s."""
    f = fl.Flight()
    f.phase, f.target, f.side, f.since = fl.FACE, math.pi, 1.0, 0.0

    def plan(room, held=True):
        return f.step(
            fl.Sensed(
                now=10.0,
                driver=(0.3, 0.0),
                request=(fl.WHEELS, False, "Level"),
                status="DRIVE",
                pitch=0.0,
                yaw=1.55,
                xy=(0.0, 0.0),
                speed=0.0,
                held=held,
                room=room,
            )
        )

    assert plan((0.25, 0.9)).forward == -ST.creep_mps  # the top step ahead: back to the middle
    assert plan((0.9, 0.25)).forward == ST.creep_mps
    p = plan((0.55, 0.6))  # about the middle: it turns
    assert p.forward == 0.0 and p.turn != 0.0
    assert plan((0.25, 0.9), held=False).turn != 0.0  # not held: it just turns


def test_turning_round_after_a_climb_with_no_room_is_given_up_and_said():
    """b14n (campus flight A, 5 Dec): on the landing, turning round held both ways, it stood half
    turned 35 s with nothing said. After the tries it hands over to the driver (drive)."""
    f = fl.Flight()
    f.phase, f.target, f.side, f.since = fl.FACE, math.pi, 1.0, 0.0
    t = 0.0
    p = None
    while t < 60.0 and f.phase == fl.FACE:
        p = f.step(
            fl.Sensed(
                now=t,
                driver=(0.3, 0.0),
                request=(fl.WHEELS, False, "Level"),
                status="DRIVE",
                pitch=0.0,
                yaw=1.55,
                xy=(0.0, 0.0),
                speed=0.0,
                held=True,
                room=(0.5, 0.5),
            )
        )
        t += 0.1
    assert f.phase == fl.DRIVE and p.phase == fl.DRIVE and f.gave_up_at > 0.0


def test_the_core_s_question_to_turn_round_turns_the_chair_round():
    """#401: with climb_reverse the core stops at a step up ahead and asks for the turn round
    (decision.ASK_TURN); that is when the flight turns, the turn let through after the stop."""
    from mana_core.decision import ASK_TURN

    assert set(fl.TURN_REASONS) == set(ASK_TURN.values())
    for reason in fl.TURN_REASONS:
        c = Chair()
        ask = (fl.WHEELS, True, reason)
        p = c.step(request=ask)
        assert p.phase == fl.TURN and p.forward == 0.0 and p.turn != 0.0, reason
        run_until(c, fl.BACK, request=ask)
    # not without the driver going on
    assert (
        Chair().step(driver=(0.0, 0.0), request=(fl.WHEELS, True, fl.TURN_REASONS[0])).phase
        == fl.DRIVE
    )


def test_a_turn_round_that_makes_no_headway_goes_the_other_way():
    # the host holds the turn (stairs down came into view), which the gate's view does not see
    f = fl.Flight()
    t, sides = 0.0, []
    ask = (fl.WHEELS, True, fl.TURN_REASONS[0])
    for _ in range(80):
        p = f.step(fl.Sensed(t, (0.3, 0.0), ask, "DRIVE", 0.0, 0.3, (0.0, 0.0), 0.0))
        sides.append(math.copysign(1.0, p.turn) if p.turn else 0.0)
        t += 0.1
    assert f.phase == fl.TURN and 1.0 in sides and -1.0 in sides


def test_a_turn_round_starts_away_from_an_edge_beside_the_chair():
    for edge, want in ((1.0, -1.0), (-1.0, 1.0)):
        f = fl.Flight()
        ask = (fl.WHEELS, True, fl.TURN_REASONS[0])
        p = f.step(
            fl.Sensed(0.0, (0.3, 0.0), ask, "DRIVE", 0.0, 0.3, (0.0, 0.0), 0.0, edge_side=edge)
        )
        p = f.step(fl.Sensed(0.1, (0.3, 0.0), ask, "DRIVE", 0.0, 0.3, (0.0, 0.0), 0.0))
        assert f.phase == fl.TURN and math.copysign(1.0, p.turn) == want


def test_a_late_core_request_in_manual_tracks_keeps_the_tracks_and_the_view():
    """#508: the gate passes no request once the core's is older than its watchdog. Manual
    tracks read that as wheels: one late request half way up a flight asked for drive mode
    there, and when the request came back the view turned forward though the chair was
    climbing backwards."""
    c = Chair()
    manual = (fl.TRACKS, False, fl.MANUAL_REASON)
    c.status, c.pitch = "STAIR", math.radians(-14.0)
    for _ in range(int(ST.flip_s / 0.1) + 2):
        p = c.step(driver=(-0.2, 0.0), request=manual)
    assert (p.phase, p.reversed, p.forward) == (fl.MANUAL, True, 0.2)
    p = c.step(driver=(-0.2, 0.0), request=None)  # the request late by one tick
    assert (p.phase, p.mode, p.reversed, p.forward, p.turn) == (
        fl.MANUAL,
        "stair",
        True,
        0.0,
        0.0,
    )
    p = c.step(driver=(-0.2, 0.0), request=manual)  # back again: still looking back
    assert (p.phase, p.mode, p.reversed, p.forward) == (fl.MANUAL, "stair", True, 0.2)
    # the core saying wheels still ends it
    p = c.step(driver=(0.0, 0.0), request=(fl.WHEELS, False, fl.MANUAL_REASON))
    assert (p.phase, p.mode) == (fl.DRIVE, "drive")


def test_a_paused_turn_round_goes_on_the_same_way_and_does_not_back_away():
    """#509: while the driver let go the headway and hold clocks kept running, so on going on
    the turn flipped side at once and counted a flip; two pauses backed the chair away."""
    f = fl.Flight()
    up = (fl.TRACKS, False, UP)
    t, yaw = 0.0, 0.0

    def step(driver):
        return f.step(fl.Sensed(t, driver, up, "DRIVE", 0.0, yaw, (0.0, 0.0), 0.0))

    p = step((0.3, 0.0))
    first = math.copysign(1.0, p.turn)
    for _ in range(10):  # turning, the chair following
        yaw += p.turn * 0.1
        t += 0.1
        p = step((0.3, 0.0))
    for _pause in range(2):
        for _ in range(int(ST.held_s * 2 / 0.1) + 10):  # longer than the no headway time
            t += 0.1
            assert step((0.0, 0.0)).phase == fl.TURN
        t += 0.1
        p = step((0.3, 0.0))
        assert p.phase == fl.TURN and p.forward == 0.0
        assert math.copysign(1.0, p.turn) == first
    assert f.flips == 0 and f.backoffs == 0


def test_a_turn_round_held_by_the_gate_and_paused_goes_on_the_same_way():
    """#509, the hold clock: the gate held the turn, the driver let go for longer than held_s
    with the hold still on; on going on the turn flipped side at once."""
    f = fl.Flight()
    up = (fl.TRACKS, False, UP)
    t, yaw = 0.0, 0.0

    def step(driver, held):
        return f.step(fl.Sensed(t, driver, up, "DRIVE", 0.0, yaw, (0.0, 0.0), 0.0, held=held))

    p = step((0.3, 0.0), False)
    first = math.copysign(1.0, p.turn)
    for _ in range(5):  # turning, then held by the gate
        yaw += p.turn * 0.1
        t += 0.1
        p = step((0.3, 0.0), True)
    for _ in range(int(ST.held_s / 0.1) + 5):  # let go, still held, longer than held_s
        t += 0.1
        step((0.0, 0.0), True)
    t += 0.1
    p = step((0.3, 0.0), True)
    assert p.phase == fl.TURN and math.copysign(1.0, p.turn) == first
    assert f.flips == 0


def test_one_backward_tick_long_after_another_does_not_end_the_turn():
    """#509: a single backward tick started the backing away clock, and going on never cleared
    it, so one more backward tick much later ended the turn at once, whatever flip_s said."""
    c = Chair()
    up = (fl.TRACKS, False, UP)
    c.step(request=up)
    c.step(driver=(-0.2, 0.0), request=up)
    for _ in range(50):
        c.step(request=up)
    p = c.step(driver=(-0.2, 0.0), request=up)
    assert p.phase == fl.TURN and (p.forward, p.turn) == (0.0, 0.0)
    for _ in range(int(ST.flip_s / 0.1) + 2):  # kept to, it still ends the turn
        p = c.step(driver=(-0.2, 0.0), request=up)
    assert p.phase == fl.DRIVE
