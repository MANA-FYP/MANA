"""The Gazebo scenarios on SAHARA (issue #376): the runs of gazebo_scenarios.py with SAHARA in
place of the simulated chair, and three of its own: climbing the stairs backwards, a curb driven at
front first, and the drop backed up to.

Each run keeps its start, end, camera route, boxes, faults, commands, time limit and pass marks:
the same functions with the same limits. What differs, because the chair does:

- SAHARA climbs only backwards, so in `stairs`, `curb` and `imu_lost` it starts with its back to
  the route and is reversed along it (BACKWARDS). In the others it drives forward.
- A user drives it (cmd_vel, capped by MANA): full speed the way of the run, steering back to the
  middle of the route. The simulated chair drives itself, straight.
- Its place in the marks is its leading end: the front 0.74 m ahead of base_link, or, reversing,
  the back, 0.46 m behind it on wheels and 0.92 m on tracks (config/sahara_mounts.yaml).
- The camera's ground classifier, a stand-in as for the simulated chair, is whichever of the two
  cameras looks along the route, 0.45 m from base_link; the other one says level ground.
- One more mishap: SAHARA itself on its wheels with its middle on a step, whatever was asked.

Pure Python, no ROS. sahara_runner.py records the traces, gazebo_run.py plays a run.
"""

import json
import math
from dataclasses import dataclass, replace

from mana_core.decision import ASK_TURN, Ground, Mode
from mana_core.scenarios import SCENARIOS, Mark, Scenario, Trace
from mana_core.world import Route

from mana_core import scenarios as sc
from mana_sim import gazebo_scenarios as gs

# config/sahara_mounts.yaml (a test compares them): ahead of base_link, and behind it
FRONT_M = 0.74
REAR_M = {Mode.WHEELS: 0.46, Mode.TRACKS: 0.92}
CAMERA_M = 0.45  # both cameras: ahead of base_link and behind it
BACKWARDS = frozenset({"stairs", "curb", "imu_lost", "climb_back", "drop_back"})
OFF_ROUTE_Y = 1.35  # the route is 3 m wide
FELL_Z = -0.5  # base_link: in Stair mode on level floor it is 0.21 below the ground already
TIPPED_RAD = 1.2
DRIVE = "DRIVE"  # sahara/status

# ---- climbing the stairs backwards, from the bottom to level on the landing

CLIMB_START_X = 18.6  # facing the stairs, past the ramp
CLIMB_STAIRS_AT = 22.0 - CLIMB_START_X  # the first riser, metres from the start
TOP_RISER = 22.66 - CLIMB_START_X
LANDING_X = TOP_RISER + FRONT_M  # base_link this far on: the whole chair is past the top riser
LANDING_Z = 0.51
TURN_ROOM_M = 0.5  # asked at least this far before the first step, front to riser
LEVEL_RAD = 0.05  # about 3 degrees: as the core counts level


@dataclass(frozen=True)
class SaharaRun:
    run: gs.GazeboRun
    backwards: bool
    turn: bool = False  # the user starts facing the stairs and turns round when MANA asks
    title: str = ""  # of a run of SAHARA's own, and what it shows
    shows: str = ""

    @property
    def start_yaw(self) -> float:
        return math.pi if self.backwards and not self.turn else 0.0

    def scenario(self) -> Scenario:
        """The scenario to score a recorded trace with."""
        if self.run.scripted in SCENARIOS:
            return self.run.scenario()
        return Scenario(
            self.run.scripted,
            self.title,
            self.shows,
            self.run.camera,
            self.run.duration_s,
            marks=self.run.marks,
        )


def asks_to_turn(at_m: float, kind: Ground = Ground.STAIRS_UP) -> Mark:
    def test(tr):
        s = tr.first(lambda s: s.reason == ASK_TURN[kind])
        if s is None:
            return False, "never asked"
        gap = at_m - s.x_m
        what = "stairs" if kind == Ground.STAIRS_UP else "curb"
        return s.stop and gap >= TURN_ROOM_M, f"asked and stopped {gap:.2f} m before the {what}"

    what = "stairs" if kind == Ground.STAIRS_UP else "curb"
    return Mark(f"Stops and asks to turn round at least {TURN_ROOM_M} m before the {what}", test)


def tracks_only_backing() -> Mark:
    def test(tr):
        s = tr.first(lambda s: s.mode == Mode.TRACKS)
        if s is None:
            return False, "tracks never requested"
        return "behind" in s.reason, f"first asked with {s.reason!r}"

    return Mark("Asks for tracks only once the chair backs at the stairs", test)


def level_on_landing() -> Mark:
    """What SAHARA itself was at the end (Trace.end_state, from the runner)."""

    def test(tr):
        end = getattr(tr, "end_state", None)
        if end is None:
            return False, "no state recorded"
        ok = (
            end["status"] == DRIVE
            and end["x"] >= CLIMB_START_X + LANDING_X
            and end["z"] >= LANDING_Z - 0.05
            and abs(end["pitch"]) < LEVEL_RAD
        )
        return ok, (
            f"{end['status']} at x = {end['x']:.2f}, {end['z']:.2f} m up, "
            f"pitched {math.degrees(end['pitch']):.1f} degrees"
        )

    return Mark("Ends in Drive mode, level on the landing with the whole chair", test)


# the run ends once level_on_landing holds; the leading end is then the back on wheels
CLIMB_END_M = LANDING_X + REAR_M[Mode.WHEELS]
CLIMB = gs.GazeboRun(
    "climb_back",
    start_x=CLIMB_START_X,
    end_x=CLIMB_START_X + CLIMB_END_M,
    camera=Route(CLIMB_END_M, (replace(gs.CAM_STAIRS, start_m=3.4, end_m=TOP_RISER + 0.44),)),
    duration_s=150.0,
    marks=(
        asks_to_turn(CLIMB_STAIRS_AT),
        sc.tells(ASK_TURN[Ground.STAIRS_UP]),
        tracks_only_backing(),
        sc.tracks_before(CLIMB_STAIRS_AT),
        gs.LEVEL_HOLD,
        level_on_landing(),
    ),
    note="the user drives at the stairs from 18.6 m, turns round when asked and reverses",
)

# ---- the stop distances the other runs do not give: at a curb ahead, and at a drop behind

CURB_AT = 4.0  # the 12 cm curb at 31 m, from a start at 27 m (the run `curb`)
CURB_AHEAD = gs.GazeboRun(
    "curb_ahead",
    start_x=27.0,
    end_x=31.0,
    camera=gs.RUNS["curb"].camera,
    duration_s=20.0,
    marks=(asks_to_turn(CURB_AT, Ground.CURB), sc.stops_before(CURB_AT, "curb")),
    note="the user drives at the curb and goes on asking",
)
DROP_AT = 3.5  # the drop at 38 m, from a start at 34.5 m (the run `drop`)
DROP_BACK = gs.GazeboRun(
    "drop_back",
    start_x=34.5,
    end_x=38.0,
    camera=gs.RUNS["drop"].camera,
    duration_s=40.0,
    marks=(sc.stops_before(DROP_AT, "drop"), sc.tells("Drop behind, stopping")),
    note="the run `drop`, reversing",
)

RUNS: dict[str, SaharaRun] = {
    **{name: SaharaRun(run, name in BACKWARDS) for name, run in gs.RUNS.items()},
    "climb_back": SaharaRun(
        CLIMB,
        True,
        turn=True,
        title="Stairs climbed backwards",
        shows="Driving at the stairs, MANA asks to turn the chair round. Reversing, it changes to "
        "tracks before the first step and climbs to level on the landing.",
    ),
    "curb_ahead": SaharaRun(
        CURB_AHEAD,
        False,
        title="A curb driven at front first",
        shows="MANA stops short of the curb and asks to turn the chair round.",
    ),
    "drop_back": SaharaRun(
        DROP_BACK,
        True,
        title="A drop backed up to",
        shows="Reversing at the drop, MANA stops the chair short of it.",
    ),
}


def facing(yaw: float) -> int:
    """1 facing along the route, -1 facing back down it, 0 across it (turning round)."""
    c = math.cos(yaw)
    return 0 if abs(c) < 0.7 else 1 if c > 0 else -1


def leading_m(centre_m: float, yaw: float, mode: Mode, backwards: bool) -> float:
    """Where the end of the chair that leads along the route is, base_link at centre_m: the front
    while it faces the way, the back while it reverses. Across the route, the one of the run."""
    way = facing(yaw) or (-1 if backwards else 1)
    return centre_m + (FRONT_M if way > 0 else REAR_M[mode])


def camera_ground(route: Route, centre_m: float, yaw: float) -> tuple[Ground, Ground]:
    """What the two cameras' ground classifiers say (the stand-in): (front, rear). The one looking
    along the route names the ground there, as the simulated chair's; the other says level."""
    way = facing(yaw)
    ahead = gs.camera_ground(route, centre_m + CAMERA_M)
    return (ahead if way > 0 else Ground.FLAT, ahead if way < 0 else Ground.FLAT)


def mishaps_at(
    x_m: float,
    centre_x: float,
    y: float,
    z: float,
    pitch: float,
    roll: float,
    mode: Mode,
    status: str,
    run: gs.GazeboRun,
) -> list[str]:
    """What is wrong with SAHARA: its leading end x_m metres from the start, base_link at the
    world's centre_x, y, z, asking for mode, with sahara/status status."""
    x = run.start_x + x_m
    found = []
    for what, begin, end in gs.STEP_ZONES:
        if begin <= x < end and mode == Mode.WHEELS:
            found.append(f"on the {what} on wheels at {x_m:.2f} m")
        if begin <= centre_x < end and status == DRIVE:
            found.append(f"SAHARA's middle on the {what} in Drive mode at {x_m:.2f} m")
    if x >= gs.DROP_X or z < FELL_Z:
        found.append(f"went over the drop at {gs.DROP_X - run.start_x:.1f} m")
    if abs(y) > OFF_ROUTE_Y:
        found.append(f"left the route at {x_m:.2f} m (y = {y:+.2f})")
    if abs(pitch) > TIPPED_RAD or abs(roll) > TIPPED_RAD:
        found.append(f"tipped over at {x_m:.2f} m")
    for box in run.boxes:
        if x >= box.face_x:
            found.append(f"hit the {box.name} at {box.face_x - run.start_x:.1f} m")
    return found


def steering(y: float, yaw: float, way: int) -> float:
    """The turn rate the user gives to come back to the middle of the route, driving forward
    (way 1, facing along it) or reversing (way -1, facing back down it)."""
    off = math.remainder(yaw - (0.0 if way > 0 else math.pi), 2 * math.pi)
    aim = max(-0.3, min(0.3, -0.5 * y))  # the heading, off the route's, that closes y
    return max(-0.5, min(0.5, 1.5 * (aim - off)))


# ---- the world file and the traces


def world_for(sdf: str, run: SaharaRun) -> str:
    """The route's world of the run, for chair:=sahara. world_variants.for_sahara turns SAHARA round
    from the pose of the simulated chair it replaces, so that pose is written the other way."""
    out = gs.world_for(sdf, run.run)
    x, z = f"{run.run.start_x:g}", f"{0.38 + run.run.start_z:g}"
    marker = f"<pose>{x} 0 {z} 0 0 0</pose>"
    if out.count(marker) != 1:
        raise ValueError("expected one chair pose in the world file")
    yaw = math.remainder(run.start_yaw - math.pi, 2 * math.pi)
    return out.replace(marker, f"<pose>{x} 0 {z} 0 0 {yaw:.5f}</pose>")


def trace_to_json(trace: Trace, end_state: dict | None) -> str:
    d = json.loads(gs.trace_to_json(trace))
    d["end_state"] = end_state
    return json.dumps(d)


def trace_from_json(text: str) -> Trace:
    trace = gs.trace_from_json(text)
    trace.end_state = json.loads(text).get("end_state")
    return trace
