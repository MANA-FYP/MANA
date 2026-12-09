"""MANA decision core (M6): how to move, as a behaviour tree. Pure Python, no ROS.

The node feeds in the latest module reports and asks for a decision at a fixed rate. The tree
checks, highest priority first: the user's stop, safety (a drop or an obstacle close ahead), the
user's control in manual mode, then MANA's own choice of wheels or tracks and speed. Losing the
position or the alert link also slows MANA down: without them a call for help could not say where
the user is, or could not be sent.

A fault in the drive or too much current stops it; a hot motor or a nearly flat battery
slows it.

Two rules from the design: a change of motion mode needs two independent sources to agree, and a
stop needs none. Stairs going down are the one change MANA does not make on its own: it stops at
the top and goes down on tracks only after the user says yes. Reports that are too old or not
trusted enough are ignored. The thresholds are defaults, to be tuned in simulation.
"""

import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import IntEnum

import py_trees

from mana_core.proprio import ProprioDetector
from mana_core.stability import tip_margin

# Codes match the constants in mana_msgs; tests/test_decision.py checks that they stay in step.


class Source(IntEnum):
    CAMERA = 0
    DEPTH_CAMERA = 1
    LIDAR = 2
    CLASSIFIER = 3  # the ground classifier that runs on the camera image
    DETECTOR = 4  # the object detector that runs on the camera image
    # all round the footprint: a host's 3D cameras on each side and its lidar, fused by its adapter
    # (mana_sim robot_gate_node). Its distances are from the device's front already
    SURROUND = 5
    # behind a stair climber in its climbing posture (SAHARA's backrest 3D camera and levelled
    # lidar, fused by mana_sim sahara_gate_node): its distances are from the device's end already
    STAIR_REAR = 6
    # a line of downward time-of-flight beams at the device's end (as a robot vacuum's cliff
    # sensors): FLAT, or DROP with its depth for the floor going down just ahead (a step down
    # too, never CURB), without light or a camera (mana_perception proximity). Ground reports
    # only, distances from its sensor (Mount.cliff_m)
    CLIFF = 7
    # an ultrasonic ring at the device's end: the nearest echo in each cone, glass included, which
    # the 3D camera and the lidar see through (mana_perception proximity). Obstacle reports only,
    # distances from its sensor (Mount.ultrasonic_m)
    ULTRASONIC = 8


# The physical sensor behind each source. The classifier and the detector look at the camera's
# image, so for agreement they are the camera, not two more sensors.
SENSOR_OF = {Source.CLASSIFIER: Source.CAMERA, Source.DETECTOR: Source.CAMERA}


class PositionSource(IntEnum):
    GPS = 0
    LIDAR_MAP = 1
    ODOMETRY = 2


class Link(IntEnum):
    WIFI = 0
    BLUETOOTH = 1


class PresenceSource(IntEnum):
    WIFI_CSI = 0  # a person sensed from a Wi-Fi link's channel state (#194)


class SoundKind(IntEnum):
    SIREN = 0  # an emergency vehicle's siren
    HORN = 1  # a vehicle horn


class Ground(IntEnum):
    FLAT = 0
    RAMP = 1
    STAIRS_UP = 2
    STAIRS_DOWN = 3
    CURB = 4
    DROP = 5
    UNKNOWN = 255


class Command(IntEnum):
    STOP = 0
    GO = 1
    LEFT = 2
    RIGHT = 3
    SPEED_UP = 4
    SLOW_DOWN = 5
    YES = 6
    NO = 7
    AUTOMATIC = 8
    MANUAL = 9
    WHEELS = 10
    TRACKS = 11


class Mode(IntEnum):
    WHEELS = 0
    TRACKS = 1


class Priority(IntEnum):
    INFO = 0
    WARNING = 1
    URGENT = 2


STEPS = {Ground.STAIRS_UP, Ground.STAIRS_DOWN, Ground.CURB}
HOLD_TRACKS_FOR = {Ground.STAIRS_UP, Ground.CURB}  # not stairs down: the core asks before those
# while the slides move after a change to wheels, the 3D camera read the chair's own tracks as a
# curb at the front (Gazebo, 30 November: at 0 m, out of flat ground, a mode change every 0.8 s):
# a step up this near that the 3D camera did not see come in from further out may be the slides
SELF_READ_M = 0.3
FLIGHT_RUN_M = 1.0  # level this far on from the yes, stairs down elsewhere are not its flight
FLIGHT_SLACK_M = 0.2  # the travelled distance is an estimate, from the speeds allowed
LIDAR_ON_STEPS_M = 0.3  # a lidar obstacle this little nearer than the step's start is the step
# a change reported this far past where its sensor saw the ground end is behind a hole: the 3D
# camera's reader counts this much missing ground as a drop (depth.Settings.hole_m)
HOLE_M = 0.3
NO_GROUND = "Ground sensors not available, slowing down"
# the 3D camera is the one sensor that sees a drop: without it the rest cannot tell level ground
# from an edge (the camera's classifier has no drops, the lidar's plane is above the ground)
NO_DEPTH = "Cannot see the ground ahead, slowing down"
# and once the ground it last saw is used up (D20): forward would be onto ground no sensor has seen
BLIND_STOP = "Cannot see the ground ahead, stopping"
WAITING = "Waiting for the ground sensors"  # then which are up, as _waiting_reason says
SENSOR_NAMES = {
    Source.CAMERA: "the camera",
    Source.DEPTH_CAMERA: "the 3D camera",
    Source.LIDAR: "the lidar",
    Source.CLIFF: "the cliff sensor",
}
DRIVE_FAULT = "Drive fault, stopping"
OVERLOAD_ON_FLIGHT = "Motor overloaded, slowing down"
MOTOR_HOT = "Motor too hot, slowing down"
BATTERY_CRITICAL = "Battery very low, slowing down"
# no number, so that it is told once and not at each percent
BATTERY_LOW = "Battery low, charge soon"
SPEED_STEP = 0.25  # how much one "up" or "down" changes the speed in manual mode
ASK_DOWN = "Stairs down ahead. Say yes to go down on tracks"
STEP_STOP = "Step ahead, stopping"
UNSURE = "Uncertain ground ahead, slowing down"  # a drop that one cue alone says, far enough off
# Limits.climb_reverse: what is asked at a step up two sensors see ahead (#376)
ASK_TURN = {
    Ground.STAIRS_UP: "Stairs ahead. Turn the chair round to climb them backwards",
    Ground.CURB: "Curb ahead. Turn the chair round to climb it backwards",
}
BUMP_SLOW = "Bumped something, slowing down"  # the front met a riser that no sensor saw (D17)
SOMEONE_NEAR = "Someone may be near"  # sensed by Wi-Fi, not seen; then where, if known
# a siren or a horn heard (#47): it has no distance, so it only slows; which way, when it is known
SOUND_NAMES = {SoundKind.SIREN: "siren", SoundKind.HORN: "horn"}
TIP_STOP = "Tipping risk, stopping"
TIP_STAIRS = "Tipping risk on the stairs, holding the slow speed"
TIP_SLOW = "Tilting, slowing down"
# the label of a return beside the device, outside its swept width but within a hand of it (a door
# jamb 0.1 m from the chair): it slows the device and never stops it
NARROW_PASSAGE = "narrow passage"
# a return alongside the device, between its back and its front, within a hand of its side (a
# person the device is passing): only SURROUND sees there. It slows the device and never stops it,
# as a narrow passage does; what would be touched is the adapter's to hold (mana_sim surround.hold).
# Not BESIDE below, which is in the way of a turn and stops the device
CLOSE_BESIDE = "close beside"
PASSING = (NARROW_PASSAGE, CLOSE_BESIDE)  # beside the path: slow for, never stop
BESIDE_SLOW = "Something close beside, slowing down"
PASSAGE_SLOW = "Narrow passage, slowing down"
DROP_REASONS = (
    "Stairs down ahead, stopping",
    "Drop ahead, stopping: ground sensors not available",
    "Drop ahead, stopping",
)
# the labels of an obstacle the device would meet turning or reversing, or of a person walking into
# its side: it stops the device as any obstacle does, and the stop also holds the turn on the spot
# and the reverse a host allows after a stop (DriveRequest.still). The simulated chair's two lidars
# see all round it (mana_sim allround.py): a person who walked at its side was not seen (#390)
BESIDE = "beside"
BEHIND = "behind"
STILL_LABELS = (BESIDE, BEHIND)
STILL_REASONS = ("Obstacle beside, stopping", "Obstacle behind, stopping")
# the label of a SURROUND report of someone or something moving into the path (mana_sim
# robot_gate's walker meeting): stopped for as any obstacle, and never taken for static structure
WALKER = "walker"


def obstacle_key(report) -> object:
    """Where a core keeps an obstacle report: the latest of each source, and a source's beside or
    behind report apart from its report ahead. Kept together, a thing close ahead replaced a person
    behind in the one report, and the reverse into them was allowed (review of #395). A sender
    clears its beside or behind report with one at an infinite distance."""
    return (report.source, "still") if report.label in STILL_LABELS else report.source


_LATCHED = {  # stop branch: the ground kinds it is held for, until their sensors clear it
    "drop": (Ground.DROP, Ground.STAIRS_DOWN),
    "lone step": (Ground.STAIRS_UP, Ground.CURB),
    "stairs down": tuple(STEPS),
    "turn round": (Ground.STAIRS_UP, Ground.CURB),
}


def _reach(r: "GroundReport") -> float:
    """How far ahead a ground report measured ground: seen_to_m; for a ramp also where it starts.
    For a step, curb, drop or stairs down, ground up to where that change begins, and no further
    than seen_to_m: the 3D camera reads the first change from its nearest ground on, so a change
    1.9 m ahead is level ground measured to 1.9 m, as a flat read to 1.9 m is. Gazebo stairs and
    curb (1 Dec): a drop at 0 m read once as the chair tipped level over the top step held the stop
    for good, the 3D camera reading level ground to the next drop or curb 1.6 to 1.9 m on."""
    if r.ground == Ground.UNKNOWN:
        return math.nan
    if r.ground not in (Ground.FLAT, Ground.RAMP):
        both = (r.distance_m, r.seen_to_m)
        return min(both) if all(math.isfinite(x) for x in both) else math.nan
    near = r.distance_m if r.ground == Ground.RAMP else math.nan
    return max((x for x in (r.seen_to_m, near) if math.isfinite(x)), default=math.nan)


EDGE_CLEAR_M = 1.0  # a held edge stop lets go when the ground is measured this far past the edge
EDGE_SPOT_M = 0.1  # or, a drop: two sensors read level ground there (DecisionCore._level_at)
# the stop branches that hold (#97)
STOPS = ("drop", "obstacle", "lone step", "stairs down", "turn round")
# an obstacle's approach is its trend over this long (at least 3 reports spanning 0.4 s); a jump
# by more than APPROACH_JUMP_M is another obstacle, and starts its trend again
APPROACH_WINDOW_S, APPROACH_SPAN_S, APPROACH_JUMP_M = 1.0, 0.4, 0.5
# close approach to static structure (CloseApproach). What the 3D camera calls structure
# (structure.py: blocked across the whole corridor, a door frame too narrow); its "obstacle" stands
# free in the path and may be a person
WALL_LABELS = ("wall", "narrow opening")
# the detector's names that never move by themselves; any other within obstacle_slow_m (a person,
# an animal, a vehicle, glass, an unsure "obstacle"), at any trust, keeps the full stop distance
# for VETO_S after it was last named
STATIONARY = ("wall", "door", "stairs", "pole")
VETO_S = 5.0
DETECTOR_LIVE_S = 1.0  # a trusted detector frame (it sends one with nothing found too) this recent
# the 3D camera's and the lidar's returns agree on a face this close along the way and across it
AGREE_M, AGREE_SIDE_M = 0.15, 0.3
# agreed this recently, the 3D camera alone carries on inside the lidar's blind zone (lidar_min_m)
# and this far past it
HANDOVER_S, BLIND_MARGIN_M = 1.0, 0.1
# behind with the ring (D21): the 3D camera's plain label for a face, which its length then
# tells from a person; and how far either side the ring's cones reach (proximity_node's rear
# face cones, 0.55 rad either side of straight behind, 0.3 rad wide)
RING_OBSTACLE = "obstacle"
RING_SPAN_RAD = 0.85
# behind with the ring, the 3D camera's track must have measured a face at least this long since
# it began (from afar): two people shoulder to shoulder read 0.91 m and three 1.3 m to SAHARA's
# rear camera, the half landing's east wall 1.6 to 2.6 m (review of #480; Gazebo, 9 Dec)
RING_FACE_M = 1.6
TURN_RAD = 0.5  # turned this far since, a face held for is no longer ahead (CloseApproach.watch)
# a face held for that neither sensor sees is gone once the 3D camera sees ground this far past it
BLIND_CLEAR_M = 0.5
# and only once that has held this long, over this many 3D camera frames, with no glass named by
# the detector for GLASS_S (the 3D camera sees through glass: a glass door reads as floor past it)
CLEAR_S, CLEAR_FRAMES, GLASS_S = 0.5, 5, 5.0
RELEASE_CRAWL_S = 1.0  # and for this long after any held face is let go, no more than the crawl
# what the core says while it holds for a face neither sensor sees any more (CloseApproach.blind)
BACK_UP = "Too close to the wall to see it, back up"
CLOSE_TO_WALL = "Close to the wall, going slowly"
# the reasons the crawl may replace: any other (a change of mode a host acts on) is kept, capped
PLAIN = (
    "Level ground",
    "Manual mode",
    "Obstacle ahead, slowing down",
    "Narrow passage, slowing down",
)


@dataclass(frozen=True)
class GroundReport:
    stamp: float  # seconds, when it was measured
    trust: float
    source: Source
    ground: Ground
    distance_m: float = math.nan  # to where the ground changes; NaN when unknown
    step_height_m: float = math.nan
    seen_to_m: float = math.nan  # how far ahead ground was measured; NaN when unknown
    relabelled: bool = False  # a drop the core takes for the stairs after a yes; never a sensor's
    # a drop only one cue says (the phone's monocular depth) is not confirmed: a walker is stopped
    # for it unconfirmed_margin_m past their own reach (_sure_stop_m), and farther out it slows with
    # "Uncertain ground ahead"
    confirmed: bool = True
    # the 3D camera's: how far ahead the device's whole width is seen clear (structure.clear_m)
    clear_m: float = math.nan


@dataclass(frozen=True)
class ObstacleReport:
    stamp: float
    trust: float
    source: Source
    distance_m: float
    label: str = ""
    # how long the straight face is that it lies on (a wall), as its 3D sensor measured it; 0 when
    # not on one or not measured: a person, a pole (mana_msgs ObstacleReport.surface_m)
    surface_m: float = 0.0
    bearing_rad: float = math.nan  # from straight ahead, positive to the left; NaN when unknown


@dataclass(frozen=True)
class MotionReport:
    stamp: float
    trust: float
    pitch_rad: float = 0.0
    roll_rad: float = 0.0
    wheel_slip: bool = False


@dataclass(frozen=True)
class PositionReport:
    stamp: float
    trust: float
    source: PositionSource
    error_m: float = math.nan  # estimated horizontal error


@dataclass(frozen=True)
class LinkReport:
    stamp: float
    trust: float
    link: Link
    connected: bool
    missed_heartbeats: int = 0  # in a row


@dataclass(frozen=True)
class PresenceReport:
    stamp: float
    trust: float
    source: PresenceSource
    present: bool
    zone: str = ""


@dataclass(frozen=True)
class SoundReport:
    """A siren or a horn heard by the audio sensors. confidence is the tagger's score for the kind
    (`trust` is the sensor's, as for every report): the rule ignores a score below its floor."""

    stamp: float
    trust: float
    kind: SoundKind
    confidence: float
    bearing_rad: float = math.nan  # 0 ahead, positive to the left; NaN when the source is unknown


@dataclass(frozen=True)
class HealthReport:
    stamp: float
    trust: float
    battery: float = math.nan  # charge left, 0 to 1; NaN when unknown
    actuator_fault: bool = False  # a motor or its driver reports a fault
    motor_hot: bool = False  # a motor is over its temperature limit
    overcurrent: bool = False  # a motor draws more than its limit (overload, a jam)

    @classmethod
    def from_msg(cls, stamp: float, m) -> "HealthReport":
        """From a mana_msgs/HealthReport. A message cannot hold NaN by default (its battery is 0.0
        until set), so the battery counts only when `battery_known` says it was measured: a
        publisher that sets only flags is not reporting an empty battery."""
        battery = m.battery if m.battery_known else math.nan
        return cls(stamp, m.trust, battery, m.actuator_fault, m.motor_hot, m.overcurrent)


@dataclass(frozen=True)
class Limits:
    min_trust: float = 0.5  # reports below this trust are ignored
    max_age_s: float = 0.5  # reports older than this are ignored
    edge_m: float = 0.5  # stop this far before a drop
    obstacle_stop_m: float = 0.8
    obstacle_slow_m: float = 2.0
    step_m: float = 2.0  # react to a step, ramp or drop this close
    # a drop one cue alone says stops a walker this far beyond their own reach (walker_reach_m plus
    # the travel at the speed): later than a confirmed drop, never inside the reach. The guarantee
    # is on the REPORTED distance and the phone's monocular depth is off by 10-15 per cent (0.3 m
    # at 2.5 m), so the margin must cover that error: 0.4 m. Set it from the conformal margin for
    # depth DROP error (#297) once the lab has numbers.
    unconfirmed_margin_m: float = 0.4
    level_rad: float = 0.05  # about 3 degrees of tilt counts as level
    # pitched nose down at least this much, the device is on a flight, not a ramp: a wheelchair
    # ramp is at most 1:12 (0.08 rad), a steep kerb ramp 1:8 (0.12 rad), and a flight of stairs
    # 0.5 rad or more (Gazebo, going down: 0.34 to 0.5 rad). Only this steep, or with the flight
    # seen within down_forget_s, does being pitched keep a yes to stairs down (review of #354)
    flight_pitch_rad: float = 0.2
    level_hold_s: float = 2.0  # level this long before going back to wheels
    # on tracks for a step or a curb, the chair stays on them this long after a sensor last
    # confirmed or still measured one: a curb seen from an oblique view flickers, and every
    # change of undercarriage moves the slides for switch_s without the chair moving
    tracks_min_s: float = 3.0
    # after wheel slip the tracks stay this long: no wheel turns on tracks, so slip cannot be seen
    # there, and tracks_min_s less the slides' switch_s gave 0.5 s of driving before the wheels
    # went back down onto the same wet floor and slipped again (Gazebo, mu 0.1: 0 of 9 runs got
    # 6 m in 60 s)
    slip_tracks_s: float = 12.0
    down_forget_s: float = 1.5  # a yes to stairs down lapses once they are out of sight this long
    # after that yes, a drop no deeper than this is those stairs (#52): passing the top edge of the
    # campus's 12-riser flight, the 3D camera saw four 0.17 m risers as one 0.69 m drop (Gazebo)
    down_drop_m: float = 0.8
    # and only while a sensor's own stairs down were seen within down_forget_s, and the drop is
    # within down_near_m of where it saw them begin, both from the sensor's own distance (second
    # and third reviews of #262): at the chair's slow speed down_forget_s alone is half a metre
    down_near_m: float = 0.3
    # after the yes, with the 3D camera blind, the front may go this far past where the stairs
    # began before the device is pitched on them (_short_of_the_flight); a device whose front
    # (front_tracks_m) reaches well past its tracks tips onto the flight later (SAHARA: 1.0)
    down_over_m: float = 0.3
    # and only this long after the yes: the tracks coming down (switch_s) and the last metre to
    # the edge. Standing blind, the yes is not kept for good (review of #417)
    down_hold_s: float = 10.0
    # a step down no taller than this is a flight's riser (as the 3D camera's reader has it): only
    # stairs down with such a step are the flight a yes was for (review of #318)
    riser_max_m: float = 0.25
    # past the top edge, the chair tipping over onto the flight (pitched nose down, riser-high
    # stairs down read within this long before), a drop deeper than a riser is the hidden risers
    # (#342; Gazebo: 0.37 to 0.74 m at 0 m within 0.12 s of the stairs, pitch 0.06 to 0.7 rad)
    tip_window_s: float = 0.5
    hold_s: float = 0.5  # a stop holds this long after its hazard was last seen (#97)
    # and a slow-down this long: one camera report coming late now and then made "Possible step
    # ahead, slowing down" and "Level ground" take turns several times a second (Gazebo)
    slow_hold_s: float = 1.0
    release_m: float = 0.1  # and while stopped, a hazard this far past its limit still counts
    answer_s: float = 2.0  # a yes this soon after the question was last asked still answers it
    slow: float = 0.3  # speed limit when slowing down, as a share of top speed
    missed_heartbeats: int = 2  # a link that missed this many heartbeats in a row cannot alert
    link_max_age_s: float = 2.5  # link and position reports come about once a second
    position_max_age_s: float = 2.5
    presence_max_age_s: float = 2.5  # Wi-Fi sensing gives a verdict for each second
    clock_back_s: float = 5.0  # a report this much older than the one held: the clock went back
    # an obstacle coming towards the device at least this fast (a person walking at it) counts
    # nearer, by how far it comes while the device stops; slower is taken for depth noise
    approach_mps: float = 0.3
    health_max_age_s: float = 2.5  # health reports come about once a second
    # sounds are scored once a second, so one verdict is current for a little over that; the
    # floors are the scores the tagger was tuned to on UrbanSound8K (docs/results.md, #47)
    sound_max_age_s: float = 2.5
    siren_min_confidence: float = 0.22
    horn_min_confidence: float = 0.08
    # a drive fault or overcurrent holds this long after it was last reported, and for good while
    # the reports are stale or missing: a pulse of overcurrent must not stop and release by turns
    fault_hold_s: float = 2.0
    battery_low: float = 0.2  # below this charge, tell the user once; nothing else changes
    battery_critical: float = 0.1  # below this, slow down so that what is left reaches a charger
    # the static tip-over margin (stability.py): below the first the device slows down, below the
    # second it stops, but not on a flight of stairs (see _tip). Placeholders, kept conservative
    # until the mechanical team gives the device's own limits; they act only where the Mount knows
    # the device's centre of mass and its support.
    margin_slow_deg: float = 15.0
    margin_stop_deg: float = 8.0
    margin_release_deg: float = 2.0  # a tipping stop holds until the margin is this much above
    # stopping-distance cap (stopping_cap_mps): the deceleration the cap plans for, and the
    # distance it keeps spare. 0.5 m/s2 is gentle on purpose: a seated rider is not thrown at it,
    # and it is below what a slow powered chair or a worn floor really gives, so the plan errs
    # towards slower. margin_m covers distance error and the device's own length of stop.
    # Next step: calibrate margin_m (conformal prediction) from distance errors in logged walks,
    # as a quantile of measured-minus-true distance; until there are such logs it is a guess.
    # brake_mps2 0: no cap. Only used when Mount.top_mps is known (speeds in m/s): with no top_mps
    # (the phone, the scripted world) the cap is off. Honest limit: on the real chair mount
    # (core.yaml: top 1.2 m/s, reaction 0.5 s, 3 m/s2) it is mostly inert. Nearer than about
    # 2.7 m the tree has already slowed or stopped, further than about 3.4 m the stop fits at full
    # speed, so it binds only for a lidar obstacle between (tests/test_stopping_cap.py pins it).
    brake_mps2: float = 0.5
    margin_m: float = 0.3
    # close approach to static structure (CloseApproach): a wall, a lift wall or a door frame
    # that both the 3D camera and the lidar see standing still is stopped for static_clear_m from
    # the front plus the travel while stopping, instead of obstacle_stop_m, at no more than the
    # crawl speed (a share of top speed) within the full stop distance. A person's own motion is
    # most of a protective distance (ISO 13855, ISO/TS 15066), a wall's is none; a safety scanner
    # adds about 0.1 m for its distance error (SICK, Leuze manuals). 0: off, everything keeps
    # obstacle_stop_m, as on the phone and the chair. SAHARA held 0.96 m off every wall without
    # it, with almost no legal move on a 2.5 m landing.
    static_clear_m: float = 0.0
    crawl: float = 0.15
    # static: over the last APPROACH_WINDOW_S its place along the way, by odometry, read no more
    # than static_nearer_m nearer than before (the sensor's noise) and within static_spread_m
    static_nearer_m: float = 0.1
    static_spread_m: float = 0.15
    # and both sensors measured it as part of a straight face at least this long
    # (ObstacleReport.surface_m), the 3D camera's reaching structure.FACE_TOP_M above the ground
    static_surface_m: float = 0.6
    # a device that climbs a step up or a curb only backwards, as SAHARA (#376): driving forward,
    # one that two sensors confirm within step_m stops it and asks to turn the chair round;
    # reversing at it changes to tracks as ever. It needs a host that reads the sensors behind
    # while it reverses (two_way.py, core_node's rear_sensors). False: no such rule.
    climb_reverse: bool = False


def stopping_cap_mps(
    d_free_m: float, t_react_s: float, brake_mps2: float, margin_m: float
) -> float:
    """The fastest forward speed v (m/s) with v*t_react + v^2/(2*brake) + margin <= d_free: the
    device, reacting for t_react_s and then braking at brake_mps2, stands still before the margin.
    0 when d_free does not leave room beyond the margin. Never negative, grows with d_free and
    falls with t_react_s, so a late report only ever lowers it."""
    room = d_free_m - margin_m
    if not room > 0.0 or not brake_mps2 > 0.0:
        return 0.0
    t = max(0.0, t_react_s)
    return brake_mps2 * (math.sqrt(t * t + 2.0 * room / brake_mps2) - t)


@dataclass(frozen=True)
class Mount:
    """Where the device's front and each sensor are, in metres ahead of one point of the device
    (the chair's centre in the simulation). Reports give distances from their sensor. The core
    turns them into distances from the front, for the current mode, so that edge_m and
    obstacle_stop_m hold from the front (#96). On tracks the chair's front is further ahead than
    on wheels. All 0: the reports already measure from the front, as the scripted world's do."""

    front_wheels_m: float = 0.0
    front_tracks_m: float = 0.0
    # the host sees all round its footprint (Source.SURROUND: 3D cameras on its sides, front
    # corners, back and low at the front, and its lidar): an obstacle stop then holds until that
    # view, which covers the front camera's blind zone, reports the path clear (_update_latch)
    surround: bool = False
    camera_m: float = 0.0  # the camera, and the classifier and detector that run on its image
    depth_camera_m: float = 0.0
    lidar_m: float = 0.0
    cliff_m: float = 0.0  # Source.CLIFF's sensor
    ultrasonic_m: float = 0.0  # Source.ULTRASONIC's sensor
    # the close approach where this way has no lidar and no detector (SAHARA's rear, D21): a face
    # its 3D camera and its ultrasonic ring both see as straight, wider than a person and standing
    # still is stopped for this far from the end, on wheels and level only, instead of
    # obstacle_stop_m (CloseApproach). 0: off, the full margin, as ahead (the lidar pairs there)
    ring_clear_m: float = 0.0
    # the lidar's minimum range: nearer than this it gives no echo, and a close approach hands
    # over to the 3D camera (CloseApproach). 0: not known
    lidar_min_m: float = 0.0
    # how high the lidar's plane is above the ground: pitched nose down going down stairs, it
    # meets the ground lidar_height_m / tan(pitch) ahead, and only a return that far is the steps
    # (review of #262). 0: not known, and the lidar is never taken for the steps there.
    lidar_height_m: float = 0.0
    # the slides take this long: until then the longer front counts. Keep it equal to the
    # `switch_s` parameter of depth_node, which reads the ground past the tracks for as long
    switch_s: float = 2.5
    # how much lower the body rides while the slides move after a change to wheels (the 3D camera
    # with it): a step up no taller than this, read at the front by that camera alone in the
    # switch_s after the change, is the chair's own ride height, not a step (_ride_dip). The
    # simulated chair dropped 0.115 m at most, with reads up to 0.13 m. 0: not known, it stops.
    ride_dip_m: float = 0.0
    # how far the chair goes after a stop is decided: at the speed it was last allowed, for
    # reaction_s, then braking at decel_mps2. A stop distance then holds where the chair stands
    # still, not where the stop was decided. 0: no allowance, as in the scripted world.
    top_mps: float = 0.0  # the host's top speed, at speed limit 1.0
    reaction_s: float = 0.0  # from a sensor frame to the wheels braking
    decel_mps2: float = 0.0
    # how many ground sensors the host has (the camera, the 3D camera): until each has reported
    # once, the core slows down, so that the first one up alone cannot set full speed (#151).
    # 0: no wait, as in the scripted world and on the phone.
    ground_sensors: int = 0
    # the host has a 3D camera, the only sensor that sees a drop: with no fresh, trusted ground
    # report from it (glare, a depth hole read as unknown, the camera gone), the core slows down,
    # in manual mode too, rather than drive on the camera's level ground alone (readiness review,
    # 25 November). False: no such wait, as in the scripted world and on the phone.
    depth_required: bool = False
    # the half-angle of the strip down the middle of the 3D camera's image whose ground it measures
    # (depth.ground_points: the middle 0.3 of the width of a 1.2 rad lens, atan(0.3 tan 0.6)):
    # with the camera gone, the device goes on only inside it (D20; review of #414)
    depth_strip_rad: float = 0.2
    # a drop, or stairs down that one sensor sees, with no distance stops as if at the edge: a
    # person walking with the phone has nothing else to tell how near it is (the stairs box needs
    # the phone's tilt), and may already be there. False: it only slows, as on the chair, whose
    # 3D camera measures it (readiness review, 25 November).
    unknown_drop_stops: bool = False
    # a person walking is not slowed by a speed limit (it is advice), so the core cannot shrink
    # their stop by slowing them: this far is added to a drop's stop distance, from the frame to
    # the person standing still. Blind cane users walk about 0.9 m/s; from a spoken stop to
    # standing still takes about 1.1 s (gait termination, PMC9953996), so about 1.0 m/s x 1.3 s
    # to hear and react, plus 0.8 m to stop: 2.1 m (docs/results.md, 26 November). Drops only (a
    # fall): an obstacle the cane meets first. 0: none, as on a chair whose limit slows it.
    walker_reach_m: float = 0.0
    # the host's own body can tell that its front met a riser (proprio.py): with a fresh bump, one
    # camera or 3D camera report of a step or curb up counts as two sensors, so the chair can change
    # to tracks when the other sensor failed. Only a chair drives on tracks, and only a host that
    # reports its speed (top_mps) can tell a bump from a hand on the frame: False, as on the phone.
    proprio_vote: bool = False
    # tip-over (stability.py): the device with its rider, from the chair's centre. All placeholders
    # until the mechanical team gives the real masses and centre of mass (docs/decisions.md, D16).
    # com_height_m 0, or no support for the mode: unknown, and the tip-over rule is off.
    com_height_m: float = 0.0  # centre of mass above the ground contact
    com_fore_m: float = 0.0  # and ahead of the chair's centre
    com_left_m: float = 0.0  # and left of it
    wheel_base_m: float = 0.0  # the wheels' contact rectangle: axle to axle
    wheel_track_m: float = 0.0  # and left wheel to right wheel
    track_length_m: float = 0.0  # the tracks' contact length, on stairs
    track_spacing_m: float = 0.0  # and the distance between the two tracks' middles

    def support_m(self, mode: Mode) -> tuple[float, float]:
        """Length and width of the support rectangle for this mode (0: unknown)."""
        if mode == Mode.TRACKS:
            return self.track_length_m, self.track_spacing_m
        return self.wheel_base_m, self.wheel_track_m

    def travel_m(self, speed_limit: float) -> float:
        """How far the chair goes at this speed limit, from a stop decided to standing still."""
        v = speed_limit * self.top_mps
        return v * self.reaction_s + (v * v / (2.0 * self.decel_mps2) if self.decel_mps2 else 0.0)

    def stop_s(self, speed_limit: float) -> float:
        """How long the chair takes, at this speed limit, from a stop decided to standing still."""
        v = speed_limit * self.top_mps
        return self.reaction_s + (v / self.decel_mps2 if self.decel_mps2 else 0.0)

    def speed_mps(self, speed_limit: float, stopped_s: float) -> float:
        """How fast the chair goes stopped_s after a stop decided at this speed limit (braking
        as above), or at the limit itself when stopped_s is negative (no stop)."""
        v = speed_limit * self.top_mps
        if stopped_s <= self.reaction_s:
            return v
        if not self.decel_mps2:
            return 0.0
        return max(0.0, v - self.decel_mps2 * (stopped_s - self.reaction_s))

    def ahead_of_sensor(
        self, source: Source, mode: Mode, switching: bool, body: bool = False
    ) -> float:
        """How far the front is ahead of the sensor of this source. body: the front an obstacle
        meets, whatever sticks out furthest: on wheels the simulated chair's lifted tracks still
        reach front_tracks_m (they lift, they do not fold), so it stopped with their tip 0.2 m
        from a glass door (#240). The ground is met where the wheels or tracks touch it."""
        front = {Mode.WHEELS: self.front_wheels_m, Mode.TRACKS: self.front_tracks_m}
        at = max(front.values()) if switching or body else front[mode]
        return at - self.sensor_m(source)

    def sensor_m(self, source: Source) -> float:
        """How far the sensor of this source is ahead of the device's own point."""
        return {
            Source.CAMERA: self.camera_m,
            Source.DEPTH_CAMERA: self.depth_camera_m,
            Source.LIDAR: self.lidar_m,
            Source.CLIFF: self.cliff_m,
            Source.ULTRASONIC: self.ultrasonic_m,
            # measured from the front that meets an obstacle already
            Source.SURROUND: max(self.front_wheels_m, self.front_tracks_m),
            Source.STAIR_REAR: max(self.front_wheels_m, self.front_tracks_m),
        }[SENSOR_OF.get(source, source)]

    def front_m(self, mode: Mode, switching: bool, body: bool = False) -> float:
        """How far the front is ahead of the device's own point (its centre): the one a report's
        distance is measured from once the core has it (ahead_of_sensor)."""
        front = {Mode.WHEELS: self.front_wheels_m, Mode.TRACKS: self.front_tracks_m}
        return max(front.values()) if switching or body else front[mode]

    def tip_lead_m(self, mode: Mode, switching: bool) -> float:
        """How far the tracks' tip is ahead of the front the reports are measured from. On wheels
        a step is measured from the front wheels, but the tracks are asked for so that their tip
        meets it, 0.63 m further ahead on the simulated chair (#144). 0 once the tracks' front
        counts: on tracks, and while the slides move."""
        if mode == Mode.TRACKS or switching:
            return 0.0
        return max(0.0, self.front_tracks_m - self.front_wheels_m)


@dataclass(frozen=True)
class Decision:
    mode: Mode
    stop: bool
    speed_limit: float
    reason: str
    priority: Priority


class _Check(py_trees.behaviour.Behaviour):
    """Condition: succeeds when its test holds."""

    def __init__(self, name, test):
        super().__init__(name)
        self.test = test

    def update(self):
        return py_trees.common.Status.SUCCESS if self.test() else py_trees.common.Status.FAILURE


class _Act(py_trees.behaviour.Behaviour):
    """Action: records the decision and succeeds."""

    def __init__(self, name, act):
        super().__init__(name)
        self.act = act

    def update(self):
        self.act()
        return py_trees.common.Status.SUCCESS


class DecisionCore:
    def __init__(self, limits: Limits | None = None, mount: Mount | None = None):
        self.limits = limits or Limits()
        self.mount = mount or Mount()
        self.mode_changed_at = -math.inf
        self.step_seen_at = -math.inf  # the last time a step put the chair on tracks
        self.slip_seen_at = -math.inf  # and the last wheel slip: kept longer, see slip_tracks_s
        self.moving_speed = 1.0  # the speed limit of the last decision that was not a stop
        # how far the device has gone, from the speeds it allowed (with Mount.top_mps), so that
        # an obstacle's own approach can be told from the device's: (stamp, odometer + distance)
        # per source, for the last APPROACH_WINDOW_S
        self.travelled_m = 0.0
        self.stopped_at = -math.inf
        # what the host was last sent, which the travel counts from: the decision, or the more
        # cautious output that replaced it (on_override)
        self.sent_stop, self.sent_speed, self._was_stop = True, 0.0, True
        self.tracks: dict[Source, list[tuple[float, float]]] = {}
        self.ground: dict[Source, GroundReport] = {}
        self.ground_own: dict[Source, GroundReport] = {}  # the same, from the sensor itself
        self.obstacles: dict[Source, ObstacleReport] = {}
        self.close = CloseApproach(self.limits, self.mount)  # close approach to static structure
        self.motion: MotionReport | None = None
        self.proprio = ProprioDetector() if self.mount.proprio_vote else None
        self.positions: dict[PositionSource, PositionReport] = {}
        self.links: dict[Link, LinkReport] = {}
        self.presence: dict[PresenceSource, PresenceReport] = {}
        self.sounds: dict[SoundKind, SoundReport] = {}
        self.health: HealthReport | None = None
        self.automatic = True
        self.stopped_by_user = False
        self.user_mode = Mode.WHEELS
        self.user_speed = 1.0
        self.mode = Mode.WHEELS
        self.level_since: float | None = None
        self.turn_for = Ground.STAIRS_UP  # climb_reverse: what the user is asked to turn for
        self.asking_down = False  # stopped at the top of stairs down, waiting for a yes
        self.down_ok = False  # the user said yes to the stairs down in sight
        self.down_went = False  # and the device went down pitched since that yes
        self.down_riser_at = -math.inf  # riser-high stairs down of a sensor last seen: when
        self.down_really_at = -math.inf  # a sensor's own stairs down last seen: when, and
        self.down_start_m = 0.0  # where they begin, along the way the device has travelled
        self.down_flight_m = 0.0  # where they began when the yes was given: the flight it is for
        self.down_yes_m = 0.0  # and how far the device had travelled then
        self.down_yes_odo: float | None = None  # and the odometer then (CloseApproach), if known
        # and when, odometry's path, heading and gaps then (_short_of_the_flight)
        self.down_yes_at: tuple[float, float, float, int] | None = None
        self.down_seen_at = -math.inf
        self.asked_at = -math.inf  # when the stairs-down question was last the decision
        self._slow_last: tuple[str, float] | None = None  # the last slow-down and when
        # the 3D camera's last step up: when, and whether it came in from past SELF_READ_M
        self._depth_step: tuple[float, bool] | None = None
        self._seen_at: dict[str, float] = {}  # stop branch: when its hazard was last seen
        self._fault_open: set[str] = set()  # drive faults reported and not yet reported clear
        self.tilted = False  # motion known and not level: on tracks, a flight
        self._latch: dict[str, set] = {}  # held stop: the sensors that saw its hazard
        self._edge: dict[str, float] = {}  # held stop: its edge, in travelled_m
        # held stop: which sensor's report put its edge there, and travelled_m then (_level_at)
        self._edge_by: dict[str, tuple[Source, float]] = {}
        # where the ground the 3D camera last measured ends, from the device's own point (_blind,
        # D20): in travelled_m (NaN: none measured); by odometry, the pose then and how far ahead
        # of the camera (None: no odometry then); the odometry's gaps then (CloseApproach); and
        # travelled_m then (TwoWayCore.look)
        self._seen_to: tuple = (math.nan, None, 0, -math.inf)
        self.now = 0.0
        self.decision = Decision(Mode.WHEELS, True, 0.0, "Starting", Priority.INFO)
        self._obstacle_seen_at = -math.inf  # _update_obstacle_latch
        self.tree = self._build()

    # ---- inputs: the latest report per source wins; one older than it, arriving late, does not

    def _newer(self, old, report) -> bool:
        """A report a little older than the one held came late and is dropped. It wins when the
        clock went back (a world reset, a bag played again): when it is much older, or when the
        one held is stamped ahead of the core's own clock."""
        return (
            old is None
            or report.stamp >= old.stamp
            or old.stamp - report.stamp > self.limits.clock_back_s
            or old.stamp - self.now > self.limits.max_age_s
        )

    def _keep(self, reports: dict, key, report) -> None:
        if self._newer(reports.get(key), report):
            reports[key] = report

    def _switching(self) -> bool:
        return 0.0 <= self.now - self.mode_changed_at < self.mount.switch_s

    def _from_front(self, report, body: bool = False):
        """The report with its distance from the device's front instead of from its sensor. A
        hazard the front has already reached is at 0 m; an unknown distance stays unknown. body:
        from the furthest point of the device, for an obstacle (Mount.ahead_of_sensor)."""
        ahead = self.mount.ahead_of_sensor(report.source, self.mode, self._switching(), body)
        if not ahead:
            return report
        if isinstance(report, GroundReport):  # NaN stays NaN
            report = replace(
                report, seen_to_m=report.seen_to_m - ahead, clear_m=report.clear_m - ahead
            )
        if not math.isfinite(report.distance_m):
            return report
        return replace(report, distance_m=max(0.0, report.distance_m - ahead))

    def from_front_m(self, source: Source, distance_m: float) -> float:
        """A distance from a source's sensor as from the device's furthest point, as an obstacle
        is measured (inf and NaN stay): the chair's lifted tracks reach 0.75 m past its 3D camera,
        so a way blocked 1.5 m from the camera was never told before the chair stopped (Gazebo)."""
        if not math.isfinite(distance_m):
            return distance_m
        ahead = self.mount.ahead_of_sensor(source, self.mode, self._switching(), body=True)
        return max(0.0, distance_m - ahead)

    def on_ground(self, report: GroundReport) -> None:
        if report.distance_m >= report.seen_to_m + HOLE_M:  # NaN never is
            # a change past where the ground seen ends: the edge is where it ends, a drop of
            # unknown depth. In Gazebo the 3D camera saw the floor end at 1.6 m, at a 0.65 m pit,
            # and read the pit's far side 1 m further on as stairs down (0.16 to 0.21 m), a curb
            # or a drop: with the camera's stairs, the chair asked to go down into the pit. Of
            # 1,285 stairs down it read in twelve runs at the flight, none were past that point
            report = replace(
                report, ground=Ground.DROP, distance_m=report.seen_to_m, step_height_m=math.nan
            )
        self._keep(self.ground_own, report.source, report)
        if (
            report.source == Source.DEPTH_CAMERA
            and report.trust >= self.limits.min_trust
            and self.ground_own[report.source] is report
        ):  # how far it measured ground, at the place the device was when it did (_blind)
            reach = self.mount.sensor_m(report.source) + _reach(report)
            at = self.travelled_m + self._own_mps() * (report.stamp - self.now)
            pose = self.close.pose(report.stamp)
            seen = None if pose is None else (*pose, _reach(report))
            self._seen_to = (at + reach, seen, self.close.gaps, self.travelled_m)
        r = self._from_front(report)
        if (
            r.source == Source.DEPTH_CAMERA
            and r.ground in (Ground.STAIRS_UP, Ground.CURB)
            and math.isfinite(r.distance_m)
            and self._newer(self.ground.get(r.source), r)
        ):  # a real step comes closer frame by frame: one read after another, from further out
            last = self._depth_step
            came_in = r.distance_m > SELF_READ_M or (
                last is not None and last[1] and 0.0 <= r.stamp - last[0] < self.limits.hold_s
            )
            self._depth_step = (r.stamp, came_in)
        self._keep(self.ground, r.source, r)

    def _place_m(self, source: Source) -> float:
        """Where the ground change this source reports is, along the way the device has
        travelled, from the sensor's own distance: from the front, the clamp at 0 m makes
        everything the front has passed one place (third review of #262). NaN when unknown."""
        own = self.ground_own[source].distance_m
        return self.travelled_m + self.mount.sensor_m(source) + own

    def on_obstacle(self, report: ObstacleReport) -> None:
        # the ring's pair (D21) only on wheels: from the end on wheels, not from the furthest point
        # the tracks would reach (0.46 m further back on SAHARA), which held the chair 1.3 m off
        if self.close.pair == Source.ULTRASONIC:
            front = self._from_front(report).distance_m
        else:
            front = self.from_front_m(report.source, report.distance_m)
        self.close.on_obstacle(report, front)
        key = obstacle_key(report)
        if key == report.source and self._newer(self.obstacles.get(key), report):
            if self.mount.top_mps > 0:
                self._track(report)
        self._keep(self.obstacles, key, self._from_front(report, body=True))

    def _track(self, report: ObstacleReport) -> None:
        """Where the obstacle is along the way, as the distance from its sensor (fixed on the
        device) plus how far the device has gone; it moves only when the obstacle does."""
        track = self.tracks.setdefault(report.source, [])
        if not math.isfinite(report.distance_m):
            track.clear()
            return
        at = self._way_m(report.stamp) + report.distance_m
        if track and (report.stamp <= track[-1][0] or abs(at - track[-1][1]) > APPROACH_JUMP_M):
            track.clear()
        track.append((report.stamp, at))
        while track[0][0] < report.stamp - APPROACH_WINDOW_S:
            track.pop(0)

    def _own_mps(self) -> float:
        """How fast the device goes now, as far as the core knows: at the speed limit it allowed,
        and after a stop, braking as the mount says. Not at all while the slides move: a change of
        undercarriage stops the chair for switch_s (tracks_min_s). Counted on, 2.5 s at 0.36 m/s put
        the flight 0.9 m further on than where the yes was given, and the yes ended (Gazebo)."""
        if self._switching():
            return 0.0
        if not self.sent_stop:
            return self.mount.speed_mps(self.sent_speed, -1.0)
        return self.mount.speed_mps(self.moving_speed, self.now - self.stopped_at)

    def _approach_m(self, source: Source, speed_limit: float) -> float:
        """How much nearer an obstacle counts for coming towards the device: how far it comes
        while the device stops from this speed limit. 0 for one standing still or moving away,
        and with no top_mps (the scripted world, the phone), where its approach cannot be told
        from the device's."""
        track = [p for p in self.tracks.get(source, ()) if p[0] >= self.now - APPROACH_WINDOW_S]
        if len(track) < 3 or track[-1][0] - track[0][0] < APPROACH_SPAN_S:
            return 0.0
        mt = sum(t for t, _ in track) / len(track)
        ma = sum(a for _, a in track) / len(track)
        slope = sum((t - mt) * (a - ma) for t, a in track) / sum((t - mt) ** 2 for t, _ in track)
        if -slope < self.limits.approach_mps:
            return 0.0
        return -slope * self.mount.stop_s(speed_limit)

    def obstacle_stop_m(self) -> float:
        """How near an obstacle stops the device at the speed limit it is moving at: the stop
        distance and the way it still travels before it stands (the approach is counted on top)."""
        return self.limits.obstacle_stop_m + self.mount.travel_m(self.moving_speed)

    def _obstacle_within(
        self, distance_m: float, speed_limit: float, passage: bool = False
    ) -> bool:
        """An obstacle this near, or this near once its approach is counted for a stop from this
        speed limit. Not the lidar's, at a step up the 3D camera sees: that is the step. Not a
        narrow passage's (NARROW_PASSAGE), unless passage: that is beside the path, to slow for."""
        return any(
            r.distance_m <= distance_m + self._approach_m(key, speed_limit)
            for key, r in self.obstacles.items()
            if self._ok(r) and (passage or r.label not in PASSING) and not self._lidar_on_steps(r)
        )

    def _lidar_on_steps(self, report: ObstacleReport) -> bool:
        """The lidar's obstacle is a step up that the 3D camera sees begin no further off. The
        lidar is one level plane: a flight of stairs higher than it crosses it a little way up
        the flight, and to the plane its risers are a wall. In Gazebo, at the foot of a 12-riser
        flight, the lidar's "obstacle" at 1.7 m stopped the chair for good, the user's TRACKS
        too, while the 3D camera read the flight as stairs (readiness review). What is really on
        the stairs, a person, the 3D camera's structure reading still reports as an obstacle;
        an obstacle of the lidar's nearer than the step still stops."""
        if (
            report.source != Source.LIDAR
            or not math.isfinite(report.distance_m)
            or report.label in STILL_LABELS  # beside or behind: never the steps ahead
        ):
            return False
        if self._descending():  # pitched nose down on a flight, the plane meets the steps below
            pitch, h = self.motion.pitch_rad, self.mount.lidar_height_m
            own = report.distance_m + self.mount.ahead_of_sensor(
                Source.LIDAR, self.mode, self._switching(), body=True
            )
            # and never one nearer than the stop distance: what is that close is not the steps
            # but a person on them (second review of #262)
            stop = self.obstacle_stop_m()
            ahead = self.mount.ahead_of_sensor(Source.LIDAR, self.mode, self._switching(), True)
            return h > 0 and own >= max(h / math.tan(pitch) - LIDAR_ON_STEPS_M, stop + ahead)
        sw = self._switching()
        steps = [
            g.distance_m + self.mount.front_m(self.mode, sw)
            for g in self._grounds()
            if g.source == Source.DEPTH_CAMERA
            and g.ground in (Ground.STAIRS_UP, Ground.CURB)
            and math.isfinite(g.distance_m)
        ]
        at = report.distance_m + self.mount.front_m(self.mode, sw, body=True)
        return any(at >= start - LIDAR_ON_STEPS_M for start in steps)

    # ---- close approach to static structure (Limits.static_clear_m, CloseApproach)

    def on_odometry(self, stamp: float, speed_mps: float, turn_rad_s: float = 0.0) -> None:
        """The host's measured forward speed and turn rate (odometry), for the close approach: how
        far the device really went, not the speeds it was allowed."""
        self.close.on_odometry(stamp, speed_mps, turn_rad_s)

    def on_detector_frame(self, report: ObstacleReport) -> None:
        """A frame the detector looked at (detector_frame): only the close approach reads it."""
        self.close.on_frame(report, self.from_front_m(report.source, report.distance_m))

    def _way_m(self, stamp: float) -> float:
        """How far the device has gone at stamp: by odometry with the close approach on, else from
        the speeds it allowed (as before)."""
        odo = self.close.odometer(stamp) if self.limits.static_clear_m > 0 else None
        if odo is not None:
            return odo
        return self.travelled_m + self._own_mps() * (stamp - self.now)

    @contextmanager
    def _obstacles_only(self, keep: set):
        """Only the obstacle reports of the sources in keep, for the rules run inside: every filter
        of theirs (a narrow passage, the lidar on steps, an approach) then holds for both kinds."""
        held = self.obstacles
        self.obstacles = {s: r for s, r in held.items() if s in keep}
        try:
            yield
        finally:
            self.obstacles = held

    def static_stop_m(self) -> float:
        """How near static structure stops the device: static_clear_m plus the way it still goes
        before it stands, at the speed odometry measures, and at least at the crawl.
        obstacle_stop_m with the setting off."""
        lim, mount = self.limits, self.mount
        clear = self.close.clear_m()
        if not (clear > 0 and mount.top_mps > 0):
            return self.obstacle_stop_m()
        speed = self.close.speed_mps(self.now) / mount.top_mps
        return clear + mount.travel_m(max(lim.crawl, speed))

    def _obstacle_stop_seen(self, past_m: float) -> bool:
        """An obstacle within its stop distance, past_m further while the stop holds: static
        structure's static_stop_m, everything else's obstacle_stop_m (as before); or a close face
        that went out of sight of both sensors (CloseApproach.blind)."""
        g = self.ground.get(Source.DEPTH_CAMERA)
        level = self._ok(g) and g.ground in (Ground.FLAT, Ground.RAMP)
        static = self.close.update(
            self.now, (g.stamp, g.seen_to_m, g.clear_m) if level else None, self._close_level()
        )
        static = static | self._surround_static()
        with self._obstacles_only(set(self.obstacles) - static):
            if self._obstacle_within(self.obstacle_stop_m() + past_m, self.moving_speed):
                return True
        # only with static structure: with none, front_m is inf, and a stop distance may be too
        near = bool(static) and self.close.front_m(self.now) <= self.static_stop_m() + past_m
        return near or self.close.blind is not None

    def _close_level(self) -> bool:
        """On wheels, the undercarriage not changing, and level (a fresh motion report within
        level_rad): the only place the ring's close approach behind is let (D21)."""
        m = self.motion if self._ok(self.motion) else None
        return (
            self.mode == Mode.WHEELS
            and not self._switching()
            and m is not None
            and abs(m.pitch_rad) <= self.limits.level_rad
            and abs(m.roll_rad) <= self.limits.level_rad
        )

    def _surround_static(self) -> set:
        """{Source.SURROUND} when the all-round view's report is the face the 3D sensors agreed on
        (CloseApproach.surround_is_face), else none: it keeps the full margin."""
        r = self.obstacles.get(Source.SURROUND)
        ok = (
            r is not None and self._ok(r) and self.close.surround_is_face(r, r.distance_m, self.now)
        )
        return {Source.SURROUND} if ok else set()

    def _cap_near_structure(self) -> None:
        """The stopping-distance cap for all but static structure, then the crawl: static structure
        within the full stop distance at the speed about to be sent caps it at `crawl`. Said as
        CLOSE_TO_WALL only in place of a plain reason (PLAIN): a change of mode, which a host acts
        on, is kept. Only ever lowers the speed."""
        lim = self.limits
        static = self.close.credited | self._surround_static()
        with self._obstacles_only(set(self.obstacles) - static):
            self._cap_to_stop_in_time()
        d = self.decision
        reach = lim.obstacle_stop_m + self.mount.travel_m(d.speed_limit)
        if d.speed_limit > lim.crawl and (
            self.close.let_go(self.now)
            or any(self.obstacles[s].distance_m <= reach for s in static if s in self.obstacles)
        ):
            said = CLOSE_TO_WALL if d.reason in PLAIN and d.mode == self.mode else d.reason
            priority = max(d.priority, Priority.WARNING) if said == CLOSE_TO_WALL else d.priority
            self.decision = replace(d, speed_limit=lim.crawl, reason=said, priority=priority)

    def on_motion(self, report: MotionReport) -> None:
        if self._newer(self.motion, report):
            self.motion = report
            if self.proprio is not None:
                # the floor's level only from the speed measured: a chair standing still with the
                # joystick let go is still allowed its speed (#520)
                measured = self.close.speed_mps(report.stamp)
                self.proprio.add(report, self._own_mps(), measured_mps=measured)

    def on_position(self, report: PositionReport) -> None:
        self._keep(self.positions, report.source, report)

    def on_link(self, report: LinkReport) -> None:
        self._keep(self.links, report.link, report)

    def on_presence(self, report: PresenceReport) -> None:
        self._keep(self.presence, report.source, report)

    def on_sound(self, report: SoundReport) -> None:
        self._keep(self.sounds, report.kind, report)

    def on_health(self, report: HealthReport) -> None:
        if self._newer(self.health, report):
            self.health = report

    def on_command(self, command: Command, trust: float) -> None:
        """A stop is obeyed at any trust; other commands need min_trust. A driving command hands
        control to the user (manual) until they choose automatic again. YES answers the question
        at the top of stairs down; at any other time it does nothing, so an early yes cannot
        approve stairs not yet seen. A NO or a STOP takes the yes back at any trust, since taking
        it back is always safe, so MANA asks again. Once the user says yes, the stairs are gone
        down on tracks whatever the mode. LEFT and RIGHT are not part of this decision."""
        if command == Command.STOP:
            self.stopped_by_user = True
            self.down_ok = False
            return
        if command == Command.NO:
            self.down_ok = False
            return
        if not trust >= self.limits.min_trust:  # NaN trust is not trusted either, as _ok (#472)
            return
        if command == Command.GO:
            self.stopped_by_user = False
        elif command in (Command.AUTOMATIC, Command.MANUAL):
            self.automatic = command == Command.AUTOMATIC
        elif command in (Command.WHEELS, Command.TRACKS):
            self.automatic = False
            self.user_mode = Mode.WHEELS if command == Command.WHEELS else Mode.TRACKS
        elif command == Command.YES and (
            self.asking_down or self.now - self.asked_at <= self.limits.answer_s
        ):
            self.down_ok = True  # also just after the question, which one reading can end
            self.down_flight_m = self.down_start_m
            self.down_yes_m = self.travelled_m
            self.down_yes_odo = self.close.odometer(self.now)
            path = self.close.path_m(self.now)
            self.down_yes_at = (
                None if path is None else (self.now, path, self.close.heading, self.close.gaps)
            )
        elif command in (Command.SPEED_UP, Command.SLOW_DOWN):
            self.automatic = False
            step = SPEED_STEP if command == Command.SPEED_UP else -SPEED_STEP
            self.user_speed = min(1.0, max(SPEED_STEP, self.user_speed + step))

    # ---- one decision

    def tick(self, now: float) -> Decision:
        if now < self.now:
            self.tracks.clear()  # the clock went back: the trends are from another run
            # and the times counted from keep how long ago they were: stopped_at left ahead of
            # the clock made the time since the stop negative, read as no stop, and travel the
            # chair never made was counted at full speed, enough to pass a held drop's edge
            # (#475). A stop still braking goes on braking; one long done stays done.
            jump = self.now - now
            self.stopped_at -= jump
            self.mode_changed_at -= jump
        else:
            self.travelled_m += self._own_mps() * (now - self.now)
        self.now = now
        motion = self.motion if self._ok(self.motion) else None
        lim = self.limits
        level = (
            motion is not None and max(abs(motion.pitch_rad), abs(motion.roll_rad)) < lim.level_rad
        )
        self.tilted = motion is not None and not level
        self.level_since = (
            (now if self.level_since is None else self.level_since) if level else None
        )
        # every tick, whichever branch fires, so that each hold counts from its own hazard; while
        # a stop holds, its hazard still counts up to release_m past the limit (hysteresis)
        past = {name: lim.release_m if self._held(name) else 0.0 for name in STOPS}
        reach = self.mount.travel_m(self.moving_speed)  # the stop distances hold at standstill
        seen = {
            "drop": self._drop_at_edge(self.drop_stop_m()),
            "obstacle": self._obstacle_stop_seen(past["obstacle"]),
            "lone step": self._lone_step_at_edge(lim.edge_m + reach + past["lone step"]),
            "stairs down": self._stairs_down(lim.step_m + past["stairs down"]),
            "turn round": self._step_to_turn_for(lim.step_m + past["turn round"]) is not None,
        }
        if seen["turn round"]:
            self.turn_for = self._step_to_turn_for(lim.step_m + past["turn round"]).ground
        if any(at > now for at in (*self._seen_at.values(), self.down_seen_at, self.asked_at)):
            # the clock went back (a world reset, a bag played again): what was seen is gone
            self._seen_at.clear()
            self._latch.clear()
            self._edge.clear()
            self._edge_by.clear()
            self.down_seen_at, self.asked_at, self.down_ok = -math.inf, -math.inf, False
            self.down_really_at, self.down_went = -math.inf, False
            self.down_riser_at = -math.inf
            self._slow_last = None
            self.step_seen_at = self.slip_seen_at = -math.inf
            self._fault_open.clear()
        self._seen_at.update({name: now for name, s in seen.items() if s})
        if any(
            self._ok(r)
            and r.label in STILL_LABELS
            and r.distance_m <= self.obstacle_stop_m() + past["obstacle"]
            for r in self.obstacles.values()
        ):
            self._seen_at["still"] = now  # still(): held for hold_s, as the stop is
        self._hold_drive_faults()
        self._update_latch(seen)
        if any(
            r.ground == Ground.STAIRS_DOWN and r.step_height_m <= lim.riser_max_m
            for r in self.ground.values()
            if self._ok(r)
        ):
            self.down_riser_at = now
        if self._really_down():  # a sensor's own stairs down: where, for _grounds' recent memory
            self.down_really_at = now
            self.down_start_m = min(
                (
                    self._place_m(s)
                    for s, r in self.ground_own.items()
                    if self._ok(r)
                    and r.ground == Ground.STAIRS_DOWN
                    and math.isfinite(r.distance_m)
                ),
                default=self.travelled_m + self.mount.front_m(self.mode, self._switching()),
            )
        if (
            self.down_ok
            and not self.down_went
            and not self._descending()
            and self.travelled_m - self.down_yes_m > FLIGHT_RUN_M
            and any(
                r.ground == Ground.STAIRS_DOWN
                and math.isfinite(r.distance_m)
                and not self._where_yes_was_given(r)
                for r in self.ground.values()
                if self._ok(r)
            )
        ):
            # level, never gone down, a good way on from the yes, and a sensor's stairs down are
            # somewhere else: a pit beside the flight read as stairs down (Gazebo). The yes was
            # for the flight; ask again
            self.down_ok = False
        if self.down_ok and self._descending():
            self.down_went = True
        elif self.down_went and self._level_held():
            # level for level_hold_s after going down: a landing or the bottom, and the next
            # flight is asked again (review of #262)
            self.down_ok = self.down_went = False
        if (seen["stairs down"] and self._really_down()) or (self.down_ok and self._still_down()):
            # only a sensor's own stairs down keeps a yes alive; after the yes one is enough: at
            # the top edge the camera looks over it at the floor below (Gazebo)
            self.down_seen_at = now
        elif (
            self.down_ok
            and now - self.down_seen_at > lim.down_forget_s
            and not self._descending()  # still pitched on the flight: the yes holds (Gazebo)
            and not self._short_of_the_flight()
        ):
            self.down_ok = False  # those stairs are behind or gone: ask at the next ones
        if not self.down_ok:
            self.down_went = False
        self._was_stop = self.sent_stop
        self.tree.tick_once()
        if self.decision.mode != self.mode:
            self.mode_changed_at = now
        if not self.decision.stop:
            self.moving_speed = self.decision.speed_limit  # the stop distances stay as before
            self._cap_near_structure()
        elif self.close.blind is not None and self.decision.reason == "Obstacle ahead, stopping":
            self.decision = replace(self.decision, reason=BACK_UP)  # what to do about it
        if self.decision.stop:
            self.close.stopped(now)
        self._send(self.decision.stop, self.decision.speed_limit)
        self.mode = self.decision.mode
        self.asking_down = self.decision.reason == ASK_DOWN
        if self.asking_down:
            self.asked_at = now
        return self.decision

    def _send(self, stop: bool, speed_limit: float) -> None:
        if stop and not self._was_stop:
            self.stopped_at = self.now
        self.sent_stop, self.sent_speed = stop, speed_limit

    def on_override(self, stop: bool, speed_limit: float) -> None:
        """This tick's decision was replaced by a more cautious output (the node's monitor): the
        travel is counted from what the host was sent, a stop braking from now on. The decision,
        the stop distances (moving_speed) and the reason stay as the tree chose. Without it, in
        Gazebo (30 Nov, run 10) the core counted 1.6 m in the 4.4 s the monitor held the chair,
        which moved about 0.2 m; the flight seemed to have moved on, and the yes ended."""
        self._send(stop, speed_limit)

    def _cap_to_stop_in_time(self) -> None:
        """A shield that only lowers the speed the tree chose (never the branch, mode or reason):
        for each fresh, trusted hazard ahead, the device must be able to stop before it
        (stopping_cap_mps), counting the reaction time plus how old that report is. A step or
        stairs are no hazard on tracks, which go to them on purpose, nor a narrow passage's walls,
        which are beside the path (NARROW_PASSAGE). Off without Mount.top_mps."""
        lim, mount = self.limits, self.mount
        if mount.top_mps <= 0.0 or lim.brake_mps2 <= 0.0:
            return
        hazards = [
            (r.stamp, r.distance_m)
            for r in self.obstacles.values()
            if self._ok(r) and r.label not in PASSING and not self._lidar_on_steps(r)
        ]
        wheels = self.decision.mode == Mode.WHEELS
        hazards += [
            (r.stamp, r.distance_m)
            for r in self._grounds()
            if r.ground == Ground.DROP or (wheels and r.ground in (*STEPS, Ground.STAIRS_DOWN))
        ]
        caps = [
            stopping_cap_mps(
                d, mount.reaction_s + max(0.0, self.now - stamp), lim.brake_mps2, lim.margin_m
            )
            for stamp, d in hazards
            if math.isfinite(d)
        ]
        if caps and min(caps) / mount.top_mps < self.decision.speed_limit:
            self.decision = replace(self.decision, speed_limit=min(caps) / mount.top_mps)

    # ---- what the reports say

    def _ok(self, report, max_age_s: float | None = None) -> bool:
        """Recent and trusted. A report stamped further ahead than max_age_s is not used either:
        after the clock went back, one held from before would otherwise stay fresh."""
        max_age_s = self.limits.max_age_s if max_age_s is None else max_age_s
        return (
            report is not None
            and -self.limits.max_age_s <= self.now - report.stamp <= max_age_s
            and report.trust >= self.limits.min_trust
        )

    def _grounds(self) -> list[GroundReport]:
        """The usable ground reports. After a yes to stairs down, a drop no deeper than
        down_drop_m counts as those stairs: once the 3D camera is past the top edge, the steps
        are in its blind zone and it sees one step down, to the floor at their foot, which it
        reads as a drop (in Gazebo, 0.52 m for three steps of 17 cm). Without that the chair
        stopped at the edge for good (#52). Only while another sensor still sees those stairs
        down, and only a drop at the edge, close enough to stop the chair: a ledge seen with a
        curb, or a drop further on, stays a drop (#173 review). A deeper drop, or one of unknown
        depth, still stops."""
        found = [self._not_self(r) for r in self.ground.values() if self._ok(r)]
        if not self.down_ok:
            return found
        # the classifier's stairs (no way up or down) never vouch for a drop: a real 0.5 to 0.8 m
        # drop beside them would be taken for the stairs (review of #262)
        down = {SENSOR_OF.get(r.source, r.source) for r in found if r.ground == Ground.STAIRS_DOWN}
        lim = self.limits
        edge = lim.edge_m + self.mount.travel_m(self.moving_speed) + lim.release_m
        # or those stairs were seen down within down_forget_s: at the top edge the camera looks
        # over it, sees the level floor far below, and its stairs are gone just as the 3D camera
        # reads the hidden risers as one drop; the chair stopped and went there by turns (Gazebo)
        # (a curb seen is a ledge, not those stairs: #173 review); and only near where they began
        # (second review of #262), the drop's place and theirs both from the sensor's own
        # distance (third review), and not while a drop's stop holds: the chair braking on counts
        # as travel, and a drop the 3D camera still reads at the same distance would come to
        # look like their place. Such a drop is marked: it is the stairs for going on, but no
        # sensor's agreement that they are stairs down, so the classifier cannot confirm it
        recent = (
            self.now - self.down_really_at <= lim.down_forget_s
            and not self._held("drop")
            and not any(r.ground == Ground.CURB for r in found)
        )
        # the chair tipping over onto the flight: nose down, riser-high stairs down just read
        m = self.motion if self._ok(self.motion) else None
        tipping = (
            m is not None
            and m.pitch_rad > lim.level_rad
            and self.now - self.down_riser_at <= lim.tip_window_s
        )
        return [
            replace(
                r,
                ground=Ground.STAIRS_DOWN,
                relabelled=not (down - {SENSOR_OF.get(r.source, r.source)}),
            )
            if r.ground == Ground.DROP
            and r.step_height_m <= lim.down_drop_m
            and r.distance_m <= edge
            and (
                down - {SENSOR_OF.get(r.source, r.source)}
                or (
                    recent
                    and (r.step_height_m <= lim.riser_max_m or tipping)  # NaN never is
                    and abs(self._place_m(r.source) - self.down_start_m) <= lim.down_near_m
                )
            )
            else r
            for r in found
        ]

    def _maybe_slides(self, r: GroundReport) -> bool:
        """While the tracks go up after a change back to wheels, a step (curb, stairs up) the 3D
        camera reads within SELF_READ_M of the front, and did not see come in from further out,
        may be the device's own slides (Gazebo, 30 Nov: a curb at 0 m out of flat ground about
        0.3 s after every change to wheels, and the mode flapped). Only on wheels, so a curb
        read while the tracks come down still counts; a drop, stairs down, a step further on,
        or one tracked in from further on always count."""
        return (
            r.source == Source.DEPTH_CAMERA
            and r.ground in (Ground.STAIRS_UP, Ground.CURB)
            and r.distance_m <= SELF_READ_M  # NaN is never <=
            and self.mode == Mode.WHEELS
            and self._switching()
            and not (self._depth_step is not None and self._depth_step[1])
        )

    def _not_self(self, r: GroundReport) -> GroundReport:
        """A read that may be the slides is unknown here, so it never confirms a step and never
        changes the mode (the loop); _lone_step_at_edge still stops for it. It stays a report,
        so the 3D camera does not count as missing."""
        return replace(r, ground=Ground.UNKNOWN) if self._maybe_slides(r) else r

    def _slides_reads(self) -> list[GroundReport]:
        """The reads _grounds made unknown because they may be the slides."""
        return [r for r in self.ground.values() if self._ok(r) and self._maybe_slides(r)]

    def _descending(self) -> bool:
        """Going down stairs after a yes, the device pitched nose down on them: stairs down that
        one sensor sees are the flight it is on. In Gazebo, two-thirds of the way down the campus's
        12-riser flight the camera, looking down it, saw the level floor at its foot, and the 3D
        camera's stairs down alone stopped the chair on the stairs for good. A drop still stops."""
        m = self.motion if self._ok(self.motion) else None
        return self.down_ok and m is not None and self._down_pitched(m.pitch_rad)

    def _down_pitched(self, pitch_rad: float) -> bool:
        """Pitched nose down on the flight the yes was for: as steep as stairs, or tipping over
        onto them, with the flight seen within down_forget_s or, by odometry, within FLIGHT_RUN_M
        of where the yes was given. A ramp's pitch alone is not a flight: it kept a yes for as
        long as the chair was on a ramp, far from the stairs it was given for, and stood in for a
        second sensor at any stairs down there (review of #354). The distance holds a slow tip: on
        tracks at a crawl the chair can tip for longer than down_forget_s with the flight out of
        view under the camera, and it lost the yes on the brink (review of #418). Only measured
        odometry counts: travelled_m stands still while the slides move, and the monitor has
        the same odometer to agree with. Without it, the time alone."""
        lim = self.limits
        odo, at = self.close.odometer(self.now), self.down_yes_odo
        near = at is not None and odo is not None and abs(odo - at) <= FLIGHT_RUN_M
        return pitch_rad > lim.level_rad and (
            pitch_rad >= lim.flight_pitch_rad
            or self.now - self.down_seen_at <= lim.down_forget_s
            or near
        )

    def _short_of_the_flight(self) -> bool:
        """After the yes, on the tracks (decided), the front not yet down_over_m past where those
        stairs began (down_flight_m), and the 3D camera blind: they are still there, though out of
        its sight. SAHARA leans back 46 degrees on its tracks on level ground: its 3D camera, 0.6
        rad down on the wheels, then looks 0.2 rad up and sees no ground for the last metre to the
        top edge; the yes lapsed 1.5 s after the tracks came down, MANA asked again, and the chair
        stood at the top for good (Gazebo, campus5, 9 Dec). Only as D20 trusts the way gone
        (_seen_left_m): by odometry, unbroken since the yes (no gap), not turned more than
        depth_strip_rad since (the flight is no longer ahead), the path counted whichever way it
        went, and within down_hold_s of the yes. Without odometry it is not kept. Only while the
        3D camera sees no ground at all: level ground or a drop where the stairs were seen still
        ends the yes (#173 review)."""
        close, yes = self.close, self.down_yes_at
        path = close.path_m(self.now)
        if yes is None or path is None:
            return False
        at, path_then, heading, gaps = yes
        ahead = self.down_flight_m - self.down_yes_m  # where they began, from the yes's place
        return (
            self.decision.mode == Mode.TRACKS
            and not any(r.source == Source.DEPTH_CAMERA for r in self._grounds())
            and close.gaps == gaps
            and abs(close.heading - heading) <= self.mount.depth_strip_rad
            and self.now - at <= self.limits.down_hold_s
            and math.isfinite(ahead)
            and path - path_then + self.mount.front_m(Mode.TRACKS, False)
            <= ahead + self.limits.down_over_m
        )

    def _still_down(self) -> bool:
        """After the yes, a sensor still sees those stairs: its own stairs down, or the camera
        classifier's stairs, which give no way up or down, while the 3D camera reads the hidden
        risers as a drop. At the top edge it did so for seconds and the yes lapsed with the
        classifier still seeing the stairs, so the chair stopped there for good (Gazebo). The
        classifier alone, with the 3D camera reading level ground, keeps nothing: a yes never used
        ended never (second review of #262)."""
        ok = [r for r in self.ground.values() if self._ok(r)]
        return self._really_down() or (
            any(r.source == Source.CLASSIFIER and r.ground == Ground.STAIRS_UP for r in ok)
            and any(
                r.source == Source.DEPTH_CAMERA
                and r.ground == Ground.DROP
                and r.step_height_m <= self.limits.down_drop_m
                for r in ok
            )
        )

    def _really_down(self) -> bool:
        """A sensor reports stairs down itself: not a drop taken for them after a yes."""
        return any(r.ground == Ground.STAIRS_DOWN for r in self.ground.values() if self._ok(r))

    def drop_stop_m(self, source: Source | None = None) -> float:
        """How near a drop stops the device now, from its front (the "drop" branch of tick), or
        from the sensor of source: a drop report beyond it only slows it down."""
        past = self.limits.release_m if self._held("drop") else 0.0
        reach = self.mount.travel_m(self.moving_speed) + self.mount.walker_reach_m
        stop = self.limits.edge_m + reach + past
        if source is None:
            return stop
        return stop + self.mount.ahead_of_sensor(source, self.mode, self._switching())

    def _drop_at_edge(self, edge_m: float | None = None) -> bool:
        """A drop at the edge, or stairs going down at the edge that only one sensor sees: a fall
        needs no second opinion. Stairs down that two sensors confirm are left to the "stairs
        down" and "going down" branches, which stop and ask, so a yes can still take the chair
        down them. A stop needs a measured distance, unless Mount.unknown_drop_stops. The 3D
        camera's own stairs down with a step deeper than any riser is a drop whatever confirms
        it: the classifier's stairs never make a pit a flight (#342)."""
        confirmed = self._stairs_down() or self._descending()
        edge_m = self.limits.edge_m if edge_m is None else edge_m
        sure_m = self._sure_stop_m(edge_m)
        return any(
            (
                r.distance_m <= (edge_m if r.confirmed else sure_m)
                or (self.mount.unknown_drop_stops and math.isnan(r.distance_m))
            )
            and (
                r.ground == Ground.DROP
                or (r.ground == Ground.STAIRS_DOWN and not confirmed and not self._the_flight(r))
                or (r.ground == Ground.STAIRS_DOWN and self._no_riser(r))
            )
            for r in self._grounds()
        )

    def _sure_stop_m(self, edge_m: float) -> float:
        """Where a drop that one cue alone says stops a walker: the walker's reach and the travel
        at the speed (edge_m less the edge's own margin, which the walker's reach replaces) plus
        unconfirmed_margin_m, so never inside the device's own reach. Farther out it slows
        (_slow_reason). The chair (no walker reach) stops as for a confirmed drop."""
        if self.mount.walker_reach_m <= 0.0:
            return edge_m
        return min(edge_m, edge_m - self.limits.edge_m + self.limits.unconfirmed_margin_m)

    def _no_riser(self, report: GroundReport) -> bool:
        """The 3D camera's own stairs down with a step deeper than riser_max_m. mana_perception's
        reader never sends one (a first step down taller than a riser is a drop there, #310), so
        this holds that limit for any other depth driver. A step of unknown depth is left as it
        is, unless there is a yes: then it is not known to be a flight's riser (#342). Not a drop
        the core takes for the stairs (_grounds: the hidden risers at the top edge, or the floor
        at the foot, a drop up to down_drop_m), so it is asked of the report as the sensor gave it;
        nor the classifier's (it has no depth)."""
        own = self.ground.get(report.source)
        return (
            report.source == Source.DEPTH_CAMERA
            and own is not None
            and own.ground == Ground.STAIRS_DOWN
            and (
                own.step_height_m > self.limits.riser_max_m
                or (self.down_ok and math.isnan(own.step_height_m))  # no riser known after a yes
            )
        )

    def _the_flight(self, report: GroundReport) -> bool:
        """After the yes, a sensor's own stairs down are the flight the yes was for, level at the
        top edge as well as pitched on it: in Gazebo the 3D camera alone saw them there, the
        classifier looking over the edge, and "Stairs down ahead, stopping" held the chair for
        0.4 to 1 s, for good once a stop latches. Not a drop taken for them (relabelled), and only
        with a step a flight's riser can be (riser_max_m; an unknown one is not known to be): a
        0.5 to 0.75 m pit near the flight, read as stairs down, still stops (review of #318). And
        only while the chair can still stand still short of them: at the edge itself one level
        sensor never lets it on; a second sensor's stairs down or the chair pitched on the flight
        do. And only where the yes was given: stairs down 2 to 3 m on, a pit beside the flight
        read as stairs down, are another place, however long the yes is kept alive."""
        return (
            self.down_ok
            and not report.relabelled
            and report.step_height_m <= self.limits.riser_max_m
            and (
                report.distance_m > self.mount.travel_m(self.moving_speed)
                or self._other_sensor_late(report)
            )
            and self._where_yes_was_given(report)
        )

    def _other_sensor_late(self, report: GroundReport) -> bool:
        """No other sensor has a usable report, and the last one each gave, no more than hold_s
        too old, saw stairs or a step: it came late, which is no disagreement. In Gazebo the
        classifier's stairs, every 0.27 s and stamped about 0.3 s before they arrive, were too old
        now and then at the top edge, and the 3D camera's stairs down at 0 m alone stopped the chair
        there five or six times; each restart counted travel the chair never made, and the yes
        ended. Another sensor that says level ground, or that is quiet for longer, still stops."""
        lim = self.limits
        own = SENSOR_OF.get(report.source, report.source)
        others = [
            r
            for r in self.ground.values()
            if SENSOR_OF.get(r.source, r.source) != own and self._ok(r, lim.max_age_s + lim.hold_s)
        ]
        return bool(others) and all(r.ground in STEPS and not self._ok(r) for r in others)

    def _where_yes_was_given(self, report: GroundReport) -> bool:
        """The stairs down are where they began when the yes was given, along the way the device
        has travelled, from the sensor's own distance (an unknown distance is not known to be)."""
        return (
            abs(self._place_m(report.source) - self.down_flight_m)
            <= 2 * self.limits.down_near_m + FLIGHT_SLACK_M
        )

    def _drop_reason(self) -> str:
        """Stairs down that stop the device are called stairs, not a drop, when no sensor sees a
        drop: in Gazebo, the 3D camera alone read the campus flight as stairs down, step 0.17 m,
        and the user heard "Drop ahead" at the top of a staircase they could see.
        A drop is kept while the stop holds: at a 0.2 m ledge, turning on the spot, the 3D camera's
        reading went from a drop to stairs down and back several times a second, and so did the
        reason (Gazebo, mws2, 4 Dec). Stairs down are never kept against a drop."""
        kinds = {r.ground for r in self.ground.values() if self._ok(r)}  # as the sensors said
        if Ground.STAIRS_DOWN in kinds and Ground.DROP not in kinds:
            fresh = DROP_REASONS[0]
        elif "drop" in self._latch and not self._latch["drop"] <= self._usable_sensors():
            return DROP_REASONS[1]  # the sensors that saw it are gone: said as it happens
        else:
            fresh = DROP_REASONS[2]
        if self._was_stop and self.decision.reason == DROP_REASONS[2]:
            # a drop is not taken back for stairs down while the stop holds; stairs down always
            # give way to a drop (komail0's review of #371: a drop must not be called stairs)
            return DROP_REASONS[2]
        return fresh

    def _lone_step_at_edge(self, edge_m: float | None = None) -> bool:
        """A step up or a curb measured within edge_m that no second sensor confirms, as when the
        camera cannot be trusted in the dark. A change of mode needs two sensors, but a stop needs
        none, so the chair stops instead of rolling onto it on wheels. A report without a
        distance (the camera alone, a picture of stairs) only slows down.

        A read that may be the slides (_maybe_slides) does not confirm a step, but it still
        stops here, at 0 m too: a short stop, until the slides have stopped and the read clears,
        is the safe side of the flap (#328 review)."""
        edge_m = self.limits.edge_m if edge_m is None else edge_m
        slides = [r for r in self._slides_reads() if not self._ride_dip(r)]
        return self._confirmed_step() is None and any(
            r.ground in (Ground.STAIRS_UP, Ground.CURB) and r.distance_m <= edge_m
            for r in self._grounds() + slides
        )

    def _ride_dip(self, r: GroundReport) -> bool:
        """A read the slides may have made (_maybe_slides) that is no taller than the ride height
        the chair loses while they move (Mount.ride_dip_m): the 3D camera, carried lower, reads
        the floor under it as a step. Gazebo, wet floor: 0.06 to 0.13 m at 0 m, 0.5 s after each
        change back to wheels, a stop every time. Not with a bump of the chair's own front (a
        riser it met, proprio.py), and a read of unknown height still stops."""
        return 0.0 < r.step_height_m <= self.mount.ride_dip_m and not self._bump()  # NaN is False

    def _may_cross_a_step(self) -> bool:
        """No stop for a lone step on tracks, which can climb it, or when the user has chosen
        tracks in manual mode to cross on purpose. Checked every tick, so it is never held."""
        return self.decision.mode == Mode.TRACKS or (
            not self.automatic and self.user_mode == Mode.TRACKS
        )

    def _bump(self) -> bool:
        """The chair's front met a riser a moment ago (proprio.py)."""
        vote = self.proprio.vote if self.proprio is not None else None
        return self._ok(vote, self.proprio.params.hold_s) if vote is not None else False

    def _confirmed_step(
        self, step_m: float | None = None, bump: bool = False
    ) -> GroundReport | None:
        """The nearest report of a step that at least two different sensors both see close ahead.

        Ground reports come from the camera and the 3D camera. The ground classifier and the
        object detector both use the camera image, so together they are one sensor: on a phone
        without depth a step is never confirmed, and the chair slows down instead. A report with
        an unknown distance can agree, but at least one of the agreeing reports must give a
        distance within step_m. On wheels step_m counts from the tracks' tip, which meets the
        step once they come down (#144).

        bump: a fresh bump of the chair's own front is a second witness, but only for a step or
        curb going up, and only while no report says a drop or stairs down: it has no direction
        of its own, so it never confirms those, and it cannot stand alone, since the reports
        above must be there. Only the branch that changes to tracks asks with bump; the stops
        and "stairs down" do not, so a bump cannot release or end a stop (D17).
        """
        agreeing = [r for r in self._grounds() if r.ground in STEPS and not r.relabelled]
        sensors = {SENSOR_OF.get(r.source, r.source) for r in agreeing}
        if bump and self._bump() and not self._down_reported():
            sensors.add("proprio")
        if len(sensors) < 2:
            return None
        step_m = self.limits.step_m if step_m is None else step_m
        step_m += self.mount.tip_lead_m(self.mode, self._switching())
        known = [r for r in agreeing if r.distance_m <= step_m]  # NaN is never <=
        return min(known, key=lambda r: r.distance_m, default=None)

    def _down_reported(self) -> bool:
        """A usable report says a drop or stairs down."""
        return any(r.ground in (Ground.DROP, Ground.STAIRS_DOWN) for r in self._grounds())

    def _stairs_down(self, step_m: float | None = None) -> bool:
        """A step two sensors agree on, where any of them sees stairs going down. One sensor
        saying stairs down and the other a curb still asks: it never goes down unasked."""
        return self._confirmed_step(step_m) is not None and any(
            r.ground == Ground.STAIRS_DOWN and not r.relabelled for r in self._grounds()
        )

    def _looks_behind(self) -> bool:
        """The reports being decided on are of the way behind (two_way.TwoWayCore); a core that
        only looks ahead never does."""
        return False

    def _step_to_turn_for(self, step_m: float) -> GroundReport | None:
        """With Limits.climb_reverse: a step up or a curb two sensors confirm ahead, which the
        device climbs only backwards. None while it looks behind (there the "step" branch changes
        to tracks), pitched on tracks (a flight is no place to turn round), or when a sensor says
        stairs down (that question comes first)."""
        if (
            not self.limits.climb_reverse
            or self._looks_behind()
            or (self.mode == Mode.TRACKS and self.tilted)
            or any(r.ground == Ground.STAIRS_DOWN for r in self._grounds())
        ):
            return None
        step = self._confirmed_step(step_m)
        return step if step is not None and step.ground in (Ground.STAIRS_UP, Ground.CURB) else None

    def _usable_sensors(self) -> set:
        return {SENSOR_OF.get(r.source, r.source) for r in self.ground.values() if self._ok(r)}

    def _update_latch(self, seen: dict[str, bool]) -> None:
        """A drop, lone step or stairs down stop holds past hold_s, until every sensor that saw
        the hazard gives a fresh, trusted report that no longer shows it. Reports gone stale,
        missing or untrusted never let the device drive on towards an edge it stopped at."""
        for name, kinds in _LATCHED.items():
            if seen[name]:
                # added to, never replaced: a sensor that saw the hazard and then went quiet
                # while another still sees it stays in, or the other's clear report alone
                # would release the stop (#317 review)
                self._latch.setdefault(name, set()).update(
                    SENSOR_OF.get(r.source, r.source)
                    for r in self.ground.values()
                    if self._ok(r) and r.ground in kinds
                )
            elif name in self._latch and self._latch[name] <= self._usable_sensors():
                del self._latch[name]
            self._update_edge(name, seen[name], kinds)
        self._update_obstacle_latch(seen["obstacle"])

    def _update_obstacle_latch(self, seen: bool) -> None:
        """With an all-round view (Mount.surround), an obstacle stop holds past hold_s until that
        view gives a fresh, trusted report of a clear path. A person the robot met lay on the floor
        just in front of it, under the front 3D camera's view and the lidar's plane; their reports
        cleared and the stop was let go four times with the person touching the robot (Gazebo,
        mws2, 4 Dec). A surround report gone stale or missing never lets the robot drive on."""
        if not self.mount.surround:
            return
        if seen:
            self._latch["obstacle"] = {Source.SURROUND}
            self._obstacle_seen_at = self.now
            return
        r = self.obstacles.get(Source.SURROUND)
        if (
            "obstacle" in self._latch
            and r is not None
            and self._ok(r)
            and r.stamp > self._obstacle_seen_at  # a clear view from after it was last seen
            and (
                r.label in PASSING
                or r.distance_m > self.obstacle_stop_m() + self.limits.release_m  # NaN never is
                # behind with the ring (D21): the view reports the face the 3D camera and the ring
                # agree on: the wall the chair backs up to, not something under the camera
                or (self.close.pair == Source.ULTRASONIC and bool(self._surround_static()))
            )
        ):
            del self._latch["obstacle"]

    def _update_edge(self, name: str, seen: bool, kinds: tuple) -> None:
        """A stop also holds where its edge is, as travelled_m plus the hazard's distance, until
        the 3D camera measures ground at least EDGE_CLEAR_M past it (_reach: flat ground, or level
        ground up to a change further on). Close to the edge the camera
        is blind (its near ground is out of view), so fresh reports of level ground there prove
        nothing. Needs the device's speed (Mount.top_mps) to tell where the edge is. A yes to the
        stairs down, or tracks that may cross the step, end it: those stops are not held then.
        Nor are a drop once two sensors confirm stairs down there, or a lone step once two
        sensors confirm the step: their own branches stop, ask or change to tracks (#323)."""
        if self.mount.top_mps <= 0 or name == "turn round":  # turning on the spot changes what
            return  # is ahead: no edge is held for it
        if seen:
            near = [
                (r.distance_m, r.source)
                for r in self._grounds()
                if r.ground in kinds and math.isfinite(r.distance_m)
            ]
            if near:
                d, source = min(near, key=lambda x: x[0])
                self._edge[name] = self.travelled_m + d
                self._edge_by[name] = (source, self.travelled_m)
        elif name in self._edge:
            past = self._edge[name] + EDGE_CLEAR_M
            if (name == "drop" and self._level_at(name)) or (
                (name == "stairs down" and self.down_ok)
                or (name == "lone step" and self._may_cross_a_step())
                or (  # the 3D camera's own stairs down: the classifier never vouches for a drop
                    name == "drop"
                    and self._stairs_down()
                    and any(
                        r.source == Source.DEPTH_CAMERA and r.ground == Ground.STAIRS_DOWN
                        for r in self.ground.values()
                        if self._ok(r)
                    )
                )
                or (name == "lone step" and self._confirmed_step() is not None)
                or any(
                    r.source == Source.DEPTH_CAMERA
                    and self.travelled_m + _reach(r) >= past  # NaN never is
                    for r in self.ground.values()
                    if self._ok(r)
                )
            ):
                del self._edge[name]
                self._edge_by.pop(name, None)

    def _level_at(self, name: str) -> bool:
        """A held drop's edge is level ground after all, by two sensors of their own (#525): the
        cliff line and the 3D camera, both with fresh, trusted reports now, and each reading the
        ground at the edge's place:
        - the cliff line reads FLAT, the edge came from its own reading (it looks at one spot,
          the edge's), and the device has moved no more than EDGE_SPOT_M since;
        - the 3D camera reads FLAT or STAIRS_UP, with level ground measured (_reach) EDGE_SPOT_M
          past the edge.
        The camera alone cannot say this (close to the device its near ground is out of view),
        and neither can the camera's classifier, which gives no place. In Gazebo (9 Dec, #518's
        candidate B) the cliff line, leaning with the chassis while its arms came up, read a drop
        0.37 m ahead for 3 s; on its wheels it read flat floor, and the 3D camera the flight up
        1.1 m on: the drop held for good, since no ground past a flight up is ever measured 1 m
        past the edge."""
        by = self._edge_by.get(name)
        if by is None or by[0] != Source.CLIFF:
            return False
        if abs(self.travelled_m - by[1]) > EDGE_SPOT_M:
            return False
        at = self._edge[name] - self.travelled_m  # the edge, from the front now
        cliff, depth = self.ground.get(Source.CLIFF), self.ground.get(Source.DEPTH_CAMERA)
        cliff_level = cliff is not None and self._ok(cliff) and cliff.ground == Ground.FLAT
        depth_level = (
            depth is not None
            and self._ok(depth)
            and depth.ground in (Ground.FLAT, Ground.STAIRS_UP)
            and _reach(depth) >= at + EDGE_SPOT_M  # NaN never is
        )
        return cliff_level and depth_level

    def _held(self, name: str) -> bool:
        """The hazard of a stop branch was seen within hold_s: one reading over a limit, or one
        lost report, does not release the stop, and while it holds a hazard up to release_m past
        the limit still counts as seen (#97)."""
        return (
            name in self._latch
            or name in self._edge
            or self.now - self._seen_at.get(name, -math.inf) < self.limits.hold_s
        )

    def still(self) -> bool:
        """The device stops for something beside or behind it (STILL_LABELS), seen within hold_s:
        the host is to stand still, without the turn on the spot or the reverse it allows after
        other stops, which would swing a corner or back the device into it."""
        return self.decision.stop and self._still_seen()

    def _still_seen(self) -> bool:
        at = self._seen_at.get("still", -math.inf)
        return 0.0 <= self.now - at < self.limits.hold_s

    def _obstacle_reason(self) -> str:
        if not self._still_seen():
            return "Obstacle ahead, stopping"
        stop = self.obstacle_stop_m() + self.limits.release_m
        near = {r.label for r in self.obstacles.values() if self._ok(r) and r.distance_m <= stop}
        if not near & set(STILL_LABELS) and self.decision.reason in STILL_REASONS:
            return self.decision.reason  # held after its report went: said as it was
        return STILL_REASONS[1] if BEHIND in near else STILL_REASONS[0]

    def _position_lost(self) -> bool:
        """A position module reports, but neither GPS nor the lidar map has a recent, trusted
        position. Odometry does not count: it drifts, so it cannot tell a helper where the user
        is. A host without a position module is not slowed down for it."""
        return bool(self.positions) and not any(
            self._ok(r, self.limits.position_max_age_s)
            for r in self.positions.values()
            if r.source != PositionSource.ODOMETRY
        )

    def _link_lost(self) -> bool:
        """A link module reports, but neither Wi-Fi nor Bluetooth could carry an alert now."""
        lim = self.limits
        return bool(self.links) and not any(
            self._ok(r, lim.link_max_age_s)
            and r.connected
            and r.missed_heartbeats < lim.missed_heartbeats
            for r in self.links.values()
        )

    def _waiting_for_ground(self) -> bool:
        """Fewer of the host's ground sensors have ever reported than it has: at start-up the 3D
        camera's level ground can come before the camera's stairs. The classifier and the
        detector are the camera, as in _confirmed_step."""
        return len(self._ground_sensors_up()) < self.mount.ground_sensors

    def _depth_missing(self) -> bool:
        """The host has a 3D camera (Mount.depth_required) but no usable ground report from it now,
        once it has reported at all (before that, "waiting" says which sensors are up)."""
        return (
            self.mount.depth_required
            and Source.DEPTH_CAMERA in self.ground
            and not any(r.source == Source.DEPTH_CAMERA for r in self._grounds())
        )

    def _blind(self) -> bool:
        """D20: the host has a 3D camera (Mount.depth_required) and no usable ground report from
        it, gone or not up yet, and the device's front has come to the stop distance of a drop
        (drop_stop_m) from where the ground it last measured ends: what lies past it no sensor
        has seen. Without that measure, or without odometry or the host's speed (Mount.top_mps) to
        tell how far the device went since, at once. Once stopped, it holds until release_m more
        is free. Not mid-flight, where a stop is the worse (D16)."""
        if not self.mount.depth_required or self._on_flight():
            return False
        if any(r.source == Source.DEPTH_CAMERA for r in self._grounds()):
            return False
        if self._backing_to_wall():
            return False
        d = self.decision
        held = d.stop and (d.reason == BLIND_STOP or d.reason.startswith(WAITING))
        stop_m = self.drop_stop_m() + (self.limits.release_m if held else 0.0)
        return not self._on_seen_ground(stop_m)

    def _backing_to_wall(self) -> bool:
        """D21 and D20: backing up to the face the 3D camera and the ultrasonic ring agree on, the
        3D camera's view is that wall, not ground: it is alive (its fresh report is half of the
        agreement) and its ground report is unknown. The cliff line reads the floor just behind
        level then (a fresh, trusted CLIFF report of flat floor), the second ground sensor that
        way, and the static stop distance holds. In Gazebo D20 stopped SAHARA 0.6 m off the east
        wall with the cliff line reading flat floor 0.37 m behind (9 Dec)."""
        c = self.ground.get(Source.CLIFF)
        return (
            self.close.pair == Source.ULTRASONIC
            and Source.DEPTH_CAMERA in self.close.credited
            and c is not None
            and self._ok(c)
            and c.ground == Ground.FLAT
        )

    def _on_seen_ground(self, stop_m: float) -> bool:
        """Whether the point stop_m ahead of the front is on the ground the 3D camera last
        measured (D20). By odometry, when it ran on unbroken since that report: the point, where
        the device now heads, before the end of that ground and inside the strip it was measured
        in (Mount.depth_strip_rad either side of the camera's heading then), so a turn and a drive
        on leave it as soon as the point does (review of #414). Else from the speeds the core
        allowed, straight on (an upper bound on the way gone, also while the device stood still).
        False when nothing was measured or the way gone cannot be told."""
        place, seen, gaps, _ = self._seen_to
        front = self.mount.front_m(self.mode, self._switching())
        pose = self.close.pose(self.now)
        if seen is not None and pose is not None and self.close.gaps == gaps:
            (x0, y0, h0, reach), (x, y, h), sign = seen, pose, self.close.sign
            ahead = sign * (front + stop_m)  # the way looked at, in odometry's forward
            px, py = x - x0 + ahead * math.cos(h), y - y0 + ahead * math.sin(h)
            along = sign * (px * math.cos(h0) + py * math.sin(h0))
            along -= self.mount.sensor_m(Source.DEPTH_CAMERA)  # from the camera's place then
            side = -px * math.sin(h0) + py * math.cos(h0)
            return along < reach and abs(side) <= along * math.tan(self.mount.depth_strip_rad)
        if self.mount.top_mps <= 0:
            return False
        return place - self.travelled_m - front > stop_m  # NaN never is

    def _blind_reason(self) -> str:
        return self._waiting_reason("stopping") if self._waiting_for_ground() else BLIND_STOP

    def _ground_sensors_up(self) -> set:
        return {SENSOR_OF.get(source, source) for source in self.ground}

    def _waiting_reason(self, doing: str = "slowing down") -> str:
        """Which sensors are up, so the person or a helper knows what to check when one never
        comes (Waqas, #152): "Waiting for the ground sensors (1 of 2 up: the 3D camera), slowing
        down". The core knows how many to expect, not which, so it names those that are up."""
        up = sorted(SENSOR_NAMES.get(s, s.name.lower()) for s in self._ground_sensors_up())
        return f"{WAITING} ({len(up)} of {self.mount.ground_sensors} up: {', '.join(up)}), {doing}"

    def _someone_near(self) -> PresenceReport | None:
        """A person sensed without a camera (Wi-Fi), recently and trusted. It has no distance, so it
        only slows the device, and only when nothing else does (#194, D15)."""
        lim = self.limits
        near = [
            r for r in self.presence.values() if self._ok(r, lim.presence_max_age_s) and r.present
        ]
        return max(near, key=lambda r: r.trust, default=None)

    def _someone_near_reason(self) -> str:
        r = self._someone_near()
        where = f" ({r.zone})" if r is not None and r.zone else ""
        return f"{SOMEONE_NEAR}{where}, slowing down"

    def _sound_heard(self) -> SoundReport | None:
        """A siren or a horn heard recently, trusted and above its confidence floor: a siren before
        a horn, then the surer one. It has no distance and a sound alone is no proof of danger, so
        it only slows the device, below every stop and every other slow-down (#47)."""
        lim = self.limits
        floor = {SoundKind.SIREN: lim.siren_min_confidence, SoundKind.HORN: lim.horn_min_confidence}
        heard = [
            r
            for r in self.sounds.values()
            if self._ok(r, lim.sound_max_age_s) and r.confidence >= floor[r.kind]
        ]
        return max(heard, key=lambda r: (r.kind == SoundKind.SIREN, r.confidence), default=None)

    def _sound_reason(self) -> str | None:
        r = self._sound_heard()
        if r is None:
            return None
        b = r.bearing_rad
        if not math.isfinite(b):
            where = "nearby"
        elif abs(b) <= math.pi / 4:
            where = "ahead"
        elif abs(b) >= 3 * math.pi / 4:
            where = "behind you"
        else:
            where = "on your left" if b > 0 else "on your right"
        return f"A {SOUND_NAMES[r.kind]} {where}, slowing down"

    def _health(self) -> HealthReport | None:
        """The health report, if recent and trusted; otherwise it is ignored, as the others are."""
        return self.health if self._ok(self.health, self.limits.health_max_age_s) else None

    def _hold_drive_faults(self) -> None:
        """A fault reported fresh stays open for fault_hold_s after its last report, and is closed
        only by a fresh report without it: a stale or missing report never releases it."""
        h, hold = self._health(), self.limits.fault_hold_s
        for name in ("actuator_fault", "overcurrent"):
            if h is not None and getattr(h, name):
                self._seen_at[name] = self.now
                self._fault_open.add(name)
            elif h is not None and self.now - self._seen_at.get(name, -math.inf) >= hold:
                self._fault_open.discard(name)

    def _climbing_on_tracks(self) -> bool:
        """On tracks and tilted: the load of a flight, where overcurrent is normal. Not the
        tipping rule's _on_flight, which also counts level tracks with a step in sight: level at
        the foot of the stairs, overcurrent still stops."""
        return self.mode == Mode.TRACKS and self.tilted

    def _drive_fault(self) -> bool:
        """Stops: an actuator fault always; overcurrent too, except on a flight, where it is
        normal under load and a stop on the nosings is worse (_overload_on_flight slows instead)."""
        return "actuator_fault" in self._fault_open or (
            "overcurrent" in self._fault_open and not self._climbing_on_tracks()
        )

    def _overload_on_flight(self) -> bool:
        return "overcurrent" in self._fault_open and self._climbing_on_tracks()

    def _overload_slow(self) -> None:
        speed = self.limits.slow if self.automatic else min(self.user_speed, self.limits.slow)
        self._set(Mode.TRACKS, False, speed, OVERLOAD_ON_FLIGHT, Priority.WARNING)

    def _battery_below(self, level: float) -> bool:
        h = self._health()
        return h is not None and h.battery < level  # NaN (unknown) is never below

    def _health_slow(self) -> str | None:
        """Why the health says to slow down: a hot motor, or a battery nearly flat. Never a stop
        for the battery: a stop on a flight of stairs, or going down, would leave the user there.
        The battery only slows (the tracks already are) and says so; the low-battery warning sits
        at the bottom of the tree and changes nothing but the words."""
        h = self._health()
        if h is not None and h.motor_hot:
            return MOTOR_HOT
        return BATTERY_CRITICAL if self._battery_below(self.limits.battery_critical) else None

    def _slipping(self) -> bool:
        """Wheel slip, but not while the slides move after a change to wheels: the tracks going
        up pull the wheels against the odometry, and that is no slip. In Gazebo, on the street
        past the curb, the chair went to wheels, "slipped" 0.1 s later, went back to tracks, and
        each change started the slides' time again. After a change to tracks it still counts, so
        real slip keeps the chair on tracks at slow speed (on level ground nothing else would)."""
        settling = self.mode == Mode.WHEELS and self._switching()
        return self._ok(self.motion) and self.motion.wheel_slip and not settling

    def _step_still_ahead(self) -> GroundReport | None:
        """On tracks for a step, the nearest step up or curb a sensor still measures ahead within
        step_m: the tracks stay down, with the same words. Two sensors put the chair on tracks, but
        one camera's report comes late now and then; on level ground before a curb in Gazebo, the
        chair went from tracks to wheels and back several times a second, and the 3D camera saw
        the tracks coming down as a step at 0 m, which stopped it."""
        step_m = self.limits.step_m + self.mount.tip_lead_m(self.mode, self._switching())
        near = [
            r for r in self._grounds() if r.ground in HOLD_TRACKS_FOR and r.distance_m <= step_m
        ]
        return min(near, key=lambda r: r.distance_m, default=None)

    def _below(self) -> Mode:
        """Wheels, unless the chair is on tracks for a step seen less than tracks_min_s ago: the
        branches below "hold tracks" keep their speed and reason, and only the mode stays."""
        recent = 0.0 <= self.now - self.step_seen_at < self.limits.tracks_min_s
        slipped = 0.0 <= self.now - self.slip_seen_at < self.limits.slip_tracks_s
        return Mode.TRACKS if self.mode == Mode.TRACKS and (recent or slipped) else Mode.WHEELS

    def _level_held(self) -> bool:
        return (
            self.level_since is not None and self.now - self.level_since >= self.limits.level_hold_s
        )

    def _slow_held(self) -> str | None:
        """The slow-down's reason, or the last one for slow_hold_s after it was last seen. Holding
        a slow-down only ever errs towards slower."""
        reason = self._slow_reason()
        last = self._slow_last
        if reason is not None:
            self._slow_last = (reason, self.now)
            return reason
        if last is not None and 0.0 <= self.now - last[1] < self.limits.slow_hold_s:
            return last[0]
        return None

    def _slow_reason(self) -> str | None:
        lim = self.limits
        # at full speed's stop time: slowing down must not shrink the reach that asked for it
        if self._obstacle_within(lim.obstacle_slow_m, 1.0):
            return "Obstacle ahead, slowing down"
        if self._obstacle_within(lim.obstacle_slow_m, 1.0, passage=True):
            beside = any(r.label == CLOSE_BESIDE for r in self.obstacles.values() if self._ok(r))
            return BESIDE_SLOW if beside else PASSAGE_SLOW
        grounds = self._grounds()
        near = [r for r in grounds if not r.distance_m > lim.step_m]  # unknown distance counts
        if any(r.ground == Ground.DROP and r.confirmed for r in near):
            return "Drop ahead, slowing down"
        # an unconfirmed drop warns from as far as a confirmed one would have stopped the device
        reach = lim.edge_m + self.mount.travel_m(self.moving_speed) + self.mount.walker_reach_m
        warn_m = max(lim.step_m, reach)
        if any(
            r.ground == Ground.DROP and not r.confirmed and not r.distance_m > warn_m
            for r in grounds
        ):
            return UNSURE
        if any(r.ground == Ground.RAMP for r in near):
            return "Ramp ahead, slowing down"
        if any(r.ground in STEPS for r in near):
            return "Possible step ahead, slowing down"
        if self._bump():  # felt, not seen: only slower, and below every stop (D17)
            return BUMP_SLOW
        return None

    def _tilt_known(self) -> bool:
        """A fresh, trusted motion report with a pitch and a roll. A NaN angle is no reading: its
        tip margin would come out as inf (min(inf, nan) is inf), and a tip stop was let go at
        full speed on it (#473)."""
        m = self.motion
        return self._ok(m) and math.isfinite(m.pitch_rad) and math.isfinite(m.roll_rad)

    def _tip_margin_deg(self) -> float:
        """The static tip-over margin now, or inf when it is unknown: no fresh motion report with
        both angles, or no centre of mass or support for the mode in the Mount."""
        mount = self.mount
        length, width = mount.support_m(self.mode if self.automatic else self.user_mode)
        if not self._tilt_known() or not (mount.com_height_m > 0 and length > 0 and width > 0):
            return math.inf
        m = self.motion
        return tip_margin(
            m.pitch_rad,
            m.roll_rad,
            mount.com_height_m,
            length,
            width,
            mount.com_fore_m,
            mount.com_left_m,
        ).least_deg

    def _on_flight(self) -> bool:
        """On tracks, level across and tilted along, or with a step in sight: mid-flight, where a
        stop is the worse. Rolled is never a flight: stairs go up and down, not sideways (review
        of #282)."""
        mode = self.mode if self.automatic else self.user_mode
        m = self.motion if self._ok(self.motion) else None
        if mode != Mode.TRACKS or (m is not None and abs(m.roll_rad) >= self.limits.level_rad):
            return False
        return self.level_since is None or self._confirmed_step() is not None

    def _tipping(self) -> bool:
        held = self.decision.reason == TIP_STOP  # a stop holds until the margin is back up
        if held and not self._tilt_known():
            return True  # the IMU dropped out: a stop is not released by what it cannot see
        lim = self.limits
        margin = self._tip_margin_deg()
        release = lim.margin_release_deg if held else 0.0
        if margin < lim.margin_stop_deg + release:
            return True
        # only slowing down gives way to a step or slip on wheels, which change to tracks (and
        # slow down too): tipping stays above them for a stop, not for a slow-down (review)
        changing = self.automatic and self.mode != Mode.TRACKS
        return margin < lim.margin_slow_deg + release and not (
            changing and (self._confirmed_step() is not None or self._slipping())
        )

    def _tip(self):
        """Slow down below margin_slow_deg, stop below margin_stop_deg. On a flight of stairs a
        stop is worse than the tilt: the device would stand tilted on the nosings, and the rider
        cannot step off. There it holds the slow speed on tracks and says so. This is a judgement
        for the team to review (docs/decisions.md, D16)."""
        lim = self.limits
        mode = self.mode if self.automatic else self.user_mode
        speed = lim.slow if self.automatic else min(lim.slow, self.user_speed)
        held = self.decision.reason == TIP_STOP
        margin = self._tip_margin_deg()
        lost = held and not self._tilt_known()  # the IMU dropped out: keep stopping
        if lost or margin < lim.margin_stop_deg + (lim.margin_release_deg if held else 0.0):
            if self._on_flight() and not lost:
                self._set(mode, False, speed, TIP_STAIRS, Priority.WARNING)
            else:
                self._set(mode, True, 0.0, TIP_STOP, Priority.URGENT)
        else:
            self._set(mode, False, speed, TIP_SLOW, Priority.WARNING)

    # ---- the tree

    def _set(self, mode, stop, speed, reason, priority):
        self.decision = Decision(mode, stop, speed, reason, priority)

    def _stop(self, reason):
        self._set(self.mode, True, 0.0, reason, Priority.URGENT)

    def _manual(self):
        """The user drives, on the undercarriage they chose. With no ground sensor at all, not all
        of the host's ground sensors up yet, or no 3D camera now on a host that has one, MANA
        cannot see a drop, so it slows down as in automatic mode (#85; the start-up case found by
        tools/verify_tree.py, #303)."""
        if self._grounds() and not self._waiting_for_ground() and not self._depth_missing():
            if (why := self._health_slow() or self._sound_reason()) is None:
                self._set(self.user_mode, False, self.user_speed, "Manual mode", Priority.INFO)
            else:  # a hot motor or a flat battery limits the user too
                speed = min(self.user_speed, self.limits.slow)
                self._set(self.user_mode, False, speed, why, Priority.WARNING)
        else:
            speed = min(self.user_speed, self.limits.slow)
            if not self._grounds():
                reason = NO_GROUND
            elif self._waiting_for_ground():
                reason = self._waiting_reason()
            else:
                reason = NO_DEPTH
            self._set(self.user_mode, False, speed, reason, Priority.WARNING)

    def _tracks(self):
        if self.down_ok and self._held("stairs down"):  # as the "going down" branch decides
            reason = "Going down the stairs on tracks"
        elif (self._confirmed_step(bump=True) or self._step_still_ahead()).ground == Ground.CURB:
            reason = "Curb ahead, changing to tracks"
        else:
            reason = "Stairs ahead, changing to tracks"
        if reason != "Going down the stairs on tracks":
            self.step_seen_at = self.now  # a step up or a curb: see tracks_min_s
        self._set(Mode.TRACKS, False, self.limits.slow, reason, Priority.WARNING)

    def _slip(self):
        self.slip_seen_at = self.now
        self._set(
            Mode.TRACKS, False, self.limits.slow, "Wheel slip, changing to tracks", Priority.WARNING
        )

    def _build(self):
        lim = self.limits

        def branch(name, test, act):
            return py_trees.composites.Sequence(
                name, memory=False, children=[_Check(name + "?", test), _Act(name, act)]
            )

        return py_trees.composites.Selector(
            "decide",
            memory=False,
            children=[
                branch(
                    "user stop", lambda: self.stopped_by_user, lambda: self._stop("Stopped by you")
                ),
                branch(
                    "drop",
                    lambda: self._held("drop"),
                    lambda: self._stop(self._drop_reason()),
                ),
                branch(
                    "obstacle",
                    lambda: self._held("obstacle"),
                    lambda: self._stop(self._obstacle_reason()),
                ),
                branch(  # above manual too: a driving command does not roll onto it
                    "lone step",
                    lambda: self._held("lone step") and not self._may_cross_a_step(),
                    lambda: self._stop(STEP_STOP),
                ),
                branch(  # above manual: a driving command at the question does not drive on
                    "stairs down",  # a yes ends the question at once; a lost report does not
                    lambda: self._held("stairs down") and not self.down_ok,
                    lambda: self._stop(ASK_DOWN),
                ),
                branch(  # below every hazard stop, so a drop or an obstacle is still what is said;
                    "drive fault",  # above going down and manual: a faulty drive is not driven
                    self._drive_fault,
                    lambda: self._stop(DRIVE_FAULT),
                ),
                branch(  # on a flight: stay on tracks, slowly, and say why (not a stop)
                    "overload on flight",
                    self._overload_on_flight,
                    self._overload_slow,
                ),
                branch(  # and after the yes, down on tracks whatever the mode
                    "going down",
                    lambda: self._held("stairs down") and self.down_ok,
                    self._tracks,
                ),
                branch(  # above manual: a driving command does not tip the device over
                    "tipping",  # below the stairs-down question and the way down: they come first
                    self._tipping,
                    self._tip,
                ),
                branch(  # climb_reverse (#376): above manual and "step": it is not climbed forward
                    "turn round",
                    lambda: self._held("turn round"),
                    lambda: self._stop(ASK_TURN[self.turn_for]),
                ),
                branch(  # D20, above manual and the tracks: no driving onto ground not seen
                    "blind",
                    self._blind,
                    lambda: self._stop(self._blind_reason()),
                ),
                branch(
                    "manual",
                    lambda: not self.automatic,
                    self._manual,
                ),
                branch(
                    "step",
                    lambda: (
                        self._confirmed_step(bump=True) is not None
                        or (self.mode == Mode.TRACKS and self._step_still_ahead() is not None)
                    ),
                    self._tracks,
                ),
                branch(
                    "slip",
                    self._slipping,
                    self._slip,
                ),
                branch(
                    "hold tracks",
                    lambda: self.mode == Mode.TRACKS and not self._level_held(),
                    lambda: self._set(
                        Mode.TRACKS,
                        False,
                        lim.slow,
                        "On tracks until the ground is level",
                        Priority.INFO,
                    ),
                ),
                branch(
                    "no ground",
                    lambda: not self._grounds(),
                    lambda: self._set(
                        self._below(),
                        False,
                        lim.slow,
                        NO_GROUND,
                        Priority.WARNING,
                    ),
                ),
                branch(
                    "slow",
                    lambda: self._slow_held() is not None,
                    lambda: self._set(
                        self._below(), False, lim.slow, self._slow_held(), Priority.WARNING
                    ),
                ),
                branch(  # below the tracks and the other slow-downs: it only ever slows
                    "health slow",
                    lambda: self._health_slow() is not None,
                    lambda: self._set(
                        self._below(), False, lim.slow, self._health_slow(), Priority.WARNING
                    ),
                ),
                branch(  # below every stop and slow-down above: it only ever lowers the speed (#47)
                    "sound",
                    lambda: self._sound_heard() is not None,
                    lambda: self._set(
                        self._below(), False, lim.slow, self._sound_reason(), Priority.WARNING
                    ),
                ),
                branch(  # below every hazard: it has no distance, and it never stops
                    "someone near",
                    lambda: self._someone_near() is not None,
                    lambda: self._set(
                        self._below(),
                        False,
                        lim.slow,
                        self._someone_near_reason(),
                        Priority.WARNING,
                    ),
                ),
                branch(
                    "waiting",
                    self._waiting_for_ground,
                    lambda: self._set(
                        self._below(), False, lim.slow, self._waiting_reason(), Priority.WARNING
                    ),
                ),
                branch(  # up before, gone now: nothing else here can see a drop
                    "no depth",
                    self._depth_missing,
                    lambda: self._set(self._below(), False, lim.slow, NO_DEPTH, Priority.WARNING),
                ),
                branch(
                    "no alert link",
                    self._link_lost,
                    lambda: self._set(
                        self._below(),
                        False,
                        lim.slow,
                        "No alert link, slowing down",
                        Priority.WARNING,
                    ),
                ),
                branch(
                    "no position",
                    self._position_lost,
                    lambda: self._set(
                        self._below(),
                        False,
                        lim.slow,
                        "Position unknown, slowing down",
                        Priority.WARNING,
                    ),
                ),
                branch(  # full speed and only a warning: it never masks a hazard or a stop
                    "battery low",
                    lambda: self._battery_below(lim.battery_low),
                    lambda: self._set(  # on tracks kept after a step: slowly, as "wheels" is
                        self._below(),
                        False,
                        1.0 if self._below() == Mode.WHEELS else lim.slow,
                        BATTERY_LOW,
                        Priority.WARNING,
                    ),
                ),
                _Act(
                    "wheels",
                    lambda: (
                        self._set(Mode.WHEELS, False, 1.0, "Level ground", Priority.INFO)
                        if self._below() == Mode.WHEELS
                        else self._set(
                            Mode.TRACKS,
                            False,
                            lim.slow,
                            "On tracks until the ground is level",
                            Priority.INFO,
                        )
                    ),
                ),
            ],
        )


@dataclass(frozen=True)
class _Seen:
    """One 3D report, as the close approach keeps it."""

    stamp: float
    trust: float
    front_m: float  # from the device's front
    side_m: float  # left of the sensor's line (REP 103); NaN when the bearing is unknown
    place_m: float  # along the way, by odometry: where it stands
    label: str
    surface_m: float


class CloseApproach:
    """Close approach to static structure (Limits.static_clear_m): which reports are stopped for at
    static_clear_m instead of obstacle_stop_m. One rule, for the core and for the monitor, each with
    its own copy fed the same reports. All of these, or the full margin:

    - ready (_ready): the setting on, odometry fresh (where things stand is told from how far the
      device really went), and a detector looking (a trusted frame on detector_frame within
      DETECTOR_LIVE_S) that has named nothing but STATIONARY things within obstacle_slow_m, at any
      trust it sends, for VETO_S;
    - agreed (_agree): the 3D camera and the lidar both report a straight face at least
      static_surface_m long (the 3D camera's reaching structure.FACE_TOP_M up: not a lying person, a
      bed or a cabinet), at the same place along the way and across it, the 3D camera's labelled
      as structure. The lidar's plane meets a flight's risers as a wall, but the 3D camera reads
      the flight as steps, or a riser too high as a face too low: they never agree there;
    - steady (_steady): each sensor's place for it, by odometry, held still for the last second;
    - come from afar (_from_afar): each sensor first saw it further off than obstacle_stop_m and
      has followed it since: a gap, a late report, or a step towards the device of more than
      static_nearer_m starts a new track, so a door shut or a panel pushed in front of a stopped
      device keeps the full margin until it is gone.

    Inside the lidar's blind zone (Mount.lidar_min_m) and BLIND_MARGIN_M past it, a face agreed
    within HANDOVER_S stays static on the 3D camera alone while it reads it as long a face at the
    same place and side. The stop is for the nearer of the two sensors' places (watch), and its
    distance is told from odometry, not from the last report (which may be half a second old). A
    static face that neither sensor reports any more holds a stop (blind) until odometry has
    measured the device backing off past obstacle_stop_m and release_m, or turning TURN_RAD away,
    or the 3D camera measures the ground BLIND_CLEAR_M past where it stood (a lift door opened),
    and the device's whole width clear that far (not through a gap narrower than the device), for
    CLEAR_S over CLEAR_FRAMES frames, with a detector looking that named no glass for GLASS_S and
    the lidar reporting nothing in the way before there (_seen_past). For RELEASE_CRAWL_S of
    moving after any face is let go, the device goes no faster than the crawl (let_go).

    Odometry is taken as the core takes any report: a non-finite one is dropped, a late one too,
    and a stamp further back than clock_back_s is a clock gone back, which also forgets what the
    detector named and when it last looked. Across a gap longer than max_age_s nothing is counted,
    and a stale odometry means the full margin. None of these lets a held face go."""

    def __init__(self, limits: Limits, mount: Mount):
        self.lim, self.mount = limits, mount
        self._turn = 0.0  # the last turn rate odometry gave
        self.sign = 1.0  # the way looked at, in odometry's forward: -1 behind (two_way)
        self.odo: tuple[float, float, float] | None = None  # stamp, odometer, speed
        self.heading = 0.0  # from odometry's turn rate
        self.path = 0.0  # the way gone either way, by odometry (DecisionCore._short_of_the_flight)
        self.gaps = 0  # breaks in the odometer: a gap or the clock gone back (DecisionCore._blind)
        self.xy = (
            0.0,
            0.0,
        )  # where the device is, from odometry, in its frame (DecisionCore._blind)
        self.seen: dict[Source, list[_Seen]] = {}  # each 3D sensor's last APPROACH_WINDOW_S
        self.start: dict[Source, float] = {}  # where each sensor's track began, from the front
        # the ring's track saw a face at least static_surface_m wide since it began (D21)
        self.wide: dict[Source, bool] = {}
        self.level = True  # on wheels and level, as the caller last said (update, D21)
        self.detector_at = -math.inf
        self.veto_until = -math.inf
        self.agreed: tuple[float, float, float] | None = None  # when, where and which side
        self.watch: tuple[float, float] | None = None  # the static face's place, and the heading
        self.blind: float | None = None  # its place while neither sensor reports it
        self.credited: set = set()
        self.glass_at = -math.inf  # when the detector last named glass
        self.clear: list[float] = []  # the 3D camera's frames in a row seeing the ground past it
        self.released_at = -math.inf  # when a held face was last let go

    def on_odometry(self, stamp: float, speed_mps: float, turn_rad_s: float = 0.0) -> None:
        if not all(math.isfinite(x) for x in (stamp, speed_mps, turn_rad_s)):
            return  # dropped: the odometry goes stale, and the full margin holds
        old, lim = self.odo, self.lim
        if old is None:
            self.odo = (stamp, 0.0, speed_mps)
        elif stamp < old[0]:
            if old[0] - stamp <= lim.clock_back_s:
                return  # late: dropped, as the core drops any late report
            # the clock went back (a world reset, a bag played again): what was seen and named
            # is from another run. The odometer carries on from where it was, so a held face
            # stays held, until it is let go by what is seen from now on
            self.seen.clear()
            self.agreed = None
            self.detector_at = self.veto_until = self.glass_at = self.released_at = -math.inf
            self.clear = []
            self.odo = (stamp, old[1], speed_mps)
            self.gaps += 1
        elif stamp - old[0] > lim.max_age_s:
            self.odo = (stamp, old[1], speed_mps)  # a gap: how far it went is not known, none
            self.gaps += 1
        else:
            dt = stamp - old[0]
            self.odo = (stamp, old[1] + old[2] * dt, speed_mps)
            mid = self.heading + self._turn * dt / 2.0
            self.xy = (
                self.xy[0] + old[2] * dt * math.cos(mid),
                self.xy[1] + old[2] * dt * math.sin(mid),
            )
            self.heading += self._turn * dt
            self.path += abs(old[2]) * dt
        self._turn = turn_rad_s

    def pose(self, stamp: float) -> tuple[float, float, float] | None:
        """Where the device is and its heading at stamp, from odometry (x, y, heading in its
        frame); None without fresh odometry."""
        if self.odometer(stamp) is None:
            return None
        dt, v = stamp - self.odo[0], self.odo[2]
        h = self.heading + self._turn * dt
        mid = self.heading + self._turn * dt / 2.0
        return self.xy[0] + v * dt * math.cos(mid), self.xy[1] + v * dt * math.sin(mid), h

    def odometer(self, stamp: float) -> float | None:
        """How far the device has gone along the way looked at, at stamp; None without fresh
        odometry."""
        if self.odo is None or not abs(stamp - self.odo[0]) <= self.lim.max_age_s:
            return None
        return self.sign * (self.odo[1] + self.odo[2] * (stamp - self.odo[0]))

    def path_m(self, stamp: float) -> float | None:
        """How far the device has gone either way, at stamp; None without fresh odometry."""
        if self.odometer(stamp) is None:
            return None
        return self.path + abs(self.odo[2]) * abs(stamp - self.odo[0])

    def speed_mps(self, now: float) -> float:
        """The measured speed, either way; inf without fresh odometry."""
        if self.odometer(now) is None:
            return math.inf
        return abs(self.odo[2])

    def on_frame(self, r: ObstacleReport, front_m: float) -> None:
        """A detector_frame report: the detector looked; and what it named, if anything."""
        if r.trust >= self.lim.min_trust:
            self.detector_at = max(self.detector_at, r.stamp)
        self._veto(r, front_m)

    def _veto(self, r: ObstacleReport, front_m: float) -> None:
        if r.label == "glass":
            self.glass_at = max(self.glass_at, r.stamp)
        if front_m <= self.lim.obstacle_slow_m and r.label not in STATIONARY:  # NaN never is
            self.veto_until = max(self.veto_until, r.stamp + VETO_S)

    def on_obstacle(self, r: ObstacleReport, front_m: float) -> None:
        """A report, with its distance from the device's front as the caller measures it."""
        lim = self.lim
        if r.source == Source.DETECTOR:
            self._veto(r, front_m)
            return
        if r.source not in (Source.DEPTH_CAMERA, self.pair):
            return
        if r.label in STILL_LABELS + PASSING or (not math.isfinite(front_m) and r.label):
            # beside or behind the device (kept apart, obstacle_key), beside the way (a jamb a hand
            # off, which would otherwise count as the held face still seen), or a labelled report
            # clearing another of the sender's: not this track
            return
        seen = self.seen.setdefault(r.source, [])
        odo = self.odometer(r.stamp)
        if odo is None or not math.isfinite(front_m):
            # the ring's scan with no echo is a scan missed, not the face gone: its track lapses
            # only when no report comes for max_age_s (in Gazebo one scan in a few lost the east
            # wall, and every loss began the track again near, never wide from afar; D21). A side
            # echo nearer than the face (proximity.broken_by) is reported at its own range: a
            # new track below, which must be wide from afar again (review of #480)
            if odo is None or r.source != Source.ULTRASONIC:
                seen.clear()
            return
        place = odo + front_m
        if seen and (
            r.stamp <= seen[-1].stamp
            or r.stamp - seen[-1].stamp > lim.max_age_s
            or place < seen[-1].place_m - lim.static_nearer_m  # nearer: something else
            or abs(place - seen[-1].place_m) > APPROACH_JUMP_M
        ):
            seen.clear()  # late, a gap, or something else: a new track
        if not seen:
            self.start[r.source] = front_m
            self.wide[r.source] = False
        # behind with the ring the 3D camera's face must be as long as a wall's (RING_FACE_M)
        ring = self.pair == Source.ULTRASONIC
        need = RING_FACE_M if ring and r.source == Source.DEPTH_CAMERA else lim.static_surface_m
        self.wide[r.source] = self.wide[r.source] or r.surface_m >= need
        side = r.distance_m * math.sin(r.bearing_rad)  # NaN for an unknown bearing
        seen.append(_Seen(r.stamp, r.trust, front_m, side, place, r.label, r.surface_m))
        seen[:] = [s for s in seen if s.stamp >= r.stamp - APPROACH_WINDOW_S]

    @property
    def pair(self) -> Source:
        """The sensor that must agree with the 3D camera: the lidar, or behind a way with none the
        ultrasonic ring (Mount.ring_clear_m, D21)."""
        return Source.ULTRASONIC if self.mount.ring_clear_m > 0 else Source.LIDAR

    def clear_m(self) -> float:
        """How near static structure is stopped for, from the front (plus the travel while
        stopping): the ring's own distance behind, else static_clear_m."""
        ring = self.pair == Source.ULTRASONIC
        return self.mount.ring_clear_m if ring else self.lim.static_clear_m

    def _ready(self, now: float) -> bool:
        lim = self.lim
        if self.pair == Source.ULTRASONIC:
            # no detector looks this way: on wheels and level only (never on a flight or with
            # the arms moving), and the face must prove itself wider than a person (_agree_ring)
            # and only with the all-round view (Mount.surround): something low that steps in behind
            # is under the 3D camera's view and may be in a side cone of the ring only (review of
            # #480)
            return (
                self.level
                and self.mount.surround
                and self.mount.top_mps > 0
                and self.odometer(now) is not None
            )
        return (
            lim.static_clear_m > 0
            and self.mount.top_mps > 0
            and self.odometer(now) is not None
            and 0.0 <= now - self.detector_at <= DETECTOR_LIVE_S
            and now >= self.veto_until
        )

    def _last(self, source: Source, now: float) -> _Seen | None:
        seen = self.seen.get(source)
        if not seen:
            return None
        s = seen[-1]
        fresh = 0.0 <= now - s.stamp <= self.lim.max_age_s and s.trust >= self.lim.min_trust
        return s if fresh else None

    def _steady(self, source: Source, now: float) -> bool:
        lim = self.lim
        seen = [s for s in self.seen.get(source, ()) if s.stamp >= now - APPROACH_WINDOW_S]
        if len(seen) < 3 or seen[-1].stamp - seen[0].stamp < APPROACH_SPAN_S:
            return False
        places = [s.place_m for s in seen]
        nearer = max(max(places[:i]) - p for i, p in enumerate(places) if i)  # came closer
        return nearer <= lim.static_nearer_m and max(places) - min(places) <= lim.static_spread_m

    def _from_afar(self, source: Source) -> bool:
        return self.start.get(source, 0.0) > self.lim.obstacle_stop_m

    def _agree(self, d: _Seen, li: _Seen) -> bool:
        lim = self.lim
        return (
            d.label in WALL_LABELS
            and li.label == ""
            and d.surface_m >= lim.static_surface_m
            and li.surface_m >= lim.static_surface_m
            and abs(d.place_m - li.place_m) <= AGREE_M
            and abs(d.side_m - li.side_m) <= AGREE_SIDE_M  # False for NaN
        )

    def _agree_ring(self, d: _Seen, ring: _Seen) -> bool:
        """The 3D camera and the ultrasonic ring on one face (D21): the 3D camera's straight face
        at least static_surface_m long, reaching structure.FACE_TOP_M up (not a person, a lying
        one, a bed or a cabinet), labelled structure or a plain obstacle: SAHARA's rear reader
        calls the campus5 east wall "obstacle" from 1.2 m in (Gazebo, 9 Dec), never a walker or
        anything beside; the ring's three cones on one straight face now (its surface_m above 0),
        and at least static_surface_m wide since its track began (from afar: a person's width
        fills the side cones only within 1.2 m); at the same place along the way, and across it
        the 3D camera's point within the ring's cones (RING_SPAN_RAD: an echo has no bearing).
        The east wall 1.1 m behind was a face 1.6 m long at -0.34 rad to the 3D camera."""
        lim = self.lim
        return (
            d.label in (*WALL_LABELS, RING_OBSTACLE)
            and ring.label == ""
            and self._longest(Source.DEPTH_CAMERA) >= lim.static_surface_m
            and self.wide.get(Source.DEPTH_CAMERA, False)
            and self._longest(Source.ULTRASONIC) > 0
            and self.wide.get(Source.ULTRASONIC, False)
            and abs(d.place_m - ring.place_m) <= AGREE_M
            and abs(d.side_m) <= d.front_m * math.tan(RING_SPAN_RAD)  # False for NaN
        )

    def _longest(self, source: Source) -> float:
        """The longest face this sensor's track measured over APPROACH_WINDOW_S (D21): the rear
        3D camera's face length on the east wall read 0.52 to 1.8 m frame by frame, and one short
        frame dropped the credit and stopped the chair for good (Gazebo, 9 Dec). A person's is
        short in every frame."""
        return max((s.surface_m for s in self.seen.get(source, ())), default=0.0)

    def _handover(self, d: _Seen, now: float) -> bool:
        m, lim = self.mount, self.lim
        front = max(m.front_wheels_m, m.front_tracks_m)
        blind_m = m.lidar_min_m + m.lidar_m - front  # nearer than this, from the front, no echo
        return (
            m.lidar_min_m > 0
            and self.agreed is not None
            and 0.0 <= now - self.agreed[0] <= HANDOVER_S
            and d.label in WALL_LABELS
            and d.surface_m >= lim.static_surface_m
            and abs(d.place_m - self.agreed[1]) <= lim.static_nearer_m
            and abs(d.side_m - self.agreed[2]) <= AGREE_SIDE_M  # False for NaN
            and d.front_m <= blind_m + BLIND_MARGIN_M
        )

    def update(
        self, now: float, ground: tuple[float, float, float] | None = None, level: bool = True
    ) -> set:
        """The sources whose report is static structure now (kept as `credited`), and the blind
        hold. ground: the 3D camera's fresh, level ground report, (stamp, how far past the
        front it measured the ground, how far past the front it saw the device's whole width
        clear); None without one. level: on wheels, level, the undercarriage not changing (the
        ring's pair only, D21)."""
        pair, self.level = self.pair, level
        d, li = self._last(Source.DEPTH_CAMERA, now), self._last(pair, now)
        agree = self._agree_ring if pair == Source.ULTRASONIC else self._agree
        credited = set()
        if self._ready(now) and d is not None and self._from_afar(Source.DEPTH_CAMERA):
            steady = self._steady(Source.DEPTH_CAMERA, now)
            if (
                li is not None
                and steady
                and agree(d, li)
                and self._steady(pair, now)
                and self._from_afar(pair)
            ):
                credited = {Source.DEPTH_CAMERA, pair}
                place = min(d.place_m, li.place_m)  # the nearer of the two
            elif pair == Source.LIDAR and li is None and steady and self._handover(d, now):
                credited = {Source.DEPTH_CAMERA}
                place = min(d.place_m, self.watch[0]) if self.watch else d.place_m
            if credited:
                # behind with the ring, the face is square behind (its middle cone), which the
                # all-round view's report is then held to (surround_is_face), not the 3D camera's
                # point on it
                side = 0.0 if pair == Source.ULTRASONIC else d.side_m
                self.agreed = (now, d.place_m, side)
                self.watch = (place, self.heading)
        self._update_blind(now, credited, ground)
        self.credited = credited
        return credited

    def let_go(self, now: float) -> bool:
        """A held face was let go within RELEASE_CRAWL_S of moving: no more than the crawl yet."""
        return 0.0 <= now - self.released_at <= RELEASE_CRAWL_S

    def stopped(self, now: float) -> None:
        """A stop was sent: the crawl after a face let go counts from when the device moves."""
        if self.let_go(now):
            self.released_at = now

    def surround_is_face(self, r: ObstacleReport, front_m: float, now: float) -> bool:
        """Whether an all-round view's report (Source.SURROUND, front_m from the front) is the
        face credited now: at its place along the way within AGREE_M, by odometry, and on its
        side across within AGREE_SIDE_M. Its bearing is from the device's own point (Mount), its
        distance from the front. Only an unlabelled report or one of structure (WALL_LABELS): a
        walker coming into the path (WALKER), anything beside or behind (STILL_LABELS) or beside
        the way (PASSING) keeps the full margin. The SURROUND sees the same wall as the two 3D
        sensors from the same front; counted apart, it stopped SAHARA 0.8 m off it."""
        odo = self.odometer(now)
        if (
            r.source != Source.SURROUND
            or r.label not in ("", *WALL_LABELS)
            or not self.credited
            or self.watch is None
            or self.agreed is None
            or odo is None
        ):
            return False
        across = (front_m + self.mount.sensor_m(Source.SURROUND)) * math.tan(r.bearing_rad)
        if self.pair == Source.ULTRASONIC:
            # behind with the ring (D21): its point on the face anywhere in the ring's cones, as
            # the 3D camera's is held to; the face is wide, and the view's nearest point on it
            # wandered with the bearing (Gazebo, the east wall, 9 Dec)
            side_ok = abs(across) <= front_m * math.tan(RING_SPAN_RAD)
        else:
            side_ok = abs(across - self.agreed[2]) <= AGREE_SIDE_M
        return abs(odo + front_m - self.watch[0]) <= AGREE_M and side_ok  # False for NaN

    def front_m(self, now: float) -> float:
        """How far the static face is from the front now, by odometry: inf when there is none."""
        odo = self.odometer(now)
        if not self.credited or self.watch is None or odo is None:
            return math.inf
        return self.watch[0] - odo

    def _seen_past(self, now: float, ground: tuple | None, front_m: float) -> bool:
        """The held face has gone: the 3D camera has measured the ground BLIND_CLEAR_M past it, and
        seen the device's whole width clear that far (structure.clear_m: not ground through a
        gap narrower than the device), in every frame for CLEAR_S and CLEAR_FRAMES frames; a
        detector is looking and has named no glass for GLASS_S; and the lidar reports nothing in
        the device's way before there (all it reports is outside its blind zone: a door leaf's
        edge it sees past a gap that is too narrow)."""
        need = front_m + BLIND_CLEAR_M
        if ground is None or not (ground[1] >= need and ground[2] >= need):  # False for NaN
            self.clear = []
            return False
        if not self.clear or ground[0] > self.clear[-1]:
            self.clear.append(ground[0])
        li = self._last(Source.LIDAR, now)
        lidar_sees = (
            li is not None and li.label == "" and li.place_m <= self.watch[0] + BLIND_CLEAR_M
        )
        return (
            len(self.clear) >= CLEAR_FRAMES
            and self.clear[-1] - self.clear[0] >= CLEAR_S
            and 0.0 <= now - self.detector_at <= DETECTOR_LIVE_S
            and not now - self.glass_at <= GLASS_S
            and not lidar_sees
        )

    def _update_blind(self, now: float, credited: set, ground) -> None:
        lim, odo = self.lim, self.odometer(now)
        if self.watch is None or odo is None or credited:
            self.clear = []
        else:
            place, heading = self.watch
            if (
                place - odo > lim.obstacle_stop_m + lim.release_m
                or abs(self.heading - heading) > TURN_RAD
                or self._seen_past(now, ground, place - odo)
            ):
                self.watch = None  # backed off, turned away, or it went (the ground is seen past)
                self.released_at = now
        lost = (
            self.watch is not None
            and not credited
            and not any(
                abs(s.place_m - self.watch[0]) <= lim.static_nearer_m
                for s in (self._last(Source.DEPTH_CAMERA, now), self._last(self.pair, now))
                if s is not None
            )
        )
        self.blind = self.watch[0] if lost else None
