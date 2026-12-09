"""What MANA's requests mean on the SAHARA wheelchair, how its host drives it, and where its
sensors are. Pure Python, no ROS: sahara_node.py only moves messages.

The core's WHEELS is SAHARA's Drive mode and TRACKS its Stair mode. SAHARA climbs stairs
backwards, and its tracks only come onto the first step when they are deployed against it: further
away they lie flat on the floor, and a flat track cannot climb the riser (docs/sahara-chair.md).
So the chair goes on reversing in Drive mode after the core asks for TRACKS, and changes once its
rear wheels are against the step: commanded back and not moving. Driving forward, TRACKS for a
step up changes nothing, since SAHARA does not climb forwards.

SAHARA must never go down a flight on its wheels. The team's model has no way down documented
(docs/sahara-chair.md: down stairs is not done yet); in Gazebo it goes down front first in Stair
mode (stairs.sdf, 8 steps, 0.12 m/s: the chassis 14 degrees nose down all the way). After the
user's yes the core asks for TRACKS to go down ("Going down the stairs on tracks"), with the chair
going forward: Stair mode then goes in at once, and until it is in the chair is not to move along
(wheels_held), whichever way it is asked.

SaharaHost is the host's profile for SAHARA (issue #375). The gate on MANA's request (watchdog,
stop, speed limit, a driver gone quiet, the hold while the undercarriage changes) is the simulated
chair's, host.Host; the profile adds SAHARA's speeds and ways, and stands still where SAHARA
cannot do what is asked.
"""

import math

import yaml
from mana_core.decision import ASK_DOWN, Ground, Mode
from mana_core.two_way import said_behind

from mana_sim.host import WATCHDOG_S, Host

DRIVE, STAIR = "drive", "stair"  # words of SAHARA's /sahara/mode
WHEELS_TOP = 1.0  # m/s on wheels: sahara_controller's max_linear_speed, sahara_core.yaml's top_mps
TRACKS_TOP = 0.15  # m/s on tracks: sahara_controller's max_stair_speed
LEVEL_RAD = 0.1  # a slope under this is level ground (ModeMap, SaharaHost's turn on the tracks)
# backed this far from a stairs-down edge, the chair's corners (0.83 m from its middle, the front
# 0.74 m) clear the edge on a turn on the spot
EDGE_AWAY_M = 0.3
# after the game's new start, the core's question about stairs down is taken for the old place's
# until it says something else, or for this long (s; Gazebo, 9 Dec: 0.5 s)
STALE_S = 2.0
# after the question about stairs down, on the wheels, a turn on the spot is let through only with
# the edge at least this far from the chair's middle (the pivot; edge_clear_m): a wheel's corner
# is 0.55 m from it and a skid-steered turn drifted 0.4 m (Gazebo, stairs.sdf, 5 Dec), with 0.25 m
# to spare; the body's front corners (0.88 m) stay clear of it too
TURN_CLEAR_M = 1.2
# after the yes, on the wheels, the chair goes on to where its tracks come down (the gate's
# approach) no faster than APPROACH_MPS and only with the edge read APPROACH_STOP_M or more from its
# middle: the front wheels 0.49 m short of it
APPROACH_MPS = 0.1
APPROACH_STOP_M = 0.9
EDGE_KEEP_S = 30.0  # an edge read this long ago still counts where it was read (odometry)
REAR_ARM_STAIR_RAD = math.radians(87)  # the rear arms in full Stair mode (sahara_bringup)
ARMS_AT_END = 0.02  # a share of Stair mode this near 0 or 1: the arms are not on the way
# the core's reasons for TRACKS to climb up (mana_core.decision; "behind" while it looks behind):
# SAHARA backs onto the step in Drive mode for these. Any other TRACKS is for going down or for
# staying on a flight
UP_REASONS = tuple(
    f"{what} {way}, changing to tracks"
    for what in ("Stairs", "Curb")
    for way in ("ahead", "behind")
)
DOWN_REASON = "Going down the stairs on tracks"  # the core's TRACKS after the user's yes
DOWN_REASONS = (ASK_DOWN, said_behind(ASK_DOWN), DOWN_REASON)  # all about stairs down
RAMP_RAD = 0.29  # steeper than this the chair is on a flight, not a ramp (depth.Settings.ramp_max)
# no flight rises more than this between landings (IBC 1011.8: 12 ft, 3.66 m): a drop deeper
# than that under the front camera is not the flight it is going down (descent_drop)
FLIGHT_RISE_MAX_M = 3.7
# a landing reads this far off past_m * tan(slope): slope, odometry, frame noise
LANDING_TOL_M = 0.1
LANDING_SEEN_M = 1.0  # a landing under the camera is ground running on at least this far behind it
# backing up a flight, the chair tips level onto the landing about when base_link is over the top
# nosing: the rear camera is then stair_tip_m past it. Still pitched TIP_MARGIN_M further on, the
# top was not where the last riser read put it (a riser not read) and a drop is a drop again
TIP_MARGIN_M = 0.05
# odometry noise and a late message: a step longer than the top speed's travel and this is a
# jump (a reset, a slip), not travel
ODOM_JUMP_M = 0.05
# the core's stop or question at a stairs-down edge: the start of one way down
DOWN_ASKS = (ASK_DOWN, said_behind(ASK_DOWN), "Stairs down ahead, stopping")
LANDING_M = 0.5  # level this far on the tracks after a flight down: at the next edge, if any


def load(path: str) -> dict:
    """config/sahara_mounts.yaml."""
    with open(path) as f:
        return yaml.safe_load(f)


def depth_settings(config: dict, frame: str) -> dict:
    """depth_node's parameters for the 3D camera on this frame, with the chair in Drive mode."""
    mount, chair = config["sensors"][frame], config["chair"]
    x, _y, z = mount["xyz"]
    rear = math.cos(mount["yaw"]) < 0
    # how far the chair's own body reaches past the camera, the way it looks: nearer than this, on
    # tracks, it sees itself
    reach = chair["rear_tracks_m"] if rear else chair["front_m"]
    return {
        "camera_height_m": z,
        "camera_pitch_rad": mount["pitch"],
        "body_m": round(max(0.0, reach - abs(x)), 3),
        "device_width_m": chair["width_m"],
    }


def stair_camera(config: dict, frame: str) -> tuple[float, float, float]:
    """The 3D camera on this frame with SAHARA in Stair mode, against the ground under its tracks:
    (ahead of base_link along that ground, height above it, tilt below it). The body leans back
    stair_lean_rad about base_link's origin, which is then stair_origin_m from that ground."""
    mount, chair = config["sensors"][frame], config["chair"]
    x, _y, z = mount["xyz"]
    c, s = math.cos(chair["stair_lean_rad"]), math.sin(chair["stair_lean_rad"])
    way = math.copysign(1.0, math.cos(mount["yaw"]))  # looking ahead, or back
    return (
        c * x - s * z,
        chair["stair_origin_m"] + s * x + c * z,
        mount["pitch"] - way * chair["stair_lean_rad"],
    )


def rear_stair_settings(config: dict) -> dict:
    """sahara_depth_node's parameters for the rear 3D camera in Stair mode, besides
    depth_settings (Drive mode's)."""
    ahead, height, pitch = stair_camera(config, "rear_depth_link")
    drive = config["sensors"]["rear_depth_link"]["xyz"][0]
    own = config["rear_depth_stair"]
    return {
        "stair_camera_height_m": round(height, 3),
        "stair_camera_pitch_rad": round(pitch, 4),
        # how much further behind base_link the camera is than in Drive mode: added to what it
        # reports, as the core measures from where the camera is in Drive mode
        "stair_shift_m": round(drive - ahead, 3),
        # added to the body's pitch, as the rear reader is given it, for the slope the chair is on
        "stair_pitch_offset_rad": -config["chair"]["stair_lean_rad"],
        "stair_min_range_m": own["min_range_m"],
        "stair_max_range_m": own["max_range_m"],
        "stair_min_obstacle_m": own["min_obstacle_m"],
        # how far past the top nosing the camera is when the chair tips level onto the landing:
        # its distance behind base_link in Stair mode (landing_under_camera)
        "stair_tip_m": round(-ahead, 3),
    }


def landing_under_camera(
    drop_m: float,
    distance_m: float,
    seen_to_m: float,
    slope_rad: float,
    past_m: float,
    tip_m: float,
) -> bool:
    """A drop read behind in Stair mode that is told from the landing at the top of the flight
    being backed up, and so is not sent as a drop. past_m is how far the camera is beyond the top
    nosing, along the flight (sahara_depth_node: where the last riser was read, and the odometry
    since; nan if no riser was). Level ground from the nosing on lies below the flight's plane by
    past_m * tan(slope) there, which is what the reader reads under the camera: a drop in its
    blind zone (0 m), uphill steeper than a ramp, no deeper than that and LANDING_TOL_M, with
    ground reaching at least LANDING_SEEN_M past it. A ledge at the top reads its own height
    deeper than the landing would, and stays a drop. What this does not tell:
    - a ledge shallower than about LANDING_TOL_M reads as a landing, and so does one shallower
      than that plus 0.17 m for each top riser that was not read (the nosing is put one tread
      too near, so the landing is expected that much deeper);
    - seen_to_m is how far ground (any, also the lower floor past a shallow ledge) is measured,
      not that it is level: it keeps out only a drop with nothing past it in the first metre;
    - with no riser read, nothing is hidden: a landing there is a false stop, not a hidden drop.
    With the top riser not read, a ledge 0.15 to 0.27 m deep reads as the landing one tread
    nearer would (#401 review): the frames are the same. Such a ledge is told from the landing by
    the chair not tipping level where it would at the top the riser read gives (tip_m, the camera
    past the top when it does): past tip_m and TIP_MARGIN_M still pitched, nothing is hidden. The
    chair then stands with its tracks over the edge, as over a landing, before it tips over it.
    The same reading while backing onto a curb, pitched less, stays a drop: the chair stands
    there."""
    uphill = -slope_rad
    return (
        uphill > RAMP_RAD
        and distance_m == 0.0
        and past_m > 0.0
        and 0.0 < drop_m <= past_m * math.tan(uphill) + LANDING_TOL_M
        and seen_to_m >= LANDING_SEEN_M
        and past_m <= tip_m + TIP_MARGIN_M
    )


def core_mount(config: dict) -> dict:
    """core_node's parameters for where the chair's ends and sensors are: ahead of base_link, and
    under "rear." the same behind it, which is what counts while it reverses."""
    s, chair = config["sensors"], config["chair"]

    def along(frame: str) -> float:
        return abs(s[frame]["xyz"][0])

    return {
        "front_wheels_m": chair["front_m"],
        "front_tracks_m": chair["front_m"],
        "camera_m": along("camera_link"),
        "depth_camera_m": along("depth_link"),
        "lidar_m": along("lidar_link"),
        "lidar_height_m": s["lidar_link"]["xyz"][2],
        "rear.front_wheels_m": chair["rear_m"],
        "rear.front_tracks_m": chair["rear_tracks_m"],
        "rear.camera_m": along("rear_camera_link"),
        "rear.depth_camera_m": along("rear_depth_link"),
        "rear.lidar_m": 0.0,  # no lidar looks back
        **extras_mount(config),
    }


def extras_mount(config: dict) -> dict:
    """core_node's places for the cliff sensors and the ultrasonic ring (sahara_mounts.yaml
    extras), when the mounts have them: their reports are from their own sensor."""
    e = config.get("extras")
    if not e:
        return {}
    return {
        "cliff_m": abs(e["cliff_front_link"]["xyz"][0]),
        "ultrasonic_m": abs(e["ring_front_link"]["xyz"][0]),
        "rear.cliff_m": abs(e["cliff_rear_link"]["xyz"][0]),
        "rear.ultrasonic_m": abs(e["ring_rear_link"]["xyz"][0]),
    }


def proximity_settings(config: dict) -> dict:
    """mana_perception proximity_node's parameters for the cliff lines and the ring as mounted:
    the cliff line's height and tilt, half the chair's width, and the front lidar's place in the
    front ring's frame (both look straight ahead); each cliff line's place along the chair and
    its odometry, so that a curb cut's slope is told from a drop (proximity.RampWatch)."""
    e, s = config["extras"], config["sensors"]
    cliff, ring = e["cliff_front_link"], e["ring_front_link"]
    lidar = s["lidar_link"]["xyz"]
    return {
        "cliff_height_m": float(cliff["xyz"][2]),
        "cliff_pitch_rad": float(cliff["pitch"]),
        "cliff_front_x_m": float(cliff["xyz"][0]),
        "cliff_rear_x_m": float(e["cliff_rear_link"]["xyz"][0]),
        "ring_half_width_m": float(config["chair"]["width_m"]) / 2 + 0.03,
        "lidar_offset_xy": [lidar[0] - ring["xyz"][0], lidar[1] - ring["xyz"][1]],
    }


def edge_point(
    xy: tuple[float, float], yaw: float, camera_x: float, distance_m: float
) -> tuple[float, float]:
    """Where (odometry) the edge a front 3D camera reading of stairs down or a drop puts it:
    distance_m ahead of the camera, which is camera_x ahead of the chair's middle."""
    d = camera_x + distance_m
    return xy[0] + d * math.cos(yaw), xy[1] + d * math.sin(yaw)


def edge_m(edges: list[tuple[float, float, float]], xy: tuple[float, float], now: float) -> float:
    """How far the nearest edge point the front 3D camera read in the last EDGE_KEEP_S (edges:
    (time, x, y)) is from the chair's middle at xy; NaN when there is none. One point of the
    edge, straight ahead of the camera: read at an angle the edge's line is nearer than that
    point (Waqas's review of #413), which is why the turn also needs the all-round view's
    (edge_clear_m)."""
    near = [math.dist(xy, (x, y)) for at, x, y in edges if 0.0 <= now - at <= EDGE_KEEP_S]
    return min(near) if near else math.nan


def descent_drop(
    ground: int, distance_m: float, depth_m: float, share: float, going_down: bool
) -> bool:
    """Whether a front 3D camera's ground report is the flight the chair is going down front
    first, read as a drop: all in Stair mode (share), going down (going_down: after MANA's stairs
    down, nose down on a flight), a drop right under the camera (distance exactly 0: its blind
    zone), of no depth measured or no deeper than one flight can be (FLIGHT_RISE_MAX_M). Leaning
    back 14 degrees on a 33 degree flight the camera looks over the nosings at the landing below:
    a drop there of no depth measured, or of the flight's height (1.57 m on campus5's flight B),
    held the chair on the flight for good; at the foot, still tilted 0.22 rad, another held it
    with its front on the landing (Gazebo, 9 Dec). The SAHARA node sends it as unknown (UNKNOWN,
    trust 0), as the rear reader does the landing under it at the top of a climb (#401): a drop
    read further off stays one, and so does every drop after it on that flight (the node's
    drop_came), and a drop deeper than a flight stops the chair (review of #417)."""
    return (
        ground == Ground.DROP
        and distance_m == 0.0
        and not abs(depth_m) > FLIGHT_RISE_MAX_M
        and share >= 1.0 - ARMS_AT_END
        and going_down
    )


def going_down(was: bool, share: float, slope: float, down: bool) -> bool:
    """Going down a flight front first on the tracks (descent_drop): MANA has asked about or is
    taking stairs down (SaharaHost.down), all in Stair mode, from a nose-down slope steeper than
    RAMP_RAD until the slope is under LEVEL_RAD (level, or nose up) or out of Stair mode. A slope
    not known (NaN: the IMU quiet) ends it (review of #417)."""
    if not down or share < 1.0 - ARMS_AT_END or not slope >= LEVEL_RAD:
        return False
    return was or slope > RAMP_RAD


def edge_clear_m(camera_m: float, view_m: float) -> float:
    """How far the stairs-down edge is from the chair's middle, for the turn at it: the nearer of
    the front 3D camera's reading (edge_m) and the all-round view's nearest edge point (the
    SAHARA gate's, from the floor all round the chair: it has the edge's shape, read at any
    angle; inf with none within its reach); NaN when either is not known."""
    if math.isnan(camera_m) or math.isnan(view_m):
        return math.nan
    return min(camera_m, view_m)


def wheels_held(request: int | None, reason: str, share: float) -> bool:
    """Whether the chair is to stand (no move along, either way): the core asks for TRACKS, not to
    climb up, and Stair mode is not all in. On its wheels at a stairs-down edge, after the yes,
    the chair would otherwise drive down the flight on them (the #388 review: ModeMap never put
    Stair mode in going forward, and the core's TRACKS was let through)."""
    return request == Mode.TRACKS and reason not in UP_REASONS and share < 1.0 - ARMS_AT_END


def climb_share(rear_arm_rad: float) -> float:
    """How far into Stair mode the chair is, 0 (Drive) to 1, from a rear arm's angle."""
    return min(1.0, max(0.0, rear_arm_rad / REAR_ARM_STAIR_RAD))


def ground_pitch(body_pitch_rad: float, share: float, stair_lean_rad: float) -> float:
    """The slope the chair is on (REP 103: positive is nose down), from its body's pitch: in Stair
    mode the body leans back on level floor, which is not a slope."""
    return body_pitch_rad + share * stair_lean_rad


def arms_moving(share: float) -> bool:
    """On the way between Drive and Stair mode. The body's lean is then not a slope that can be
    told from the arm angle, so the core is not given the slope as one to trust: it keeps the
    tracks it asked for, instead of reading the level approach as ground to go back to wheels on."""
    return ARMS_AT_END < share < 1.0 - ARMS_AT_END


def rear_depth_reads(share: float, stair_settings: bool = False) -> bool:
    """Whether the rear 3D camera's reading holds: in Drive mode, and in Stair mode only if its
    reader has Stair settings of its own (sahara_depth_node; stair_settings), never while the
    arms are on the way between the modes. Read with Drive mode's height and tilt in Stair mode,
    the stairs under it were a wall 0.3 m off, which stopped the chair on its first step
    (Gazebo), and its drops and landings were not what they were."""
    if arms_moving(share):
        return False
    return stair_settings or share < 0.5


class ModeMap:
    """The core's mode requests, as SAHARA's modes. update() returns a mode to send, or None."""

    def __init__(
        self,
        command_mps: float = 0.03,
        still_mps: float = 0.02,
        against_s: float = 0.7,
        level_rad: float = LEVEL_RAD,
    ):
        self.command_mps = command_mps  # a command back at least this fast is pushing back
        self.still_mps = still_mps  # and a chair moving back slower than this is not moving
        self.against_s = against_s  # for this long: its rear wheels are against the step
        self.level_rad = level_rad  # the slope under which Stair mode may be left
        self.mode = DRIVE
        self._since: float | None = None

    def update(
        self,
        now: float,
        request: int | None,
        command_mps: float,
        speed_mps: float,
        slope_rad: float,
        stop: bool = False,
        reason: str = "",
    ) -> str | None:
        """request: the core's DriveRequest.mode, None when there is no fresh one (the mode then
        stays). command_mps and speed_mps: the forward speed the chair is commanded and has,
        negative backwards. slope_rad: ground_pitch. stop: the request's stop. A chair pushed back
        against a wall or a person is told to stop: the arms do not go down against it. reason:
        the request's; after the yes to stairs down (DOWN_REASON) Stair mode goes in at once,
        whichever way the chair is asked (it is to stand until it is in: wheels_held)."""
        if self.mode == DRIVE and request == Mode.TRACKS and not stop and reason == DOWN_REASON:
            self.mode, self._since = STAIR, None
            return STAIR
        against = (
            self.mode == DRIVE
            and request == Mode.TRACKS
            and not stop
            and command_mps < -self.command_mps
            and speed_mps > -self.still_mps
        )
        if not against:
            self._since = None
        elif self._since is None or now < self._since:
            self._since = now
        if against and now - self._since >= self.against_s:
            self.mode, self._since = STAIR, None
            return STAIR
        # never back onto the wheels on a slope: they cannot hold the chair on a flight
        if self.mode == STAIR and request == Mode.WHEELS and abs(slope_rad) < self.level_rad:
            self.mode = DRIVE
            return DRIVE
        return None


def arms_there(chair: str, share: float) -> bool:
    """Whether the arms have reached the mode SAHARA was told (DRIVE or STAIR)."""
    return share < ARMS_AT_END if chair == DRIVE else share > 1.0 - ARMS_AT_END


class SaharaHost(Host):
    """drive() is the command for sahara_controller's cmd_vel at this moment.

    The undercarriage that Host follows is the one SAHARA was told (ModeMap), not the one asked
    for: after the core asks for tracks SAHARA goes on reversing on its wheels, at the tracks'
    speed, until it is against the step. A change of mode holds the chair still for the arms' time,
    and until they have arrived. The command is applied only for the way the request was decided
    for (DriveRequest.behind): a command the other way waits for a request decided for it.

    - SAHARA allows a 0.1 m/s creep while the arms move; this host does not use it. Held still
      against the first step, the arms push the chair back, and it backs on to it again in Stair
      mode.
    - Top speed 1.0 m/s on wheels and 0.15 m/s on tracks. Reversing on wheels is held to the
      simulated chair's 0.3 m/s: no lidar looks back, and no stop distance is measured at more.
    - SAHARA does not climb forwards: forward on wheels with tracks asked for, it only turns.
    - While the core asks for TRACKS and Stair mode is not all in, it only turns (wheels_held),
      unless it is backing on to a step: from a reason to climb up until the core asks for wheels
      with no stop, the core may say other things on the way ("Possible step behind, slowing
      down") and the chair goes on. A wheel slip or a user's choice of tracks away from a step
      therefore leaves it standing.
    - From the core's question about stairs down it goes only front first on the tracks, once
      Stair mode is all in: never on wheels and never backwards, until the core asks for wheels
      with no stop again.
    - On the tracks it turns only on level ground: never on a flight, after a stop either, nor
      while the slope is not known.
    - At the stairs-down edge after the question, on its wheels, it does not go on (after the
      yes only to where the tracks come down: APPROACH_MPS, the edge APPROACH_STOP_M or more from
      its middle), and it turns on the spot only with the edge TURN_CLEAR_M or more from its
      middle (edge_clear_m: the 3D camera's reading and the all-round view's nearest edge point):
      a skid-steered SAHARA sweeps its corners over an edge it is near (#394 review). The question
      comes as soon as the 3D camera has the flight in the path, which a turn on a landing may
      bring into view 2 m off (Gazebo, campus5, 9 Dec): held there, the chair could not line up
      with the flight, and stood.
    - On the tracks it goes down a slope only after the yes: on a flight after a climb, a request
      with no stop decided for forward would take it front first down the flight it just climbed,
      with no yes (#394 review). Down is the way the chair goes with the ground falling that way:
      forward with the nose down (slope > LEVEL_RAD), backward with it up.
    - On level tracks at that edge, before going down, a stop holds the turn the same way, until
      the chair has backed EDGE_AWAY_M: the tracks' corners sweep over the edge too (#401
      review). At the foot of the flight, once it has gone down, it may turn again; the way down
      is one question's: a new one, or LANDING_M level on the tracks, holds it at the next edge."""

    top_speed = WHEELS_TOP
    switch_s = 4.0  # the arms take about 3.5 s: sahara_core.yaml's and depth_node's switch_s

    def __init__(self):
        super().__init__(Mode.WHEELS)
        self.down = False  # the core has asked about stairs down, or is taking them
        self.edge = False  # at a stairs-down edge on wheels: no turn until backed EDGE_AWAY_M
        self.backed = 0.0  # m backed away from that edge, from the measured speed
        self.descended = False  # since the question about stairs down, it has been on the way down
        self.level_m = 0.0  # m on level tracks since the last slope
        self.said = ""  # the reason of the last request
        self.last = math.nan  # the time of the last drive()
        self.climbing = False  # backing on to, or up, a step the core asked for tracks for
        self.there: str | None = DRIVE  # the mode the arms last arrived in, None on the way
        self.told = DRIVE  # the mode SAHARA was last told
        self.fresh, self.fresh_at = False, None  # since a new start (new_start), and its time

    def new_start(self) -> None:
        """The chair was put somewhere else (the game's new start, reset_flight): what it kept
        about an edge or a step where it was is not about where it is now. Kept, the stairs-down
        edge's turn hold stayed on after a start at the edge and the chair turned on the spot
        nowhere until it had backed 0.3 m (Gazebo, 9 Dec: auto305 after the edge run, 95 s in the
        lobby). The arms and the mode are the chair's own and stay as they are.

        The core's question about stairs down can outlive the start by a few requests (Gazebo,
        9 Dec, edge_turn: still asked 0.5 s after the start on floor 3), and taken for a new one
        it held the turn there again. So until the core says something else, or for STALE_S, its
        question is not taken for an edge here; a start at an edge holds the turn once the core
        asks there (after STALE_S at the latest)."""
        self.down = self.edge = self.descended = self.climbing = False
        self.backed = self.level_m = 0.0
        self.said = ""
        self.fresh, self.fresh_at = True, None

    def drive(
        self,
        request: tuple[int, bool, float, bool, str] | None,
        received_at: float,
        now: float,
        chair: str,
        share: float,
        asked: tuple[float, float] | None,
        asked_at: float,
        slope: float = math.nan,
        speed: float = math.nan,
        still: bool = False,
        edge_m: float = math.nan,
    ) -> tuple[float, float]:
        """(forward m/s, turn rad/s). request is (mode, stop, speed_limit, behind, reason) of the
        last drive request, or None, received at received_at. chair is the mode SAHARA was last
        told, share how far its arms are into Stair mode (climb_share). asked is (forward, turn)
        from whoever drives, at asked_at. slope is the ground's (ground_pitch), NaN when not
        known. still is the request's (DriveRequest.still): with its stop, no turn either. edge_m:
        how far the stairs-down edge read is from the chair's middle (edge_m()), NaN unknown."""
        on = Mode.TRACKS if chair == STAIR else Mode.WHEELS
        if chair != self.told:  # told back before the arms arrived: they are not there either
            self.told, self.there = chair, None
        if self.there != chair and arms_there(chair, share):
            self.there = chair
        mode, stop, limit, behind, reason = request or (on, True, 0.0, False, "")
        if self.fresh:  # since a new start (new_start): the core's question may be the old one's
            self.fresh_at = now if self.fresh_at is None else self.fresh_at
            later = request is not None and reason not in DOWN_REASONS
            self.fresh = not (later or now - self.fresh_at >= STALE_S)
        old = self.fresh and reason in DOWN_REASONS
        if reason in DOWN_ASKS and self.said not in DOWN_ASKS:
            self.descended = False  # asked again: a new edge, after a landing
        if request is not None:
            self.said = reason
        if old:
            pass  # not an edge here: the question from before the start
        elif reason in DOWN_REASONS:
            self.down, self.climbing = True, False
        elif reason in UP_REASONS:
            self.climbing = True
        elif request is not None and mode == Mode.WHEELS and not stop:
            self.down = self.climbing = self.descended = False
        way = -1.0 if behind else 1.0
        if asked is not None:  # along the way MANA looked: nothing of a command the other way
            asked = (max(0.0, asked[0] * way), asked[1])
        gate = None if request is None else (on, stop, limit)
        c = self.follow(gate, received_at, now, WATCHDOG_S, asked, asked_at, True, still)
        forward = c.wheels_mps + c.tracks_mps  # the set that is up has 0
        turn = c.wheels_turn + c.tracks_turn
        if on == Mode.TRACKS and not abs(slope) < LEVEL_RAD:
            turn = 0.0  # a turn on a flight slews the tracks across the nosings
        forwards_to_a_step = mode == Mode.TRACKS and on == Mode.WHEELS and not behind
        if self.there != chair:  # the arms are on the way
            return 0.0, 0.0
        held = not self.climbing and wheels_held(mode, reason, 1.0 if chair == STAIR else 0.0)
        dt = now - self.last if 0.0 < now - self.last < 1.0 else 0.0
        self.last = now
        if self.down and on != Mode.TRACKS:
            self.edge, self.backed = True, 0.0
            # at the edge on wheels: no turn near it either, its corners sweep over it; after the
            # yes, on slowly to where the tracks come down, never nearer than APPROACH_STOP_M
            go = 0.0
            if reason == DOWN_REASON and not stop and not behind and edge_m >= APPROACH_STOP_M:
                go = min(max(forward, 0.0), APPROACH_MPS)
            return go, turn if edge_m >= TURN_CLEAR_M else 0.0
        if on == Mode.TRACKS and abs(slope) < LEVEL_RAD and math.isfinite(speed):
            self.level_m += abs(speed) * dt
        else:
            self.level_m = 0.0
        if self.level_m >= LANDING_M:
            self.descended = False  # on a landing, or the floor: the next edge is a new one
        if on == Mode.TRACKS and self.down and slope > LEVEL_RAD:
            self.descended = True  # front first, nose down: on the flight
        if on == Mode.TRACKS and not (self.down and not self.descended):
            self.edge = False  # not at a stairs-down edge on the tracks
        elif on == Mode.TRACKS and stop and not self.edge:
            self.edge, self.backed = True, 0.0  # at the edge before going down, stopped
        if self.edge:
            # the turn stays held until the chair has backed away for real: one tick of reverse
            # asked made the core look behind and end the question with the chair 1 cm from the
            # edge (#397 review). An unknown speed backs nothing
            self.backed += max(0.0, -speed) * dt if math.isfinite(speed) else 0.0
            if self.backed >= EDGE_AWAY_M:
                self.edge = False
            else:
                turn = 0.0
        not_down_so = self.down and behind
        # down the slope on the tracks only after the yes; with the slope not known (a quiet
        # IMU) not forwards either, and backwards only up a step it is climbing (#397 review)
        unknown = not math.isfinite(slope)
        downhill = (
            on == Mode.TRACKS
            and not self.down
            and (way * slope > LEVEL_RAD or (unknown and (way > 0 or not self.climbing)))
        )
        if held or forwards_to_a_step or not_down_so or downhill:
            return 0.0, turn  # it may still turn on the spot, as after any stop (D3)
        if Mode.TRACKS in (mode, on):
            top = TRACKS_TOP
        else:
            top = self.reverse_max if behind else self.top_speed
        return way * min(forward, top) + 0.0, turn  # + 0.0: no minus zero
