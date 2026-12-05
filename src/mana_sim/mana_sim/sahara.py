"""What MANA's requests mean on the SAHARA wheelchair, and where its sensors are. Pure Python, no
ROS: sahara_node.py only moves messages.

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
"""

import math

import yaml
from mana_core.decision import Mode

DRIVE, STAIR = "drive", "stair"  # words of SAHARA's /sahara/mode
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
    }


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


def rear_depth_reads(share: float) -> bool:
    """Whether the rear 3D camera's reading holds. Its height and tilt are Drive mode's: with the
    body leaning back in Stair mode the camera is about 1 m lower, and the stairs under it read as
    a wall 0.3 m off, which stopped the chair on its first step (Gazebo)."""
    return share < ARMS_AT_END


class ModeMap:
    """The core's mode requests, as SAHARA's modes. update() returns a mode to send, or None."""

    def __init__(
        self,
        command_mps: float = 0.03,
        still_mps: float = 0.02,
        against_s: float = 0.7,
        level_rad: float = 0.1,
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
