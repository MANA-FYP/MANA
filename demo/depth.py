"""Depth from the camera image alone (#131): ground reports and obstacle distances in metres.

    camera frame --> depth model --> depth image, scaled so the floor just ahead is where it must be
                                        |                                |
                     mana_perception.depth.read_ground       median depth inside each box
                     (flat, ramp, curb, stairs, drop)         (obstacle distance)

The model is Depth Anything V2, metric, small (Apache-2.0), on the laptop's CPU. Its metres can be
off by 10 to 20 percent on a phone's picture, and the ground reader needs better than that: it
compares the ground with the camera's height to find an edge. So the depth is scaled first. The
phone's motion sensors give the camera's tilt, the person holds it at a known height, and level
floor at the bottom of the image must then lie that far below the camera: one number fixes the
scale. It is learned from frames of level floor and then held (Reader), so an edge close to the
person still shows. With that, the synthetic tests read the same ground with the model's scale
20 percent off.

It is the same camera as the detector, so for the decision core it is the camera (Source.CAMERA),
not a second sensor: a step it sees slows or stops, but changing mode still needs another sensor.
"""

from __future__ import annotations

import io
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src" / "mana_perception") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

from mana_perception import depth as dp  # noqa: E402

MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


def device() -> str:
    """Where the models run: the GPU when torch has one (a lab PC serving the phone), else the
    CPU (MANA_DEVICE overrides it, for example cpu to leave a shared GPU alone). A MANA_DEVICE that
    asks for a GPU this torch cannot use falls back to the CPU with a warning, rather than leaving
    a model out or stopping the server at start-up."""
    import torch

    asked = os.environ.get("MANA_DEVICE")
    if not asked:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if asked.startswith("cuda") and not torch.cuda.is_available():
        print(f"MANA_DEVICE={asked}, but torch has no GPU here: the models run on the CPU",
              flush=True)  # fmt: skip
        return "cpu"
    return asked


MAX_FLOOR_M = 4.0  # the bottom of the picture must show the floor closer than this
FLOOR_SPREAD = 0.15  # the floor rows must agree on the scale to within this share


@dataclass(frozen=True)
class Mount:
    """How the camera is held: its height above the floor and its field of view across the long
    side of the picture (a phone's main camera is about 65 to 70 degrees)."""

    height_m: float = 1.2
    long_fov_deg: float = 66.0

    def camera(self, cols: int, rows: int, pitch_rad: float) -> dp.Camera:
        f = (max(cols, rows) / 2.0) / math.tan(math.radians(self.long_fov_deg) / 2.0)
        return dp.Camera(f, f, (cols - 1) / 2.0, (rows - 1) / 2.0, self.height_m, pitch_rad)


def camera_pitch(ax: float, ay: float, az: float) -> float | None:
    """How far the back camera looks below level, in radians, from the phone's gravity reading
    (accelerationIncludingGravity: +9.8 on the axis pointing up). Upright gives 0, lying flat
    with the screen up gives pi/2 (looking at the floor)."""
    g = math.sqrt(ax * ax + ay * ay + az * az)
    return None if g < 5.0 else math.asin(max(-1.0, min(1.0, az / g)))


def floor_at(cam: dp.Camera, row: float) -> float | None:
    """How far ahead, along the floor, the floor seen at this image row is: from the camera's
    height and tilt alone, no depth needed. None at or above the horizon."""
    yn = (row - cam.cy) / cam.fy
    c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)
    down = yn * c + s  # metres down per metre along the ray
    if down <= 0.02:
        return None
    return cam.height_m * (c - yn * s) / down


def floor_in_view(cam: dp.Camera, rows: int) -> bool:
    """The bottom of the picture shows the floor within MAX_FLOOR_M."""
    ahead = floor_at(cam, rows - 1)
    return ahead is not None and ahead <= MAX_FLOOR_M


def stairs_ground(
    box, frame_w: int, frame_h: int, mount: Mount, pitch_rad, seen=None, held: bool = False
):
    """A detector's stairs box as ground: (code, distance). The distance is where the box's
    bottom edge meets the floor, from the camera's height and tilt (NaN without a tilt). Up or
    down comes from the depth when a scaled one is there: the middle of the box above the floor
    is steps up, below it steps down; without depth, steps up. A box says what is there; the
    floor and the depth say where and which way. `held`: the depth has read a drop on enough of
    its last images (Persist.held; the server passes it only with --depth-ground); only then does
    a stairs box in the lower half whose middle is not clearly above the floor count as stairs
    down."""
    distance = math.nan
    if pitch_rad is not None:
        at = floor_at(mount.camera(frame_w, frame_h, pitch_rad), box.y2)
        distance = math.nan if at is None else at
    ground = dp.STAIRS_UP
    if seen is not None and seen.scale is not None and seen.cam is not None:
        height = box_height(seen, box, frame_w, frame_h)
        if height is not None and height < -0.1:
            ground = dp.STAIRS_DOWN
        elif (
            held
            and (height is None or height <= 0.1)  # stairs clearly going up stay up
            and box.y2 >= frame_h / 2
            and seen.reading is not None
            and (seen.reading.ground in (dp.DROP, dp.STAIRS_DOWN))
        ):
            # stairs in the lower half of the picture with the floor falling away: standing at
            # the top edge, the steps are in the blind zone and the box's middle is not below us
            ground = dp.STAIRS_DOWN
    return ground, distance


def box_height(seen, box, frame_w: int, frame_h: int) -> float | None:
    """The median height above the person's floor of what is in the middle of a box."""
    depth, cam = seen.depth, seen.cam
    rows, cols = depth.shape
    sx, sy = cols / frame_w, rows / frame_h
    w, h = box.x2 - box.x1, box.y2 - box.y1
    x1, x2 = int((box.x1 + w / 4) * sx), int(math.ceil((box.x2 - w / 4) * sx))
    y1, y2 = int((box.y1 + h / 4) * sy), int(math.ceil((box.y2 - h / 4) * sy))
    y1, y2 = max(0, y1), min(rows, max(y2, y1 + 1))
    z = depth[y1:y2, max(0, x1) : min(cols, max(x2, x1 + 1))]
    yn = ((np.arange(y1, y2) - cam.cy) / cam.fy)[:, None]
    height = cam.height_m - z * (yn * math.cos(cam.pitch_rad) + math.sin(cam.pitch_rad))
    height = height[np.isfinite(height) & (z > 0)]
    return float(np.median(height)) if height.size else None


def floor_scale(depth: np.ndarray, cam: dp.Camera, rows_share=0.15, strip=0.3) -> float | None:
    """The factor that puts the floor at the bottom of the middle strip at cam.height_m below the
    camera. None when the camera looks too level to see the floor, or the rows do not agree (not
    a floor: a person, a table)."""
    rows, cols = depth.shape
    if not floor_in_view(cam, rows):
        return None
    v = np.arange(rows - max(3, int(rows * rows_share)), rows)
    u = slice(int(cols * (0.5 - strip / 2)), int(cols * (0.5 + strip / 2)))
    down = (v - cam.cy) / cam.fy * math.cos(cam.pitch_rad) + math.sin(cam.pitch_rad)
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0) & (down[:, None] > 0.05)
    if ok.sum() < 20:
        return None
    each = (cam.height_m / (z * down[:, None]))[ok]
    mid = float(np.median(each))
    q1, q3 = np.percentile(each, [25, 75])
    return mid if (q3 - q1) / mid <= FLOOR_SPREAD else None


@dataclass(frozen=True)
class Seen:
    """One depth image, as the server keeps it."""

    depth: np.ndarray  # metres, scaled to the floor when it could be
    scale: float | None  # the factor applied, None when the model's own metres were kept
    reading: dp.Reading | None  # the ground, None when the floor was not in view
    ahead_m: float | None = None  # the nearest thing standing in the path
    why: str = ""  # why there is no reading
    cam: dp.Camera | None = None  # as it was held for this image


class Reader:
    """Reads the ground in each depth image with a **held** scale, learned from frames of level
    floor, not with each frame's own.

    Scaling each frame so its bottom rows lie at the floor would hide an edge in the camera's blind
    zone: standing at a kerb or the top of stairs, the lower floor at the bottom of the picture
    would be scaled up to the person's level and read as flat (Waqas, #138). The model's scale is
    a property of the model on the scene and changes slowly, so it is held:

    - it is learned from `learn` frames in a row whose bottom rows are level floor (floor_plane),
      and then follows such frames slowly; until then there is no reading;
    - each frame is read with the held scale, so the ground reader's own check of the blind zone
      works: nearest ground off the person's level is an edge at 0 m;
    - and when a frame's own floor scale differs from the held one by more than `differ`, the
      bottom of the picture is not where level floor would be: farther is a drop at 0 m, nearer
      (a step up, or feet) is unknown ground, which slows.

    The model's scale can change between scenes (a corridor, then outdoors). If the frames keep
    differing after `relearn_steps` steps, the person has walked past where an edge would be, so
    the held scale is learned again.

    All of that assumes the phone is held at about the mount's height. The floor in the picture
    says how high it really is: the model gives metres, so the floor's own depth puts the camera
    at height_m / own scale. Sitting on our floor with the phone in hand that was 0.49 m, and the
    floor-learned scale (2.45) put a cupboard 0.46 m away at 1.13 m. So when the floor puts the
    camera outside `held_share` of the mount's height (0.72 to 1.98 m for 1.2 m: lower or higher
    than a phone held while walking), no scale is learned
    from it: the model's own metres are kept with the camera at the height the floor gives, and
    the ground is not read. This is asked only while learning: once a scale is held, a lower floor
    at the bottom of the picture is a drop, as above.
    The nearest thing ahead is measured in every frame the tilt is known, also while the scale is
    being learned, so an obstacle is never missed for want of a scale.
    """

    def __init__(
        self,
        mount: Mount,
        learn=3,
        follow=0.1,
        differ=0.15,
        relearn_steps=4,
        held_share=(0.6, 1.65),
    ):
        self.mount, self.learn, self.follow, self.differ = mount, learn, follow, differ
        # a share of the mount's height, so a camera mounted low (a rover at 0.5 m, Komail #180)
        # is not always taken for a phone held low
        self.relearn_steps = relearn_steps
        self.held_m = (held_share[0] * mount.height_m, held_share[1] * mount.height_m)
        self.held: float | None = None
        self._learning: list[float] = []
        self._differs_since: int | None = None  # the step count when the frames began to differ

    def read(self, depth: np.ndarray, pitch_rad: float | None, steps: int = 0, glare=None) -> Seen:
        """glare: pixels of the picture that are specular highlights (glare_mask), same shape as
        depth: the model's depth there is not the floor's, so it is taken from beside them."""
        if glare is not None:
            depth = fill_glare(depth, glare)
        if pitch_rad is None:
            return Seen(depth, None, None, why="no tilt from the motion sensor")
        cam = self.mount.camera(depth.shape[1], depth.shape[0], pitch_rad)
        own = floor_scale(depth, cam)
        if self.held is None:
            height = None if own is None else cam.height_m / own  # the camera above the floor
            if height is not None and not self.held_m[0] <= height <= self.held_m[1]:
                # not learned from: the phone is not held as when walking (sitting, lying, on a
                # table). Once a scale is held this is not asked, so a drop at the bottom of the
                # picture (which also puts the camera higher) is still read as a drop
                low = replace(cam, height_m=height)
                why = f"phone held {height:.1f} m above the floor: the ground is not read"
                return Seen(depth, None, None, nearest_ahead(depth, low), why=why, cam=low)
            return self._learn(depth, cam, own)
        scaled = depth * self.held
        reading, ahead = dp.read_ground(scaled, cam), nearest_ahead(scaled, cam)
        differs = own is not None and abs(own / self.held - 1.0) > self.differ
        if not differs:
            self._differs_since = None
            # follow only level floor the reader also calls level: the floor past a kerb is a
            # plane at the camera's tilt as well, and following it would walk the held scale down
            # onto it until the kerb read flat (Waqas, #142)
            if own is not None and reading.ground == dp.FLAT and floor_plane(depth, cam):
                self.held += (own - self.held) * self.follow
        else:
            if self._differs_since is not None and steps < self._differs_since:
                # the step count went back ("start again" makes a new track, at 0 steps): counted
                # from the old walk's count, the relearn would wait as many steps as that walk
                # had, a false drop on every level frame till then (#490)
                self._differs_since = steps
            if self._differs_since is None:
                self._differs_since = steps
            elif steps - self._differs_since >= self.relearn_steps:
                self.held, self._learning, self._differs_since = None, [], None
                return self._learn(depth, cam, own)
            if reading.ground == dp.FLAT:  # the reader saw nothing, but the floor is off
                reading = (
                    dp.Reading(dp.DROP, 0.0)  # the bottom of the picture is farther: lower
                    if own < self.held
                    else dp.Reading(dp.UNKNOWN)  # nearer: a step up, or feet in the picture
                )
        return Seen(scaled, self.held, reading, ahead, cam=cam)

    def look(self, depth: np.ndarray, pitch_rad: float | None) -> Seen:
        """What is ahead of the camera in a frame that must not teach or be read for ground (one
        that shows nearly nothing, see texture): the nearest thing in the path, with the held scale
        when there is one, else the model's own metres at the camera height the floor gives. No
        ground reading, and the held scale and the learning are left as they are."""
        why = "the camera sees little: no ground read, nothing learned"
        if pitch_rad is None:
            return Seen(depth, None, None, why="no tilt from the motion sensor")
        cam = self.mount.camera(depth.shape[1], depth.shape[0], pitch_rad)
        if self.held is not None:
            scaled = depth * self.held
            return Seen(scaled, self.held, None, nearest_ahead(scaled, cam), why=why, cam=cam)
        own = floor_scale(depth, cam)
        low = cam if own is None else replace(cam, height_m=cam.height_m / own)
        return Seen(depth, None, None, nearest_ahead(depth, low), why=why, cam=cam)

    def _learn(self, depth, cam, own) -> Seen:
        # while there is no held scale, the model's own metres still measure what is ahead
        ahead = nearest_ahead(
            depth, cam if own is None else replace(cam, height_m=cam.height_m / own)
        )
        if own is None:
            low = not floor_in_view(cam, depth.shape[0])
            why = "tilt the camera down to the floor" if low else "no floor in view"
            return Seen(depth, None, None, ahead, why=why, cam=cam)
        if floor_plane(depth, cam):
            self._learning.append(own)
        else:
            self._learning = []  # in a row: one frame of an edge starts over
        if len(self._learning) >= self.learn:
            self.held = float(np.median(self._learning))
        why = "learning the scale: point at level floor"
        return Seen(depth, None, None, ahead, why=why, cam=cam)


GLARE_V, GLARE_S = 235, 0.2  # a highlight: very bright and nearly white
GLARE_ROW_SHARE = 0.6  # a row with more glare than this is left as it is: a blown-out floor
# A glare pixel is filled only where the model's depth is this many times the depth beside it: a
# mirrored light is a hole or a far surface, but a white step or tile has a depth of its own, and
# filling it would interpolate a real edge away.
GLARE_FAR_X = 2.0


def glare_mask(jpeg: bytes, rows: int, cols: int) -> np.ndarray:
    """The very bright, nearly white pixels of a frame (ceiling lights mirrored in a glossy floor),
    at the depth image's size and grown by one pixel to take in their halo. On a mirror-like floor
    the depth model reads them as holes or far surfaces, which look like a drop."""
    from PIL import Image

    with Image.open(io.BytesIO(jpeg)) as im:
        rgb = np.asarray(im.convert("RGB").resize((cols, rows), Image.BILINEAR), dtype=np.int16)
    top, low = rgb.max(axis=2), rgb.min(axis=2)
    hot = (top >= GLARE_V) & (top - low <= GLARE_S * top)
    grown = hot.copy()
    grown[1:] |= hot[:-1]
    grown[:-1] |= hot[1:]
    grown[:, 1:] |= hot[:, :-1]
    grown[:, :-1] |= hot[:, 1:]
    return grown


def fill_glare(depth: np.ndarray, glare: np.ndarray) -> np.ndarray:
    """The depth with each glare pixel replaced by the depth interpolated along its row from the
    pixels beside it, where it reads far (GLARE_FAR_X) there. A row that is mostly glare, or has
    too few pixels left, is not touched, so a floor that is bright all over (sun on a drop's edge)
    is still read as it is. Limit: a real drop whose far side is white and read over twice as far
    as the edge is filled."""
    if glare.shape != depth.shape or not glare.any():
        return depth
    out = depth.copy()
    cols = np.arange(depth.shape[1])
    for r in np.flatnonzero(glare.any(axis=1)):
        ok = ~glare[r] & np.isfinite(depth[r]) & (depth[r] > 0)
        if glare[r].mean() > GLARE_ROW_SHARE or ok.sum() < 8:
            continue
        g = cols[glare[r]]
        beside = np.interp(g, cols[ok], depth[r, ok])
        far = depth[r, g] > GLARE_FAR_X * beside
        out[r, g[far]] = beside[far]
    return out


class Persist:
    """A drop or stairs down from the depth is sent when `frames` of the last `window` depth
    images say it (2 of 3 by default), and at once when it is within `near_m` (the core's own drop
    stop distance, DecisionCore.drop_stop_m: the hold only delays a drop the core would slow down
    for) or its distance is not known (NaN). One stray far image on a glossy floor then changes
    nothing, but a real drop whose reading flickers (drop, level, drop, ...) is still sent: every
    drop image within the stop distance, and beyond it from the second of 3 on. The count is of
    depth images processed, so a far drop seen on every image waits one image: 80 ms at 12.5
    images a second, 0.2 s at 5.
    Anything else is sent at once. A gap of more than `gap_s` between images starts the count
    over, and the drop on the image after the gap is sent: at under one image a second, a drop is
    never held."""

    def __init__(self, frames: int = 2, window: int = 3, gap_s: float = 1.0):
        self.frames, self.gap_s = frames, gap_s
        self.recent: deque[bool] = deque(maxlen=window)
        self.last: float | None = None

    @property
    def held(self) -> bool:
        return sum(self.recent) >= self.frames

    def ok(
        self, ground: int | None, now: float, distance_m: float = math.inf, near_m: float = 0.0
    ) -> bool:
        gap = self.last is not None and now - self.last > self.gap_s
        if gap:
            self.recent.clear()
        self.last = now
        drop = ground in (dp.DROP, dp.STAIRS_DOWN)
        self.recent.append(drop)
        # after a gap there is no earlier image to wait for: images that slow never hold a drop
        return not drop or gap or self.held or not distance_m > near_m  # NaN: not known, sent


def floor_plane(depth: np.ndarray, cam: dp.Camera, rows_share=0.15, strip=0.3,
                tilt_deg=7.0, residual=0.03) -> bool:  # fmt: skip
    """The bottom of the picture is level floor: a frame the scale can be learned from.

    On a plane, 1/depth is a straight line in the image row: 1/z = A*yn + B, with the plane's tilt
    atan2(B, A), whatever the model's scale. So the bottom rows are level floor when they fit a line
    to within `residual` and the line's tilt is the camera's own (from the phone) to within
    `tilt_deg`. Close steps or a kerb at the bottom fail it: on real phone frames their fitted tilt
    was 28 to 62 degrees for a camera 9 to 21 degrees down (docs/results.md). It does not ask the
    reader whether the whole frame is level, which on real frames it rarely said."""
    rows, cols = depth.shape
    v = np.arange(rows - max(3, int(rows * rows_share)), rows)
    u = slice(int(cols * (0.5 - strip / 2)), int(cols * (0.5 + strip / 2)))
    z = np.median(depth[v, u], axis=1)
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < 3:
        return False
    yn, inv = (v[ok] - cam.cy) / cam.fy, 1.0 / z[ok]
    a, b = np.polyfit(yn, inv, 1)
    fit = np.sqrt(np.mean((inv - (a * yn + b)) ** 2)) / np.mean(inv)
    tilt = math.atan2(b, a)
    return bool(fit <= residual and abs(math.degrees(tilt - cam.pitch_rad)) <= tilt_deg)


def nearest_ahead(
    depth: np.ndarray,
    cam: dp.Camera,
    low_m=0.3,
    high_m=2.0,
    strip=0.3,
    share=0.01,
    centre=0.5,
) -> float | None:
    """How far ahead the nearest thing in the path is that stands between low_m and high_m above
    the floor (a wall, a door, a person, a pole), whatever it is: the detector names things, this
    measures them. The depth must be scaled to the floor. None when nothing stands in the path.
    centre: where the strip is across the picture (0.5 the middle, the path)."""
    rows, cols = depth.shape
    u = slice(int(cols * max(0.0, centre - strip / 2)), int(cols * min(1.0, centre + strip / 2)))
    z = depth[:, u]
    yn = ((np.arange(rows) - cam.cy) / cam.fy)[:, None]
    c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)
    ahead = z * (c - yn * s)
    height = cam.height_m - z * (yn * c + s)
    hit = np.isfinite(z) & (z > 0) & (height >= low_m) & (height <= high_m) & (ahead > 0.2)
    if hit.sum() < max(10, share * z.size):
        return None
    return float(np.percentile(ahead[hit], 5))


def ahead_by_side(depth: np.ndarray, cam: dp.Camera) -> tuple:
    """The nearest thing standing in the left third of the picture, its middle and its right
    third, each as nearest_ahead measures it (None: nothing there), for which way is open."""
    return tuple(nearest_ahead(depth, cam, centre=c) for c in (1 / 6, 0.5, 5 / 6))


def floor_level(
    depth: np.ndarray, cam: dp.Camera, centre: float, strip=0.3, below_m=0.3, share=0.05
) -> bool:
    """Whether the floor in a strip of the picture is at the person's own level: False when a share
    of what it sees out to 3 m lies below_m or more lower (a drop, a platform edge, stairs down
    beside the path), so that side is never called open. The phone's depth is rough (it took
    level floors for drops), so this errs towards "not open", never towards a fall."""
    rows, cols = depth.shape
    u = slice(int(cols * max(0.0, centre - strip / 2)), int(cols * min(1.0, centre + strip / 2)))
    z = depth[:, u]
    yn = ((np.arange(rows) - cam.cy) / cam.fy)[:, None]
    c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)
    ahead = z * (c - yn * s)
    height = cam.height_m - z * (yn * c + s)
    seen = np.isfinite(z) & (z > 0) & (ahead > 0.2) & (ahead < 3.0)
    low = seen & (height < -below_m)
    return int(low.sum()) < max(10, share * int(seen.sum()))


def box_distance(seen: Seen, box, frame_w: int, frame_h: int) -> float | None:
    """How far ahead an object is, along the floor: the median over the middle half of its box (the
    edges of a box hold background). box has x1, y1, x2, y2 in the frame's pixels. None unless the
    depth was scaled to the floor: the model's own metres can be 10 to 20 percent off, or more on
    a scene unlike its training (the indoor model outdoors)."""
    if seen.scale is None or seen.cam is None:
        return None
    depth, cam = seen.depth, seen.cam
    rows, cols = depth.shape
    sx, sy = cols / frame_w, rows / frame_h
    w, h = box.x2 - box.x1, box.y2 - box.y1
    x1, x2 = int((box.x1 + w / 4) * sx), int(math.ceil((box.x2 - w / 4) * sx))
    y1, y2 = int((box.y1 + h / 4) * sy), int(math.ceil((box.y2 - h / 4) * sy))
    y1, y2 = max(0, y1), min(rows, max(y2, y1 + 1))
    z = depth[y1:y2, max(0, x1) : min(cols, max(x2, x1 + 1))]
    yn = ((np.arange(y1, y2) - cam.cy) / cam.fy)[:, None]
    ahead = z * (math.cos(cam.pitch_rad) - yn * math.sin(cam.pitch_rad))
    ahead = ahead[np.isfinite(ahead) & (z > 0)]
    return float(np.median(ahead)) if ahead.size else None


def texture(jpeg: bytes) -> float:
    """How much the picture shows: the mean brightness change between neighbouring pixels of a
    picture shrunk to about 240 by 320 (0 to 255). Real frames of walks, rooms and stairs, blurred
    ones included, are 2.6 and up; a lens against a pocket, a hand or a sleeve, and a black frame,
    are 0.0 to 0.4. The depth model still returns a smooth surface for those, and the ground
    reader reads steps and drops in it. A picture that cannot be read counts as one that shows
    something (infinity): only seeing nothing stops the ground being read."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(jpeg)) as im:
            im.draft("L", (240, 320))  # the JPEG decoder shrinks it, much faster
            gray = np.asarray(im.convert("L").resize((240, 320)), dtype=np.float32)
    except Exception:
        return math.inf
    gy, gx = np.gradient(gray)
    return float(np.abs(gx).mean() + np.abs(gy).mean())


NO_TEXTURE = 1.0  # below this the camera sees nothing to read the ground from


def colour(depth: np.ndarray, far_m: float | None = None) -> bytes:
    """A JPEG of the depth for the dashboard: near is warm, far is dark blue. The far end is the
    image's own 95th percentile (at least 3 m) unless far_m is given, so a room and a street both
    use the whole range."""
    from PIL import Image

    if far_m is None:
        valid = depth[np.isfinite(depth) & (depth > 0)]
        far_m = max(3.0, float(np.percentile(valid, 95))) if valid.size else 6.0
    t = np.clip(np.nan_to_num(depth, nan=far_m, posinf=far_m) / far_m, 0.0, 1.0)
    r = np.clip(1.5 - 2.0 * t, 0, 1)
    g = np.clip(1.2 - np.abs(2.2 * t - 0.9), 0, 1)
    b = np.clip(0.3 + 1.2 * t, 0, 1) * (1.0 - 0.6 * t)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=70)
    return buf.getvalue()


class DepthModel:
    """Depth Anything V2 through transformers. load() returns None when torch or transformers is
    missing or the model cannot be read; the server then runs without depth."""

    def __init__(self, processor, model, size: int):
        self.processor, self.model, self.size = processor, model, size

    @classmethod
    def load(cls, name: str = MODEL, size: int = 266) -> DepthModel | None:
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            processor = AutoImageProcessor.from_pretrained(name)
            model = AutoModelForDepthEstimation.from_pretrained(name).eval().to(device())
        except Exception as e:  # not installed, not downloaded, no network
            print(f"depth model not loaded ({name}): {e}", file=sys.stderr)
            return None
        return cls(processor, model, size)

    def estimate(self, jpeg: bytes) -> np.ndarray:
        """Depth in metres along the optical axis, at the model's output size (the frame's shape,
        smaller)."""
        import torch
        from PIL import Image

        with Image.open(io.BytesIO(jpeg)) as im:
            image = im.convert("RGB")
        size = {"height": self.size, "width": self.size}
        inputs = self.processor(images=image, return_tensors="pt", size=size)
        on = getattr(self.model, "device", None)  # the GPU when there is one
        if on is not None:
            inputs = inputs.to(on)
        with torch.inference_mode():
            out = self.model(**inputs).predicted_depth
        return out[0].float().cpu().numpy()


VDA_REPO = "~/models/Video-Depth-Anything"
VDA_CKPT = "metric_video_depth_anything_vits.pth"  # Small: Apache-2.0 (Base, Large: CC-BY-NC-4.0)
# frames further apart than this are a new walk or a new phone: the model's cache starts again, so
# a frame from before the pause is not kept as context (upstream always keeps its first one)
VDA_GAP_S = 3.0


class VdaModel:
    """Video Depth Anything Small, metric, in its streaming mode: one frame at a time, with a
    cache of past frames' attention states inside the model (no 32-frame chunks). estimate()
    gives metres along the optical axis like DepthModel, at the frame's own size (long side
    `long_side`), so the Reader and the rules after it are unchanged. The cache starts again when
    the frame size changes (the model locks to the first frame's size: the phone turned), after a
    gap of VDA_GAP_S, and after a frame that failed (upstream sets its transform before the first
    frame's run and fills its cache only after it)."""

    def __init__(self, net, device: str = "cpu", fp16: bool = True, long_side: int = 640,
                 clock=time.monotonic):  # fmt: skip
        self.net, self.device, self.fp16, self.long_side = net, device, fp16, long_side
        self.clock = clock
        self.shape = None  # the frame size the cache is for; None: start it again
        self.last: float | None = None  # when the last frame ran

    @classmethod
    def load(cls, repo: str = VDA_REPO, ckpt: str | None = None, gpu_gb: float | None = None,
             fp16: bool = True, long_side: int = 640) -> VdaModel | None:  # fmt: skip
        """None when it cannot run here (the caller then falls back): torch, the repo or the
        checkpoint missing, no GPU (on the CPU it is too slow to stream), or a blank first frame
        that fails on the device (upstream passes the device to torch.autocast as it is given).
        gpu_gb caps the whole process's GPU memory on that device (the lab GPU is shared); the cap
        is taken off again when loading fails."""
        capped = False
        try:
            dev = device()
            if not dev.startswith("cuda"):
                raise RuntimeError(f"it needs a GPU to stream, not {dev!r}")
            import torch

            root = Path(repo).expanduser()
            path = Path(ckpt).expanduser() if ckpt else root / "checkpoints" / VDA_CKPT
            if not path.exists():
                raise FileNotFoundError(f"no checkpoint at {path}")
            sys.path.insert(0, str(root))
            from video_depth_anything.video_depth_stream import VideoDepthAnything

            gpu = torch.device(dev).index  # cuda:1 is capped on its own card
            gpu = torch.cuda.current_device() if gpu is None else gpu
            if gpu_gb:
                total = torch.cuda.get_device_properties(gpu).total_memory / 2**30
                torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_gb / total), gpu)
                capped = True
            cfg = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}
            net = VideoDepthAnything(**cfg)
            net.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
            return cls(net.to(dev).eval(), dev, fp16, long_side).probed()
        except Exception as e:  # not installed, not downloaded, or does not run here
            if capped:
                torch.cuda.set_per_process_memory_fraction(1.0, gpu)
            print(f"Video Depth Anything not loaded: {e}", file=sys.stderr)
            return None

    def probed(self) -> VdaModel:
        """Runs one blank frame (raises where the model cannot run), then starts the cache again."""
        self.infer(np.zeros((self.long_side * 3 // 4, self.long_side, 3), np.uint8))
        self.reset()
        return self

    def reset(self) -> None:
        """The streaming model's fresh state (video_depth_stream.VideoDepthAnything)."""
        self.net.transform, self.net.id = None, -1
        self.net.frame_id_list, self.net.frame_cache_list = [], []
        self.shape = self.last = None

    def estimate(self, jpeg: bytes) -> np.ndarray:
        from PIL import Image

        with Image.open(io.BytesIO(jpeg)) as im:
            im = im.convert("RGB")
            scale = self.long_side / max(im.size)
            if scale < 1:
                im = im.resize((round(im.width * scale), round(im.height * scale)))
            rgb = np.asarray(im)
        return self.infer(rgb)

    def infer(self, rgb: np.ndarray) -> np.ndarray:
        now = self.clock()
        if self.shape != rgb.shape or (self.last is not None and now - self.last > VDA_GAP_S):
            self.reset()
        self.shape = None  # until this frame has run: a failed one starts the cache again
        out = self.net.infer_video_depth_one(
            rgb, input_size=518, device=self.device, fp32=not self.fp16
        )
        self.shape, self.last = rgb.shape, now
        return np.asarray(out, dtype=np.float32)


class MonoModel:
    """A camera-only mode model (mana_perception.mono_depth, e.g. "da3-metric-l": Depth Anything 3
    Metric Large, Apache-2.0) behind DepthModel's estimate(). The focal length comes from the
    phone's lens (Mount.long_fov_deg). On Gazebo frames, in its own metres, its depth error within
    2 m was less than half V2 Small's (AbsRel 0.168 against 0.433, docs/depth_models.md), but it
    needs a GPU (about 0.9 GB in half precision, 51 ms a frame on the lab's), so V2 Small stays
    the default."""

    def __init__(self, est, mount: Mount | None = None):
        self.est, self.mount = est, mount or Mount()

    @classmethod
    def load(cls, spec: str, weights: str = "") -> MonoModel | None:
        from mana_perception import mono_depth

        try:
            return cls(mono_depth.load(spec, weights, device()))
        except Exception as e:  # not installed, not downloaded, no room on the GPU
            print(f"depth model not loaded ({spec}): {e}", file=sys.stderr)
            return None

    def estimate(self, jpeg: bytes) -> np.ndarray:
        from PIL import Image

        with Image.open(io.BytesIO(jpeg)) as im:
            rgb = np.asarray(im.convert("RGB"))
        rows, cols = rgb.shape[:2]
        return self.est(rgb, self.mount.camera(cols, rows, 0.0).fx)


def load_depth(spec: str, size: int = 266, repo: str = VDA_REPO, ckpt: str | None = None,
               gpu_gb: float | None = None, loaders: dict | None = None):  # fmt: skip
    """The depth model for --depth: "vda" is Video Depth Anything Small, a name in
    mana_perception.mono_depth.MODELS (da3-metric-l, ...) that model, anything else a Depth
    Anything V2 name. VDA that cannot load falls back to Depth Anything V2 (same units), with a
    line saying so; None when nothing loads. `loaders` swaps the loaders (tests)."""
    from mana_perception import mono_depth

    load = {
        "vda": lambda: VdaModel.load(repo, ckpt, gpu_gb),
        "dav2": lambda: DepthModel.load(size=size),
        "mono": MonoModel.load,
        **(loaders or {}),
    }
    if spec in mono_depth.MODELS:
        return load["mono"](spec)
    if spec != "vda":
        return load["dav2"]() if spec == MODEL else DepthModel.load(spec, size)
    model = load["vda"]()
    if model is None:
        print("depth: falling back to Depth Anything V2", file=sys.stderr)
        model = load["dav2"]()
    return model
