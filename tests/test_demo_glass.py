"""Glass in the path (demo.vision.GlassSegmenter, demo.server.glass_ahead): only glass in the
middle third counts, and its distance is where its bottom edge meets the floor."""

import io
import math

import numpy as np
import pytest
from PIL import Image

from demo import server
from demo.vision import GlassSegmenter

S = 320  # the segmenter's mask size


class Fixed(GlassSegmenter):
    """A segmenter whose mask is set by the test."""

    def __init__(self, mask):
        super().__init__([], "cpu")
        self.fixed = mask

    def segment(self, jpeg, depth=None):
        self.mask = self.fixed
        return self.mask


def mask(rows, cols):
    m = np.zeros((S, S), np.float32)
    m[rows, cols] = 0.9
    return m


def test_glass_in_the_middle_of_the_picture_is_in_the_path():
    seg = Fixed(mask(slice(40, 240), slice(110, 210)))
    seg.segment(b"")
    box = seg.in_path(640, 480)
    assert box is not None and box.label == "glass"
    assert 200 < box.x1 < box.x2 < 440  # within the middle third of 640
    bottom = np.percentile(np.arange(40, 240), 98)  # the glass's lowest rows, in mask pixels
    assert box.y2 == pytest.approx((bottom + 1) * 480 / S)


def test_glass_off_to_the_side_is_not_in_the_path():
    seg = Fixed(mask(slice(40, 240), slice(0, 90)))  # a window on the left wall
    seg.segment(b"")
    assert seg.in_path(640, 480) is None


def jpeg():
    out = io.BytesIO()
    Image.new("RGB", (640, 480), "white").save(out, "JPEG")
    return out.getvalue()


def tilted(pitch_deg):
    g, p = 9.81, math.radians(pitch_deg)
    return (0.0, g * math.cos(p), g * math.sin(p))


def test_glass_reaching_the_floor_ahead_is_an_obstacle_where_it_meets_it():
    app = server.build_app(glass=Fixed(mask(slice(40, 240), slice(110, 210))))
    assert server.glass_ahead(app, jpeg(), 640, 480) is None  # no tilt yet: no distance
    app["mw"].gravity = tilted(20)
    for _ in range(server.GLASS_FRAMES - 1):
        assert server.glass_ahead(app, jpeg(), 640, 480) is None  # not yet: frames in a row
    ob = server.glass_ahead(app, jpeg(), 640, 480)
    assert ob.label == "glass" and 1.0 < ob.distance_m < 6.0
    assert abs(ob.bearing_rad) < 0.05  # straight ahead


def test_glass_whose_bottom_is_above_the_horizon_is_not_on_the_floor_ahead():
    app = server.build_app(glass=Fixed(mask(slice(0, 60), slice(110, 210))))
    app["mw"].gravity = tilted(0)  # held level: the top of the picture is above the horizon
    assert server.glass_ahead(app, jpeg(), 640, 480) is None


def test_glass_seen_in_one_frame_and_gone_in_the_next_is_not_told():
    seg = Fixed(mask(slice(40, 240), slice(110, 210)))
    app = server.build_app(glass=seg)
    app["mw"].gravity = tilted(20)
    glass, clear = seg.fixed, np.zeros((S, S), np.float32)
    for frame in (glass, glass, clear, glass, glass):  # never 3 in a row
        seg.fixed = frame
        assert server.glass_ahead(app, jpeg(), 640, 480) is None
    seg.fixed = glass
    assert server.glass_ahead(app, jpeg(), 640, 480) is not None


def test_glass_that_starts_at_the_feet_is_the_floor_not_a_door():
    # a glossy floor is segmented from the bottom of the picture up: never seen coming
    seg = Fixed(mask(slice(10, 320), slice(110, 210)))
    app = server.build_app(glass=seg)
    app["mw"].gravity = tilted(20)
    for _ in range(server.GLASS_FRAMES + 5):
        assert server.glass_ahead(app, jpeg(), 640, 480) is None


def test_glass_seen_coming_stays_when_it_reaches_the_feet_and_the_user_waits():
    seg = Fixed(mask(slice(40, 240), slice(110, 210)))
    app = server.build_app(glass=seg)
    app["mw"].gravity = tilted(20)
    now = [100.0]
    app["mw"].clock = lambda: now[0]
    for _ in range(server.GLASS_FRAMES):
        far = server.glass_ahead(app, jpeg(), 640, 480)
    assert far is not None
    seg.fixed = mask(slice(10, 320), slice(110, 210))  # the door fills the picture
    for _ in range(40):  # and the user stands at it for 20 s
        now[0] += 0.5
        assert server.glass_ahead(app, jpeg(), 640, 480) is not None
    seg.fixed = np.zeros((S, S), np.float32)  # it goes out of the path, then is at the feet
    server.glass_ahead(app, jpeg(), 640, 480)
    now[0] += 10
    seg.fixed = mask(slice(10, 320), slice(110, 210))
    for _ in range(server.GLASS_FRAMES + 2):
        assert server.glass_ahead(app, jpeg(), 640, 480) is None


def test_glass_at_the_feet_after_a_turn_toward_it_is_told_and_after_a_straight_walk_is_not():
    floor = mask(slice(10, 320), slice(110, 210))  # fills the picture from the feet up

    def run(headings):
        app = server.build_app(glass=Fixed(floor))
        app["mw"].gravity = tilted(20)
        now = [100.0]
        app["mw"].clock = lambda: now[0]
        for h in headings:  # the phone's compass over the last 2 s
            now[0] += 0.25
            app["live"]["yaw"].append((now[0], h))
        out = [server.glass_ahead(app, jpeg(), 640, 480) for _ in range(server.GLASS_FRAMES)]
        return out[-1]

    assert run([10, 12, 11, 13, 12, 11, 12, 13]) is None  # a straight corridor
    assert run([10, 20, 35, 50, 70, 85, 100, 110]) is not None  # turned toward a door 1 m away
    assert run([350, 355, 0, 5, 10, 15, 20, 25]) is not None  # across north (wraps at 360)
    assert run([]) is None  # no heading known: as a straight walk
