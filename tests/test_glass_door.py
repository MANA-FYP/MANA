"""Glass door, glass wall or unknown (demo/glassdoor.py), on synthetic masks, boxes and edges."""

import numpy as np

from demo import glassdoor as gd
from demo.middleware import Middleware

S = 320  # mask size
W, H = 640, 480
F = 500.0  # focal length in frame pixels: at 3 m, 1 m is 167 px


def mask(x1, x2, y1=40, y2=300):
    m = np.zeros((S, S), np.float32)
    m[y1:y2, x1:x2] = 0.9
    return m


# a 1 m wide panel 3 m away: 167 px in the frame, 83 px in the mask, around the centre
DOOR = mask(118, 202)
DOOR_BOX = (213, 80, 427, 450, 0.6)  # a detector door on the panel (frame pixels)


def classify(m=DOOR, dist=3.0, **kw):
    return gd.classify(m, W, H, dist, F, **kw)


def test_panel_is_the_glass_run_around_the_middle():
    x1, y1, x2, y2 = gd.panel(DOOR)
    assert (x1, x2) == (118, 202) and y1 > 40 and y2 < 300


def test_no_glass_no_panel():
    assert gd.panel(np.zeros((S, S))) is None
    assert classify(np.zeros((S, S))).kind is None


def test_door_box_alone_is_not_enough():
    assert classify(doors=[DOOR_BOX], dist=None).kind is None  # no distance, no width


def test_door_box_on_a_door_wide_panel_is_a_door():
    v = classify(doors=[DOOR_BOX])
    assert v.kind == "door" and v.side is None


def test_sign_with_door_width_is_a_door_with_its_side():
    v = classify(sign="pull")
    assert v.kind == "door" and v.side == "pull"


def test_sign_alone_without_width_is_unknown():
    assert classify(dist=None, sign="push").kind is None


def test_door_box_off_the_glass_does_not_count():
    off = (0, 80, 100, 450, 0.9)
    assert classify(doors=[off]).kind is None


def test_weak_door_box_does_not_count():
    assert classify(doors=[(213, 80, 427, 450, 0.1)]).kind is None


def test_frame_lines_and_a_person_support_but_never_alone():
    x1 = 118 * W / S
    x2 = 202 * W / S
    lines = [x1, x2]  # 1.0 m apart at 3 m
    assert classify(edges=lines).kind is None
    person = (x1 + 20, 100, x1 + 80, 440, True)
    assert classify(edges=lines, people=[person]).kind is None  # width + lines + person, no strong
    assert classify(doors=[DOOR_BOX], edges=lines, people=[person]).kind == "door"


def test_a_still_person_does_not_count():
    still = (240, 100, 300, 440, False)
    assert classify(doors=[DOOR_BOX], people=[still]).kind == "door"  # box + width already
    assert classify(dist=None, doors=[DOOR_BOX], people=[still]).kind is None


def test_wide_glass_is_a_wall_without_cues():
    wall = mask(0, S)  # edge to edge
    assert classify(wall).kind == "wall"
    assert classify(mask(60, 260), dist=4.0).kind == "wall"  # 200 px mask = 400 px = 3.2 m


def test_wide_glass_with_a_sign_is_not_called_a_wall_or_a_door():
    assert classify(mask(60, 260), dist=4.0, sign="push").kind is None


def test_door_in_a_wide_wall_stays_unknown():
    assert classify(mask(60, 260), dist=4.0, doors=[DOOR_BOX]).kind is None


def test_small_pane_is_not_a_wall():
    assert classify(mask(0, S, 100, 140)).kind is None


def test_unknown_distance_wall_only_when_it_spans_the_picture():
    assert classify(mask(60, 260), dist=None).kind is None
    assert classify(mask(0, S), dist=None).kind == "wall"


def test_vertical_edges_find_long_lines():
    g = np.full((200, 300), 200, np.uint8)
    g[:, 100:] = 50  # a step at column 99/100, all rows
    g[:, 180:] = 200  # and another
    assert gd.vertical_edges(g, 20, 180) == [99, 179]
    short = np.full((200, 300), 200, np.uint8)
    short[:30, 100:] = 50  # only 30 of the 160 rows
    assert gd.vertical_edges(short, 20, 180) == []


def test_moving_people_need_a_shift_between_frames():
    prev = [(100, 0, 140, 100)]
    assert gd.moving_people(prev, [(120, 0, 160, 100)], W)[0][4] is True  # 20 px
    assert gd.moving_people(prev, [(100, 0, 140, 100)], W)[0][4] is False
    assert gd.moving_people([], [(100, 0, 140, 100)], W)[0][4] is False


def said(mw):
    return [d["text"] for d in mw.decisions]


def test_middleware_says_door_wall_and_nothing_for_unknown():
    mw = Middleware()
    mw.on_foot = True
    mw.on_glass_kind("door", "push", now=1.0)
    mw.on_glass_kind("wall", now=20.0)
    mw.on_glass_kind("door", None, now=40.0)
    assert said(mw) == [
        "It looks like a glass door. Push to open.",
        "Glass wall: no way through.",
        "It looks like a glass door.",
    ]
    mw.on_glass_kind("unknown", now=60.0)  # nothing extra
    assert len(mw.decisions) == 3
