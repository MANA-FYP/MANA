"""demo/doorsign.py: push or pull from the words read, and reading only around the door."""

import importlib.util
import io

import pytest
from PIL import Image

from demo.doorsign import DoorSign, way


def test_a_push_or_pull_sign_says_which_way():
    assert way([("PUSH", 0.9)]) == ("push", 0.9)
    assert way([("Pull", 0.8), ("Exit", 0.9)]) == ("pull", 0.8)
    assert way([("PUSH→", 0.7), ("push", 0.95)]) == ("push", 0.95)  # the surer reading


def test_no_sign_both_words_or_a_doubtful_reading_say_nothing():
    assert way([]) == (None, 0.0)
    assert way([("EXIT", 0.9)]) == (None, 0.0)
    assert way([("PUSH", 0.9), ("PULL", 0.9)]) == (None, 0.0)  # does not say which
    assert way([("PULL", 0.3)]) == (None, 0.0)  # below MIN_SCORE
    assert way([("pushchairs", 0.9)]) == (None, 0.0)  # a word containing it is not the sign


class Engine:
    """Stands in for RapidOCR: says PULL, and keeps the size of what it was given."""

    def __init__(self):
        self.shapes = []

    def __call__(self, image):
        self.shapes.append(image.shape)
        return [[[[0, 0], [1, 0], [1, 1], [0, 1]], "PULL", 0.93]], 0.01


def jpeg(w=400, h=300):
    out = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(out, "JPEG")
    return out.getvalue()


def test_only_the_door_and_a_margin_round_it_are_read():
    engine = Engine()
    sign = DoorSign(engine)
    assert sign.read(jpeg()) == ("pull", 0.93)
    assert engine.shapes[-1][:2] == (300, 400)
    sign.read(jpeg(), box=(100, 50, 200, 250))  # 100 x 200, grown 25% each way
    assert engine.shapes[-1][:2] == (300, 150)  # 0..300 high (clipped), 75..225 wide


def test_the_way_a_door_opens_is_said_once_and_a_pull_door_warns_a_chair_user():
    from demo.middleware import Middleware

    chair, foot = Middleware(), Middleware(on_foot=True)
    for mw in (chair, foot):
        mw.on_door_sign("pull", 1.0)
        mw.on_door_sign("pull", 5.0)  # the same door, still in view: not said again
    said = [d["text"] for d in chair.decisions if d["kind"] == "door"]
    assert said == ["Door ahead. It opens towards you: pull. You may need help."]
    assert [d["text"] for d in foot.decisions if d["kind"] == "door"] == [
        "Door ahead. Pull to open."
    ]


class Reader:
    def __init__(self):
        self.boxes = []

    def read(self, jpeg, box=None, turn=None):
        self.boxes.append(box)
        return "push", 0.9


def test_the_server_reads_the_largest_door_at_most_once_a_second():
    import time

    from demo import server
    from demo.vision import Detection

    reader = Reader()
    app = server.build_app(door_signs=reader)
    small = Detection("door", 0.8, 0, 0, 10, 10)
    big = Detection("glass door", 0.6, 100, 50, 300, 400)
    for now in (10.0, 10.3, 11.2):
        server.door_sign(app, jpeg(), [small, big, Detection("person", 0.9, 0, 0, 50, 50)], now)
        for _ in range(100):  # the reading runs in its own thread
            if not app["live"]["door_reading"]:
                break
            time.sleep(0.01)
    assert reader.boxes == [(100, 50, 300, 400)] * 2  # 10.0 and 11.2; 10.3 is too soon
    assert any(
        d["text"] == "Door ahead. It opens away from you: push." for d in app["mw"].decisions
    )
    # no door boxed surely enough: the whole frame, every FRAME_READ_S
    for now in (20.0, 21.0, 22.1):
        server.door_sign(app, jpeg(), [Detection("door", 0.1, 0, 0, 50, 50)], now)
        for _ in range(100):
            if not app["live"]["door_reading"]:
                break
            time.sleep(0.01)
    assert reader.boxes[2:] == [None, None]  # 20.0 and 22.1; 21.0 is too soon
    # with no door in view, only what the sign says: the text may not be on a door
    assert any(
        d["text"] == "A sign ahead says push: a door there would open away from you."
        for d in app["mw"].decisions
    )


def test_a_sign_with_no_door_in_view_is_told_as_a_sign_not_a_door():
    from demo.middleware import Middleware

    said = []
    for on_foot in (True, False):
        mw = Middleware(on_foot=on_foot)
        mw.on_door_sign("pull", 1.0, door=False)
        said += [d["text"] for d in mw.decisions if d["kind"] == "door"]
    assert said == [
        "A sign ahead says pull.",
        "A sign ahead says pull: a door there would open towards you.",
    ]


def test_a_letter_height_in_pixels_is_a_distance_for_a_5_cm_letter():
    import numpy as np

    from tools import door_sign_sizes as ds

    f = 320 / np.tan(np.radians(33))  # 640 pixels across 66 degrees
    assert ds.metres(10) == pytest.approx(f * 0.05 / 10)  # about 2.5 m
    assert ds.metres(20) == pytest.approx(ds.metres(10) / 2)


def test_only_a_door_filling_a_tenth_of_the_picture_is_used():
    import numpy as np

    from tools import door_sign_sizes as ds

    seg = np.zeros((100, 100), np.uint8)
    seg[10:60, 20:40] = ds.DOOR  # a tenth exactly
    assert ds.door_box(seg) == (20, 10, 39, 59)
    seg[10:60, 39] = 0
    assert ds.door_box(seg) is None


class SignBesideTheDoor:
    """Nothing in the boxed door; PULL somewhere else in the frame."""

    def __init__(self):
        self.boxes = []
        self.turns = []

    def read(self, jpeg, box=None, turn=None):
        self.boxes.append(box)
        self.turns.append(turn)
        return (None, 0.0) if box is not None else ("pull", 0.9)


def test_a_sign_outside_the_boxed_door_is_read_from_the_whole_frame():
    import time

    from demo import server
    from demo.vision import Detection

    reader = SignBesideTheDoor()
    app = server.build_app(door_signs=reader)
    server.door_sign(app, jpeg(), [Detection("door", 0.8, 10, 10, 100, 200)], 5.0)
    for _ in range(100):
        if not app["live"]["door_reading"]:
            break
        time.sleep(0.01)
    assert reader.boxes == [(10, 10, 100, 200), None]
    assert reader.turns[1] is False  # the whole-frame retry is never turned
    assert [d["text"] for d in app["mw"].decisions if d["kind"] == "door"] == [
        "Door ahead. It opens towards you: pull. You may need help."
    ]


class SlowReader:
    """Reads PUSH in a box, taking `took` seconds of the middleware's clock."""

    def __init__(self, clock, took):
        self.clock, self.took, self.box = clock, took, (10, 20, 60, 40)

    def read(self, jpeg, box=None, turn=None):
        self.clock[0] += self.took
        return "push", 0.9


@pytest.mark.parametrize("took", [0.5, 2.21, 5.0])
def test_the_sign_box_is_drawn_from_when_the_sign_was_read(took):
    """Review of #370: the box was timed from the frame the read began in, so a read longer than
    SIGN_BOX_S was never drawn. It is drawn for SIGN_BOX_S after the read, on the frames' clock."""
    import time

    from demo import server
    from demo.vision import Detection

    clock = [100.0]
    app = server.build_app(door_signs=SlowReader(clock, took))
    app["mw"].clock = lambda: clock[0]
    server.door_sign(app, jpeg(), [Detection("door", 0.8, 0, 0, 80, 80)], 50.0)  # frame time
    for _ in range(200):
        if not app["live"]["door_reading"]:
            break
        time.sleep(0.01)
    done = 50.0 + took
    assert server.sign_box(app["live"], done + 0.1) is not None
    assert server.sign_box(app["live"], done + server.SIGN_BOX_S + 0.1) is None


def test_a_door_sign_does_not_drop_a_siren_that_waits_to_be_said():
    """Both are a notice, not a decision: before, the door line, pushed as a decision, dropped
    every waiting message below a stop, a siren's warning among them."""
    from demo.middleware import Middleware

    mw = Middleware()
    mw._decide(1.0, "sound", "A siren nearby. Take care.")  # a notice, as a sound once was
    mw.on_door_sign("push", 1.1)
    waiting = [m.text for m in mw.queue.waiting]
    assert "A siren nearby. Take care." in waiting
    assert any(w.startswith("Door ahead") for w in waiting)


class Sideways(Engine):
    """Reads PULL only when the picture is turned a quarter (wider than tall, from a tall one)."""

    def __call__(self, image):
        self.shapes.append(image.shape)
        word = "PULL" if image.shape[1] < image.shape[0] else "EXIT"
        return [[[[0, 0], [1, 0], [1, 1], [0, 1]], word, 0.9]], 0.01


def test_a_vertical_sign_is_read_with_the_picture_turned_a_quarter():
    """On our route's glass doors the PULL signs run top to bottom: read upright, nothing; turned a
    quarter, PULL. With turn off, the reader is as before."""
    engine = Sideways()
    sign = DoorSign(engine)
    assert sign.read(jpeg(400, 300)) == ("pull", 0.9)  # upright EXIT, then turned: PULL
    assert [s[:2] for s in engine.shapes] == [(300, 400), (400, 300)]
    sign.turn = False
    assert sign.read(jpeg(400, 300)) == (None, 0.0)


class Marked(Engine):
    """Says what `words` gives for a picture whose top-left pixel is marked: after a quarter turn
    anticlockwise (np.rot90 k=1) the mark that was top-right is top-left."""

    def __init__(self, marked, unmarked):
        super().__init__()
        self.marked, self.unmarked = marked, unmarked

    def __call__(self, image):
        self.shapes.append(image.shape)
        words = (
            self.marked
            if image[0, 0, 0] == 255 and image.shape[0] > image.shape[1]
            else self.unmarked
        )
        return [[[[0, 0], [1, 0], [1, 1], [0, 1]], w, 0.9] for w in words], 0.01


def marked_picture():
    import numpy as np

    image = np.zeros((300, 400, 3), np.uint8)
    image[0, 399] = 255  # top-right: top-left only when turned anticlockwise
    return image


def test_a_sign_read_only_when_turned_anticlockwise_is_found():
    engine = Marked(["PULL"], ["EXIT"])
    assert DoorSign(engine).read_array(marked_picture()) == ("pull", 0.9)
    assert len(engine.shapes) == 3  # upright, clockwise, anticlockwise
    assert DoorSign(Marked(["PULL"], ["EXIT"])).read_array(marked_picture(), turn=False) == (
        None,
        0.0,
    )


def test_a_turn_that_shows_both_words_says_nothing():
    engine = Marked(["PUSH", "PULL"], ["PUSH", "PULL"])
    assert DoorSign(engine).read_array(marked_picture()) == (None, 0.0)
    assert len(engine.shapes) == 3


def test_look_alike_letters_but_not_other_words_are_read_as_the_sign():
    assert way([("PU1L", 0.9)]) == ("pull", 0.9)
    assert way([("PU5H", 0.9)]) == ("push", 0.9)
    for word in ("BUSH", "FULL", "PULP", "PUSHY", "RUSH", "BULL"):
        assert way([(word, 0.99)]) == (None, 0.0)


def test_the_four_quarters_overlap_and_cover_the_picture():
    import numpy as np

    from demo.doorsign import quarters

    qs = quarters(np.zeros((100, 200, 3), np.uint8))
    assert [q.shape[:2] for q in qs] == [(60, 120)] * 4


def test_tiles_are_read_only_when_asked_and_only_when_the_whole_says_nothing():
    class Blank:
        calls = 0

        def __call__(self, image):
            Blank.calls += 1
            return None, None

    sign = DoorSign(Blank())
    sign.turn = False
    sign.read(jpeg())
    assert Blank.calls == 1
    sign.tiles = True
    sign.read(jpeg())
    assert Blank.calls == 1 + 5


def _rendered(word, height_px, size=(640, 480)):
    import numpy as np
    from PIL import ImageDraw, ImageFont

    im = Image.new("RGB", size, (150, 150, 160))
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=round(height_px / 0.72))
    w = d.textlength(word, font=font)
    x, y = 200, 300
    d.rectangle((x - 8, y - 6, x + w + 8, y + height_px * 1.5), fill=(235, 235, 235))
    d.text((x, y), word, font=font, fill=(20, 20, 20))
    return np.asarray(im)


def _has_ocr():
    try:
        import rapidocr_onnxruntime  # noqa: F401
        from PIL import ImageFont

        ImageFont.load_default(size=20)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _has_ocr(), reason="needs rapidocr_onnxruntime and Pillow 10.1+")
def test_small_and_large_signs_are_read_and_another_word_is_not():
    reader = DoorSign.load()
    reader.turn = False
    assert reader.read_array(_rendered("PUSH", 12))[0] == "push"  # 2.5% of the photo's height
    assert reader.read_array(_rendered("PULL", 12))[0] == "pull"
    assert reader.read_array(_rendered("PULL", 60))[0] == "pull"
    assert reader.read_array(_rendered("PUSH", 60))[0] == "push"
    assert reader.read_array(_rendered("OPEN", 12))[0] is None
    assert reader.read_array(_rendered("BUSH", 60))[0] is None


def test_the_detector_size_is_set_where_each_rapidocr_keeps_it():
    from types import SimpleNamespace as NS

    from demo.doorsign import _set_det_side

    new = NS(text_det=NS(limit_side_len=736))  # rapidocr_onnxruntime 1.4
    assert _set_det_side(new, 864) and new.text_det.limit_side_len == 864
    old = NS(text_detector=NS(preprocess_op=[NS(limit_side_len=736)]))
    assert _set_det_side(old, 864) and old.text_detector.preprocess_op[0].limit_side_len == 864
    assert not _set_det_side(NS(), 864)  # neither: left as it was, signs still read


class At(Engine):
    """Says PULL in a box at (x1, y1, x2, y2) of whatever picture it is given, EXIT elsewhere."""

    def __init__(self, box, only_shape=None):
        super().__init__()
        self.at, self.only_shape = box, only_shape

    def __call__(self, image):
        self.shapes.append(image.shape)
        x1, y1, x2, y2 = self.at
        word = "PULL" if self.only_shape in (None, image.shape[:2]) else "EXIT"
        return [[[[x1, y1], [x2, y1], [x2, y2], [x1, y2]], word, 0.9]], 0.01


def test_where_the_sign_was_is_kept_in_the_frames_pixels():
    """For the camera view: the word's box, moved back by the crop round the door."""
    sign = DoorSign(At((10, 20, 50, 40)))
    assert sign.read(jpeg()) == ("pull", 0.9)
    assert sign.box == (10, 20, 50, 40)
    sign.read(jpeg(), box=(100, 50, 200, 250))  # read from x 75, y 0 (grown 25%, clipped)
    assert sign.box == (85, 20, 125, 40)


def test_a_sign_read_turned_is_boxed_where_it_is_upright():
    import numpy as np

    image = np.zeros((300, 400, 3), np.uint8)
    # turned clockwise (k=3) the picture is 400 x 300; a word at x 10-50, y 20-40 there is,
    # upright, at x 20-40 (its y), y 250-290 (300 minus its x)
    sign = DoorSign(At((10, 20, 50, 40), only_shape=(400, 300)))
    assert sign.read_array(image) == ("pull", 0.9)
    assert sign.box == (20, 250, 40, 290)
    # anticlockwise (k=1): upright x = 400 - its y, y = its x
    from demo.doorsign import _unturn

    assert _unturn((10, 20, 50, 40), 1, 300, 400) == (360, 10, 380, 50)


def test_a_sign_read_in_a_quarter_is_boxed_where_that_quarter_is():
    import numpy as np

    sign = DoorSign(At((5, 5, 15, 15), only_shape=(180, 240)))  # quarters of 300 x 400
    sign.turn, sign.tiles = False, True
    assert sign.read_array(np.zeros((300, 400, 3), np.uint8)) == ("pull", 0.9)
    # every quarter says it: the box covers all four, from the top-left one's word to the
    # bottom-right one's (which starts at x 160, y 120)
    assert sign.box == (5, 5, 175, 135)


def test_no_sign_leaves_no_box():
    sign = DoorSign(At((10, 20, 50, 40)))
    sign.read(jpeg())
    sign.engine = Sideways()
    sign.turn = False
    assert sign.read(jpeg()) == (None, 0.0) and sign.box is None


def test_a_sign_read_is_drawn_on_the_camera_view_while_fresh():
    from demo.server import SIGN_BOX_S, sign_box

    live = {"sign_box": ("pull", 0.91, (10, 20, 50, 40), 100.0)}
    b = sign_box(live, 100.5)
    assert b["label"] == "door: PULL" and (b["x1"], b["y2"]) == (10, 40) and b["confidence"] == 0.91
    assert sign_box(live, 100.0 + SIGN_BOX_S + 0.1) is None
    assert sign_box({"sign_box": None}, 1.0) is None


def test_letters_read_one_under_another_say_which_way():
    from demo.doorsign import column_says

    assert column_says([(10, "P"), (40, "U"), (70, "S"), (100, "H")]) == "push"
    assert column_says([(70, "S"), (10, "P"), (40, "U")]) == "push"  # read top to bottom
    assert column_says([(10, "P"), (30, "U"), (45, "I"), (60, "S")]) == "push"  # a stray I
    assert column_says([(10, "P"), (40, "U"), (70, "L"), (100, "L")]) == "pull"
    assert column_says([(10, "P"), (40, "U")]) is None  # not enough to tell
    assert column_says([(10, "B"), (40, "U"), (70, "S")]) is None
    assert column_says([]) is None


def _door_frame():
    """A dark door frame with a light sticker 20 x 70 px on it, in a light corridor."""
    import numpy as np

    image = np.full((480, 360, 3), 200, np.uint8)
    image[:, 150:230] = 25  # the frame
    image[200:270, 170:190] = 150  # the sticker
    return image


needs_cv2 = pytest.mark.skipif(
    importlib.util.find_spec("cv2") is None, reason="the sticker finder needs OpenCV"
)


@needs_cv2
def test_a_tall_light_sticker_on_a_dark_frame_is_found():
    from demo.doorsign import stickers

    assert stickers(_door_frame()) == [(170, 200, 20, 70)]
    import numpy as np

    assert stickers(np.full((480, 360, 3), 200, np.uint8)) == []  # a plain wall: none


class Stacked(Engine):
    """Reads P, U, S one under another in a small picture (a sticker's crop), nothing in a big
    one."""

    def __call__(self, image):
        self.shapes.append(image.shape)
        if image.shape[0] > 400 and image.shape[1] > 300:
            return None, 0.01
        return [
            [[[0, top], [9, top], [9, top + 9], [0, top + 9]], letter, 0.8]
            for top, letter in ((10, "P"), (40, "U"), (70, "S"))
        ], 0.01


@needs_cv2
def test_a_stacked_sign_on_a_sticker_is_read_and_boxed_round_the_sticker():
    sign = DoorSign(Stacked())
    sign.turn = False
    assert sign.read_array(_door_frame()) == ("push", 0.8)
    x1, y1, x2, y2 = sign.box
    assert x1 < 170 and y1 < 200 and x2 > 190 and y2 > 270  # round the sticker
    sign.stacked = False
    assert sign.read_array(_door_frame()) == (None, 0.0) and sign.box is None
