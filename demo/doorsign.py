"""Which way a door opens, from the PUSH or PULL sign on it.

A wheelchair user can push a door open from the chair but often cannot pull one; a blind user
needs to know before reaching the handle. The plainest cue is the door's own sign, so when the
detector sees a door, this reads the text on and around it (RapidOCR, PaddleOCR's models on ONNX
Runtime, Apache-2.0) and looks for the words. A door with no readable sign stays "unknown":
handles and push plates are left for later, as a handle alone does not say which way.

Measured on TextOCR's real photos (tools/eval_door_signs.py, docs/results.md).
"""

from __future__ import annotations

import io
import re
import sys

WORDS = {"push": "push", "pull": "pull"}  # what a sign says -> which way the door opens
MIN_SCORE = 0.5  # the reader's own confidence in a word, below which it is not used
GROW = 0.25  # the door's box is grown by this share each way: signs sit on the frame too
THREADS = 2  # CPU threads for each of the reader's three models
# The detector enlarges the picture until its short side is this many pixels (RapidOCR's default is
# 736, so a 640 x 480 frame is only 1.5x). A small sign word is 10 to 25 px high at the phone's
# width and the detector finds it less often than a word of 40 px, so it is enlarged more. The
# cost is the detector's pixels: 864 is 1.4x the work of 736.
DET_SIDE = 864
# Stacked signs: P, U, S, H one under another on a narrow sticker down a door's frame. The text
# finder sees no line there; in a tight crop of the sticker, enlarged, it finds the letters one by
# one. On our building's glass doors (2 Dec) both stickers read "PUS" (the H, smallest at the
# bottom, never), so a column starting PUS or PUL is taken as the sign.
STICKER_LEVELS = (70, 90, 110, 130, 150)  # grey levels a light sticker is cut out at
MAX_STICKERS = 4  # tall light shapes read a frame, the largest first (each about 0.3 s)
STICKER_WIDTH = 150  # px: a sticker's crop is enlarged to about this wide before reading


def stickers(image) -> list[tuple[int, int, int, int]]:
    """Tall, narrow, light shapes (x, y, w, h) in an image (H x W x 3) where a stacked sign may
    be: at least 2.5 times as tall as wide, 2 to 12% of the width, 6% of the height or more.
    None found without OpenCV (the reader's RapidOCR brings it, so the live demo has it)."""
    try:
        import cv2
    except ImportError:
        return []
    import numpy as np

    grey = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
    h, w = grey.shape
    found: list[tuple[int, int, int, int]] = []
    for level in STICKER_LEVELS:
        n, _, stats, _ = cv2.connectedComponentsWithStats((grey > level).astype(np.uint8))
        for x, y, sw, sh, area in stats[1:n]:
            if not (sh >= 2.5 * sw and 0.02 * w <= sw <= 0.12 * w and sh >= 0.06 * h):
                continue
            if area < 0.4 * sw * sh:  # mostly light, not a thin outline
                continue
            if any(abs(x - fx) < sw / 2 and abs(y - fy) < sh / 4 for fx, fy, _, _ in found):
                continue  # the same shape at another level
            found.append((int(x), int(y), int(sw), int(sh)))
    return sorted(found, key=lambda s: -s[2] * s[3])[:MAX_STICKERS]


def column_says(letters: list[tuple[float, str]]) -> str | None:
    """push or pull from letters read one under another ((top, text)): read top to bottom, a
    column starting PUS is push, PUL pull (a stray I or 1 after the U allowed); else None."""
    word = re.sub(r"[^a-z0-9|!$]", "", "".join(t for _, t in sorted(letters)).lower())
    if re.match(r"^pu[i1|!]?[s5$]", word):
        return "push"
    if re.match(r"^pu[i1|!]?l", word):
        return "pull"
    return None


def said(text: str) -> set[str]:
    """The ways ("push", "pull") a piece of text read says."""
    out = set()
    # a PULL read as PU1L or PU|L, a PUSH as PU5H: only these letter-for-look-alike swaps
    for token in re.findall(r"[a-z0-9|!$]+", text.lower()):
        token = re.sub(r"^pu[l1i|!]{2}$", "pull", re.sub(r"^pu[s5$]h$", "push", token))
        if token in WORDS:
            out.add(WORDS[token])
    return out


def way(found: list[tuple[str, float]]) -> tuple[str | None, float]:
    """From the words read ((text, confidence)), "push" or "pull" and its confidence; None when
    neither, or both (a sign like "push button, pull lever" does not say)."""
    best: dict[str, float] = {}
    for text, score in found:
        if score < MIN_SCORE:
            continue
        for side in said(text):
            best[side] = max(best.get(side, 0.0), score)
    if len(best) != 1:
        return None, 0.0
    ((side, score),) = best.items()
    return side, score


def _corners(h: int, w: int, overlap: float = 0.2):
    """Where each of quarters() starts (x, y), and its height and width."""
    th, tw = int(h * (0.5 + overlap / 2)), int(w * (0.5 + overlap / 2))
    return [(x, y) for y in (0, h - th) for x in (0, w - tw)], th, tw


def quarters(image, overlap: float = 0.2):
    """The four corners of an image (H x W x 3), each a little over half of it each way."""
    starts, th, tw = _corners(*image.shape[:2], overlap)
    return [image[y : y + th, x : x + tw] for x, y in starts]


def _unturn(box, k: int, h: int, w: int):
    """A box (x1, y1, x2, y2) found in np.rot90(image, k), in the upright image (h x w)."""
    x1, y1, x2, y2 = box
    if k == 1:  # a quarter anticlockwise: upright x = w - y, y = x
        return (w - y2, x1, w - y1, x2)
    return (y1, h - x2, y2, h - x1)  # k == 3, clockwise: upright x = y, y = h - x


def _set_det_side(engine, side: int) -> bool:
    """The text detector's input size, where this RapidOCR keeps it: `text_det.limit_side_len`
    (1.4, which builds its resize for every image) or `text_detector.preprocess_op[0]` (older).
    False, and the engine as it was, when neither is there: signs are still read, at its size."""
    det = getattr(engine, "text_det", None)
    if det is not None and hasattr(det, "limit_side_len"):
        det.limit_side_len = side
        return True
    try:
        engine.text_detector.preprocess_op[0].limit_side_len = side
        return True
    except (AttributeError, IndexError, TypeError):
        print("door signs: detector size not set in this RapidOCR", file=sys.stderr)
        return False


class DoorSign:
    """Reads a frame, or the part of it around a door, for PUSH or PULL."""

    def __init__(self, engine):
        self.engine = engine  # a RapidOCR(): image (H x W x 3 array) -> ([box, text, score]...)
        self.turn = True  # also read the picture turned a quarter, when upright says nothing
        self.tiles = False  # also read its four overlapping quarters, upright (4 more passes)
        # where the sign's word was on the last read that found one (x1, y1, x2, y2, in the
        # picture given to read() or read_array()), for the dashboard; None when none was found
        self.box = None
        # last, when nothing else read a sign: stickers with the letters stacked (read_stacked)
        self.stacked = True

    @classmethod
    def load(cls, det_side: int = DET_SIDE, tiles: bool = True) -> DoorSign | None:
        try:
            import cv2
            from rapidocr_onnxruntime import RapidOCR

            # left to their defaults, its three ONNX models and OpenCV used 14.5 of a shared PC's
            # 28 cores, their idle threads spinning; at 2 threads each, 1.6 cores and 207 ms a
            # 640 x 480 frame, read once a second
            cv2.setNumThreads(1)
            engine = RapidOCR(intra_op_num_threads=THREADS, inter_op_num_threads=1)
            _set_det_side(engine, det_side)
            sign = cls(engine)
            # the quarters: 30 of 80 TextOCR signs read against 23, none wrong, none false on 80
            # photos without the words (lab, 30 Nov); about 2.5 times the reading time when the
            # whole frame says nothing
            sign.tiles = tiles
            return sign
        except Exception as e:  # not installed
            print(f"door signs not read: {e}", file=sys.stderr)
            return None

    def hits(self, image) -> list[tuple[str, float, tuple[float, float, float, float]]]:
        """Each word read: its text, the reader's confidence, and its box in the image."""
        result, _ = self.engine(image)
        out = []
        for pts, text, score in result or []:
            xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
            out.append((text, float(score), (min(xs), min(ys), max(xs), max(ys))))
        return out

    def words(self, image) -> list[tuple[str, float]]:
        return [(text, score) for text, score, _ in self.hits(image)]

    def read(self, jpeg: bytes, box=None, turn=None) -> tuple[str | None, float]:
        """push or pull from the frame; box (x1, y1, x2, y2 in pixels): only around the door.
        turn: read it turned as well (default: self.turn)."""
        import numpy as np
        from PIL import Image

        ox = oy = 0.0  # where the part read starts in the frame
        with Image.open(io.BytesIO(jpeg)) as im:
            im = im.convert("RGB")
            if box is not None:
                x1, y1, x2, y2 = box
                gx, gy = (x2 - x1) * GROW, (y2 - y1) * GROW
                ox, oy = max(0, x1 - gx), max(0, y1 - gy)
                im = im.crop((ox, oy, min(im.width, x2 + gx), min(im.height, y2 + gy)))
            image = np.asarray(im)
        side, score = self.read_array(image, turn)
        if self.box is not None:  # in the frame's pixels
            bx1, by1, bx2, by2 = self.box
            self.box = (bx1 + ox, by1 + oy, bx2 + ox, by2 + oy)
        return side, score

    def read_stacked(self, image) -> tuple[str | None, float]:
        """A sign whose letters stand one under another, on a sticker (stickers()): each sticker
        cropped tight, enlarged, read, and its letters joined top to bottom (column_says)."""
        import numpy as np
        from PIL import Image, ImageOps

        h, w = image.shape[:2]
        for x, y, sw, sh in stickers(image):
            # the light shape can end above the last letter: read down to 0.6 of it more
            x1, y1 = max(0, x - int(0.15 * sw) - 2), max(0, y - int(0.15 * sh))
            x2, y2 = min(w, x + sw + int(0.15 * sw) + 2), min(h, y + int(1.6 * sh))
            crop = Image.fromarray(np.ascontiguousarray(image[y1:y2, x1:x2]))
            k = min(10, max(1, round(STICKER_WIDTH / crop.width)))
            big = crop.resize((crop.width * k, crop.height * k), Image.LANCZOS)
            letters = [
                (b[1], t.strip(), s)
                for t, s, b in self.hits(np.asarray(ImageOps.expand(big, 40, "white")))
                if s >= MIN_SCORE and 1 <= len(t.strip()) <= 2
            ]
            side = column_says([(top, t) for top, t, _ in letters])
            if side is not None:
                self.box = (x1, y1, x2, y2)
                return side, min(s for _, _, s in letters)
        return None, 0.0

    def read_array(self, image, turn=None) -> tuple[str | None, float]:
        """push or pull from an image (H x W x 3 array): upright, then turned a quarter. Where
        the word was is left in self.box."""
        import numpy as np

        self.box = None
        h, w = image.shape[:2]
        found = self.hits(image)
        side, score = way([f[:2] for f in found])
        if side is None and self.tiles:
            starts, _, _ = _corners(h, w)
            found = [
                (t, s, (b[0] + x, b[1] + y, b[2] + x, b[3] + y))
                for (x, y), q in zip(starts, quarters(image), strict=True)
                for t, s, b in self.hits(q)
            ]
            side, score = way([f[:2] for f in found])
        if side is None and (self.turn if turn is None else turn):
            # a sign printed along a narrow door frame reads top to bottom: on our route's glass
            # doors the PULL signs are vertical, read upright in 3 of 14 frames and turned in 11
            for k in (3, 1):  # a quarter turn clockwise, then anticlockwise
                turned = self.hits(np.ascontiguousarray(np.rot90(image, k)))
                found = [(t, s, _unturn(b, k, h, w)) for t, s, b in turned]
                side, score = way([f[:2] for f in found])
                if side is not None:
                    break
        if side is None and self.stacked:
            return self.read_stacked(image)
        if side is not None:
            boxes = [b for t, s, b in found if s >= MIN_SCORE and side in said(t)]
            if boxes:
                self.box = (
                    min(b[0] for b in boxes),
                    min(b[1] for b in boxes),
                    max(b[2] for b in boxes),
                    max(b[3] for b in boxes),
                )
        return side, score
