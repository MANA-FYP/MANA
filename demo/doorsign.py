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


def way(found: list[tuple[str, float]]) -> tuple[str | None, float]:
    """From the words read ((text, confidence)), "push" or "pull" and its confidence; None when
    neither, or both (a sign like "push button, pull lever" does not say)."""
    best: dict[str, float] = {}
    for text, score in found:
        if score < MIN_SCORE:
            continue
        # a PULL read as PU1L or PU|L, a PUSH as PU5H: only these letter-for-look-alike swaps
        for token in re.findall(r"[a-z0-9|!$]+", text.lower()):
            token = re.sub(r"^pu[l1i|!]{2}$", "pull", re.sub(r"^pu[s5$]h$", "push", token))
            if token in WORDS:
                best[WORDS[token]] = max(best.get(WORDS[token], 0.0), score)
    if len(best) != 1:
        return None, 0.0
    ((side, score),) = best.items()
    return side, score


def quarters(image, overlap: float = 0.2):
    """The four corners of an image (H x W x 3), each a little over half of it each way."""
    h, w = image.shape[:2]
    th, tw = int(h * (0.5 + overlap / 2)), int(w * (0.5 + overlap / 2))
    return [image[y : y + th, x : x + tw] for y in (0, h - th) for x in (0, w - tw)]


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

    def words(self, image) -> list[tuple[str, float]]:
        result, _ = self.engine(image)
        return [(text, float(score)) for _, text, score in result or []]

    def read(self, jpeg: bytes, box=None, turn=None) -> tuple[str | None, float]:
        """push or pull from the frame; box (x1, y1, x2, y2 in pixels): only around the door.
        turn: read it turned as well (default: self.turn)."""
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(jpeg)) as im:
            im = im.convert("RGB")
            if box is not None:
                x1, y1, x2, y2 = box
                gx, gy = (x2 - x1) * GROW, (y2 - y1) * GROW
                im = im.crop(
                    (
                        max(0, x1 - gx),
                        max(0, y1 - gy),
                        min(im.width, x2 + gx),
                        min(im.height, y2 + gy),
                    )
                )
            image = np.asarray(im)
        return self.read_array(image, turn)

    def read_array(self, image, turn=None) -> tuple[str | None, float]:
        """push or pull from an image (H x W x 3 array): upright, then turned a quarter."""
        import numpy as np

        side, score = way(self.words(image))
        if side is None and self.tiles:
            side, score = way([w for q in quarters(image) for w in self.words(q)])
        if side is None and (self.turn if turn is None else turn):
            # a sign printed along a narrow door frame reads top to bottom: on our route's glass
            # doors the PULL signs are vertical, read upright in 3 of 14 frames and turned in 11
            for k in (3, 1):  # a quarter turn clockwise, then anticlockwise
                side, score = way(self.words(np.ascontiguousarray(np.rot90(image, k))))
                if side is not None:
                    break
        return side, score
