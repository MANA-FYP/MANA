"""A glass door, a glass wall, or glass we cannot tell: said after "Stop. Glass ahead".

Glass in the path always stops the user (demo/server.py glass_ahead); this only decides what is
said next. It looks for a door-sized vertical panel in the glass mask and adds up cues we already
have each frame: a detector door box on the glass, a PUSH or PULL sign read, vertical frame lines
a door's width apart, and a person moving across the glass. A door needs one of the first two
(the strong cues) plus enough others; a wall needs a wide or frame-spanning panel and none of
the cues. Anything else is unknown, and nothing extra is said. Thresholds are first guesses from
door sizes, not tuned on data (docs/results.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DOOR_WIDTH_M = (0.7, 1.3)  # one leaf, with its frame
FRAME_GAP_M = (0.7, 1.2)  # between a door's two frame lines
WALL_WIDTH_M = 2.6  # wider than a pair of doors
EDGE_TOL_M = 0.15  # how far a frame line may be from the panel's side
DOOR_ON_GLASS = 0.5  # share of a door box that lies on the glass panel
DOOR_CONFIDENCE = 0.3
MIN_HEIGHT = 0.25  # a wall is at least this share of the picture tall (not a small pane)
NEEDED = 3  # score for a door: a strong cue (2 points) and one more
EDGE_STEP = 30  # grey-level step that counts as an edge
EDGE_SHARE = 0.6  # share of the panel's rows a frame line must run through


@dataclass(frozen=True)
class Verdict:
    kind: str | None  # "door", "wall" or None (unknown)
    side: str | None = None  # "push" or "pull" when a sign was read for a door
    why: str = ""


def panel(mask: np.ndarray):
    """The glass panel in the middle third: (x1, y1, x2, y2) in mask pixels, or None. Its rows are
    where the middle third has glass; its columns the run of columns that are mostly glass there,
    around the glassiest one."""
    w = mask.shape[1]
    mid = mask[:, w // 3 : 2 * w // 3] > 0.5
    rows = np.nonzero(mid.any(axis=1))[0]
    if rows.size == 0:
        return None
    r1, r2 = int(np.percentile(rows, 5)), int(np.percentile(rows, 95))
    share = (mask[r1 : r2 + 1] > 0.5).mean(axis=0)
    c = w // 3 + int(np.argmax(share[w // 3 : 2 * w // 3]))
    if share[c] < 0.5:
        return None
    x1, x2 = c, c
    while x1 > 0 and share[x1 - 1] >= 0.5:
        x1 -= 1
    while x2 < w - 1 and share[x2 + 1] >= 0.5:
        x2 += 1
    return x1, r1, x2 + 1, r2 + 1


def vertical_edges(gray: np.ndarray, y1: int, y2: int) -> list[int]:
    """Columns of long vertical edges (a door's frame lines) in rows y1..y2 of a grey picture."""
    step = np.abs(np.diff(gray[y1:y2].astype(np.int16), axis=1)) > EDGE_STEP
    share = step.mean(axis=0) if step.size else np.zeros(1)
    found: list[int] = []
    for x in np.nonzero(share >= EDGE_SHARE)[0]:
        if found and x - found[-1] <= 3:  # a thick line is one line
            continue
        found.append(int(x))
    return found


def moving_people(prev: list[tuple], now: list[tuple], frame_w: int) -> list[tuple]:
    """People boxes (x1, y1, x2, y2) of this frame with whether each moved sideways since the last
    frame: the nearest earlier box's centre shifted by 1% to 15% of the picture's width."""
    out = []
    for b in now:
        cx = (b[0] + b[2]) / 2
        if not prev:
            out.append((*b[:4], False))
            continue
        shift = min(abs(cx - (p[0] + p[2]) / 2) for p in prev)
        out.append((*b[:4], 0.01 * frame_w <= shift <= 0.15 * frame_w))
    return out


def _gap_ok(edges: list[float], x1: float, x2: float, px_per_m: float | None) -> bool:
    """Two frame lines at a door's width apart, at the panel's two sides."""
    if px_per_m is None:
        return False
    tol = EDGE_TOL_M * px_per_m
    for a in edges:
        for b in edges:
            gap = (b - a) / px_per_m
            if (
                FRAME_GAP_M[0] <= gap <= FRAME_GAP_M[1]
                and abs(a - x1) <= tol
                and abs(b - x2) <= tol
            ):
                return True
    return False


def classify(
    mask: np.ndarray,
    frame_w: int,
    frame_h: int,
    distance_m: float | None,
    focal_px: float,
    doors: list[tuple] = (),
    sign: str | None = None,
    edges: list[float] = (),
    people: list[tuple] = (),
) -> Verdict:
    """Glass door, glass wall or unknown for the glass in the path.

    mask: the segmenter's glass probabilities (any size, stretched over the frame). distance_m:
    where the glass meets the floor (None when unknown: no widths are used). focal_px: the
    camera's focal length in frame pixels. doors: detector door boxes (x1, y1, x2, y2, conf) in
    frame pixels. sign: "push" or "pull" if one was read lately. edges: x of vertical lines in
    frame pixels. people: (x1, y1, x2, y2, moving) in frame pixels."""
    p = panel(mask)
    if p is None:
        return Verdict(None)
    sx, sy = frame_w / mask.shape[1], frame_h / mask.shape[0]
    x1, y1, x2, y2 = p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy
    px_per_m = None if not distance_m else focal_px / distance_m
    width_m = None if px_per_m is None else (x2 - x1) / px_per_m
    strong, score, why = False, 0, []
    for d in doors:
        iw, ih = min(x2, d[2]) - max(x1, d[0]), min(y2, d[3]) - max(y1, d[1])
        area = (d[2] - d[0]) * (d[3] - d[1])
        if d[4] >= DOOR_CONFIDENCE and area > 0 and iw > 0 and ih > 0:
            if iw * ih / area >= DOOR_ON_GLASS:
                strong, score = True, score + 2
                why.append("door box")
                break
    if sign in ("push", "pull"):
        strong, score = True, score + 2
        why.append(f"sign {sign}")
    if width_m is not None and DOOR_WIDTH_M[0] <= width_m <= DOOR_WIDTH_M[1]:
        score += 1
        why.append("door width")
    if _gap_ok(list(edges), x1, x2, px_per_m):
        score += 1
        why.append("frame lines")
    if any(q[4] and min(x2, q[2]) - max(x1, q[0]) >= 0.5 * (q[2] - q[0]) for q in people):
        score += 1
        why.append("person crossing")
    wide = width_m is not None and width_m >= WALL_WIDTH_M
    if strong and score >= NEEDED and not wide:
        return Verdict("door", sign if sign in ("push", "pull") else None, ", ".join(why))
    spans = x1 <= 0.03 * frame_w and x2 >= 0.97 * frame_w
    tall = (y2 - y1) >= MIN_HEIGHT * frame_h
    if score == 0 and tall and (wide or spans):
        return Verdict("wall", None, "wide panel" if wide else "spans the picture")
    return Verdict(None, None, ", ".join(why))
