"""Which way a door opens, guessed from its hardware, when it has no readable PUSH or PULL sign.

A push plate or a push bar on the near side means push; a pull handle (D-handle, bar handle)
usually means pull; a lever or a knob says nothing about the direction. This is a heuristic for
doors with closers, not a rule: a pull handle also sits on doors that push from the other side,
and a plate can be on a door that opens either way. So a pull is only ever said as "probably".
It is used only when no sign has been read: a read sign always wins (demo/doorsign.py).

The decision is a pure function on boxes; the model that finds them is trained by
tools/door_hardware_data.py and the lab script door_hardware_train.sh.
"""

from __future__ import annotations

DOOR = "door"
PUSH_PLATE = "push_plate"
PULL_HANDLE = "pull_handle"
MIN_CONFIDENCE = 0.4  # a part below this is not used
GROW = 0.1  # the door's box is grown by this share each way: hardware sits on its edge

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def _inside(box: Box, door: Box) -> bool:
    """True when the box's centre is in the door's box, grown by GROW each way."""
    gx, gy = (door[2] - door[0]) * GROW, (door[3] - door[1]) * GROW
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return door[0] - gx <= cx <= door[2] + gx and door[1] - gy <= cy <= door[3] + gy


def way(doors: list[Box], parts: list[tuple[str, float, Box]]) -> str | None:
    """ "push" or "pull" from the hardware near the largest door that has any, else None.

    doors: boxes of doors in view. parts: (label, confidence, box) of what the hardware model
    found. A push plate beats a pull handle on the same door; knobs and levers give None."""
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    for door in sorted(doors, key=area, reverse=True):
        near = {
            label for label, conf, box in parts if conf >= MIN_CONFIDENCE and _inside(box, door)
        }
        if PUSH_PLATE in near:
            return "push"
        if PULL_HANDLE in near:
            return "pull"
        if near:
            # this door has hardware, a knob or a lever: it says nothing, and a smaller door
            # elsewhere in the picture is not the one ahead (#493)
            return None
    return None
