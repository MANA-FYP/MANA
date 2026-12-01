"""Cables and litter on the floor, from a small detector of its own (tools/floor_hazards.py), for
the phone demo (--floor-weights) and the ROS detector node (floor_weights). Off unless given.

The depth cannot see a thin cable: the stereo, or the depth model, merges it into the floor. So
the camera names it, and its distance is where its box meets the floor. The demo's YOLOE keeps
its own classes and thresholds (demo/server.py ON_THE_FLOOR); this model runs beside it, with its
own names, so a "floor cable" here is never confused with YOLOE's "cable".

FLOOR_CLASSES: the model's class -> the label it is reported under, the least confidence that
counts, and what is said. The confidences are the lowest at which the model raised no false alarm
on the validation negatives (litter-free floor crops, clear SANPO walks and the other class's
photos); docs/results.md "Cables and litter on the floor" has the test scores, the recall they
cost, and why the flag stays off by default: on our own phone frames most of its alarms are wrong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from mana_perception.detection import Detection, Detector


@dataclass(frozen=True)
class FloorClass:
    label: str
    confidence: float
    say: str


FLOOR_CLASSES = {
    "cable": FloorClass("floor cable", 0.7, "Cable ahead"),
    "litter": FloorClass("litter", 0.55, "Something on the floor"),
}
AHEAD_RAD = math.radians(8.0)  # within this of straight ahead it is "ahead", not left or right


def side(bearing_rad: float) -> str:
    """left, right or ahead, from a bearing positive to the left."""
    if abs(bearing_rad) <= AHEAD_RAD:
        return "ahead"
    return "left" if bearing_rad > 0 else "right"


def sentence(say: str, where: str) -> str:
    """What is said: "Cable ahead, on your left." or "Cable ahead." straight ahead."""
    return f"{say}." if where == "ahead" else f"{say}, on your {where}."


def say_for(label: str) -> str | None:
    """The words for a reported label, or None for a label not from this model."""
    return next((c.say for c in FLOOR_CLASSES.values() if c.label == label), None)


class FloorHazards:
    """The floor model and its table; detect gives its detections over their confidence, under
    their reported labels."""

    def __init__(self, detector: Detector, classes: dict[str, FloorClass] = FLOOR_CLASSES):
        self.detector, self.classes = detector, classes
        self.labels = {c.label for c in classes.values()}

    @classmethod
    def load(cls, weights: str, imgsz: int = 640) -> FloorHazards | None:
        detector = Detector.load(weights, imgsz)
        return None if detector is None else cls(detector)

    def keep(self, found: list[Detection]) -> list[Detection]:
        out = []
        for d in found:
            c = self.classes.get(d.label)
            if c is not None and d.confidence >= c.confidence:
                out.append(Detection(c.label, d.confidence, d.x1, d.y1, d.x2, d.y2))
        return out

    def detect(self, jpeg: bytes) -> list[Detection]:
        least = min(c.confidence for c in self.classes.values())
        return self.keep(self.detector.detect(jpeg, least)[0])

    def detect_image(self, image) -> list[Detection]:
        least = min(c.confidence for c in self.classes.values())
        return self.keep(self.detector.detect_image(image, least))
