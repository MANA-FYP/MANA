"""A sound zone of the city world, through the demo's listener to the core's sound rule (#378). The
model is a stand-in here: it hears a siren in any window that is not silent."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_sim"))

from mana_sim.sound_zones import SOUND_ZONES, load  # noqa: E402

from demo.sounds import CLASSES, Listener  # noqa: E402
from mana_core import decision as d  # noqa: E402

CLIPS = ROOT / "src" / "mana_sim" / "sounds"


def score(window: np.ndarray) -> np.ndarray:
    out = np.zeros(527)
    out[CLASSES["siren"][0]] = 0.9 if np.abs(window).max() > 0.05 else 0.0
    return out


def test_a_siren_is_heard_in_its_zone_and_until_it_leaves_the_window():
    zones, listener = load(CLIPS), Listener(score)
    x0, x1, y0, y1 = SOUND_ZONES["siren"]
    heard = {}
    for step in range(60):  # 0.5 s steps: outside to 5 s, inside to 15 s, outside again
        t = step / 2
        zones.moved((x0 + x1) / 2, (y0 + y1) / 2 if 5 <= t < 15 else y0 - 2)
        if got := zones.hear(listener, t):
            heard[t] = got
    assert min(heard) == 5.0 or min(heard) == 5.5
    assert all(set(h) == {"siren"} for h in heard.values())
    assert 23 <= max(heard) <= 25  # the last 10 s are listened to
    assert max(b - a for a, b in zip(sorted(heard), sorted(heard)[1:], strict=False)) <= 1.0


def test_the_core_slows_for_what_is_heard():
    core = d.DecisionCore()
    core.on_sound(d.SoundReport(1.0, 0.9, d.SoundKind.SIREN, 0.58))
    core.tick(1.0)
    assert core._sound_reason() == "A siren nearby, slowing down"


def test_a_reset_clock_starts_the_sound_again():
    zones, listener = load(CLIPS), Listener(score)
    zones.moved(-2.0, 12.0)
    zones.hear(listener, 100.0)
    assert zones.hear(listener, 101.0) == {"siren": 0.9}
    assert zones.hear(listener, 3.0) == {} and listener.sound.size == 0
