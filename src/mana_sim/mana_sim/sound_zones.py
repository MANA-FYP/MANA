"""Places in the city world where a siren or a horn is heard (#378). Gazebo has no sound, so the
clip of a zone is what the chair's microphone would hear while the chair is in it: the samples go
to the sound model (demo.sounds, #47), run by tools/sim_sounds.py. Pure Python, no ROS.

A clip plays again and again while the chair is in its zone, from its start each time the chair
comes in; outside every zone there is silence. Zones are entered and left as the fault zones are
(mana_sim.zones). The clips and their licence are in NOTICE.
"""

import wave
from pathlib import Path

import numpy as np

from mana_sim.zones import ZoneWatch

# the city world (mana_sim.city): zone (x0, x1, y0, y1), named as its clip
SOUND_ZONES = {
    "siren": (-12.0, -0.2, 9.0, 17.0),  # the plaza, north of the plaza start
    "horn": (-8.0, 4.0, -15.0, -7.0),  # the road at the crossing (start before_kerb_ramp)
}
CLIPS = {"siren": "siren.wav", "horn": "horn.wav"}


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """A 16-bit WAV file as mono samples between -1 and 1, and its sample rate."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: not a 16-bit WAV file")
        channels, rate = w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, channels)
    return samples.mean(axis=1) / 32768.0, rate


class SoundZones:
    """What is heard where the chair is: moved() with its position, sound() for what comes next."""

    def __init__(self, clips: dict[str, np.ndarray], rate: int, zones=SOUND_ZONES):
        self.clips = clips
        self.rate = rate
        self.watch = ZoneWatch(zones, faults={n: (("sound", n, 1.0),) for n in zones})
        self.at: dict[str, int] = {}  # zone the chair is in -> the next sample of its clip
        self.fed_to: float | None = None  # the simulation time the sound has reached

    def moved(self, x: float, y: float) -> list[tuple[str, bool]]:
        """The zones just entered (True) or left (False)."""
        changes = []
        for _, _, inside, _, zone in self.watch.update(x, y):
            if inside:
                self.at[zone] = 0
            else:
                self.at.pop(zone, None)
            changes.append((zone, inside))
        return changes

    def sound(self, seconds: float) -> np.ndarray:
        """The next `seconds` of what is heard here."""
        n = int(round(seconds * self.rate))
        out = np.zeros(n, dtype=np.float32)
        for zone, start in self.at.items():
            clip = self.clips[zone]
            out += clip[(start + np.arange(n)) % clip.size]
            self.at[zone] = (start + n) % clip.size
        return np.clip(out, -1.0, 1.0)

    def hear(self, listener, now: float) -> dict[str, float]:
        """Give `listener` (a demo.sounds.Listener) the sound up to the simulation time `now` and,
        when it is time to score it, return what it hears. A clock that goes back (the simulation
        was reset) starts the sound again."""
        if self.fed_to is None or now < self.fed_to:
            self.fed_to = now
            listener.clear()
            return {}
        seconds = min(now - self.fed_to, 10.0)  # more than the listener keeps is not needed
        self.fed_to = now
        listener.feed(self.sound(seconds), self.rate)
        return listener.hear(now) if listener.due(now) else {}


def load(folder: Path) -> SoundZones:
    """The city's sound zones with the clips of `folder`."""
    read = {name: read_wav(Path(folder) / file) for name, file in CLIPS.items()}
    rates = {rate for _, rate in read.values()}
    if len(rates) != 1:
        raise ValueError(f"the clips of {folder} have different sample rates: {sorted(rates)}")
    return SoundZones({name: samples for name, (samples, _) in read.items()}, rates.pop())
