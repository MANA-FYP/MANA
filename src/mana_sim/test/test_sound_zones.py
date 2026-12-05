"""Sirens and horns in places of the city world (#378)."""

import math
from pathlib import Path

import numpy as np
import pytest
from mana_sim.city import build
from mana_sim.sound_zones import CLIPS, SOUND_ZONES, SoundZones, load, read_wav

SIM = Path(__file__).resolve().parents[1]
CITY = build()


def test_the_clips_are_there_and_are_not_silent():
    zones = load(SIM / "sounds")
    assert zones.rate == 44100 and set(zones.clips) == set(SOUND_ZONES) == set(CLIPS)
    for name, clip in zones.clips.items():
        assert 0.5 < clip.size / zones.rate < 10 and np.abs(clip).max() > 0.1, name
        assert (SIM / "sounds" / CLIPS[name]).stat().st_size < 500_000, name


def test_a_clip_plays_again_and_again_in_its_zone_and_not_outside():
    clip = np.arange(1, 6, dtype=np.float32) / 10  # 5 samples at 10 Hz
    zones = SoundZones({"siren": clip}, 10, {"siren": (0.0, 1.0, 0.0, 1.0)})
    assert not zones.sound(0.5).any()
    assert zones.moved(0.5, 0.5) == [("siren", True)]
    assert zones.sound(0.7) == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.1, 0.2])
    assert zones.sound(0.4) == pytest.approx([0.3, 0.4, 0.5, 0.1])  # it goes on
    assert zones.moved(1.2, 0.5) == []  # just outside: still in it (a doorway does not flicker)
    assert zones.moved(1.5, 0.5) == [("siren", False)] and not zones.sound(1.0).any()
    zones.moved(0.5, 0.5)
    assert zones.sound(0.2) == pytest.approx([0.1, 0.2])  # from the start again


def test_the_zones_are_where_a_chair_can_stand():
    # the siren zone is ahead of the plaza start, the horn zone holds the start on the road
    x, y, yaw, _ = CITY.starts["plaza"]
    x0, x1, y0, y1 = SOUND_ZONES["siren"]
    assert x0 < x < x1 and y < y0 and yaw == pytest.approx(math.pi / 2, abs=1e-3)
    x, y = CITY.starts["before_kerb_ramp"][:2]
    x0, x1, y0, y1 = SOUND_ZONES["horn"]
    assert x0 < x < x1 and y0 < y < y1
    for x0, x1, y0, y1 in SOUND_ZONES.values():
        assert x0 < x1 and y0 < y1


def test_a_file_that_is_not_16_bit_is_refused(tmp_path):
    import wave

    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(bytes(10))
    with pytest.raises(ValueError, match="16-bit"):
        read_wav(tmp_path / "a.wav")
