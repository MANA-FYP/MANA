"""Tests for the simulation as a phone (demo/ros_source.py, #379): ROS messages as the phone's
messages, the client against the real server, and the server's default source unchanged. No ROS is
needed: the messages are stand-ins with the same fields. No microphone is read: a WAV file, or a
program writing generated audio, stands in for it."""

import asyncio
import io
import math
import sys
import wave
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("aiohttp")

import numpy as np  # noqa: E402
from aiohttp import WSServerHandshakeError  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer, unused_port  # noqa: E402
from PIL import Image  # noqa: E402

from demo import depth as dz  # noqa: E402
from demo import ros_source as rs  # noqa: E402
from demo import server, sounds  # noqa: E402
from demo.middleware import LevelReference, Middleware  # noqa: E402

SIREN = Path(__file__).resolve().parents[1] / "src" / "mana_sim" / "sounds" / "siren.wav"
G = 9.81


def stamp(t):
    return NS(sec=int(t), nanosec=int((t % 1) * 1e9))


def imu(t=1.0, accel=(0.0, 0.0, G), turn=(0.0, 0.0, 0.0), yaw=0.0):
    xyz = lambda v: NS(x=v[0], y=v[1], z=v[2])  # noqa: E731
    return NS(
        header=NS(stamp=stamp(t)),
        linear_acceleration=xyz(accel),
        angular_velocity=xyz(turn),
        orientation=NS(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2)),
    )


def fix(t=1.0, status=0, cov_type=0, var=0.0):
    return NS(
        header=NS(stamp=stamp(t)),
        status=NS(status=status),
        latitude=33.6844,
        longitude=73.0479,
        altitude=540.0,
        position_covariance=[var, 0, 0, 0, var, 0, 0, 0, var],
        position_covariance_type=cov_type,
    )


def camera(t=1.0, encoding="rgb8", w=640, h=480, pad=4):
    """A picture red on the left half, noise on the right, with padding at the end of each row."""
    pixels = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    red = (255, 0, 0) if encoding != "bgr8" else (0, 0, 255)
    pixels[:, : w // 2] = red
    rows = np.zeros((h, w * 3 + pad), np.uint8)
    rows[:, : w * 3] = pixels.reshape(h, -1)
    return NS(
        header=NS(stamp=stamp(t)),
        encoding=encoding,
        width=w,
        height=h,
        step=w * 3 + pad,
        data=rows.tobytes(),
    )


def write_wav(path, samples, rate):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return str(path)


# ---- one message at a time


def test_the_imu_at_rest_reads_as_a_phone_looking_as_far_down_as_the_chairs_camera():
    m = rs.motion_message(imu(t=2.5, turn=(0.0, 0.0, math.radians(30))))
    assert dz.camera_pitch(m["ax"], m["ay"], m["az"]) == pytest.approx(rs.CAMERA_PITCH_RAD)
    assert math.hypot(m["ax"], m["ay"], m["az"]) == pytest.approx(G)
    assert (m["rot"], m["t"]) == (pytest.approx(30.0), pytest.approx(2.5))
    # a proper rotation: no axis mirrored
    axes = np.array([rs.phone_axes(*e) for e in np.eye(3)])
    assert np.linalg.det(axes) == pytest.approx(1.0)


def test_the_chair_nose_up_is_the_phones_camera_looking_less_far_down():
    up = 0.2
    level, ramp = (
        rs.motion_message(imu()),
        rs.motion_message(imu(accel=(G * math.sin(up), 0.0, G * math.cos(up)))),
    )
    assert dz.camera_pitch(ramp["ax"], ramp["ay"], ramp["az"]) == pytest.approx(
        rs.CAMERA_PITCH_RAD - up
    )
    ref = LevelReference(samples=1)
    ref.add((level["ax"], level["ay"], level["az"]))
    pitch, roll = ref.tilt((ramp["ax"], ramp["ay"], ramp["az"]))
    assert (pitch, roll) == (pytest.approx(-up), pytest.approx(0.0))  # positive is nose down


@pytest.mark.parametrize(("yaw", "compass"), [(0.0, 90.0), (math.pi / 2, 0.0), (math.pi, 270.0)])
def test_the_heading_is_degrees_clockwise_from_north(yaw, compass):
    m = rs.orientation_message(imu(yaw=yaw))
    got = (m["compass"] - compass + 180.0) % 360.0 - 180.0
    assert got == pytest.approx(0.0, abs=1e-6)
    mw = Middleware()
    mw.on_orientation(m["alpha"], m["beta"], m["gamma"], m["compass"])
    assert mw.nav.track.heading is not None


def test_gps_as_the_phone_sends_it():
    m = rs.gps_message(fix())
    assert m["accuracy"] == rs.GPS_ERROR_M and (m["lat"], m["lon"]) == (33.6844, 73.0479)
    assert m["speed"] is None and m["heading"] is None and m["altitude_accuracy"] is None
    assert rs.gps_message(fix(cov_type=2, var=16.0))["accuracy"] == pytest.approx(4.0)
    assert rs.gps_message(fix(status=-1)) == {"type": "gps", "accuracy": None}


@pytest.mark.parametrize("encoding", ["rgb8", "bgr8"])
def test_a_camera_image_is_the_phones_jpeg_frame(encoding):
    data = rs.frame_message(camera(encoding=encoding))
    assert data[0] == 1
    picture = Image.open(io.BytesIO(data[1:]))
    assert picture.format == "JPEG" and picture.size == (480, 360)
    r, g, b = picture.convert("RGB").getpixel((100, 180))
    assert r > 230 and g < 30 and b < 30


def test_a_picture_in_another_encoding_is_said_not_sent():
    with pytest.raises(ValueError, match="mono8"):
        rs.frame_message(camera(encoding="mono8"))


# ---- what is due


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


def kinds(messages):
    return ["frame" if isinstance(m, bytes) else m["type"] for m in messages]


def test_each_message_goes_once_and_no_more_often_than_a_phone_sends_it():
    clock = Clock()
    phone = rs.SimPhone(clock)
    assert phone.due(clock.t) == []  # nothing from the simulation yet: not even the link
    phone.on("imu", imu())
    phone.on("gps", fix())
    phone.on("camera", camera())
    assert kinds(phone.due(clock.t)) == ["motion", "orientation", "gps", "radio", "frame"]
    assert phone.due(clock.t + 0.01) == []  # nothing new
    clock.t += 0.05
    phone.on("imu", imu(1.05))
    phone.on("gps", fix(1.05))
    phone.on("camera", camera(1.05))
    assert kinds(phone.due(clock.t)) == ["motion"]  # the others are not due yet
    clock.t += 1.0
    phone.on("imu", imu(2.05))
    assert kinds(phone.due(clock.t)) == ["motion", "orientation", "gps", "radio", "frame"]
    assert phone.due(clock.t + rs.SILENT_S + 0.1) == []  # the simulation stopped


def test_the_link_follows_the_simulations_wifi_heartbeats_by_its_own_clock():
    clock = Clock()
    phone = rs.SimPhone(clock)
    phone.on("imu", imu(10.0))
    assert phone.due(clock.t) == [
        rs.motion_message(imu(10.0)),
        rs.orientation_message(imu(10.0)),
        {"type": "radio", "wifi": None, "bluetooth": None},
    ]
    phone.on("wifi", NS(stamp=stamp(10.0)))
    phone.on("bluetooth", NS(stamp=stamp(10.0)))
    # a slow simulation: 3 s of real time are 1 s of its own, and the link is still there
    clock.t += 2.9
    phone.on("imu", imu(11.0))
    out = phone.due(clock.t)
    assert {"type": "radio", "wifi": True, "bluetooth": True} in out and "ping" in kinds(out)
    # a heartbeat stamped late by a loaded sender still counts from when it came
    phone.on("imu", imu(12.0))
    phone.on("wifi", NS(stamp=stamp(10.5)))
    clock.t += 1.0
    phone.on("imu", imu(13.5))
    assert phone.alive("wifi") is True
    # the Wi-Fi fades: the simulation goes on, with only the Bluetooth heartbeats
    clock.t += 1.0
    phone.on("bluetooth", NS(stamp=stamp(15.0)))
    out = phone.due(clock.t)
    assert {"type": "radio", "wifi": False, "bluetooth": True} in out and "ping" not in kinds(out)


# ---- against the real server


async def watch(dash, predicate, tries=200):
    for _ in range(tries):
        msg = await asyncio.wait_for(dash.receive_json(), 3)
        if msg.get("type") == "snapshot" and predicate(msg):
            return msg
    raise AssertionError(f"the dashboard never saw the expected snapshot: {msg}")


def state(snap, sid):
    return next(s for s in snap["sensors"] if s["id"] == sid)["state"]


async def running(phone, mic, test, key=None, then=None, **models):
    """The real server with the simulation's phone attached, its ROS side replaced by `feed`."""
    port, stopped = unused_port(), []

    def feed(phone):
        async def forever():
            t = 1.0
            while True:
                phone.on("imu", imu(t))
                phone.on("gps", fix(t))
                phone.on("camera", camera(t))
                phone.on("wifi", NS(stamp=stamp(t)))
                phone.on("bluetooth", NS(stamp=stamp(t)))
                t += 0.05
                await asyncio.sleep(0.05)

        task = asyncio.get_running_loop().create_task(forever())
        return lambda: (task.cancel(), stopped.append(True))

    app = server.build_app(key=key, frame_ms=100, **models)
    rs.attach(app, f"ws://127.0.0.1:{port}/ws/phone", key, mic, phone, feed)
    client = TestClient(TestServer(app, port=port))
    await client.start_server()
    try:
        dash = await client.ws_connect("/ws/dashboard" + ("" if key is None else f"?k={key}"))
        await test(app, dash)
        if then is not None:
            await then(app, client)
    finally:
        await asyncio.wait_for(client.close(), 10)  # its socket does not hold the shutdown
    assert stopped == [True]


def test_only_the_simulations_phone_is_let_in(monkeypatch):
    # the token is in no address: aiohttp prints a refused socket's address (url=...) in its error
    monkeypatch.setattr(rs.secrets, "token_urlsafe", lambda n: "this-runs-token")

    async def online(app, dash):
        await watch(dash, lambda s: s["phone_online"])  # the simulation's own phone

    async def others(app, client):
        for sim in ("", "&sim=guessed", "&sim=this-runs-token"):
            address = f"/ws/phone?k=a-test-key{sim}"
            with pytest.raises(WSServerHandshakeError) as refused:
                await client.ws_connect(address)
            assert refused.value.status == 403
        assert len(app["phones"]) == 1
        await (await client.ws_connect("/ws/dashboard?k=a-test-key")).close()  # as before

    asyncio.run(running(rs.SimPhone(), "off", online, key="a-test-key", then=others))


class Ears:
    """A sound model and a speech recogniser that only keep what reaches them."""

    last_phrase = ""

    def __init__(self):
        self.pcm = b""

    def score(self, wave10s):
        out = np.zeros(527)
        out[396] = 0.9 if np.abs(wave10s).max() > 0.05 else 0.0  # AudioSet's "Siren"
        return out

    def feed(self, pcm):
        self.pcm += pcm
        return [("stop", 0.95)] if len(self.pcm) > 8000 else []


def test_the_server_sees_the_simulation_as_it_sees_a_phone(monkeypatch):
    monkeypatch.setattr(rs, "recorder_command", lambda rate: pytest.fail("the microphone"))

    async def test(app, dash):
        snap = await watch(
            dash,
            lambda s: (
                all(state(s, x) == "active" for x in ("camera", "motion", "gps", "wifi"))
                and s["phone_online"]
                and "phone_rtt_ms" in app["mw"].latency
            ),
        )
        assert state(snap, "microphone") != "active"  # the server listens to nothing
        assert app["frame"]["jpeg"].startswith(b"\xff\xd8")
        assert app["mw"].accuracy_m == rs.GPS_ERROR_M

    # nothing listens, so the laptop's microphone is never opened, and the key goes as a cookie
    asyncio.run(running(rs.SimPhone(), "laptop", test, key="a-test-key"))


def test_a_wav_file_as_the_microphone_reaches_the_sound_model_and_the_recogniser():
    ears = Ears()
    listener = sounds.Listener(ears.score, every_s=0.2)

    async def test(app, dash):
        await watch(
            dash,
            lambda s: (
                state(s, "microphone") == "active"
                and "siren" in app["mw"].sounds
                and app["mw"].core.stopped_by_user
            ),
        )
        assert app["live"]["audio_rate"] == 32000  # as the phone page when sirens are heard
        assert len(ears.pcm) > 8000

    asyncio.run(running(rs.SimPhone(), str(SIREN), test, listener=listener, recognizer=ears))


def test_the_laptops_microphone_is_read_from_the_recorder(monkeypatch):
    """The recorder is replaced by a program writing 2 s of a generated tone, then ending."""
    program = (
        "import array, math, sys, time\n"
        "for n in range(16):\n"
        "    a = array.array('f', (0.5 * math.sin(i / 3) for i in range(4096)))\n"
        "    sys.stdout.buffer.write(a.tobytes()); sys.stdout.flush(); time.sleep(0.1)\n"
    )
    asked = []
    monkeypatch.setattr(
        rs, "recorder_command", lambda rate: asked.append(rate) or [sys.executable, "-c", program]
    )
    ears = Ears()

    async def test(app, dash):
        await watch(dash, lambda s: state(s, "microphone") == "active")
        # the recorder ended: the page says why, as the phone page does for its microphone
        await watch(dash, lambda s: app["mw"].sensors["microphone"].why_not == "No microphone")
        assert len(ears.pcm) > 8000

    asyncio.run(running(rs.SimPhone(), "laptop", test, recognizer=ears))
    assert asked == [16000]  # as the phone page with a speech model and no sounds


def test_the_recorder_is_parec_then_arecord_then_none(monkeypatch):
    have = set()
    monkeypatch.setattr(rs.shutil, "which", lambda name: name if name in have else None)
    assert rs.recorder_command(16000) is None
    have.add("arecord")
    command = rs.recorder_command(16000)
    assert command[0] == "arecord" and "16000" in command
    have.add("parec")
    command = rs.recorder_command(32000)
    assert command[0] == "parec" and "--rate=32000" in command


def test_with_no_recorder_installed_the_rest_of_the_phone_goes_on(monkeypatch):
    """Neither parec nor arecord: the server is told the microphone is off and runs on."""
    monkeypatch.setattr(rs, "recorder_command", lambda rate: None)
    ears = Ears()

    async def test(app, dash):
        await watch(
            dash,
            lambda s: (
                state(s, "camera") == "active"
                and app["mw"].sensors["microphone"].why_not == "No microphone"
            ),
        )
        assert ears.pcm == b""  # nothing reached the recogniser

    asyncio.run(running(rs.SimPhone(), "laptop", test, recognizer=ears))


def test_a_recorder_that_cannot_open_leaves_the_server_running(monkeypatch):
    """parec with PulseAudio gone, or the source unplugged: it ends at once with no audio."""
    monkeypatch.setattr(
        rs, "recorder_command", lambda rate: [sys.executable, "-c", "raise SystemExit(1)"]
    )
    ears = Ears()

    async def test(app, dash):
        await watch(
            dash,
            lambda s: (
                state(s, "camera") == "active"
                and app["mw"].sensors["microphone"].why_not == "No microphone"
            ),
        )
        assert ears.pcm == b""

    asyncio.run(running(rs.SimPhone(), "laptop", test, recognizer=ears))


def test_the_wav_stands_in_at_the_rate_asked_for_and_starts_again(tmp_path):
    ramp = write_wav(tmp_path / "ramp.wav", np.linspace(-0.5, 0.5, 3000), 16000)

    async def two():
        gen = rs.played(ramp, 16000)
        first, second = await gen.__anext__(), await gen.__anext__()
        await gen.aclose()
        return np.frombuffer(first + second, "<f4")

    got = asyncio.run(two())
    assert got.size == 2 * rs.CHUNK
    assert got[3000] == pytest.approx(got[0], abs=1e-4) and got[1] > got[0]


def test_the_shutdown_waits_for_a_sign_still_being_read():
    done = []

    async def test(app, dash):
        app["live"]["door_reading"] = True

        def read_out():
            app["live"]["door_reading"] = False
            done.append(True)

        asyncio.get_running_loop().call_later(0.5, read_out)

    asyncio.run(running(rs.SimPhone(), "off", test))
    assert done == [True]


# ---- the command line


def started(monkeypatch, tmp_path, *argv):
    """server.main with these arguments up to where it would serve: the app it built."""
    seen = {}
    monkeypatch.setattr(server.access, "load_or_make", lambda: "a-test-key")
    monkeypatch.setattr(server.wifi, "LaptopWifi", lambda: None)
    monkeypatch.setattr(server.web, "run_app", lambda app, **kw: seen.update(app=app, **kw))
    server.main(["--no-detector", "--tile-cache", str(tmp_path), *argv])
    return seen


def test_the_default_source_is_the_phone_and_nothing_of_the_simulation_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(rs, "attach", lambda *a, **k: pytest.fail("attached"))
    monkeypatch.setattr(rs, "check", lambda *a: pytest.fail("checked"))
    monkeypatch.setattr("demo.ros_core.attach", lambda *a: pytest.fail("joined core_node"))
    for argv in ((), ("--source", "phone")):
        seen = started(monkeypatch, tmp_path, *argv)
        app = seen["app"]
        assert app["mount"] == dz.Mount(1.2, 66.0) and app["frame_ms"] == 200
        assert (seen["host"], seen["port"]) == ("127.0.0.1", 8000)
        assert list(app.on_startup)[-1] is server.start_loop and len(app.on_shutdown) == 0


def test_the_simulation_source_takes_the_simulated_chairs_camera(monkeypatch, tmp_path):
    attached, joined = [], []
    monkeypatch.setattr(rs, "check", lambda mic: None)
    monkeypatch.setattr(rs, "attach", lambda app, url, key, mic: attached.append((url, key, mic)))
    monkeypatch.setattr("demo.ros_core.attach", joined.append)
    app = started(monkeypatch, tmp_path, "--source", "sim", "--port", "8579")["app"]
    assert joined == [app]  # core_node decides
    assert app["mount"] == dz.Mount(0.98, 68.75)
    assert attached == [("ws://127.0.0.1:8579/ws/phone", "a-test-key", "laptop")]
    given = ("--source", "sim", "--camera-height", "1.25", "--sim-mic", "off", "--https")
    monkeypatch.setattr("demo.certs.context", lambda: None)
    monkeypatch.setattr("demo.certs.addresses", lambda: [])
    app = started(monkeypatch, tmp_path, *given)["app"]
    assert app["mount"] == dz.Mount(1.25, 68.75)
    assert attached[-1] == ("wss://127.0.0.1:8000/ws/phone", "a-test-key", "off")


def test_a_wav_that_cannot_be_read_stops_the_start(tmp_path):
    pytest.importorskip("rclpy")
    bad = tmp_path / "x.wav"
    bad.write_bytes(b"not a wav")
    with pytest.raises(SystemExit, match="--sim-mic"):
        rs.check(str(bad))
    rs.check(str(SIREN))
    rs.check("off")
