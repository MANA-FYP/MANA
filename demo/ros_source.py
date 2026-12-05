"""The simulation as a phone (#379): what Gazebo's sensors read, sent to the server as the phone's
own messages.

    ros2 launch mana_sim world.launch.py headless:=true     # the simulation, as always
    python -m demo.server --source sim                      # in a shell with ROS 2 sourced

It is a client of the server's /ws/phone, as the phone page and demo.replay are, so the server
handles what it sends exactly as what a phone sends, and every model runs as it does for a phone.
It reads MANA's ROS topic names and sends:

    camera/image          camera frames, JPEG 480 wide at quality 60, as the phone page's
    imu                   motion, as a phone held where the chair's camera is, and orientation
    gps/fix               gps
    link/*/heartbeat      ping and rtt while the Wi-Fi heartbeats arrive, and radio
    the laptop's mic      audio, only when the server listens (--kws, --vosk-model or --sounds);
                          --sim-mic a WAV file to play it instead, again and again, or off

A topic that goes quiet (a fault, or the simulation stopped) stops its messages, as a phone's
sensor that stops would. The laptop's microphone is read with parec (pulseaudio-utils) or arecord
(alsa-utils).
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import io
import json
import math
import secrets
import shutil
import sys
import threading
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src" / "mana_sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "mana_sim"))

import numpy as np  # noqa: E402
from mana_sim.frames import SENSORS, SETTLED_CHASSIS_M  # noqa: E402
from mana_sim.sound_zones import read_wav  # noqa: E402

from demo.recording import FRAME_TAG  # noqa: E402
from demo.sounds import resample  # noqa: E402

# the simulated chair's RGB camera (models/mana_chair/model.sdf): the server's --camera-height and
# --camera-fov with --source sim, when not given
CAMERA_PITCH_RAD = SENSORS["camera_link"][4]
CAMERA_DEFAULTS = {
    "camera_height": round(SETTLED_CHASSIS_M["wheels"] + SENSORS["camera_link"][2], 2),
    "camera_fov": round(math.degrees(1.2), 2),  # its horizontal_fov, the picture's long side
}
AUDIO_TAG = 2  # the binary tag of the microphone's audio, as in phone.js
CHUNK = 4096  # audio samples a message, as in phone.js
FRAME_WIDTH, JPEG_QUALITY = 480, 60  # as in phone.js
MOTION_S, HEADING_S, GPS_S, BEAT_S = 0.033, 0.1, 1.0, 1.0  # as often as the phone page sends
BEAT_LOST_S = 2.5  # simulation seconds: heartbeats come once a second, so one late one is let by
SILENT_S = 3.0  # nothing at all from the simulation for this long: it is not running
LAST_FRAME_S = 30.0  # how long the shutdown waits for the models still on a frame
GPS_ERROR_M = 1.5  # a fix with no covariance, as position_node's unknown_error_m in the launch
RADIOS = ("wifi", "bluetooth")


def seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


# ---- one ROS message as the phone's message


def phone_axes(x: float, y: float, z: float) -> tuple[float, float, float]:
    """A vector in the chair's frame (x forward, y left, z up) in the axes of a phone whose back
    camera is the chair's camera (x right, y up the screen, z out of the screen)."""
    c, s = math.cos(CAMERA_PITCH_RAD), math.sin(CAMERA_PITCH_RAD)
    return -y, s * x + c * z, -c * x + s * z


def motion_message(imu) -> dict:
    a, w = imu.linear_acceleration, imu.angular_velocity  # with gravity, as the phone's reading
    ax, ay, az = phone_axes(a.x, a.y, a.z)
    return {
        "type": "motion",
        "ax": ax,
        "ay": ay,
        "az": az,
        "rot": math.degrees(math.hypot(w.x, w.y, w.z)),
        "t": seconds(imu.header.stamp),
    }


def orientation_message(imu) -> dict:
    """Where the chair faces, as the compass heading an iPhone gives. The simulation's imu topic
    has its yaw from east, anticlockwise (REP 103)."""
    q = imu.orientation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    compass = (90.0 - math.degrees(yaw)) % 360.0
    return {"type": "orientation", "alpha": None, "beta": None, "gamma": None, "compass": compass}


def gps_message(fix) -> dict:
    """speed and heading are not in a NavSatFix: null, as when a phone does not know them."""
    if fix.status.status < 0:  # STATUS_NO_FIX
        return {"type": "gps", "accuracy": None}
    cov = fix.position_covariance
    known = fix.position_covariance_type != 0  # COVARIANCE_TYPE_UNKNOWN
    accuracy = math.sqrt(max(cov[0], cov[4])) if known else 0.0
    return {
        "type": "gps",
        "accuracy": accuracy or GPS_ERROR_M,
        "lat": fix.latitude,
        "lon": fix.longitude,
        "speed": None,
        "heading": None,
        "altitude": fix.altitude,
        "altitude_accuracy": (math.sqrt(cov[8]) if known and cov[8] > 0 else None),
    }


def frame_message(image) -> bytes:
    """A camera image as the phone's binary frame: the tag and a JPEG."""
    from PIL import Image

    if image.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"camera images in {image.encoding}, not rgb8 or bgr8")
    rows = np.frombuffer(bytes(image.data), np.uint8).reshape(image.height, image.step)
    pixels = rows[:, : image.width * 3].reshape(image.height, image.width, 3)
    if image.encoding == "bgr8":
        pixels = pixels[..., ::-1]
    size = (FRAME_WIDTH, round(FRAME_WIDTH * image.height / image.width))
    out = io.BytesIO()
    picture = Image.fromarray(np.ascontiguousarray(pixels)).resize(size)
    picture.save(out, "JPEG", quality=JPEG_QUALITY)
    return bytes([FRAME_TAG]) + out.getvalue()


class SimPhone:
    """The newest of each ROS message, and what is due to be sent. No ROS and no network here: the
    subscriptions call on() (from their own thread) and the client below calls due()."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.latest: dict = {}  # topic -> its newest message
        self.beats: dict[str, float] = {}  # radio -> sim_t when its last heartbeat came
        self.sim_t = 0.0
        self.heard_at = -math.inf  # when anything last came, on this clock
        self.sent: dict = {}  # message kind -> (the ROS message it was made from, when)
        self.frame_ms = 200  # the server says its own (config)
        self.bad_frame = False

    def on(self, topic: str, msg) -> None:
        if topic in RADIOS:  # a heartbeat is a bare Header
            # timed by when it comes, not by its own stamp: under load the node that sends the
            # heartbeats runs behind the sensors' clock. Its stamp keeps the clock going when
            # the sensors send nothing
            self.sim_t = self.beats[topic] = max(self.sim_t, seconds(msg.stamp))
        else:
            self.sim_t = seconds(msg.header.stamp)
            self.latest[topic] = msg
        self.heard_at = self.clock()

    def alive(self, radio: str) -> bool | None:
        """Whether the radio's heartbeats arrive, by the simulation's own clock, so a simulation
        slower than real time does not look like a lost link. None before the first one."""
        beat = self.beats.get(radio)
        return None if beat is None else abs(self.sim_t - beat) <= BEAT_LOST_S

    def _new(self, kind: str, topic: str, every_s: float, now: float):
        msg = self.latest.get(topic)
        made_from, at = self.sent.get(kind, (None, -math.inf))
        if msg is None or msg is made_from or now - at < every_s:
            return None
        self.sent[kind] = (msg, now)
        return msg

    def due(self, now: float) -> list:
        """The messages to send now: dicts as text, bytes as binary."""
        if now - self.heard_at > SILENT_S:
            return []
        out: list = []
        if (imu := self._new("motion", "imu", MOTION_S, now)) is not None:
            out.append(motion_message(imu))
        if (imu := self._new("orientation", "imu", HEADING_S, now)) is not None:
            out.append(orientation_message(imu))
        if (fix := self._new("gps", "gps", GPS_S, now)) is not None:
            out.append(gps_message(fix))
        if now - self.sent.get("beat", (None, -math.inf))[1] >= BEAT_S:
            self.sent["beat"] = (None, now)
            wifi = self.alive("wifi")
            out.append({"type": "radio", "wifi": wifi, "bluetooth": self.alive("bluetooth")})
            if wifi:  # the phone's link: no ping while the simulation's Wi-Fi is gone
                out.append({"type": "ping", "t": round(now * 1000)})
        if (image := self._new("camera", "camera", self.frame_ms / 1000.0, now)) is not None:
            try:
                out.append(frame_message(image))
            except ValueError as e:
                if not self.bad_frame:
                    self.bad_frame = True
                    print(f"sim source: {e}", flush=True)
        return out


def hello(audio_rate: int, mic: str) -> dict:
    caps = {s: {"available": True} for s in ("camera", "motion", "gps", *RADIOS)}
    off = mic == "off"
    caps["microphone"] = {"available": not off, "why": "Switched off" if off else ""}
    return {"type": "hello", "caps": caps, "audio_rate": audio_rate}


# ---- the microphone


def recorder_command(rate: int) -> list[str] | None:
    """The command that writes the laptop's microphone as raw float32 mono, or None."""
    for command in (
        ["parec", "--raw", "--format=float32le", "--channels=1", f"--rate={rate}",
         "--latency-msec=100"],
        ["arecord", "-q", "-t", "raw", "-f", "FLOAT_LE", "-c", "1", "-r", str(rate)],
    ):  # fmt: skip
        if shutil.which(command[0]):
            return command
    return None


async def recorded(command: list[str]):
    """CHUNK samples at a time from a recorder's output. OSError when it stops."""
    proc = await asyncio.create_subprocess_exec(
        *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
    )
    try:
        while True:
            try:
                yield await proc.stdout.readexactly(CHUNK * 4)
            except asyncio.IncompleteReadError:
                raise OSError(f"{command[0]} stopped") from None
    finally:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()


async def played(path: str, rate: int):
    """A WAV file in place of the microphone: CHUNK samples at a time, at their own pace, from the
    start again at its end."""
    samples, source_rate = read_wav(Path(path))
    samples = resample(samples, source_rate, rate)
    loop = asyncio.get_running_loop()
    at, due = 0, loop.time()
    while True:
        yield samples[(at + np.arange(CHUNK)) % samples.size].astype("<f4").tobytes()
        at = (at + CHUNK) % samples.size
        due += CHUNK / rate
        await asyncio.sleep(max(0.0, due - loop.time()))


async def microphone(ws, mic: str, rate: int) -> None:
    """Stream the microphone as the phone page does: the audio, and once a second that it is
    listening; or why it is not."""
    try:
        if mic == "laptop":
            command = recorder_command(rate)
            if command is None:
                raise OSError("no recorder: install pulseaudio-utils (parec) or alsa-utils")
            chunks = recorded(command)
        else:
            chunks = played(mic, rate)
        said = -math.inf
        async with contextlib.aclosing(chunks):
            async for chunk in chunks:
                if time.monotonic() - said >= 1.0:
                    said = time.monotonic()
                    await ws.send_json({"type": "mic", "state": "listening"})
                await ws.send_bytes(bytes([AUDIO_TAG]) + chunk)
    except ConnectionError:
        pass  # the server went: the client connects again
    except (OSError, ValueError, EOFError, wave.Error) as e:
        print(f"sim source: the microphone is off: {e}", flush=True)
        await ws.send_json({"type": "mic", "state": "audio-capture"})


# ---- the client


async def session(ws, phone: SimPhone, mic: str) -> None:
    """One connection to the server, until it closes."""
    await ws.send_json(hello(48000, mic))
    streaming: list[asyncio.Task] = []

    async def read() -> None:
        async for msg in ws:
            if not isinstance(msg.data, str):
                continue
            m = json.loads(msg.data)
            if m.get("type") == "config" and m.get("frame_ms", 0) > 0:
                phone.frame_ms = m["frame_ms"]
            elif m.get("type") == "pong":
                await ws.send_json({"type": "rtt", "ms": round(phone.clock() * 1000) - m["t"]})
            elif m.get("type") == "state" and not streaming and mic != "off":
                models = m.get("models") or {}
                if models.get("speech") or models.get("sounds"):  # as the phone page
                    rate = 32000 if models.get("sounds") else 16000
                    await ws.send_json(hello(rate, mic))
                    streaming.append(asyncio.create_task(microphone(ws, mic, rate)))

    reader = asyncio.create_task(read())
    try:
        while not reader.done() and not ws.closed:
            for m in phone.due(phone.clock()):
                await (ws.send_bytes(m) if isinstance(m, bytes) else ws.send_json(m))
            await asyncio.sleep(0.01)
        if reader.done():
            reader.result()
    finally:
        for task in (reader, *streaming):
            task.cancel()
        await asyncio.gather(reader, *streaming, return_exceptions=True)


async def run(
    url: str, key: str | None, phone: SimPhone, mic: str, retry_s: float = 1.5, token: str = ""
) -> None:
    """Stay connected to the server's phone socket, as the phone page does. The key goes in the
    cookie and the token in a header, so neither is part of an address that an error could print."""
    import aiohttp

    from demo import access

    headers = {} if key is None else {"Cookie": f"{access.COOKIE}={key}"}
    if token:
        headers[SIM_HEADER] = token
    while True:
        try:
            async with (
                aiohttp.ClientSession(headers=headers) as http,
                # ssl=False: with --https the server's certificate is its own, and this is itself
                http.ws_connect(url, ssl=False, max_msg_size=16 * 1024 * 1024) as ws,
            ):
                await session(ws, phone, mic)
        except Exception as e:  # said, then tried again: the server goes on
            print(f"sim source: {type(e).__name__}: {e}", flush=True)
        await asyncio.sleep(retry_s)


# ---- ROS 2


def listen(phone: SimPhone):
    """Subscribe to the simulation's sensors, in a thread of their own. Returns what stops it."""
    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image, Imu, NavSatFix
    from std_msgs.msg import Header

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl+C is the server's
    node = rclpy.create_node("demo_phone")
    for topic, kind, name, qos in (
        ("camera/image", Image, "camera", qos_profile_sensor_data),
        ("imu", Imu, "imu", qos_profile_sensor_data),
        ("gps/fix", NavSatFix, "gps", qos_profile_sensor_data),
        ("link/wifi/heartbeat", Header, "wifi", 10),  # reliable: a lost one is a lost link
        ("link/bluetooth/heartbeat", Header, "bluetooth", 10),
    ):
        node.create_subscription(kind, topic, lambda m, name=name: phone.on(name, m), qos)
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin() -> None:
        with contextlib.suppress(ExternalShutdownException):
            executor.spin()

    thread = threading.Thread(target=spin, name="ros", daemon=True)
    thread.start()

    def stop() -> None:
        executor.shutdown()
        thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()

    return stop


# ---- in the server


def check(mic: str) -> None:
    """Stop with the reason before the models load: ROS 2 not sourced, or a WAV file not read."""
    try:
        import rclpy  # noqa: F401
        import sensor_msgs.msg  # noqa: F401
    except ImportError:
        raise SystemExit("--source sim needs ROS 2: source /opt/ros/jazzy/setup.bash") from None
    if mic not in ("laptop", "off"):
        try:
            read_wav(Path(mic))
        except (OSError, ValueError, EOFError, wave.Error) as e:
            raise SystemExit(f"--sim-mic: laptop, off or a 16-bit WAV file: {e}") from None


SIM_HEADER = "X-MANA-Sim"  # the simulation's phone's token for this run (attach)


def only(token: str):
    """Refuse the phone socket to all but the simulation's own phone: what a second phone sent
    (its camera, its words, its GO button) would reach core_node and drive the chair."""
    from aiohttp import web

    @web.middleware
    async def check(request, handler):
        if request.path == "/ws/phone" and not hmac.compare_digest(
            request.headers.get(SIM_HEADER, "").encode(), token.encode()
        ):
            raise web.HTTPForbidden(text="This server's phone is the simulation: no other one.")
        return await handler(request)

    return check


def attach(app, url: str, key: str | None, mic: str, phone: SimPhone | None = None, ros=listen):
    """Run the simulation's phone beside this server, from its start to its shutdown, and let
    no other phone in."""
    phone = phone or SimPhone()
    running: list = []
    token = secrets.token_urlsafe(16)  # this run's, known only to the phone below
    app.middlewares.append(only(token))

    async def start(app) -> None:
        running.append(ros(phone))
        running.append(asyncio.create_task(run(url, key, phone, mic, token=token)))

    async def end(app) -> None:  # on shutdown: its socket must close for the server to stop
        stop, task = running
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        stop()
        # a phone leaves long before the server is stopped; this one leaves with it, maybe with a
        # door's sign still being read. The reader's thread is a daemon, and Python ending under
        # it aborts the process ("terminate called without an active exception")
        until = time.monotonic() + LAST_FRAME_S
        while (app["live"]["busy"] or app["live"]["door_reading"]) and time.monotonic() < until:
            await asyncio.sleep(0.05)

    app.on_startup.append(start)
    app.on_shutdown.append(end)
