"""How long a decision takes to reach the dashboard (#381): from core_node publishing a changed
drive_request on ROS to the dashboard socket carrying the same decision, in wall seconds.

    python3 tools/sim_dashboard_latency.py --seconds 120 [--server http://localhost:8000]

Run beside the running profile (ros2 launch mana_sim dashboard.launch.py), in a sourced workspace
with aiohttp installed, from the repo (the server's key is read from certs/access-key.txt). Each
change of (reason, stop, mode, speed limit) in drive_request is timed until a snapshot on
/ws/dashboard shows that decision; the page renders each snapshot as it comes, so this is what
the issue's done-when asks to be under 1 s. Decisions that changed again before they were shown
are counted as missed, not guessed. Exit 0 when every shown decision made it in time.
"""

import argparse
import asyncio
import contextlib
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rclpy  # noqa: E402
from mana_core.decision import Mode  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402

from demo import access  # noqa: E402
from mana_msgs.msg import DriveRequest  # noqa: E402

LIMIT_S = 1.0  # the done-when: each decision shows within this long of drive_request


def key_of(reason: str, stop: bool, mode: int, speed: float) -> tuple:
    return (reason, bool(stop), int(mode), round(float(speed), 2))


class Probe:
    def __init__(self):
        self.lock = threading.Lock()
        self.last = None  # the newest drive_request's key
        self.sent: dict[tuple, float] = {}  # a changed decision -> when it came, monotonic
        self.deltas: list[float] = []
        self.missed = 0  # changed again before the dashboard showed it

    def on_drive(self, m) -> None:
        k = key_of(m.reason, m.stop, m.mode, m.speed_limit)
        now = time.monotonic()
        with self.lock:
            if k == self.last:
                return  # the same decision again: nothing new to show
            self.last = k
            if self.sent:
                self.missed += len(self.sent)
                self.sent.clear()
            self.sent[k] = now

    def on_snapshot(self, decision: dict) -> None:
        k = key_of(
            decision["reason"], decision["stop"], Mode[decision["mode"]].value, decision["speed"]
        )
        now = time.monotonic()
        with self.lock:
            sent = self.sent.pop(k, None)
            if sent is not None:
                self.deltas.append(now - sent)


async def watch(probe: Probe, server: str, seconds: float) -> None:
    import aiohttp

    key = access.load_or_make()
    headers = {"Cookie": f"{access.COOKIE}={key}"}
    url = server.replace("http", "ws", 1) + "/ws/dashboard"
    until = time.monotonic() + seconds
    async with aiohttp.ClientSession(headers=headers) as http, http.ws_connect(url) as ws:
        while time.monotonic() < until:
            msg = await asyncio.wait_for(ws.receive_json(), 10.0)
            if msg.get("type") == "snapshot":
                probe.on_snapshot(msg["decision"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--server", default="http://localhost:8000")
    p.add_argument("--seconds", type=float, default=120.0)
    a = p.parse_args(argv)

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("dashboard_latency_probe")
    probe = Probe()
    node.create_subscription(DriveRequest, "drive_request", probe.on_drive, 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=lambda: spin(executor), daemon=True)
    spinner.start()
    try:
        asyncio.run(watch(probe, a.server, a.seconds))
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()

    d = probe.deltas
    if not d:
        print("no decision changed while watching: nothing measured")
        return 1
    print(
        f"{len(d)} decisions shown, {probe.missed} replaced before they were shown; "
        f"drive_request to the dashboard socket: "
        f"mean {statistics.mean(d):.3f} s, worst {max(d):.3f} s "
        f"(each under {LIMIT_S} s: {'yes' if max(d) <= LIMIT_S else 'NO'})"
    )
    return 0 if max(d) <= LIMIT_S else 1


def spin(executor) -> None:
    with contextlib.suppress(ExternalShutdownException):
        executor.spin()


if __name__ == "__main__":
    sys.exit(main())
