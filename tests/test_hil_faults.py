"""tools/hil_faults.py: the judging and the run loop, against a fake board (no ROS, no hardware)."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hil_faults as hf  # noqa: E402

BY_NAME = {f.name: f for f in hf.FAULTS}


class FakeEnv:
    """A board that goes off `delay` s after the fault, with `status` as the reason."""

    def __init__(self, delay=0.1, status=0, ready=True, pin_delay=None):
        self.now, self.delay, self.reason, self.ready = 1000.0, delay, status, ready
        self.events, self.fbs, self.pins, self.log = [(0.0, 3)], [], [], []
        self.pin_delay, self.injected, self.restored = pin_delay, 0, 0

    def sleep(self, s):
        self.now += s

    def wait_ready(self, fault, seconds):
        return self.ready

    def use_pin(self, fault):
        return self.pin_delay is not None

    def status(self):
        return [(t, v) for t, v in self.events if t <= self.now]

    def pin(self):
        return [(t, v) for t, v in self.pins if t <= self.now]

    def fb(self):
        return [(t, x) for t, x in self.fbs if t <= self.now]

    def bridge_log(self):
        return self.log

    def inject(self, fault):
        t0 = self.now
        self.injected += 1
        if fault.check == "off" and self.delay is not None:
            self.events.append((t0 + self.delay, self.reason))
        if self.pin_delay is not None:
            self.pins.append((t0 + self.pin_delay, 0))
        if fault.check == "zero_on":
            self.fbs += [(t0 - 0.1, 0.3), (t0 + self.delay, 0.0), (t0 + 1.0, 0.0)]
        if fault.check == "replay":
            self.log += [{"ev": "replay", "t": t0 + 0.01, "stream": "wheels", "seq": 5}]
            self.log += [{"ev": "stale", "t": t0 + 0.05, "stream": "wheels", "seq": 45}]
        return t0

    def restore(self, fault):
        self.restored += 1
        self.events.append((self.now + 0.1, 3))


def test_a_board_that_goes_off_in_time_with_the_right_status_passes_every_run():
    env = FakeEnv(delay=0.21, status=0)
    out = hf.run_fault(BY_NAME["frozen_bridge"], env, 5)
    assert len(out) == 5 and all(r.passed for r in out)
    assert env.injected == env.restored == 5
    assert "5/5 passed" in hf.summary(out)


def test_one_slow_run_in_twenty_fails_the_fault():
    env = FakeEnv(delay=0.2)
    real = env.inject

    def inject(fault):
        t0 = real(fault)
        if env.injected == 7:  # the 7th run: 0.4 s, over the limit
            env.events[-1] = (t0 + 0.4, 0)
        return t0

    env.inject = inject
    out = hf.run_fault(BY_NAME["frozen_bridge"], env, 20)
    assert [r.passed for r in out].count(False) == 1 and not out[6].passed
    assert "19/20 passed" in hf.summary(out)


def test_a_board_that_never_goes_off_fails():
    out = hf.run_fault(BY_NAME["frozen_bridge"], FakeEnv(delay=None), 1)
    assert not out[0].passed and "never" in out[0].text


def test_the_status_must_say_why_it_is_off():
    # a frozen bridge also stops the commands, and the 0.2 s command timeout trips first
    assert hf.run_fault(BY_NAME["frozen_bridge"], FakeEnv(status=1), 1)[0].passed
    assert hf.run_fault(BY_NAME["frozen_bridge"], FakeEnv(status=0), 1)[0].passed
    assert not hf.run_fault(BY_NAME["frozen_bridge"], FakeEnv(status=2), 1)[0].passed
    assert hf.run_fault(BY_NAME["command_cut"], FakeEnv(status=1), 1)[0].passed
    assert not hf.run_fault(BY_NAME["command_cut"], FakeEnv(status=0), 1)[0].passed


def test_with_a_pin_file_the_pin_gives_the_time_not_the_status():
    fault = BY_NAME["link_cut"]
    ok = hf.run_fault(fault, FakeEnv(delay=None, pin_delay=0.2), 1)[0]
    assert ok.passed and abs(ok.seconds - 0.2) < 1e-6
    assert not hf.run_fault(fault, FakeEnv(delay=None, pin_delay=0.35), 1)[0].passed


def test_a_board_that_is_not_ready_stops_the_fault_at_once():
    env = FakeEnv(ready=False)
    out = hf.run_fault(BY_NAME["frozen_host"], env, 20)
    assert len(out) == 1 and not out[0].passed and env.injected == 0


def test_a_dead_core_must_zero_the_echo_in_time_and_keep_the_motors_on():
    fault = BY_NAME["dead_core"]
    assert hf.run_fault(fault, FakeEnv(delay=0.55), 1)[0].passed
    assert not hf.run_fault(fault, FakeEnv(delay=0.9), 1)[0].passed  # host watchdog too slow
    env = FakeEnv(delay=0.55)
    real = env.inject

    def inject(f):
        t0 = real(f)
        env.events.append((t0 + 0.7, 0))  # the board trips: the stop must not need it
        return t0

    env.inject = inject
    r = hf.run_fault(fault, env, 1)[0]
    assert not r.passed and "motors went off" in r.text


def test_an_echo_that_moves_again_after_zero_fails():
    t0 = 100.0
    fb = [(t0 + 0.1, 0.0), (t0 + 0.6, 0.3)]
    assert not hf.judge_zero_on(BY_NAME["dead_core"], t0, [], fb).passed


def _replay_env(echo_ev):
    """A board that echoes the replayed number 5 as `echo_ev`, or None for one that ignores it."""
    env = FakeEnv()
    real = env.inject

    def inject(f):
        t0 = real(f)
        if echo_ev:
            env.log.append({"ev": echo_ev, "t": t0 + 0.1, "stream": "wheels", "seq": 5})
        return t0

    env.inject = inject
    return env


def test_replay_passes_when_the_board_ignores_it():
    assert hf.run_fault(BY_NAME["replay"], _replay_env(None), 1)[0].passed


def test_replay_fails_when_the_board_accepts_it_whatever_the_bridge_calls_the_echo():
    # the real bridge logs an echo of an old number as "stale", never "echo"
    for ev in ("stale", "echo"):
        r = hf.run_fault(BY_NAME["replay"], _replay_env(ev), 1)[0]
        assert not r.passed and "accepted" in r.text
    assert not hf.judge_replay([], 0.0).passed


def test_faults_that_need_hardware_or_a_person_are_skipped_without_their_flags():
    run, skipped = hf.selected(None, hardware=False, manual=False)
    assert {n for n, _ in skipped} == {"link_cut", "board_reset"}
    assert "link_cut" not in {f.name for f in run}
    run, skipped = hf.selected(None, hardware=True, manual=True)
    assert not skipped and len(run) == len(hf.FAULTS)
    run, _ = hf.selected(["dead_core"], False, False)
    assert [f.name for f in run] == ["dead_core"]


def test_the_limits_are_the_plans():
    plan = (Path(__file__).resolve().parents[1] / "docs" / "hil-plan.md").read_text("utf-8")
    off = float(re.search(r"\*\*at most (\d\.\d+) s\*\*", plan).group(1))
    hb = float(re.search(r"Heartbeat timeout on the board \| (\d\.\d+) s", plan).group(1))
    host = float(re.search(r"`watchdog_s` = (\d\.\d+) s", plan).group(1))
    assert (off, hb, host) == (0.30, 0.25, 0.5)  # the numbers the plan states
    assert hf.OFF_LIMIT_S == off and hf.OFF_LIMIT_S > hb
    assert hf.HOST_STOP_S >= host
    assert all(f.limit_s == off for f in hf.FAULTS if f.check == "off")
