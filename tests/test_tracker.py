"""The speed trackers keep the core's limits and the MPC beats the PID on a slope (synthetic)."""

import math

from mana_sim.tracker import MpcTracker, PidTracker

DT, TOP, TAU = 0.05, 1.2, 0.4
GS_TRUE = 3.0 * DT * 1.2  # the plant feels 20 percent more slope than the MPC's model assumes


def run(tracker, v_ref, limits, pitch, steps, v0=0.0):
    """The lagged-speed plant under gravity. v_ref, limits and pitch may be functions of the step.
    Returns (speeds, commands). v does not go below 0."""
    a = math.exp(-DT / TAU)
    v, vs, us = v0, [], []
    for k in range(steps):
        lim = limits(k) if callable(limits) else limits
        p = pitch(k) if callable(pitch) else pitch
        r = v_ref(k) if callable(v_ref) else v_ref
        u = tracker.step(r, v, lim, lim == 0.0, p)
        v = max(a * v + (1 - a) * u - GS_TRUE * math.sin(p), 0.0)
        vs.append(v)
        us.append(u)
    return vs, us


def both():
    return PidTracker(DT, top_speed=TOP), MpcTracker(DT, top_speed=TOP)


def test_limit_never_exceeded_even_if_ref_is_higher():
    for tr in both():
        _, us = run(tr, v_ref=3.0, limits=0.5, pitch=0.0, steps=200)
        assert max(us) <= 0.5 * TOP + 1e-9
        # a limit that drops: the command follows at once, it is never above the new limit
        _, us = run(tr, 3.0, lambda k: 1.0 if k < 100 else 0.3, 0.0, 200)
        assert max(us[100:]) <= 0.3 * TOP + 1e-9


def test_stop_gives_braking_command_at_once_and_resets():
    for tr in both():
        run(tr, 1.0, 1.0, 0.0, 100)
        assert tr.u_prev > 0.5
        assert tr.step(1.0, 1.0, 1.0, True, 0.0) == 0.0
        assert tr.u_prev == 0.0
        assert tr.step(1.0, 1.0, 0.0, False, 0.0) == 0.0  # a limit of 0 is a stop too
    pid, mpc = both()
    run(pid, 1.0, 1.0, 0.0, 100)
    pid.step(1.0, 1.0, 1.0, True, 0.0)
    assert pid.integral == 0.0
    run(mpc, 1.0, 1.0, 0.0, 100)
    mpc.step(1.0, 1.0, 1.0, True, 0.0)
    assert not mpc.warm.any()


def test_du_bound_holds():
    for tr in both():
        _, us = run(tr, lambda k: 1.0 if k < 60 else 0.2, 1.0, 0.1, 160)
        steps = [abs(b - a) for a, b in zip([0.0, *us], us, strict=False)]
        assert max(steps) <= tr.du_max * DT + 1e-9


def test_fallback_when_iteration_cap_is_zero():
    mpc = MpcTracker(DT, top_speed=TOP, iters=0)
    pid = PidTracker(DT, top_speed=TOP)
    for _ in range(20):
        assert abs(mpc.step(0.8, 0.2, 1.0, False, 0.1) - pid.step(0.8, 0.2, 1.0, False, 0.1)) < 1e-9
    assert mpc.fallbacks == 20
    _, us = run(MpcTracker(DT, top_speed=TOP, iters=0), 3.0, 0.5, 0.0, 100)
    assert max(us) <= 0.5 * TOP + 1e-9  # the fallback keeps the limit too


def test_normal_run_does_not_fall_back():
    mpc = MpcTracker(DT, top_speed=TOP)
    run(mpc, 0.8, 1.0, math.radians(15), 300)
    assert mpc.fallbacks == 0


def metrics(tracker, ref, limit, pitch, steps=300):
    vs, _ = run(tracker, ref, limit, pitch, steps)
    cap = min(ref, limit * TOP)
    iae = sum(abs(cap - v) for v in vs) * DT
    over = max(max(vs) - limit * TOP, 0.0)
    return iae, over


def test_mpc_beats_pid_on_a_15_degree_slope():
    up, down = math.radians(15), math.radians(-15)
    # uphill step: 0.6 m/s asked, the limit is 0.8 of top speed
    pid_up, mpc_up = (metrics(t, 0.6, 0.8, up) for t in both())
    # downhill: gravity pushes the chair past the limit unless the tracker brakes ahead
    pid_dn, mpc_dn = (metrics(t, 1.0, 0.8, down) for t in both())
    print(
        f"uphill   IAE m: pid {pid_up[0]:.3f} mpc {mpc_up[0]:.3f}; over limit m/s: "
        f"pid {pid_up[1]:.3f} mpc {mpc_up[1]:.3f}"
    )
    print(
        f"downhill IAE m: pid {pid_dn[0]:.3f} mpc {mpc_dn[0]:.3f}; over limit m/s: "
        f"pid {pid_dn[1]:.3f} mpc {mpc_dn[1]:.3f}"
    )
    assert mpc_up[0] < pid_up[0]
    assert mpc_dn[0] < pid_dn[0]
    assert mpc_up[1] <= 1e-9 and mpc_dn[1] <= 0.02
    assert mpc_dn[1] < pid_dn[1] or pid_dn[1] <= 0.02


def test_mpc_beats_pid_when_a_ramp_starts():
    """Level at 0.8 m/s, then the chair meets a 15 degree ramp at step 100 (the IMU sees it)."""
    ramp = lambda k: math.radians(15) if k >= 100 else 0.0  # noqa: E731
    out = []
    for tr in both():
        vs, _ = run(tr, 0.8, 1.0, ramp, 300, v0=0.8)
        dip = max(0.8 - min(vs[100:]), 0.0)
        iae = sum(abs(0.8 - v) for v in vs[100:]) * DT
        out.append((iae, dip))
    (pid_iae, pid_dip), (mpc_iae, mpc_dip) = out
    print(
        f"ramp start IAE m: pid {pid_iae:.3f} mpc {mpc_iae:.3f}; dip m/s: "
        f"pid {pid_dip:.3f} mpc {mpc_dip:.3f}"
    )
    assert mpc_iae < pid_iae
    assert mpc_dip < pid_dip
