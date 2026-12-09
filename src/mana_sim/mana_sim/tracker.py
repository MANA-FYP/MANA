"""Speed trackers that sit between the host's speed request and the drives (pure Python, numpy).

The decision core stays the safety supervisor. A tracker may ask for less speed than the host
wanted, never more: whatever it computes is clipped to the core's speed limit, and a stop gives the
braking command at once and clears the tracker's state. The command is never below 0 (a tracker
slows the chair, it does not reverse it) and never above the limit.

Plant model (the chair's speed loop): v[k+1] = a v[k] + b u[k] + gs sin(pitch),
with a = exp(-dt/tau), b = 1 - a, and gs the share of gravity the drive does not hold back (m/s per
step). Pitch is REP 103 (as MotionReport.pitch_rad): positive nose DOWN, so uphill is negative
and slows the chair.

Both trackers have the same call: step(v_ref, v_meas, speed_limit, stop, pitch) -> u, in m/s.
"""

import math
import time

import numpy as np

G = 9.81


def _clip(x, lo, hi):
    return min(max(x, lo), hi)


class _Base:
    def __init__(self, dt, top_speed, du_max, brake_cmd):
        self.dt, self.top_speed, self.du_max, self.brake_cmd = dt, top_speed, du_max, brake_cmd
        self.u_prev = brake_cmd
        self.fallbacks = 0

    def limit_mps(self, speed_limit):
        ok = math.isfinite(speed_limit)
        return max(0.0, min(speed_limit, 1.0)) * self.top_speed if ok else 0.0

    def shape(self, u, vmax):
        """What is sent: inside the limit, the command range and the rate bound."""
        step = self.du_max * self.dt
        u = _clip(u, self.u_prev - step, self.u_prev + step)
        self.u_prev = _clip(u, 0.0, vmax)
        return self.u_prev

    def reset(self):
        self.u_prev = self.brake_cmd


class PidTracker(_Base):
    """Speed PID on the measured speed, with the request as feed-forward. The integral stops
    growing while the command is clipped (anti-windup)."""

    def __init__(
        self,
        dt=0.05,
        top_speed=1.2,
        kp=1.0,
        ki=1.5,
        du_max=2.0,
        brake_cmd=0.0,
    ):
        super().__init__(dt, top_speed, du_max, brake_cmd)
        self.kp, self.ki, self.integral = kp, ki, 0.0

    def reset(self):
        super().reset()
        self.integral = 0.0

    def step(self, v_ref, v_meas, speed_limit, stop, pitch=0.0):
        vmax = self.limit_mps(speed_limit)
        if stop or vmax == 0.0:
            self.reset()
            return self.brake_cmd
        ref = _clip(v_ref, 0.0, vmax)
        e = ref - v_meas
        raw = ref + self.kp * e + self.integral
        u = self.shape(raw, vmax)
        if u == raw or (u < raw) == (e < 0):  # not clipped, or the error pulls back
            self.integral += self.ki * e * self.dt
        return u


class MpcTracker(_Base):
    """Linear MPC over a horizon on the lagged speed model, solved by accelerated projected
    gradient (box on the commands), warm-started from the last solution.

    Hard: the command is inside [0, speed limit] and moves at most du_max per second (applied
    to what is sent). Soft, with a heavy penalty: the predicted speed stays in [0, speed limit].
    If the solver has not converged within iters, the PID's command is sent instead (clipped the
    same way) and fallbacks is counted.
    """

    def __init__(
        self,
        dt=0.05,
        horizon=30,
        top_speed=1.2,
        tau=0.4,
        slope_gain=3.0,
        q=1.0,
        r_u=0.01,
        r_du=0.2,
        w_state=20.0,
        d_alpha=0.3,
        du_max=2.0,
        iters=120,
        tol=1e-3,
        brake_cmd=0.0,
        pid=None,
    ):
        super().__init__(dt, top_speed, du_max, brake_cmd)
        self.n, self.iters, self.tol = horizon, iters, tol
        self.a, self.d_alpha = math.exp(-dt / tau), d_alpha
        self.d_hat, self.v_pred = 0.0, None  # what the model misses per step (offset-free)
        self.q, self.r_u, self.r_du, self.w_state = q, r_u, r_du, w_state
        self.slope_gs = slope_gain * dt  # m/s per step per sin(pitch)
        a = math.exp(-dt / tau)
        k = np.arange(1, horizon + 1)
        self.A = a**k
        self.G = (1 - a**k) / (1 - a)  # how much a constant per-step disturbance adds up
        e = np.arange(horizon)[:, None] - np.arange(horizon)[None, :]
        self.B = np.where(e >= 0, a ** np.clip(e, 0, None) * (1 - a), 0.0)
        self.D = np.eye(horizon) - np.eye(horizon, k=-1)  # u_j - u_(j-1)
        self.BtB = self.B.T @ self.B
        h = q * self.BtB + r_u * np.eye(horizon) + r_du * self.D.T @ self.D
        # the state penalty is piecewise quadratic with curvature at most w_state
        self.lip = float(np.linalg.eigvalsh(h + w_state * self.BtB)[-1])
        self.pid = pid or PidTracker(dt, top_speed, du_max=du_max, brake_cmd=brake_cmd)
        self.warm = np.zeros(horizon)
        self.solve_s, self.solves = 0.0, 0  # total solver time and count, for the lab report

    def reset(self):
        super().reset()
        self.pid.reset()
        self.warm = np.zeros(self.n)
        self.d_hat, self.v_pred = 0.0, None

    def _solve(self, v0, ref, vmax, dist):
        """Returns (u over the horizon, converged)."""
        free = self.A * v0 + self.G * dist  # the speed along the horizon with u = 0
        e0 = np.zeros(self.n)
        e0[0] = self.u_prev
        lo, hi = 0.0, vmax
        u = np.clip(np.append(self.warm[1:], self.warm[-1]), lo, hi)
        y, t = u.copy(), 1.0
        for _ in range(self.iters):
            v = free + self.B @ y
            over = np.maximum(v - vmax, 0.0) - np.maximum(-v, 0.0)
            g = (
                self.B.T @ (self.q * (v - ref) + self.w_state * over)
                + self.r_u * y
                + self.r_du * self.D.T @ (self.D @ y - e0)
            )
            un = np.clip(y - g / self.lip, lo, hi)
            if float(np.max(np.abs(un - u))) < self.tol:
                return un, True
            tn = (1 + math.sqrt(1 + 4 * t * t)) / 2
            y = un + (t - 1) / tn * (un - u)
            u, t = un, tn
        return u, False

    def step(self, v_ref, v_meas, speed_limit, stop, pitch=0.0):
        vmax = self.limit_mps(speed_limit)
        if stop or vmax == 0.0:
            self.reset()
            return self.brake_cmd
        pid_u = self.pid.step(v_ref, v_meas, speed_limit, False, pitch)
        ref = _clip(v_ref, 0.0, vmax)
        slope = self.slope_gs * math.sin(pitch) if math.isfinite(pitch) else 0.0
        if self.v_pred is not None:  # learn what slope and the model do not explain
            miss = _clip(v_meas - self.v_pred, -0.2, 0.2)
            self.d_hat += self.d_alpha * (miss - self.d_hat)
        dist = slope + self.d_hat
        t0 = time.perf_counter()
        u, ok = self._solve(v_meas, ref, vmax, dist)
        self.solve_s += time.perf_counter() - t0
        self.solves += 1
        if not ok:
            self.fallbacks += 1
            self.warm = np.full(self.n, pid_u)
            u0 = pid_u
        else:
            self.warm = u
            u0 = float(u[0])
        # the PID shares u_prev bookkeeping: keep both on what was sent
        sent = self.shape(u0, vmax)
        self.pid.u_prev = sent
        self.v_pred = self.a * v_meas + (1 - self.a) * sent + slope
        return sent


def track_speed(tracker, wheels, v_meas, odom_age, max_age, speed_limit, stop, pitch):
    """The host's forward speed through the tracker. Returns (command, bypassed).

    The tracker only runs on a fresh, finite speed measurement. With stale odom the host's own
    speed goes through unchanged (and the tracker restarts clean), so a frozen measurement can
    never drive the chair. The result is never below 0 for a forward request, above the request,
    or above the limit: a tracker asks for less, never more.
    """
    if not (math.isfinite(v_meas) and 0.0 <= odom_age <= max_age):
        tracker.reset()
        # the rate limit goes on from what is sent here, the host's speed: from the brake
        # command instead, the first fresh tick cut 1.0 m/s to 0.1 in one tick (#510)
        sent = max(0.0, wheels) if math.isfinite(wheels) else tracker.brake_cmd
        tracker.u_prev = sent
        if isinstance(getattr(tracker, "pid", None), _Base):
            tracker.pid.u_prev = sent  # the MPC's fallback PID shares that bookkeeping
        return wheels, True
    u = tracker.step(wheels, v_meas, speed_limit, stop, pitch)
    return _clip(u, 0.0, wheels), False
