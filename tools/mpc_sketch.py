"""Feasibility sketch of a speed-tracking MPC under the decision core's speed limit.

Not part of the product. It shows that a constrained MPC fits in numpy alone and keeps the
core's rules: the speed limit is an upper bound, and a stop (limit 0) always wins.

Model: the chair's speed follows its command with a first-order lag, v' = (u - v) / tau.
The problem is condensed to a QP in the horizon's commands u and solved by accelerated
projected gradient (box 0 <= u <= v_max). The acceleration limit and the stop are applied to
the command that is sent, so they hold whatever the solver returns. The acceleration limit
applies to rises only: when the core's limit drops, the command drops to it at once (safe).
"""

import numpy as np

TAU = 0.4  # lag of the speed loop, s


class SpeedMpc:
    def __init__(self, dt=0.1, horizon=20, accel=0.8, brake=2.0, r=0.5, iters=200):
        self.dt, self.n, self.accel, self.brake, self.r, self.iters = (
            dt,
            horizon,
            accel,
            brake,
            r,
            iters,
        )
        a = np.exp(-dt / TAU)  # exact discretisation of the lag
        # v_k = a^k v0 + sum_j a^(k-1-j) (1-a) u_j, k = 1..n
        self.A = a ** np.arange(1, horizon + 1)
        idx = np.arange(horizon)
        e = idx[:, None] - idx[None, :]
        self.B = np.where(e >= 0, a ** np.clip(e, 0, None) * (1 - a), 0.0)
        d = np.eye(horizon) - np.eye(horizon, k=-1)  # u_j - u_(j-1), smoothness
        self.d = d
        self.H = self.B.T @ self.B + r * d.T @ d
        self.lip = np.linalg.eigvalsh(self.H)[-1]
        self.u_prev = 0.0

    def step(self, v, v_ref, v_max):
        """One control step: the speed command to send (m/s)."""
        v_max = max(v_max, 0.0)
        if v_max == 0.0:  # a stop is a hard constraint, not a cost
            self.u_prev = 0.0
            return 0.0
        ref = min(v_ref, v_max)
        f = self.B.T @ (self.A * v - ref)
        f[0] -= self.r * self.u_prev  # u_0 is smoothed against the last command
        u = np.full(self.n, min(self.u_prev, v_max))
        y, t = u.copy(), 1.0
        for _ in range(self.iters):
            un = np.clip(y - (self.H @ y + f) / self.lip, 0.0, v_max)
            tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
            y = un + (t - 1) / tn * (un - u)
            u, t = un, tn
        step = self.accel * self.dt
        self.u_prev = float(np.clip(u[0], self.u_prev - step, self.u_prev + step))
        self.u_prev = min(max(self.u_prev, 0.0), v_max)
        return self.u_prev


def simulate(mpc, v_ref, limits):
    """Run the lagged-speed plant. limits[k] is the core's speed limit at step k.

    Returns (command, speed) per step. On a stop the host brakes at mpc.brake.
    """
    v, out = 0.0, []
    for lim in limits:
        u = mpc.step(v, v_ref, lim)
        v = v + mpc.dt * (u - v) / TAU
        if lim == 0.0:
            v = max(min(v, out[-1][1] - mpc.brake * mpc.dt if out else v), 0.0)
        out.append((u, v))
    return out
