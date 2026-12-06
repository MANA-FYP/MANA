"""SAHARA mechanism kinematics - the SOLIDWORKS design equations, without any ROS dependency.

Global variables in "Stair Climbing Wheelchair.SLDASM" (Tools > Equations):
    Stand_Pct   = clamp(Joystick_Forward / 30)      Recline_Pct = clamp(-Joystick_Forward / 30)
    Climb_Pct   = clamp(Joystick_Side / 30)         Fold_Pct    = clamp(-Joystick_Side / 30)
    Seat_Lift_mm         = 50 * Stand_Pct
    Stair_Mode_deg       = 87 * Climb_Pct           (rear arms)
    Front_Wheel_Lift_deg = 48 * Climb_Pct           (front swing arms)
    Backrest_Recline_deg = 30 * Recline_Pct - 80 * Fold_Pct
    Legrest_Raise_deg    = 40 * Climb_Pct + 30 * Recline_Pct
    Armrest_Height_mm    = clamp(60 * Stand_Pct + 25 * Fold_Pct, 0, 60)
Passive linkages (scissor lift arms, front shock body/rod) follow polynomial fits measured in the CAD.
"""
import math

import numpy as np

from sahara_bringup.linkage_fit import FITS

MODES = {"drive": (0, 0), "stand": (30, 0), "recline": (-30, 0), "stair": (0, 30), "fold": (0, -30)}


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def ramp(v, last, accel, decel, dt, cap=math.inf):
    """v held to the mode's cap first, then reached from last (the speed sent before) no faster
    than accel speeding up and decel slowing down (m/s2; 0: at once). Capped after the ramp, the
    ramp's speed ran on above what was sent and a stop had to come down from it (review of #392).
    A cap lower than last holds at once: the arms starting (creep 0.1 m/s) with the chair at
    1.0 m/s, the ramp from 1.0 told the tracks 0.97 m/s; a cap is never exceeded."""
    v, last = clamp(v, -cap, cap), clamp(last, -cap, cap)
    slowing = abs(v) < abs(last) or v * last < 0.0
    lim = decel if slowing else accel
    return clamp(v, last - lim * dt, last + lim * dt) if lim > 0.0 else v


def equations(F, S):
    stand = clamp(F / 30.0, 0, 1) if F > 0 else 0.0
    recline = clamp(F / -30.0, 0, 1) if F < 0 else 0.0
    climb = clamp(S / 30.0, 0, 1) if S > 0 else 0.0
    fold = clamp(S / -30.0, 0, 1) if S < 0 else 0.0
    return stand, recline, climb, fold


def joint_targets(F, S):
    """Joystick_Forward / Joystick_Side [deg] -> joint positions [rad | m] for every mechanism joint."""
    stand, recline, climb, fold = equations(F, S)
    q = {
        "seat_lift_joint": 0.050 * stand,
        "rear_arm_left_joint": math.radians(87 * climb),
        "rear_arm_right_joint": math.radians(87 * climb),
        "front_arm_left_joint": math.radians(48 * climb),
        "front_arm_right_joint": math.radians(48 * climb),
        "backrest_joint": math.radians(30 * recline - 80 * fold),
        "legrest_joint": math.radians(40 * climb + 30 * recline),
        "armrest_joint": clamp(60 * stand + 25 * fold, 0, 60) / 1000.0,
        "joystick_side_joint": math.radians(clamp(S, -30, 30)),
        "joystick_forward_joint": math.radians(clamp(F, -30, 30)),
    }
    for j, (driver, coeffs) in FITS.items():
        q[j] = float(np.polyval(coeffs, q[driver]))
    return q
