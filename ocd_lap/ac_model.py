"""Assetto Corsa (2014) suspension and tyre conventions, mapped onto OCD parameters.

AC's force laws are not published by Kunos. They come from the commented Kunos data files
(ks_mazda_mx5_cup_nd2 suspensions.ini/tyres.ini) and two independent reimplementations of AC's
physics (rustyAC, projectd-core) that agree with each other. They are listed in
docs/stage6/ac_model.md with sources. Only the equations are used here, never their code.

OCD (with patches 0001/0002) vs AC, per element:
    damper     same law: piecewise linear, continuous at the knee, wheel-rate N s/m, speed at
               the wheel. AC's default knee is 0.2 m/s (DAMP_FAST_*THRESHOLD = 0).
    spring     same wheel rate (SPRING_RATE, N/m at the wheel). AC's spring only pushes and can
               be progressive; OCD's is linear both ways (differs only after a wheel lifts).
    ARB        AC: F = k (y_R - y_L) on each hub, so a wheel sees 2k in pure roll.
               OCD: F = c_ar/2 (s_L - s_R), so a wheel sees c_ar.     ->  c_ar = 2 k_AC
    heave      AC: F = k_h x_mean on EACH hub.  OCD: half the axle force c_h x_mean per corner.
               ->  c_h = 2 k_h,AC, and the heave damper axle coefficients are 2 x AC's.
    packer     AC: PACKER_RANGE is measured on spring travel from its free length (includes
               ROD_LENGTH). OCD (patch 0001): gap from the static position.
               ->  gap = PACKER_RANGE - static spring compression.
    tyre load  AC: mu = DY_REF (Fz/FZ0)^(LS_EXPY - 1).  OCD MF5.2: mu = PDY1 + PDY2 dfz (linear).
               `ac_load_sensitivity` fits PDY2/PDX2 to AC's power law.
"""
import math
import numpy as np
from scipy.optimize import brentq
from .translator import P

AC_DEFAULT_KNEE_MPS = .2
WHEEL_KEYS = ('front_left', 'front_right', 'rear_left', 'rear_right')


def ocd_arb_from_ac(k_ac_Npm):
    """OCD antirollbar_virtual_spring_stiffness from AC [ARB] FRONT/REAR (N/m)."""
    return 2. * k_ac_Npm


def ac_arb_from_ocd(c_ar_Npm):
    return c_ar_Npm / 2.


def ocd_heave_from_ac(k_heave_ac_Npm):
    """OCD heave.spring_stiffness (axle force per m of mean travel) from AC SPRING_RATE_HF/HR.
    The same factor 2 converts AC heave DAMP_* to OCD heave damper axle coefficients."""
    return 2. * k_heave_ac_Npm


def ocd_packer_gap_from_ac(packer_range_m, static_corner_load_N, wheel_rate_Npm):
    """OCD packer gap (bump travel from static) from AC PACKER_RANGE (travel from free length)."""
    return packer_range_m - static_corner_load_N / wheel_rate_Npm


def ac_mu(Fz, dy_ref, fz0, ls_exp):
    """AC tyre peak friction coefficient at load Fz (tyres.ini VERSION >= 5)."""
    return dy_ref * (np.asarray(Fz, float) / fz0) ** (ls_exp - 1.)


def mf52_mu(params, wheel, Fz, axis='y'):
    """MF5.2 pure-slip peak friction at zero camber (mf_52.cpp)."""
    p = lambda k: float(params[P + f'z.tire_model.{wheel}.{k}'])
    fz0 = p('FNOMIN') * p('LFZO')
    dfz = (np.asarray(Fz, float) - fz0) / fz0
    D = 'DY' if axis == 'y' else 'DX'
    return (p(f'P{D}1') + p(f'P{D}2') * dfz) * p('LMUY' if axis == 'y' else 'LMUX')


def ac_load_sensitivity(params, *, ls_expy=.8, ls_expx=.8, stiffness=True, offsets=True):
    """OCD overrides that give every MF5.2 tyre AC's load-sensitivity exponent at nominal load.

    Peak friction: MF5.2 is linear in load (PDY1 + PDY2 dfz), AC a power law, so they are matched
    by value and slope at FNOMIN (= AC's FZ0, DY_REF = PDY1): PDY2 = PDY1 (LS_EXPY - 1), same in x.
    Cornering stiffness (`stiffness`): AC's slope is roughly peak force over peak slip, so it
    scales like Fz^LS_EXPY too. PKY2 is chosen so that d ln K_y / d ln Fz = LS_EXPY at FNOMIN,
    and PKY1 so that K_y at FNOMIN is unchanged.
    Offsets (`offsets`): AC's tyre has no zero-slip side force; MF5.2's PHY1/2 and PVY1/2 are
    mirrored on the right-hand tyres, which makes load transfer *raise* an axle's side force at
    small slip. They are set to 0, as is the slip-ratio-induced side force RVY1/2 (mirrored the
    same way; AC's combined slip has no such term).
    LS_EXP 0.8 is a PLACEHOLDER until the SF70H tyres.ini is read; OCD's shipped tyre
    corresponds to about 0.92 (y) and its cornering stiffness to about 0.91."""
    out = {}
    for w in WHEEL_KEYS:
        key = P + f'z.tire_model.{w}.'
        g = lambda k: float(params[key + k])
        out[key + 'PDY2'] = g('PDY1') * (ls_expy - 1.)
        out[key + 'PDX2'] = g('PDX1') * (ls_expx - 1.)
        if stiffness:
            c = g('PKY4')
            slope = lambda x: c * x * math.cos(c * math.atan(x)) / ((1 + x * x) * math.sin(c * math.atan(x)))
            x = brentq(lambda x: slope(x) - ls_expy, 1e-6, math.tan(math.pi / (2 * c)) - 1e-9)
            ky0 = g('PKY1') * math.sin(c * math.atan(1. / g('PKY2')))
            out[key + 'PKY2'] = 1. / x
            out[key + 'PKY1'] = ky0 / math.sin(c * math.atan(x))
        if offsets:
            for k in ('PHY1', 'PHY2', 'PVY1', 'PVY2', 'RVY1', 'RVY2'):
                out[key + k] = 0.
    return out


def cornering_stiffness_exponent(params, wheel='front_left'):
    """d ln K_y / d ln Fz of the MF5.2 tyre at FNOMIN, zero camber."""
    g = lambda k: float(params[P + f'z.tire_model.{wheel}.{k}'])
    c, x = g('PKY4'), 1. / g('PKY2')
    return c * x * math.cos(c * math.atan(x)) / ((1 + x * x) * math.sin(c * math.atan(x)))


def equivalent_ls_exp(params, wheel='front_left', axis='y', fz_range=(500., 8000.)):
    """Load-sensitivity exponent of the current MF5.2 tyre (log-log slope of mu vs Fz)."""
    Fz = np.linspace(*fz_range, 200)
    mu = mf52_mu(params, wheel, Fz, axis)
    return 1. + float(np.polyfit(np.log(Fz), np.log(mu), 1)[0])


ROLL_CENTRE_PLACEHOLDER_M = .05  # PLACEHOLDER: F1-like low roll centre; OCD ships 0.2 m


def ac_aligned_overrides(params, *, ls_exp=.8, roll_centre_m=ROLL_CENTRE_PLACEHOLDER_M):
    """The 'AC-aligned' OCD variant used in Stage 6: AC-style tyre load sensitivity (no offsets)
    and a low roll centre, so most lateral load transfer is elastic and the ARBs can move it, as
    with AC's double-wishbone geometry. Both numbers are placeholders until read from the SF70H
    data (tyres.ini LS_EXPY; suspension hardpoints)."""
    out = ac_load_sensitivity(params, ls_expy=ls_exp, ls_expx=ls_exp)
    out[P + 'suspension.roll_center_height_m'] = roll_centre_m
    return out
