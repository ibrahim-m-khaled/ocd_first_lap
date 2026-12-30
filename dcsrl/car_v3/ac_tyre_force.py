"""Car v3's tyre force: OCD's MF5.2 driven to Assetto Corsa's own tyre (SCTM) every step.

MF5.2 alone cannot follow AC's tyre: its peak friction is linear in load (AC: DY_REF (Fz / FZ0)^(LS_EXPY - 1)), and it has no sliding-speed
loss and no braking-only grip. So the split is:
  * the MF coefficients are fixed so that its peak friction is 1 (PDY1 = PDX1 = 1) and its zero-slip stiffness a known function of load;
    its curve shape (C, E and the combined-slip weights) is matched once to AC's normalised curves (scripts/fit_ac_tyre_mf.py ->
    configs/car_v3_tyre_mf.json);
  * every step, per wheel, MF's own scale factors carry AC's numbers at that wheel's load, slip and sliding speed (`scales`):
      LMUY = u DY(Fz) / (1 + SPEED_SENSITIVITY v_slide)            AC's lateral peak friction (SCTM::solve: d_y / speed_div)
      LMUX = u DX(Fz) [x (1 + BRAKE_DX_MOD) while braking] / (same)
      LKY  = KY_FACTOR (3 / peak_y) LMUY Fz / K_MF(Fz),  LKX = KX_FACTOR (3 / peak_x) LMUX     AC's slope at zero slip (the curve
             1 - (1 - s/peak)^3) times one constant per direction: AC's cubic bends over much sooner than MF's sine curve, so the fit
             picks the MF stiffness that follows AC's whole curve up to and past the peak best rather than its slope at exactly 0
    with peak = MAX_SLIP(Fz) / pressure_cf (x 1 / CX_MULT longitudinally), u = AC's grip (ac_sctm.Sctm), v_slide = the wheel's sliding
    speed (AC: |(v sin(alpha), v cos(alpha) kappa)|, v = the car's speed here).
Exact force (`exact_ratios`, 9 Dec): MF's curve shape still differs from AC's where MF cannot follow it (AC's slip is kappa / (1 + kappa), which
runs to infinity at lock: MF had 3.3-3.6 % more locked-wheel force, the +4 % braking against the game). So every step, per wheel, the force
MF would give at that wheel's slips is scaled to AC's own SCTM force there: LMUX and LKX x r_x, LMUY and LKY x r_y (D and K together, so MF's
B and the curve's shape are unchanged and the force scales by exactly r). Both forces share the same peak friction, so r is a ratio of curve
shapes only; it is bounded by RATIO_CLIP. Slips below SLIP_FLOOR are evaluated at the floor (the ratio of the slopes at zero slip), so r is continuous through zero.
The sign of the inputs: alpha, kappa as OCD's states (kappa < 0 = braking, as AC's slip ratio).
"""
import numpy as np

from . import mf52

FIXED = {'PDY1': 1.0, 'PDY2': 0.0, 'PKY1': -1.0, 'PKY2': 2.0, 'PKY4': 2.0, 'PDX1': 1.0, 'PDX2': 0.0, 'PKX1': 1.0, 'PKX2': 0.0, 'PKX3': 0.0}
ZERO = ('PHY1', 'PHY2', 'PHY3', 'PVY1', 'PVY2', 'PVY3', 'PVY4', 'PEY3', 'PEY4', 'PDY3', 'PKY3', 'PHX1', 'PHX2', 'PVX1', 'PVX2', 'PEX3',
        'PDX3', 'REX1', 'REX2', 'REY1', 'REY2', 'RHX1', 'RHY1', 'RHY2', 'RVY1', 'RVY2', 'RVY3', 'RVY4', 'RVY5', 'RVY6', 'RBY3', 'RBY4')
UNIT = ('LFZO', 'LMUY', 'LMUX', 'LKY', 'LKX', 'LCY', 'LCX', 'LEY', 'LEX', 'LHY', 'LHX', 'LVY', 'LVX', 'LXAL', 'LYKA', 'LVYKA')
LIVE = ('LMUY', 'LKY', 'LMUX', 'LKX')


def fixed_coefficients(fz0):
    return dict({k: 0.0 for k in ZERO}, **{k: 1.0 for k in UNIT}, **FIXED, FNOMIN=float(fz0))


def k_mf_lateral(p, fz):
    """MF5.2 K_ya at LKY = 1 (|PKY1| FNOMIN sin(PKY4 atan(Fz / (PKY2 FNOMIN))))."""
    fz0 = p['FNOMIN'] * p.get('LFZO', 1.0)
    return abs(p['PKY1']) * fz0 * np.sin(p['PKY4'] * np.arctan(np.asarray(fz, float) / (p['PKY2'] * fz0)))


def scales(t, p, fz, kappa, slide_speed):
    """AC's numbers as MF scale factors at load fz [N], slip ratio kappa and sliding speed [m/s] (arrays or scalars). t: ac_sctm.Sctm."""
    fz = np.maximum(np.asarray(fz, float), 1.0)
    div = np.asarray(slide_speed, float) * t.ss + 1.0
    dy = t.u * t.mu_y(fz) / div
    dx = t.u * t.mu_x(fz) * np.where(np.asarray(kappa) < 0.0, t.brake_dx, 1.0) / div
    peak_y = t.max_slip(fz) / t.pressure_cf
    peak_x = peak_y / t.cx_mult
    ky, kx = p.get('KY_FACTOR', 1.0), p.get('KX_FACTOR', 1.0)
    return {'LMUY': dy, 'LKY': ky * 3.0 / peak_y * dy * fz / k_mf_lateral(p, fz), 'LMUX': dx, 'LKX': kx * 3.0 / peak_x * dx}


def ocd_coefficients(p):
    """The MF5.2 coefficients of a fitted set (configs/car_v3_tyre_mf.json) without the two stiffness factors, which are not OCD's."""
    return {k: v for k, v in p.items() if k not in ('KY_FACTOR', 'KX_FACTOR')}


SLIP_FLOOR = 0.002                     # slip angle [rad] / slip ratio below which the shape ratio is taken at the floor
RATIO_CLIP = (0.67, 1.5)               # the ratio also multiplies MF's slope: unbounded it reaches 4 (Fx in a 0.6 rad slide) and 70 (Fy of a
                                       # locked wheel at 0.003 rad), the minor force component near zero, which would make OCD's wheel
                                       # equation stiff. Inside |alpha| <= 0.15 rad, |kappa| <= 0.25 and for straight lock it never binds
                                       # (force exact); beyond, the force stays within 1.3 % (Fx) / 2.5 % (Fy) of the peak (before: 4.4 / 7.1 %)


def camber_dy_factor(t, lean, alpha_c):
    """AC's camber change of the lateral peak friction (SCTM::solve, rustyAC sctm.rs): d_y / (1 + cs DCAMBER_0 - cs^2 DCAMBER_1), cs = -|camber|
    when the wheel leans the way its (cambered) slip angle pushes and +|camber| otherwise; lean and alpha_c in the same (+y) convention."""
    lean = np.asarray(lean, float)
    cs = np.where(np.sign(lean) == np.sign(alpha_c), -np.abs(lean), np.abs(lean))
    dl = cs * t.dcamber0 - cs * cs * t.dcamber1
    dl = np.where(dl <= -1.0, -0.9, dl)
    return np.where(lean == 0.0, 1.0, 1.0 / (dl + 1.0))


def exact_ratios(t, p, sc, fz, alpha, kappa, lean=0.0):
    """r_x, r_y = AC's SCTM force / MF5.2's combined force at load fz, slip angle alpha and slip ratio kappa (arrays), MF with the scale factors
    sc (from `scales`). t: ac_sctm.Sctm. Scaling LMUX and LKX by r_x (LMUY and LKY by r_y) makes MF's force AC's.
    lean (camber, 9 Dec): the wheel's camber as a lean of its top toward +y (alpha's convention: alpha > 0 pushes to +y). AC adds
    sin(lean) CAMBER_GAIN to the slip angle (camber thrust; OCD's MF gets it as its horizontal shift, `camber_shift`) and changes the lateral
    peak friction (`camber_dy_factor`). With lean 0 the ratios are the camber-free ones."""
    fz = np.maximum(np.asarray(fz, float), 1.0)
    alpha = np.asarray(alpha, float)
    shift = np.sin(np.asarray(lean, float)) * t.camber_gain
    ac = alpha + shift
    sgn = np.where(ac >= 0.0, 1.0, -1.0)
    ac = sgn * np.maximum(np.abs(ac), SLIP_FLOOR)
    a_raw = ac - shift
    kappa = np.asarray(kappa, float)
    k = np.where(kappa < 0.0, np.minimum(kappa, -SLIP_FLOOR), np.maximum(kappa, SLIP_FLOOR))
    cf = (3 * 78.125 / t.max_slip(fz)) * t.pressure_cf                  # AC's SCTM::solve, as ac_sctm.Sctm.forces
    kl = np.maximum(k, -0.99999)
    slx, sly = k / (kl + 1), np.tan(np.abs(ac)) / (kl + 1)
    slip = np.hypot(slx, sly)
    fx_ac = t.pure(cf * t.cx_mult, slip) * sc['LMUX'] * fz * np.abs(slx) / slip
    fy_ac = t.pure(cf, slip) * sc['LMUY'] * fz * np.abs(sly) / slip * camber_dy_factor(t, lean, ac)
    fx_mf, fy_mf = mf52.combined(dict(p, **sc), fz, a_raw, k, shift)
    lo, hi = RATIO_CLIP
    return (np.clip(fx_ac / np.maximum(np.abs(fx_mf), 1e-9), lo, hi), np.clip(fy_ac / np.maximum(np.abs(fy_mf), 1e-9), lo, hi))


def camber_shift(t, lean):
    """The camber thrust as a slip angle shift (+y convention): sin(lean) CAMBER_GAIN."""
    return np.sin(np.asarray(lean, float)) * t.camber_gain
