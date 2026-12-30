"""Car v3's per-step tyre-force scale factors (backend._v3_tyre_force_scales with tyre_force_exact and camber) for all four wheels in one
pass. Same formulas, same operation order and the same numpy functions as ac_tyre_force.scales / exact_ratios / camber_dy_factor /
camber_shift and mf52.combined / fx0 / fy0 / ac_sctm.Sctm.pure; only the per-call coefficient lookups (mf52._g: ~140 dict lookups and
numpy conversions per axle per step) and the per-axle split are gone: every fixed coefficient is read once into a per-wheel array
[front, front, rear, rear]. Element-wise numpy arithmetic gives the same result per element as before (checked bit for bit:
tests/test_tyre_fast.py). 12 Dec 2026: speed only, no physics change."""
import numpy as np

from .ac_tyre_force import RATIO_CLIP, SLIP_FLOOR

_NAMES = ('LMUY', 'LKY', 'LMUX', 'LKX', 'PHY1')


class TyreForceFast:
    def __init__(self, tf, mf_prefix, wheels):
        """tf: backend.v3_tf {'front': (mf, Sctm), 'rear': (mf, Sctm)}; mf_prefix + wheel + '.' + name are OCD's parameter keys."""
        ax = [tf['front'], tf['front'], tf['rear'], tf['rear']]

        def col(f):
            return np.array([f(mf, t) for mf, t in ax], float)

        def g(k, d=0.0):                            # mf52._g on the fitted set (the four live factors come from the step)
            return col(lambda mf, t: float(mf.get(k, d)))

        self.keys = [[mf_prefix + w + '.' + n for n in _NAMES] for w in wheels]
        # Sctm
        self.u = col(lambda mf, t: t.u)
        self.ss = col(lambda mf, t: t.ss)
        self.dy_ref, self.dx_ref = col(lambda mf, t: t.dy_ref), col(lambda mf, t: t.dx_ref)
        self.t_fz0 = col(lambda mf, t: t.fz0)
        self.ls_y1, self.ls_x1 = col(lambda mf, t: t.ls_y - 1), col(lambda mf, t: t.ls_x - 1)
        self.brake_dx = col(lambda mf, t: t.brake_dx)
        self.ms_d, self.ms0 = col(lambda mf, t: t.ms1 - t.ms0), col(lambda mf, t: t.ms0)
        self.u_ms = col(lambda mf, t: (t.u - 1) * 0.75 + 1)
        self.pressure_cf, self.cx_mult = col(lambda mf, t: t.pressure_cf), col(lambda mf, t: t.cx_mult)
        self.falloff_speed, self.asy = col(lambda mf, t: t.falloff_speed), col(lambda mf, t: t.asy)
        self.one_asy = col(lambda mf, t: 1 - t.asy)
        self.camber_gain = col(lambda mf, t: t.camber_gain)
        self.dc0, self.dc1 = col(lambda mf, t: t.dcamber0), col(lambda mf, t: t.dcamber1)
        # scales
        self.ky3 = col(lambda mf, t: mf.get('KY_FACTOR', 1.0) * 3.0)
        self.kx3 = col(lambda mf, t: mf.get('KX_FACTOR', 1.0) * 3.0)
        self.kml_fz0 = col(lambda mf, t: mf['FNOMIN'] * mf.get('LFZO', 1.0))
        self.kml_a = col(lambda mf, t: abs(mf['PKY1']) * (mf['FNOMIN'] * mf.get('LFZO', 1.0)))
        self.kml_pky4, self.kml_den = col(lambda mf, t: mf['PKY4']), col(lambda mf, t: mf['PKY2'] * (mf['FNOMIN'] * mf.get('LFZO', 1.0)))
        # mf52 (fixed coefficients; LMUY / LKY / LMUX / LKX are live)
        self.fz0 = g('FNOMIN') * g('LFZO', 1)
        for k, d in (('RBX1', 0.), ('RBX2', 0.), ('LXAL', 1), ('RCX1', 0.), ('REX1', 0.), ('REX2', 0.), ('RHX1', 0.), ('RBY1', 0.),
                     ('RBY2', 0.), ('RBY3', 0.), ('LYKA', 1), ('RCY1', 0.), ('REY1', 0.), ('REY2', 0.), ('RHY1', 0.), ('RHY2', 0.),
                     ('PDY1', 0.), ('PDY2', 0.), ('RVY1', 0.), ('RVY2', 0.), ('RVY4', 0.), ('RVY5', 0.), ('RVY6', 0.), ('LVYKA', 1),
                     ('PHX1', 0.), ('PHX2', 0.), ('LHX', 1), ('PCX1', 0.), ('LCX', 1), ('PDX1', 0.), ('PDX2', 0.), ('PEX1', 0.),
                     ('PEX2', 0.), ('PEX3', 0.), ('PEX4', 0.), ('LEX', 1), ('PKX1', 0.), ('PKX2', 0.), ('PKX3', 0.), ('PVX1', 0.),
                     ('PVX2', 0.), ('LVX', 1), ('PHY1', 0.), ('PHY2', 0.), ('LHY', 1), ('PCY1', 0.), ('LCY', 1), ('PEY1', 0.),
                     ('PEY2', 0.), ('PEY3', 0.), ('LEY', 1), ('PKY1', 0.), ('PKY4', 2.0), ('PKY2', 0.), ('PVY1', 0.), ('PVY2', 0.),
                     ('LVY', 1)):
            setattr(self, k, g(k, d))
        for k in ('LMUY', 'LKY', 'LMUX', 'LKX'):     # the fitted set's own values are overridden by the step's (dict(p, **sc))
            setattr(self, '_fit_' + k, g(k, 1))
        self.absPKY1 = np.abs(self.PKY1)

    # ---- ac_sctm.Sctm -------------------------------------------------------------------------------------------------------------
    def _max_slip(self, fz):
        return (((fz - self.t_fz0) / self.t_fz0) * self.ms_d + self.ms0) * self.u_ms

    def _pure(self, cf, slip):
        k = cf * 2 * 0.0064
        peak = 1 / (k / 3)
        nd = slip / peak
        below = (1 - nd) ** 2 * k * slip + (3 - 2 * nd) * nd ** 2
        above = (1 / ((slip - peak) * self.falloff_speed + 1)) * self.one_asy + self.asy
        return np.where(slip <= peak, below, above)

    # ---- mf52 ---------------------------------------------------------------------------------------------------------------------
    def _fy0(self, fz, alpha, LMUY, LKY):
        fz0 = self.fz0
        dfz = (fz - fz0) / fz0
        shy = (self.PHY1 + self.PHY2 * dfz) * self.LHY
        ay = alpha + shy
        cy = self.PCY1 * self.LCY
        muy = (self.PDY1 + self.PDY2 * dfz) * LMUY
        dy = muy * fz
        ey = (self.PEY1 + self.PEY2 * dfz) * (1 - (self.PEY3) * np.sign(ay)) * self.LEY
        ey = np.minimum(ey, 1.0)
        kya = self.absPKY1 * fz0 * np.sin(self.PKY4 * np.arctan(fz / (self.PKY2 * fz0))) * LKY
        by = kya / (cy * dy)
        svy = fz * (self.PVY1 + self.PVY2 * dfz) * self.LVY * LMUY
        return dy * np.sin(cy * np.arctan(by * ay - ey * (by * ay - np.arctan(by * ay)))) + svy

    def _fx0(self, fz, kappa, LMUX, LKX):
        fz0 = self.fz0
        dfz = (fz - fz0) / fz0
        shx = (self.PHX1 + self.PHX2 * dfz) * self.LHX
        kx = kappa + shx
        cx = self.PCX1 * self.LCX
        mux = (self.PDX1 + self.PDX2 * dfz) * LMUX
        dx = mux * fz
        ex = (self.PEX1 + self.PEX2 * dfz + self.PEX3 * dfz ** 2) * (1 - self.PEX4 * np.sign(kx)) * self.LEX
        ex = np.minimum(ex, 1.0)
        kxk = fz * (self.PKX1 + self.PKX2 * dfz) * np.exp(self.PKX3 * dfz) * LKX
        bx = kxk / (cx * dx)
        svx = fz * (self.PVX1 + self.PVX2 * dfz) * self.LVX * LMUX
        return dx * np.sin(cx * np.arctan(bx * kx - ex * (bx * kx - np.arctan(bx * kx)))) + svx

    def _combined(self, fz, alpha, kappa, shift, LMUY, LKY, LMUX, LKX):
        fz0 = self.fz0
        dfz = (fz - fz0) / fz0
        bxa = self.RBX1 * np.cos(np.arctan(self.RBX2 * kappa)) * self.LXAL
        cxa = self.RCX1; exa = self.REX1 + self.REX2 * dfz
        shxa = self.RHX1
        a_s = alpha + shxa
        gxa = np.cos(cxa * np.arctan(bxa * a_s - exa * (bxa * a_s - np.arctan(bxa * a_s)))) / np.cos(cxa * np.arctan(bxa * shxa - exa * (bxa * shxa - np.arctan(bxa * shxa))))
        byk = self.RBY1 * np.cos(np.arctan(self.RBY2 * (alpha - self.RBY3))) * self.LYKA
        cyk = self.RCY1; eyk = self.REY1 + self.REY2 * dfz
        shyk = self.RHY1 + self.RHY2 * dfz
        ks = kappa + shyk
        gyk = np.cos(cyk * np.arctan(byk * ks - eyk * (byk * ks - np.arctan(byk * ks)))) / np.cos(cyk * np.arctan(byk * shyk - eyk * (byk * shyk - np.arctan(byk * shyk))))
        muy = (self.PDY1 + self.PDY2 * dfz) * LMUY
        dvyk = muy * fz * (self.RVY1 + self.RVY2 * dfz) * np.cos(np.arctan(self.RVY4 * alpha))
        svyk = dvyk * np.sin(self.RVY5 * np.arctan(self.RVY6 * kappa)) * self.LVYKA
        return gxa * self._fx0(fz, kappa, LMUX, LKX), gyk * self._fy0(fz, alpha + shift, LMUY, LKY) + svyk

    # ---- the step -----------------------------------------------------------------------------------------------------------------
    def scales(self, load, sr, sa, speed, lean):
        """OCD parameter dict {key: float} as backend._v3_tyre_force_scales(load, sr, sa, speed, lean) with tyre_force_exact."""
        fz_in = np.array(load, float)
        k = np.array(sr, float)
        sa_s = np.array(sa, float)
        a = np.abs(sa_s)
        slide = speed * np.hypot(np.sin(a), np.cos(a) * k)
        # ac_tyre_force.scales
        fz = np.maximum(fz_in, 1.0)
        div = slide * self.ss + 1.0
        dy = self.u * (self.dy_ref * (fz / self.t_fz0) ** self.ls_y1) / div
        dx = self.u * (self.dx_ref * (fz / self.t_fz0) ** self.ls_x1) * np.where(k < 0.0, self.brake_dx, 1.0) / div
        peak_y = self._max_slip(fz) / self.pressure_cf
        peak_x = peak_y / self.cx_mult
        kml = self.kml_a * np.sin(self.kml_pky4 * np.arctan(fz / self.kml_den))
        LMUY, LKY, LMUX, LKX = dy, self.ky3 / peak_y * dy * fz / kml, dx, self.kx3 / peak_x * dx
        # ac_tyre_force.exact_ratios (fz is the same max(load, 1))
        ln = np.array(lean, float)
        alpha = sa_s
        shift = np.sin(ln) * self.camber_gain
        ac = alpha + shift
        sgn = np.where(ac >= 0.0, 1.0, -1.0)
        ac = sgn * np.maximum(np.abs(ac), SLIP_FLOOR)
        a_raw = ac - shift
        kk = np.where(k < 0.0, np.minimum(k, -SLIP_FLOOR), np.maximum(k, SLIP_FLOOR))
        cf = (3 * 78.125 / self._max_slip(fz)) * self.pressure_cf
        kl = np.maximum(kk, -0.99999)
        slx, sly = kk / (kl + 1), np.tan(np.abs(ac)) / (kl + 1)
        slip = np.hypot(slx, sly)
        cs = np.where(np.sign(ln) == np.sign(ac), -np.abs(ln), np.abs(ln))
        dl = cs * self.dc0 - cs * cs * self.dc1
        dl = np.where(dl <= -1.0, -0.9, dl)
        cdy = np.where(ln == 0.0, 1.0, 1.0 / (dl + 1.0))
        fx_ac = self._pure(cf * self.cx_mult, slip) * LMUX * fz * np.abs(slx) / slip
        fy_ac = self._pure(cf, slip) * LMUY * fz * np.abs(sly) / slip * cdy
        fx_mf, fy_mf = self._combined(fz, a_raw, kk, shift, LMUY, LKY, LMUX, LKX)
        lo, hi = RATIO_CLIP
        rx = np.clip(fx_ac / np.maximum(np.abs(fx_mf), 1e-9), lo, hi)
        ry = np.clip(fy_ac / np.maximum(np.abs(fy_mf), 1e-9), lo, hi)
        vals = (LMUY * ry, LKY * ry, LMUX * rx, LKX * rx)
        sh = np.sin(ln) * self.camber_gain                     # ac_tyre_force.camber_shift
        phy1 = (-sh[0], sh[1], -sh[2], sh[3])                  # OCD's MF takes the right wheels' slip mirrored
        q = {}
        for i in range(4):
            kk_ = self.keys[i]
            q[kk_[0]] = float(vals[0][i]); q[kk_[1]] = float(vals[1][i]); q[kk_[2]] = float(vals[2][i]); q[kk_[3]] = float(vals[3][i])
            q[kk_[4]] = float(phy1[i])
        return q


# ---- scalar version (12 Dec): the same per-wheel arithmetic in plain Python floats ---------------------------------------------------
# Python's math.sin / cos / tan / atan / exp and float ** float call the same C library as numpy's float64 loops (checked bit for bit on
# 500k values); x ** 2 is numpy's square (x * x), not pow; hypot is numpy's own (np.hypot), since math.hypot uses another algorithm.
# Any division by zero (numpy: inf / nan) falls back to the array code for that step. Selected by TyreForceFast.scales_fast.
import math as _m

_sin, _cos, _tan, _atan, _exp = _m.sin, _m.cos, _m.tan, _m.atan, _m.exp
_hyp = np.hypot


def _sign(x):
    return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else (0.0 if x == 0.0 else x))


def _mx(a, b):                       # np.maximum (NaN propagates)
    if a != a:
        return a
    if b != b:
        return b
    return a if a > b else b


def _minimum(a, b):
    if a != a:
        return a
    if b != b:
        return b
    return a if a < b else b


def _wheel_consts(o, i):
    names = ('u', 'ss', 'dy_ref', 'dx_ref', 't_fz0', 'ls_y1', 'ls_x1', 'brake_dx', 'ms_d', 'ms0', 'u_ms', 'pressure_cf', 'cx_mult',
             'falloff_speed', 'asy', 'one_asy', 'camber_gain', 'dc0', 'dc1', 'ky3', 'kx3', 'kml_a', 'kml_pky4', 'kml_den', 'fz0',
             'RBX1', 'RBX2', 'LXAL', 'RCX1', 'REX1', 'REX2', 'RHX1', 'RBY1', 'RBY2', 'RBY3', 'LYKA', 'RCY1', 'REY1', 'REY2', 'RHY1', 'RHY2',
             'PDY1', 'PDY2', 'RVY1', 'RVY2', 'RVY4', 'RVY5', 'RVY6', 'LVYKA', 'PHX1', 'PHX2', 'LHX', 'PCX1', 'LCX', 'PDX1', 'PDX2', 'PEX1',
             'PEX2', 'PEX3', 'PEX4', 'LEX', 'PKX1', 'PKX2', 'PKX3', 'PVX1', 'PVX2', 'LVX', 'PHY1', 'PHY2', 'LHY', 'PCY1', 'LCY', 'PEY1',
             'PEY2', 'PEY3', 'LEY', 'absPKY1', 'PKY4', 'PKY2', 'PVY1', 'PVY2', 'LVY')
    return {n: float(getattr(o, n)[i]) for n in names}


def _wheel(c, fz_in, k, sa_s, speed, ln):
    """One wheel: (LMUY r_y, LKY r_y, LMUX r_x, LKX r_x, camber shift sin(lean) CAMBER_GAIN), as TyreForceFast.scales element-wise."""
    a = abs(sa_s)
    slide = speed * float(_hyp(_sin(a), _cos(a) * k))
    fz = _mx(fz_in, 1.0)
    div = slide * c['ss'] + 1.0
    dy = c['u'] * (c['dy_ref'] * (fz / c['t_fz0']) ** c['ls_y1']) / div
    dx = c['u'] * (c['dx_ref'] * (fz / c['t_fz0']) ** c['ls_x1']) * (c['brake_dx'] if k < 0.0 else 1.0) / div
    ms = (((fz - c['t_fz0']) / c['t_fz0']) * c['ms_d'] + c['ms0']) * c['u_ms']
    peak_y = ms / c['pressure_cf']
    peak_x = peak_y / c['cx_mult']
    kml = c['kml_a'] * _sin(c['kml_pky4'] * _atan(fz / c['kml_den']))
    LMUY, LKY, LMUX, LKX = dy, c['ky3'] / peak_y * dy * fz / kml, dx, c['kx3'] / peak_x * dx
    shift = _sin(ln) * c['camber_gain']
    ac = sa_s + shift
    sgn = 1.0 if ac >= 0.0 else -1.0
    ac = sgn * _mx(abs(ac), SLIP_FLOOR)
    a_raw = ac - shift
    kk = _minimum(k, -SLIP_FLOOR) if k < 0.0 else _mx(k, SLIP_FLOOR)
    cf = (3 * 78.125 / ms) * c['pressure_cf']
    kl = _mx(kk, -0.99999)
    slx, sly = kk / (kl + 1), _tan(abs(ac)) / (kl + 1)
    slip = float(_hyp(slx, sly))
    sl, sa_ = _sign(ln), _sign(ac)
    cs = -abs(ln) if sl == sa_ else abs(ln)
    dl = cs * c['dc0'] - cs * cs * c['dc1']
    dl = -0.9 if dl <= -1.0 else dl
    cdy = 1.0 if ln == 0.0 else 1.0 / (dl + 1.0)

    def pure(cfv):
        kp = cfv * 2 * 0.0064
        peak = 1 / (kp / 3)
        nd = slip / peak
        if slip <= peak:
            t1 = 1 - nd
            return t1 * t1 * kp * slip + (3 - 2 * nd) * (nd * nd)
        return (1 / ((slip - peak) * c['falloff_speed'] + 1)) * c['one_asy'] + c['asy']

    fx_ac = pure(cf * c['cx_mult']) * LMUX * fz * abs(slx) / slip
    fy_ac = pure(cf) * LMUY * fz * abs(sly) / slip * cdy
    # mf52.combined(fz, a_raw, kk, shift)
    fz0 = c['fz0']
    dfz = (fz - fz0) / fz0
    alpha, kappa = a_raw, kk
    bxa = c['RBX1'] * _cos(_atan(c['RBX2'] * kappa)) * c['LXAL']
    cxa = c['RCX1']; exa = c['REX1'] + c['REX2'] * dfz
    shxa = c['RHX1']
    a_s = alpha + shxa
    gxa = _cos(cxa * _atan(bxa * a_s - exa * (bxa * a_s - _atan(bxa * a_s)))) / _cos(cxa * _atan(bxa * shxa - exa * (bxa * shxa - _atan(bxa * shxa))))
    byk = c['RBY1'] * _cos(_atan(c['RBY2'] * (alpha - c['RBY3']))) * c['LYKA']
    cyk = c['RCY1']; eyk = c['REY1'] + c['REY2'] * dfz
    shyk = c['RHY1'] + c['RHY2'] * dfz
    ks = kappa + shyk
    gyk = _cos(cyk * _atan(byk * ks - eyk * (byk * ks - _atan(byk * ks)))) / _cos(cyk * _atan(byk * shyk - eyk * (byk * shyk - _atan(byk * shyk))))
    muy_c = (c['PDY1'] + c['PDY2'] * dfz) * LMUY
    dvyk = muy_c * fz * (c['RVY1'] + c['RVY2'] * dfz) * _cos(_atan(c['RVY4'] * alpha))
    svyk = dvyk * _sin(c['RVY5'] * _atan(c['RVY6'] * kappa)) * c['LVYKA']
    # fx0(fz, kappa)
    shx = (c['PHX1'] + c['PHX2'] * dfz) * c['LHX']
    kx = kappa + shx
    cx = c['PCX1'] * c['LCX']
    mux = (c['PDX1'] + c['PDX2'] * dfz) * LMUX
    dxm = mux * fz
    ex = (c['PEX1'] + c['PEX2'] * dfz + c['PEX3'] * (dfz * dfz)) * (1 - c['PEX4'] * _sign(kx)) * c['LEX']
    ex = _minimum(ex, 1.0)
    kxk = fz * (c['PKX1'] + c['PKX2'] * dfz) * _exp(c['PKX3'] * dfz) * LKX
    bx = kxk / (cx * dxm)
    svx = fz * (c['PVX1'] + c['PVX2'] * dfz) * c['LVX'] * LMUX
    fx0 = dxm * _sin(cx * _atan(bx * kx - ex * (bx * kx - _atan(bx * kx)))) + svx
    # fy0(fz, alpha + shift)
    al = alpha + shift
    shy = (c['PHY1'] + c['PHY2'] * dfz) * c['LHY']
    ay = al + shy
    cy = c['PCY1'] * c['LCY']
    muy = (c['PDY1'] + c['PDY2'] * dfz) * LMUY
    dym = muy * fz
    ey = (c['PEY1'] + c['PEY2'] * dfz) * (1 - (c['PEY3']) * _sign(ay)) * c['LEY']
    ey = _minimum(ey, 1.0)
    kya = c['absPKY1'] * fz0 * _sin(c['PKY4'] * _atan(fz / (c['PKY2'] * fz0))) * LKY
    by = kya / (cy * dym)
    svy = fz * (c['PVY1'] + c['PVY2'] * dfz) * c['LVY'] * LMUY
    fy0 = dym * _sin(cy * _atan(by * ay - ey * (by * ay - _atan(by * ay)))) + svy
    fx_mf, fy_mf = gxa * fx0, gyk * fy0 + svyk
    lo, hi = RATIO_CLIP
    rx = _minimum(_mx(fx_ac / _mx(abs(fx_mf), 1e-9), lo), hi)
    ry = _minimum(_mx(fy_ac / _mx(abs(fy_mf), 1e-9), lo), hi)
    return LMUY * ry, LKY * ry, LMUX * rx, LKX * rx, _sin(ln) * c['camber_gain']


def _scales_fast(self, load, sr, sa, speed, lean):
    if self._consts is None:
        self._consts = [_wheel_consts(self, i) for i in range(4)]
    try:
        out = [_wheel(self._consts[i], float(load[i]), float(sr[i]), float(sa[i]), float(speed), float(lean[i])) for i in range(4)]
    except (ZeroDivisionError, ValueError, OverflowError):     # numpy would give inf / nan: take the array code
        return self.scales(load, sr, sa, speed, lean)
    q = {}
    for i in range(4):
        kk_, v = self.keys[i], out[i]
        q[kk_[0]] = v[0]; q[kk_[1]] = v[1]; q[kk_[2]] = v[2]; q[kk_[3]] = v[3]
        q[kk_[4]] = -v[4] if i in (0, 2) else v[4]
    return q


TyreForceFast._consts = None
TyreForceFast.scales_fast = _scales_fast
