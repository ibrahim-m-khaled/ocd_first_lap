"""Assetto Corsa's tyre force model (SCTM) for car v3's tyre fit: a port of rustyAC (commit e29dd8a) crates/rustyac-physics/src/tyre/sctm.rs
VanillaSctm::solve with the tyres_ini.rs loader, at camber 0 and no grain / blister. Vectorised; alpha (rad) >= 0 and kappa (slip ratio)
give the force magnitudes along the slips; kappa < 0 (braking) multiplies the longitudinal peak by BRAKE_DX_MOD + 1 as AC does.
Grip u = thermal x 1 / (1 + |p - PRESSURE_IDEAL| PRESSURE_D_GAIN) (Tyre::getCorrectedD): thermal 0.99 = tcurves-soft.lut near the 80 C
core of requests 001-003 (practical temperature = core + (patch - core) / 4; the patch is not logged); with it AC's nd_slip formula
meets the game's NdSlip (request 003 laps: the game was 2-3 % above u = 1)."""
import math
from pathlib import Path

import numpy as np

from .ac_powertrain import read_ini

class Sctm:
    def __init__(self, folder, axle, *, pressure=25.64, thermal=0.99, grip_mod=1.0):
        ini = read_ini(Path(folder) / 'tyres.ini')
        idx = int(ini['COMPOUND_DEFAULT']['INDEX'])
        s = ini[f'{axle.upper()}' + ('' if idx == 0 else f'_{idx}')]
        f = lambda k: float(s[k])
        self.fz0 = f('FZ0'); self.dy_ref = f('DY_REF'); self.dx_ref = f('DX_REF'); self.ls_y = f('LS_EXPY'); self.ls_x = f('LS_EXPX')
        fla = f('FRICTION_LIMIT_ANGLE') or 7.5
        self.ms0 = math.tan(math.radians(fla)); self.ms1 = math.tan(math.radians((f('FLEX_GAIN') + 1) * fla))
        self.asy = f('FALLOFF_LEVEL'); self.falloff_speed = f('FALLOFF_SPEED'); self.ss = f('SPEED_SENSITIVITY')
        self.cx_mult = f('CX_MULT'); b = f('BRAKE_DX_MOD'); self.brake_dx = 1.0 if b == 0 else 1.0 + b
        self.p = pressure; self.ideal = f('PRESSURE_IDEAL')
        self.pressure_cf = f('PRESSURE_FLEX_GAIN') * (pressure / self.ideal - 1) + 1
        self.u = thermal / (abs(pressure - self.ideal) * f('PRESSURE_D_GAIN') + 1) * grip_mod
        self.combined_factor = float(s.get('COMBINED_FACTOR', 0) or 0)
        self.camber_gain = float(s.get('CAMBER_GAIN', 0) or 0)         # camber: SCTM::solve (rustyAC sctm.rs, see camber_terms)
        self.dcamber0 = float(s.get('DCAMBER_0', 0) or 0)
        self.dcamber1 = float(s.get('DCAMBER_1', 0) or 0)
        if s.get('DCAMBER_LUT'):
            raise NotImplementedError('DCAMBER_LUT (this car has none)')

    def mu_y(self, fz):
        return self.dy_ref * (np.asarray(fz, float) / self.fz0) ** (self.ls_y - 1)

    def mu_x(self, fz):
        return self.dx_ref * (np.asarray(fz, float) / self.fz0) ** (self.ls_x - 1)

    def max_slip(self, fz):
        return (((fz - self.fz0) / self.fz0) * (self.ms1 - self.ms0) + self.ms0) * ((self.u - 1) * 0.75 + 1)

    def pure(self, cf, slip):
        k = cf * 2 * 0.0064
        peak = 1 / (k / 3)
        nd = slip / peak
        below = (1 - nd) ** 2 * k * slip + (3 - 2 * nd) * nd ** 2
        above = (1 / ((slip - peak) * self.falloff_speed + 1)) * (1 - self.asy) + self.asy
        return np.where(slip <= peak, below, above)

    def forces(self, fz, alpha, kappa, speed=45.0):
        fz, alpha, kappa = np.broadcast_arrays(np.asarray(fz, float), np.asarray(alpha, float), np.asarray(kappa, float))
        dy = self.u * self.mu_y(fz); dx = self.u * self.mu_x(fz)
        dx = np.where(kappa < 0, dx * self.brake_dx, dx)
        sy = speed * np.sin(alpha); sx = np.cos(alpha) * speed * kappa
        div = np.sqrt(sy ** 2 + sx ** 2) * self.ss + 1
        dy = dy / div; dx = dx / div
        cf = (3 * 78.125 / self.max_slip(fz)) * self.pressure_cf
        kl = np.maximum(kappa, -0.99999)
        slx = kappa / (kl + 1); sly = np.tan(alpha) / (kl + 1)
        slip = np.hypot(slx, sly)
        slip_s = np.where(slip > 0, slip, 1e-12)
        fx = self.pure(cf * self.cx_mult, slip_s) * dx * fz * (slx / slip_s)
        fy = self.pure(cf, slip_s) * dy * fz * (sly / slip_s)
        return fx, fy
