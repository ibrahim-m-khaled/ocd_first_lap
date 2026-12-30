"""Assetto Corsa's tyre torque arm and rolling resistance (tyres.ini of F1MODELL) as the game steps them, for car v3.

The logic is rustyAC's port of acs.exe (github.com/thesupersupersigma/rustyAC, commit e29dd8a, crates/rustyac-physics/src/tyre: vanilla
tyre step, stepRollingResistance, SCTM::solve; src/data/tyres_ini.rs). Nothing is fitted.

What AC does on a wheel, and what OCD does instead:
  torque arm   AC: the tyre force turns the wheel with the loaded radius. Measured in request 003 (the game's TyreLoadedRadius, 10 runs,
               throttle / coast / brake / standstill: mean residual <= 0.003 mm, sd 0.15 mm): RADIUS - load / k_tyre, with no speed
               growth, k_tyre = RATE + (pressure - PRESSURE_STATIC) PRESSURE_SPRING_GAIN (tyres_ini.rs sets the pressure reference to
               PRESSURE_STATIC, 17 psi here). The growth (RADIUS_ANGULAR_K) is in the slip radius only (game, front wheels on the coast:
               v / omega = 0.33478 + 1.97e-5 omega against the file's 0.335 + 1.98e-5). OCD: torque arm = its dynamic radius (RADIUS
               with that growth), the same as its slip radius.
  rolling res. AC: a wheel torque load 0.001 (RR1 v^2 + RR0) pmult (1 + 0.001 nd_slip RR_SLIP pmult) R_live (the slip term above
               20 rad/s, none below 1 rad/s), pmult = (PRESSURE_IDEAL / p - 1) PRESSURE_RR_GAIN + 1. OCD: c_rr load R_dyn.

How car v3 gets AC's wheel law out of OCD without changing OCD (the backend does the scaling):
  OCD's wheel:  I w' = T_drive - T_brake - R_dyn Fx - R_dyn c_rr Fz
  with c_rr = 0, every torque v3 hands OCD (drive, brake + AC's rolling resistance, LSD preload, the kick) and every inertia (wheels,
  engine side) multiplied by k = R_dyn / R_loaded of the axle, OCD integrates
                k I w' = k (T_drive - T_brake - T_rr) - R_dyn Fx   <=>   I w' = T_drive - T_brake - T_rr - R_loaded Fx,
  AC's law. OCD has one inertia per axle, so k is per axle with the axle's mean loaded radius (the left / right difference in loaded
  radius, about 1-2 mm in hard corners, is the one residual).

Inputs from OCD (what OCD does not have, and what is assumed):
  * Tyre load = OCD's vertical tyre force. Taken: the game's TyreLoadedRadius is the arm AC turns the wheel with (status.loaded_radius,
    rustyAC's local_mx).
  * Pressure: OCD has no tyre pressure or temperature. Default 25.64 psi = the game's hot pressure at every start of requests 001 and
    002 (cold 17 psi, blankets, 80 C core); it stays within +-0.5 psi on the straight-line runs. On a full lap it will move: open item.
  * nd_slip (AC's slip / peak slip, SCTM::solve) from OCD's slip ratio and slip angle states and OCD's static camber (as a lean, see
    CAMBER_LEAN_SIGN, confirmed by request 003's laps), with AC's formula and
    tyres.ini numbers: slip = |(sr, tan(sa + sin(camber) CAMBER_GAIN))| / (1 + sr), max_slip = ((load - FZ0) / FZ0) (tan(FLA (1 +
    FLEX_GAIN)) - tan(FLA)) + tan(FLA) scaled by ((u - 1) 0.75 + 1), nd = slip / max_slip (1 + PRESSURE_FLEX_GAIN (p / ideal - 1)).
    u = the pressure part of AC's grip, 1 / (1 + |p - ideal| PRESSURE_D_GAIN); the thermal and wear parts of u are taken as 1 (not
    modelled; request 003's laps: the game's NdSlip is 2-3 % above this formula on all four tyres, a slightly lower grip u). AC uses the previous step's nd_slip; so does this (OCD's last state).
"""
import math
from pathlib import Path

from .ac_powertrain import read_ini

# Camber in nd_slip: AC adds sin(camber) CAMBER_GAIN to the slip angle, so camber acts like slip angle toward the side the wheel's top leans
# (camber thrust). Car v3 passes the camber as that lean toward +y, from OCD's camber_out (negative = top in): x (+1, -1, +1, -1) for
# FL, FR, RL, RR. Confirmed by request 003's lap with AC's default camber (-2.9 / -1.9 deg): NdSlip fits to 2-3 % with this relation and
# to 19-59 % with the other, and with it the camber term adds to the slip of the outer front wheel in 626 of 626 cornering packets.
CAMBER_LEAN_SIGN = (1.0, -1.0, 1.0, -1.0)
GAME_HOT_PRESSURE_PSI = 25.64     # requests 001 / 002: every start, all four tyres (cold 17 psi, blankets)
AXLES = ('front', 'rear')


class TyreData:
    """The numbers of one axle's tyre (compound COMPOUND_DEFAULT INDEX; [FRONT] / [REAR] are index 0, [FRONT_n] index n)."""

    def __init__(self, sec):
        f = lambda k: float(sec[k])  # noqa: E731
        self.radius = f('RADIUS')
        self.rim_radius = f('RIM_RADIUS')
        self.radius_raise_k = f('RADIUS_ANGULAR_K') * 0.001
        self.rate = f('RATE')
        self.rr0, self.rr1, self.rr_slip = f('ROLLING_RESISTANCE_0'), f('ROLLING_RESISTANCE_1'), f('ROLLING_RESISTANCE_SLIP')
        self.pressure_spring_gain = f('PRESSURE_SPRING_GAIN')
        self.pressure_rr_gain = f('PRESSURE_RR_GAIN')
        self.pressure_flex_gain = f('PRESSURE_FLEX_GAIN')
        self.pressure_d_gain = f('PRESSURE_D_GAIN')
        self.ideal = f('PRESSURE_IDEAL')
        self.pressure_ref = f('PRESSURE_STATIC') or 26.0       # tyres_ini.rs: model_data.pressure_ref = PRESSURE_STATIC (0 -> 26)
        self.fz0 = f('FZ0')
        fla = f('FRICTION_LIMIT_ANGLE') or 7.5
        self.max_slip0 = math.tan(math.radians(fla))
        self.max_slip1 = math.tan(math.radians((f('FLEX_GAIN') + 1.0) * fla))
        self.camber_gain = f('CAMBER_GAIN')
        self.combined_factor = float(sec.get('COMBINED_FACTOR', 0.0))


class AcTyres:
    """AC's loaded radius, rolling resistance and nd_slip for the four wheels (FL, FR, RL, RR)."""

    def __init__(self, folder, *, pressure_psi=GAME_HOT_PRESSURE_PSI):
        ini = read_ini(Path(folder) / 'tyres.ini')
        version = int(ini['HEADER']['VERSION'])
        if version < 10:
            raise ValueError(f'tyres.ini VERSION {version}: only VERSION >= 10 (nd_slip rolling resistance, CX_MULT) is ported')
        self.compound = int(ini.get('COMPOUND_DEFAULT', {}).get('INDEX', 0))
        suffix = '' if self.compound == 0 else f'_{self.compound}'
        self.data = {ax: TyreData(ini[f'{ax.upper()}{suffix}']) for ax in AXLES}
        for ax, d in self.data.items():
            if d.combined_factor not in (0.0, 2.0):
                raise ValueError(f'{ax}: COMBINED_FACTOR {d.combined_factor} is not ported (only the default, Euclidean)')
        self.pressure = float(pressure_psi)
        self.out = {}

    def axle(self, i):
        return self.data['front' if i < 2 else 'rear']

    def tyre_rate(self, d):
        return max(0.0, (self.pressure - d.pressure_ref) * d.pressure_spring_gain + d.rate)

    def live_radius(self, d, omega):
        return abs(omega) * d.radius_raise_k + d.radius

    def loaded_radius(self, d, omega, load):
        """The game's TyreLoadedRadius (request 003): RADIUS - load / k_tyre; omega does not enter (no growth)."""
        if load <= 0.0:
            return d.radius
        return d.radius - load / self.tyre_rate(d)

    def nd_slip(self, d, load, sr, sa, camber):
        if load <= 0.0 or (sa == 0.0 and sr == 0.0 and camber == 0.0):
            return 0.0
        p = self.pressure
        sr_lim = sr if sr > -0.99999 else -0.99999
        div = sr_lim + 1.0
        sx = sr / div
        sy = math.tan(math.sin(camber) * d.camber_gain + sa) / div
        slip = math.hypot(sx, sy)
        u = 1.0 / (abs(p - d.ideal) * d.pressure_d_gain + 1.0)
        max_slip = ((load - d.fz0) / d.fz0) * (d.max_slip1 - d.max_slip0) + d.max_slip0
        max_slip *= (u - 1.0) * 0.75 + 1.0
        return slip / max_slip * (d.pressure_flex_gain * (p / d.ideal - 1.0) + 1.0)

    def rolling_resistance(self, d, omega, load, nd):
        """The magnitude of AC's rolling-resistance torque [N m] (it opposes the rotation)."""
        w = abs(omega)
        if w <= 1.0 or load <= 0.0:
            return 0.0
        r = self.live_radius(d, omega)
        pm = (d.ideal / self.pressure - 1.0) * d.pressure_rr_gain + 1.0
        v = r * w
        res = (v * v * d.rr1 + d.rr0) * pm
        if w > 20.0:
            res *= min(1.0, max(0.0, nd)) * d.rr_slip * pm * 0.001 + 1.0
        return load * 0.001 * res * r

    def step(self, omega, load, sr, sa, camber, r_dyn):
        """Per wheel lists (FL, FR, RL, RR). Returns (k_front, k_rear, rr_torque[4]): k = r_dyn / mean loaded radius of the axle."""
        rl, rr, nd = [], [], []
        for i in range(4):
            d = self.axle(i)
            n = self.nd_slip(d, load[i], sr[i], sa[i], camber[i])
            nd.append(n)
            rl.append(self.loaded_radius(d, omega[i], load[i]))
            rr.append(self.rolling_resistance(d, omega[i], load[i], n))
        k_f = 0.5 * (r_dyn[0] + r_dyn[1]) / (0.5 * (rl[0] + rl[1]))
        k_r = 0.5 * (r_dyn[2] + r_dyn[3]) / (0.5 * (rl[2] + rl[3]))
        self.out = {'k_front': k_f, 'k_rear': k_r, 'loaded_radius': rl, 'rr_Nm': rr, 'nd_slip': nd}
        return k_f, k_r, rr
