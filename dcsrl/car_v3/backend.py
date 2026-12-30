"""Car v3 backend: rlsetup.ac's AcSetupBackend (the v2 car: chassis, tyres, aero, setup translation, brakes) with AC's powertrain
(dcsrl.car_v3.ac_powertrain) in place of the v2 powertrain, stepped at OCD's 500 Hz, and AC's start after a teleport.

Paddles: by default the harness's shift rule (dcsrl.ac.runner.OcdGearbox, the class the game runs with) decides once per control step from
the state at its start, and a press lasts that control step, as with the game's 25 Hz commands; a caller that sends its own paddles (the
fake AC through the same harness) uses `set_paddles` instead.
Start (`reset`), as AC's Car::forcePosition: engine, gearbox input and turbo spin at 0, neutral, full ERS battery and lap energy; the autoclutch
value and the controller values (turbo, ERS) carry over from the previous start, as in the game (they start at 0 when the backend is created,
as at a game launch). start_wheels 'rolling' (default): OCD's free-rolling wheel speeds; 'zero': the four wheels start at 0 rad/s as AC's
teleport leaves them. OCD adds up to 15 x the wheel inertia below 20 rad/s (its low-speed integration aid): with it a zero-wheel start lost
about 7 m/s (7 Dec); with wheel_inertia_aid 'ac' (the aid cancelled from AID_CANCEL_V[1]) a start at 30 m/s follows the game's within about
0.5 m/s from 0.6 s on (9 Dec). Below AID_CANCEL_V[1] the aid stays, so 'zero' starts slower starts with rolling wheels.
A gear going in moves the wheels at once in AC; here that jump is delivered as axle torque over the next steps, never more than
KICK_AXLE_TORQUE_CAP in total on the axle (or the drive torque if larger), because OCD's LSD friction grows with the axle torque and one
2 ms step of the whole impulse would drive it past what its integrator takes.
Aero (aero 'ac', default): AC's wing model (dcsrl.car_v3.ac_aero) every step from OCD's body state, applied as OCD's external force and
torque at the CG; OCD's own ride-height aero is zeroed (its static ride heights stay, so OCD still reports ride heights). aero 'ocd': the v2
fit (OCD's polynomial and constant drag), for comparison.
Tyre (tyre 'ac', default): AC's wheel law (dcsrl.car_v3.ac_tyre): the tyre force turns the wheel with AC's loaded radius and AC's rolling
resistance acts on it, and OCD's tyre spring takes AC's tyre rate (RATE + pressure law). OCD's rolling resistance is zeroed and AC's is
added to the brake torque; every torque and inertia handed to OCD is
multiplied by k = OCD's dynamic radius / AC's loaded radius of the axle, which makes OCD's wheel equation AC's (see ac_tyre). The kick and
the powertrain work in true units; only what goes into OCD is scaled. tyre 'ocd': OCD's own (v2: unloaded radius, c_rr 0.0041).
"""
import json
import math
import os

import numpy as np

from ocd_lap.backend import DT

from .ac_aero import AcAero
from .ac_powertrain import Drivetrain, RPM_PER_RADPS
from . import ac_tyre_force
from .ac_sctm import Sctm
from .ac_tyre import CAMBER_LEAN_SIGN, GAME_HOT_PRESSURE_PSI, AcTyres

KICK_AXLE_TORQUE_CAP = 9000.0
# AC's LSD (drivetrain.rs step2WD) gives each driven wheel +-lock/2 when the two slip and holds them together while |torque difference|
# <= lock; OCD's (drivetrain_rwd_lsd_eqns.cpp) gives each wheel +-tanh(omega_diff) x max(preload, lock_x x axle torque), i.e. holds up to
# twice that. So OCD's preload and ramps are AC's / 2. (OCD's tanh of the speed difference in rad/s makes it softer near lock than AC's
# locked state below 0.1 rad/s; that stays.)
OCD_PER_AC_LSD = 0.5
_LSD = ('drivetrain.LSD_preload', 'drivetrain.LSD_lock_drive', 'drivetrain.LSD_lock_coast')
DEFAULTS = {'ambient_c': 12.0, 'start_wheels': 'rolling', 'paddles': 'rule', 'aero': 'ac', 'tyre': 'ac',
            'tyre_pressure_psi': GAME_HOT_PRESSURE_PSI, 'tyre_force': 'ac', 'tyre_force_mf': 'configs/car_v3_tyre_mf.json', 'road': None,
            'aero_attitude_offset_rad': 0.0, 'aero_cog_offset_m': 0.0, 'tyre_force_exact': False,
            'wheel_inertia_aid': 'ocd', 'roll_centres_m': None, 'steering': None, 'camber': None, 'lsd_lock': None}
AID_CANCEL_V = (10.0, 15.0)          # wheel_inertia_aid 'ac': OCD's low-speed aid kept below 10 m/s car speed, cancelled from 15 m/s, linear between
def cancel_aid(omega, speed, i_f, i_r):
    """wheel_inertia_aid 'ac'. OCD adds 15 I_wheel_rear c, c = max(0, 1 - mean wheel speed / 20 rad/s), to every wheel's inertia (its
    low-speed integration aid, drivetrain_rwd_lsd_eqns.cpp). AC has none: when the wheels lock at speed the aid slows them down (in full
    braking from 50 m/s v3's fronts hung at slip -0.6, the game's locked at 0.7 s). From AID_CANCEL_V[1] car speed the inertias handed to
    OCD (i_f, i_r: the wanted ones) are chosen so that, with the aid OCD adds, every wheel turns with the wanted inertia:
    I_r' (1 + 15 c) = I_r and I_f' + 15 c I_r' = I_f, which leaves the rear axle (2 I_r' (1 + 15 c) + engine) and the differential exact.
    Below AID_CANCEL_V[0] the aid stays (OCD's free-rolling wheels need it at low speed), linear between. Returns (I_f', I_r', the aid
    left in rear wheel inertias)."""
    c = max(0.0, 1.0 - sum(omega) / 4.0 / 20.0)
    lo, hi = AID_CANCEL_V
    b = min(1.0, max(0.0, (speed - lo) / (hi - lo)))
    keep = (1.0 - b) * 15.0 * c
    ir = i_r * (1.0 + keep) / (1.0 + 15.0 * c)
    i_front = i_f + keep * i_r - 15.0 * c * ir
    if i_front < 0.01 * i_f:                                      # cannot happen with this car's inertias (at least 0.019 i_f)
        raise RuntimeError(f'wheel_inertia_aid: front inertia {i_front} at c {c}')
    return i_front, ir, keep


def roll_centre_warp(p, k_tyre_f, k_tyre_r, h_rc_f, h_rc_r):
    """roll_centres_m (9 Dec): AC's double wishbones give each axle its own roll centre (front 0.171 m, rear 0.119 m from the hard points);
    OCD has one height for both (the mean, 0.145 m), so its front axle took too little of the lateral load transfer (Monza, request 004's
    Parabolica at 48 m/s: game 0.649 of it on the front axle, v3 0.568). The difference the two roll centres make, per axle
    dF_a (left - right) = -2 F_a (h_a - h_ocd) / b_a, F_a = the axle's share of m a_y (l_other / L), is put in through OCD's road height
    under each wheel as a warp (FL +z, FR -z, RL -z, RR +z): the setup's springs and bars stay as translated. A warp z moves
    G_a z across each axle, G from the axles' roll stiffnesses (springs + bars in series with the tyres; checked in OCD: 1 mm gave
    +122 / -156 N, the model +138 / -148); z is the least-squares warp for both axles' targets. Returns z per unit lateral acceleration
    [m per m/s2] and the numbers."""
    P = 'vehicle_dynamics_double_track.'
    m = p[P + 'mass_vehicle_kg']; L = p[P + 'wheelbase_m']; a = p[P + 'cog.distance_from_front_axle_m']
    bf, br = p[P + 'track_width_m.front'], p[P + 'track_width_m.rear']
    h_ocd = p[P + 'suspension.roll_center_height_m']
    series = lambda x, y: 1.0 / (1.0 / x + 1.0 / y)
    K = {}
    for x, b, kt in (('front', bf, k_tyre_f), ('rear', br, k_tyre_r)):
        ks = p[P + f'suspension.vehicle_spring_stiffness_Npm.{x}'] + p[P + f'suspension.antirollbar_virtual_spring_stiffness_Npm.{x}']
        K[x] = series(0.5 * b * b * ks, 0.5 * b * b * kt)
    th_f, th_r = 2.0 / bf, -2.0 / br                                      # axle road roll per metre of warp
    phi = (K['front'] * th_f + K['rear'] * th_r) / (K['front'] + K['rear'])
    G_f, G_r = 2.0 * K['front'] * (th_f - phi) / bf, 2.0 * K['rear'] * (th_r - phi) / br   # N (L - R) per metre of warp
    c_f = -2.0 * m * (L - a) / L * (h_rc_f - h_ocd) / bf                # N (L - R) per m/s2 of lateral acceleration
    c_r = -2.0 * m * a / L * (h_rc_r - h_ocd) / br
    k_z = (G_f * c_f + G_r * c_r) / (G_f * G_f + G_r * G_r)
    return {'z_per_ay': k_z, 'G_front': G_f, 'G_rear': G_r, 'target_front_per_ay': c_f, 'target_rear_per_ay': c_r,
            'achieved_front_per_ay': G_f * k_z, 'achieved_rear_per_ay': G_r * k_z}


FRONT_ROLL_CAP = 0.8                    # roll_centre_bars: the front axle's roll stiffness at most this share of its tyres'


def roll_centre_bars(p, k_tyre_f, k_tyre_r, h_rc_f, h_rc_r):
    """roll_centres_m (9 Dec). AC's double wishbones give each axle its own roll centre (front 0.171 m, rear 0.119 m from the hard
    points); OCD has one height for both (the mean, 0.145 m), so the front took too little of the lateral load transfer (request 007:
    game 0.62 of the total on the front axle, v3 0.57). OCD's anti-roll bars are chosen so that each axle's steady-state lateral load
    transfer is the one with AC's two roll centres, the total roll stiffness (so the body roll) unchanged:
      per g, axle a: geometric 2 F_a h_a / b_a (F_a = the axle's share of m g, l_other / L) + elastic 2 M s_a / b_a,
      M = m_s g (h_cg - h_axis), h_axis = the roll axis height at the CoG, s_a = K_a / (K_f + K_r),
      K_a = 0.5 b_a^2 (k_spring + c_ar) in series with the tyres 0.5 b_a^2 k_tyre (OCD: anti-roll force 0.5 c_ar (dz_L - dz_R) a wheel).
    With OCD's single h_rc the geometric part differs, so the elastic split s_f' takes the difference; c_ar' from K' = s' K. If the rear
    would need a negative bar it is 0 and the front stiffer (the body then rolls a little less). Returns the bars and the numbers."""
    P = 'vehicle_dynamics_double_track.'
    m = p[P + 'mass_vehicle_kg']; L = p[P + 'wheelbase_m']; a = p[P + 'cog.distance_from_front_axle_m']; h = p[P + 'cog.height_m']
    m_s = m - 2.0 * (p[P + 'mass_wheel_kg.front'] + p[P + 'mass_wheel_kg.rear'])
    bf, br = p[P + 'track_width_m.front'], p[P + 'track_width_m.rear']
    h_ocd = p[P + 'suspension.roll_center_height_m']
    ks = {'f': p[P + 'suspension.vehicle_spring_stiffness_Npm.front'], 'r': p[P + 'suspension.vehicle_spring_stiffness_Npm.rear']}
    car = {'f': p[P + 'suspension.antirollbar_virtual_spring_stiffness_Npm.front'], 'r': p[P + 'suspension.antirollbar_virtual_spring_stiffness_Npm.rear']}
    b = {'f': bf, 'r': br}; kt = {'f': k_tyre_f, 'r': k_tyre_r}
    series = lambda x, y: 1.0 / (1.0 / x + 1.0 / y)
    K = {x: series(0.5 * b[x] ** 2 * (ks[x] + car[x]), 0.5 * b[x] ** 2 * kt[x]) for x in 'fr'}
    Kt = K['f'] + K['r']
    g = 9.81
    F = {'f': m * g * (L - a) / L, 'r': m * g * a / L}
    h_axis_ac = h_rc_f + (h_rc_r - h_rc_f) * a / L
    M_ac, M_ocd = m_s * g * (h - h_axis_ac), m_s * g * (h - h_ocd)
    hr = {'f': h_rc_f, 'r': h_rc_r}
    target = {x: 2.0 * F[x] * hr[x] / b[x] + 2.0 * M_ac * K[x] / Kt / b[x] for x in 'fr'}       # AC: N per g, L - R
    s_f = (target['f'] - 2.0 * F['f'] * h_ocd / bf) * bf / (2.0 * M_ocd)
    Kn = {'f': s_f * Kt, 'r': (1.0 - s_f) * Kt}
    bar = {}
    for x in 'fr':
        ksusp = 1.0 / (1.0 / Kn[x] - 1.0 / (0.5 * b[x] ** 2 * kt[x])) if Kn[x] < 0.5 * b[x] ** 2 * kt[x] else float('inf')
        bar[x] = 2.0 * ksusp / b[x] ** 2 - ks[x]
    if bar['r'] < 0.0:                                                    # rear bar at 0: the front carries the share alone
        bar['r'] = 0.0
        Kr = series(0.5 * br ** 2 * ks['r'], 0.5 * br ** 2 * kt['r'])
        Kf = s_f * Kr / (1.0 - s_f)
        Kt_f = 0.5 * bf ** 2 * kt['f']
        bar['f'] = 2.0 / bf ** 2 / (1.0 / Kf - 1.0 / Kt_f) - ks['f'] if Kf < Kt_f else float('inf')
    # Feasibility: the front axle's roll stiffness cannot pass its tyres' (in series). Setups with a stiff front and a soft rear would need
    # more (dcsrl_05: a negative bar): the front axle is then held at FRONT_ROLL_CAP of its tyres' roll stiffness, the closest split OCD
    # can carry (the front share comes out lower than AC's), and never below v2's bar.
    Kt_f = 0.5 * bf ** 2 * kt['f']
    ksusp_cap = 1.0 / (1.0 / (FRONT_ROLL_CAP * Kt_f) - 1.0 / Kt_f)
    bar_cap = 2.0 * ksusp_cap / bf ** 2 - ks['f']
    capped = not (0.0 <= bar['f'] <= bar_cap)
    if capped:
        bar['f'] = max(car['f'], bar_cap)
    return {'c_ar_front': bar['f'], 'c_ar_rear': bar['r'], 'capped': capped, 'c_ar_front_v2': car['f'], 'c_ar_rear_v2': car['r'], 'elastic_front_share': s_f,
            'elastic_front_share_v2': K['f'] / Kt, 'transfer_N_per_g_ac': target}


_P = 'vehicle_dynamics_double_track.'
_A = _P + 'aerodynamics.'
_OCD_AERO_ZERO = {_A + k: 0.0 for k in ('c_d', 'c0', 'c1_F', 'c2_F', 'c3_F', 'c1_R', 'c2_R', 'c3_R', 'c4', 'c5', 'c6',
                                        'a0', 'a1_F', 'a2_F', 'a3_F', 'a1_R', 'a2_R', 'a3_R', 'a4', 'a5', 'a6')}
_X = 'vehicle_dynamics/x_vec/'
_AERO_SIGNALS = [_X + k for k in ('v_x_mps', 'v_y_mps', 'v_z_mps', 'phi_rad', 'theta_rad', 'phi_dot_radps', 'theta_dot_radps',
                                  'psi_dot_radps', 'z_m')]
_FLAT_ROAD = [0.0, 0.0, 0.0, 0.0]
_WL = ('front_left', 'front_right', 'rear_left', 'rear_right')
_WS = ('FL', 'FR', 'RL', 'RR')
_I = ('drivetrain.I_wheel_front_kgm2', 'drivetrain.I_wheel_rear_kgm2')
_CRR = _P + 'tire.rolling_resistance_coefficient'
_MF = _P + 'z.tire_model.'
_TYRE_REFERENCE = os.environ.get('DCSRL_V3_TYRE_REFERENCE') == '1'   # 1: the per-axle reference code (comparisons)
_ARB = {'front': _P + 'suspension.antirollbar_virtual_spring_stiffness_Npm.front',
        'rear': _P + 'suspension.antirollbar_virtual_spring_stiffness_Npm.rear'}
_COMPRESSION = (['vehicle_dynamics/imr/suspension_spring_compression_m/' + w for w in _WL]
                + ['vehicle_dynamics/imr/suspension_spring_initial_compression_m/' + w for w in _WL])
_TYRE_SPRING = {'front': _P + 'tire.spring_stiffness_Npm.front', 'rear': _P + 'tire.spring_stiffness_Npm.rear'}
_TYRE_SIGNALS = (['drivetrain/x_vec/omega_FL_radps', 'drivetrain/x_vec/omega_FR_radps', 'drivetrain/x_vec/omega_rear_axle_radps',
                  'drivetrain/x_vec/omega_diff_rear_radps']
                 + ['vehicle_dynamics/imr/vertical_tire_force_N/' + w for w in _WL]
                 + [_X + 'kappa_tire_' + w for w in _WS] + [_X + 'alpha_tire_' + w for w in _WS]
                 + ['vehicle_dynamics/imr/dynamic_tire_radius/' + w for w in _WL])


def make_class(Base):
    """A subclass of an AcSetupBackend class (rlsetup.ac.car.backend_class) with the car v3 powertrain."""

    class CarV3Backend(Base):
        def __init__(self, *args, v3=None, **kwargs):
            super().__init__(*args, **kwargs)
            o = dict(DEFAULTS, **(v3 or {}))
            if o['start_wheels'] not in ('zero', 'rolling') or o['paddles'] not in ('rule', 'external') or o['aero'] not in ('ac', 'ocd') \
                    or o['tyre'] not in ('ac', 'ocd') or o['tyre_force'] not in ('ac', 'ocd') \
                    or (o['tyre_force'] == 'ac' and o['tyre'] != 'ac') or (o['road'] and o['aero'] != 'ac') \
                    or not isinstance(o['tyre_force_exact'], bool) or (o['tyre_force_exact'] and o['tyre_force'] != 'ac') \
                    or o['wheel_inertia_aid'] not in ('ocd', 'ac') or (o['wheel_inertia_aid'] == 'ac' and o['tyre'] != 'ac') \
                    or (o['roll_centres_m'] is not None and (len(o['roll_centres_m']) != 2 or o['tyre'] != 'ac')) \
                    or (o['steering'] is not None and set(o['steering']) != {'gain', 'lock_rad', 'T_PT1_s', 'rate_max_radps'}) \
                    or (o['camber'] is not None and (o['tyre_force'] != 'ac' or not o['tyre_force_exact'] or set(o['camber']) != {'front', 'rear'})) \
                    or (o['lsd_lock'] is not None and (set(o['lsd_lock']) != {'eps_min_radps', 'lambda_h'} or o['tyre'] != 'ac')):
                raise ValueError(f'car v3 options: {o}')
            self.v3_options = o
            self.v3 = None
            self.v3_external = (False, False)
            self.v3_gearbox = None
            self.v3_t = 0.0
            self.v3_kick = 0.0
            self.v3_last = None
            self.v3_lsd = None
            self.v3_aero = None
            self.v3_aero_geo = None
            self.v3_aero_first = False
            self.v3_tyre = None
            self.v3_tyre_k = (1.0, 1.0)
            self.v3_tyre_first = False
            self.v3_road = None
            self.v3_roads = []
            if o['road']:                                                 # one file or a list (one per track), picked at each start
                from pathlib import Path
                from .road import RoadProfile
                root = Path(__file__).resolve().parents[2]
                for f in ([o['road']] if isinstance(o['road'], str) else o['road']):
                    self.v3_roads.append(RoadProfile(Path(f) if Path(f).is_absolute() else root / f))

        # --- start -----------------------------------------------------------------------------------------------------------
        def reset(self, setup, start_pose):
            state = super().reset(setup, start_pose)
            if self.v3_roads:
                from .road import pick
                track_road = getattr(self, 'v3_track_road', None)
                self.v3_road = track_road if track_road is not None else \
                    pick(self.v3_roads, float(start_pose.x), float(start_pose.y), float(start_pose.yaw))
            from rlsetup.ac import sources
            p = self.params
            if self.v3 is None:
                self.v3 = Drivetrain(sources.f1modell_dir(), wheel_inertia_kgm2=2.0 * p['drivetrain.I_wheel_rear_kgm2'],
                                     ambient_c=self.v3_options['ambient_c'])
            self._v3_check_ratios()
            if self.v3_options['start_wheels'] == 'zero' and float(start_pose.speed) >= AID_CANCEL_V[1]:
                q = dict(p)
                for wheel in ('FL', 'FR', 'rear_axle'):
                    q[f'initial_state.drivetrain.omega_{wheel}_radps'] = 0.0
                self.car.set_parameters(q)
                self.car.reset()
                self.params = q
                self._omega = 0.0
            self.v3.reset()
            self.v3_lsd = None
            self._v3_set_lsd()
            if self.v3_options['aero'] == 'ac':
                self._v3_aero_reset(setup)
            if self.v3_options['tyre'] == 'ac':
                self._v3_tyre_reset()
            if self.v3_options['steering'] is not None:                   # the game's steering chain (steer_wheels)
                st_o = self.v3_options['steering']
                self.car.set_parameters({'steering_actuator.T_PT1': st_o['T_PT1_s'], 'steering_actuator.angle_rate_max_radps': st_o['rate_max_radps']})
            self.v3_bars = None
            self.v3_warp = None
            self.v3_warp_z = 0.0
            if self.v3_options['roll_centres_m'] is not None:
                if self.v3_options['tyre'] == 'ac':
                    d = self.v3_tyre.data
                    kt = (self.v3_tyre.tyre_rate(d['front']), self.v3_tyre.tyre_rate(d['rear']))
                else:                                                         # OCD's own tyre springs
                    kt = (self.params[_TYRE_SPRING['front']], self.params[_TYRE_SPRING['rear']])
                self.v3_warp = roll_centre_warp(self.params, *kt, *self.v3_options['roll_centres_m'])
            from ..ac.runner import OcdGearbox
            self.v3_gearbox = OcdGearbox()
            self.v3_t, self.v3_kick = 0.0, 0.0
            self.v3_external = (False, False)
            self.v3_last = dict(state)
            return state

        def _v3_aero_reset(self, setup):
            """AC's aero for this start: the setup's wing angles, its CoG height and static rake; OCD's own aero to zero. The wing
            controllers' smoothed values carry over (created once per backend = a game launch)."""
            from rlsetup.ac import sources
            from rlsetup.ac.car import active_config
            p = self.params
            if self.v3_aero is None:
                self.v3_aero = AcAero(sources.f1modell_dir(), ambient_c=self.v3_options['ambient_c'])
            off = active_config().wing_angle_offset_deg
            self.v3_aero.set_setup_angles(setup.wing_front_deg + off, setup.wing_rear_deg + off)
            h_f, h_r = -p[_A + 'static_ride_height_front_m'], -p[_A + 'static_ride_height_rear_m']
            # AC's body attitude and CG height at rest: v2's geometry (cog.height_m, rake from the static floor heights) plus the offsets measured
            # in the game (request 004: the game's rideHeight at AC's [RIDE] pickup points against v3's pose, 3 setups x throttle / coast
            # 40-75 m/s: -14.09 mrad (nose up) and -0.93 mm, residual 1.9 mm rms)
            o = self.v3_options
            self.v3_aero_geo = {'cog_h': p[_P + 'cog.height_m'] + o['aero_cog_offset_m'],
                                'rake': math.atan2(h_r - h_f, p[_P + 'wheelbase_m']) + o['aero_attitude_offset_rad']}
            self.car.set_parameters(_OCD_AERO_ZERO)
            self.v3_aero_first = True

        def _v3_aero_step(self, inputs, start_vx, st=None):
            v = self.v3
            if self.v3_aero_first:                      # OCD's signals are not filled before its first step: the start pose
                s = [start_vx, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                self.v3_aero_first = False
            else:
                s = self.car.signals(_AERO_SIGNALS)
            g = self.v3_aero_geo
            force, torque = self.v3_aero.step(DT, vx=s[0], vy=s[1], vz=s[2], roll=s[3], pitch=s[4], droll=s[5], dpitch=s[6], dyaw=s[7],
                                              heave=s[8], cog_h=g['cog_h'], rake=g['rake'], gas=v.gas_ctrl, brake=inputs.brake,
                                              steer_rad=self.steer_wheels(inputs.steering_rad))
            force = list(force)
            if self.v3_road is not None and st is not None:             # Monza's grade, bank and vertical curvature (road.py)
                rf = self.v3_road.force(self.params[_P + 'mass_vehicle_kg'], st['x'], st['y'], s[0], s[7])
                force = [force[0] + rf[0], force[1] + rf[1], force[2] + rf[2]]
            road = _FLAT_ROAD
            if self.v3_warp is not None:                                   # roll_centres_m: AC's two roll centres as a warp
                z = self.v3_warp['z_per_ay'] * s[0] * s[7]                  # lateral acceleration v_x x yaw rate
                road = [z, -z, -z, z]
                self.v3_warp_z = z
            self.car.set_external(road, force, list(torque))

        def _v3_tyre_reset(self):
            """AC's tyre wheel law for this start: OCD's rolling resistance to zero (AC's goes in with the brakes). The model is created
            once per backend (it has no state)."""
            from rlsetup.ac import sources
            p = self.params
            if self.v3_tyre is None:
                self.v3_tyre = AcTyres(sources.f1modell_dir(), pressure_psi=self.v3_options['tyre_pressure_psi'])
            # nd_slip takes the camber as the lean of the wheel's top toward +y (left), the side OCD's positive slip angle pushes to
            # (checked: alpha > 0 <=> lateral force > 0): OCD's camber_out (the setup's, negative = top in on both sides) leans a left
            # wheel to -y and a right wheel to +y. Static only: OCD has no camber change with travel or roll.
            cam = [p[_P + 'suspension.camber_out_rad.' + w] for w in _WL]
            self.v3_tyre_camber = [c * sgn for c, sgn in zip(cam, CAMBER_LEAN_SIGN)]
            self.v3_tyre_inertia = (p[_I[0]], p[_I[1]])
            # AC's tyre is also a spring of that rate (load = depth x k_tyre, request 003: 392 / 483 kN/m at 25.64 psi); OCD's is RATE
            self.car.set_parameters({_CRR: 0.0, **{key: self.v3_tyre.tyre_rate(self.v3_tyre.data[ax]) for ax, key in _TYRE_SPRING.items()}})
            if self.v3_options['tyre_force'] == 'ac':
                self._v3_tyre_force_reset()
            self.v3_tyre_first = True
            self.v3_tyre_first_lean = True
            self.v3_lap_prev, self.v3_laps = None, 0
            self.v3_diff_w = 0.0
            self.v3_steer_now = 0.0
            self.v3_aid = None                  # wheel_inertia_aid 'ac': the share of OCD's low-speed aid left this step (None: OCD's own)

        def _v3_tyre_force_reset(self):
            """AC's tyre force (ac_tyre_force): the fitted MF5.2 shape on all four tyres; the scale factors follow each step."""
            from pathlib import Path
            from rlsetup.ac import sources
            if getattr(self, 'v3_tf', None) is None:
                path = Path(self.v3_options['tyre_force_mf'])
                if not path.is_absolute():
                    path = Path(__file__).resolve().parents[2] / path
                fit = json.loads(path.read_text())['axles']
                folder = sources.f1modell_dir()
                p = self.v3_options['tyre_pressure_psi']
                self.v3_tf = {ax: (fit[ax]['mf'], Sctm(folder, ax, pressure=p)) for ax in ('front', 'rear')}
            q = {}
            for w in _WL:
                mf, _ = self.v3_tf['front' if w.startswith('front') else 'rear']
                q.update({_MF + w + '.' + k: float(v) for k, v in ac_tyre_force.ocd_coefficients(mf).items()})
            self.car.set_parameters(q)

        def _v3_tyre_force_scales(self, load, sr, sa, speed, lean=None):
            """AC's peak friction and stiffness at each wheel's load, slip and sliding speed as MF scale factors (one parameter dict); with
            tyre_force_exact also AC's curve shape at the wheel's slips (ac_tyre_force.exact_ratios). With exact force and camber (car v3's
            config) the four wheels go through tyre_fast in one pass (same numbers, 12 Dec); DCSRL_V3_TYRE_REFERENCE=1 keeps this code."""
            if self.v3_options['tyre_force_exact'] and lean is not None and not _TYRE_REFERENCE:
                if getattr(self, 'v3_tf_fast_src', None) is not self.v3_tf:     # built once per tyre set
                    from .tyre_fast import TyreForceFast
                    self.v3_tf_fast, self.v3_tf_fast_src = TyreForceFast(self.v3_tf, _MF, _WL), self.v3_tf
                return self.v3_tf_fast.scales_fast(load, sr, sa, speed, lean)
            q = {}
            for axle, idx in (('front', (0, 1)), ('rear', (2, 3))):
                mf, t = self.v3_tf[axle]
                fz = np.array([load[i] for i in idx], float)
                k = np.array([sr[i] for i in idx], float)
                a = np.abs(np.array([sa[i] for i in idx], float))
                slide = speed * np.hypot(np.sin(a), np.cos(a) * k)
                sc = ac_tyre_force.scales(t, mf, fz, k, slide)
                if self.v3_options['tyre_force_exact']:
                    if lean is None:
                        rx, ry = ac_tyre_force.exact_ratios(t, mf, sc, fz, a, k)
                    else:                                                # camber: signed slip angles (+y), the lean, OCD's shift
                        ln = np.array([lean[i] for i in idx], float)
                        rx, ry = ac_tyre_force.exact_ratios(t, mf, sc, fz, np.array([sa[i] for i in idx], float), k, ln)
                    sc = {'LMUY': sc['LMUY'] * ry, 'LKY': sc['LKY'] * ry, 'LMUX': sc['LMUX'] * rx, 'LKX': sc['LKX'] * rx}
                    if lean is not None:                                 # OCD's MF takes the right wheels' slip mirrored (checked in OCD)
                        sh = ac_tyre_force.camber_shift(t, ln)
                        sc['PHY1'] = np.array([-sh[0], sh[1]])
                for j, i in enumerate(idx):
                    for name, val in sc.items():
                        q[_MF + _WL[i] + '.' + name] = float(np.broadcast_to(val, (2,))[j])
            return q

        def _v3_tyre_step(self, start_vx):
            """k_front, k_rear and AC's rolling-resistance torques [FL, FR, RL, RR] from OCD's state at the start of this step."""
            t = self.v3_tyre
            if self.v3_tyre_first:          # OCD's signals are not filled before its first step: static loads, free rolling, no slip
                self.v3_tyre_first = False
                p = self.params
                m, l, lf = p[_P + 'mass_vehicle_kg'], p[_P + 'wheelbase_m'], p[_P + 'cog.distance_from_front_axle_m']
                fz_f, fz_r = 9.81 * m * (l - lf) / l / 2.0, 9.81 * m * lf / l / 2.0
                load = [fz_f, fz_f, fz_r, fz_r]
                r_dyn = [p[_P + 'tire.rolling_radius_m.front']] * 2 + [p[_P + 'tire.rolling_radius_m.rear']] * 2
                omega = [start_vx / r for r in r_dyn]
                sr = sa = [0.0] * 4
            else:
                s = self.car.signals(_TYRE_SIGNALS)
                axle, diff = s[2], s[3]
                omega = [s[0], s[1], axle + diff, axle - diff]   # OCD: rear left = axle + diff, right = axle - diff
                self.v3_diff_w = diff
                load, sr, sa, r_dyn = s[4:8], s[8:12], s[12:16], s[16:20]
            lean = self.v3_tyre_camber
            if self.v3_options['camber'] is not None:
                lean = self._v3_camber_lean()
            self.v3_lean = lean
            k_f, k_r, rr = t.step(omega, load, sr, sa, lean, r_dyn)
            self.v3_tyre_k = (k_f, k_r)
            i_f, i_r = self.v3_tyre_inertia
            q = {_I[0]: k_f * i_f, _I[1]: k_r * i_r}
            if self.v3_options['wheel_inertia_aid'] == 'ac':
                q.update(self._v3_cancel_aid(omega, abs(start_vx), k_f * i_f, k_r * i_r))
            if self.v3_options['tyre_force'] == 'ac':
                q.update(self._v3_tyre_force_scales(load, sr, sa, abs(start_vx), lean if self.v3_options['camber'] is not None else None))
            self.car.set_parameters(q)
            return k_f, k_r, rr

        def _v3_camber_lean(self):
            """camber (9 Dec): each wheel's camber as AC's suspension and steering give it, as a lean toward +y (CAMBER_LEAN_SIGN), plus the
            setup's static camber (OCD's camber_out). AC computes the camber from the hub matrix and the road normal (rustyAC
            ks_calc_camber_rad); OCD has no camber kinematics, so the game's own camber is modelled from what both cars share (fit to
            requests 006 / 007, the default setup, ~12500 packets): camber_deg = c0 + travel x t + dtravel x (t - t_other) [+ steer x side
            x road-wheel angle_deg, front], t = AC's suspension travel [mm] = t0 + scale x OCD's spring compression beyond its static value
            (scale = AC's travel / OCD's compression per v^2 on the straights). The road-normal part (0.1-0.6 deg of noise per packet in
            the game) is not modelled."""
            if self.v3_tyre_first_lean:
                self.v3_tyre_first_lean = False
                return list(self.v3_tyre_camber)
            x = self.car.signals(_COMPRESSION)
            extra = [(-x[i] - x[4 + i]) * 1000.0 for i in range(4)]                  # mm beyond the static compression
            steer_deg = math.degrees(self.v3_steer_now)
            out = []
            for i in range(4):
                c = self.v3_options['camber']['front' if i < 2 else 'rear']
                o = i ^ 1                                                             # the other wheel of the axle
                ti, to = c['t0_mm'] + c['scale'] * extra[i], c['t0_mm'] + c['scale'] * extra[o]
                deg = c['c0_deg'] + c['travel_deg_per_mm'] * ti + c['dtravel_deg_per_mm'] * (ti - to)
                if i < 2:
                    deg += c['steer_deg_per_deg'] * (1.0 if i == 0 else -1.0) * steer_deg
                out.append(self.v3_tyre_camber[i] + math.radians(deg) * CAMBER_LEAN_SIGN[i])
            return out

        def _v3_cancel_aid(self, omega, speed, i_f, i_r):
            i_front, ir, keep = cancel_aid(omega, speed, i_f, i_r)
            self.v3_aid = keep / 15.0
            return {_I[0]: i_front, _I[1]: ir}

        def _v3_check_ratios(self):
            """The v2 powertrain built by the reset carries the setup's final drive; car v3 takes AC's gears and final from drivetrain.ini.
            They must agree (no final-drive knob in the AC setup)."""
            r2 = [float(x) for x in self.powertrain.ratios]
            r3 = [self.v3.final * g for g in self.v3.gears[2:]]
            if len(r2) != len(r3) or any(abs(a - b) > 1e-9 * max(1.0, abs(b)) for a, b in zip(r2, r3)):
                raise RuntimeError(f'gear ratios of the v2 powertrain {r2} differ from drivetrain.ini {r3}')

        def _v3_set_lsd(self):
            v = self.v3
            k_r = self.v3_tyre_k[1]                                 # the preload is a torque: scaled as every torque handed to OCD
            lsd = (OCD_PER_AC_LSD * v.diff_preload * k_r, OCD_PER_AC_LSD * v.diff_power, OCD_PER_AC_LSD * v.diff_coast)
            lk = self.v3_options['lsd_lock']
            if lk is not None:
                # lsd_lock (9 Dec): AC's differential holds the rear wheels together up to its lock torque (and slips with that torque
                # beyond); OCD's gives tanh(omega_diff) x its cap, so near equal wheel speeds it is almost open (tanh(0.1) = 0.1). On
                # request 003's Attacker laps the game's rear wheels stay within 0.15-0.23 rad/s of each other on the Rettifilo exit under
                # power (slip 0.17-0.24): locked. Each step OCD's cap is divided by tanh(max(|omega_diff|, eps)), so the LSD torque is
                # the full cap from eps on and cap x omega_diff / eps below: a lock as stiff as OCD's 2 ms integrator takes
                # (eps = cap DT / (lambda_h I_wheel), the diff's own rate lambda_h / DT), not below eps_min.
                aid = getattr(self, 'v3_aid', None)
                i_eff = self.params[_I[1]] * k_r * (1.0 + 15.0 * (aid if aid is not None else 0.0))
                cap = max(lsd[0], 1e-6)
                eps = max(lk['eps_min_radps'], cap * DT / (lk['lambda_h'] * i_eff))
                f = 1.0 / math.tanh(max(abs(getattr(self, 'v3_diff_w', 0.0)), eps))
                lsd = (lsd[0] * f, lsd[1] * f, lsd[2] * f)
                self.v3_lsd_f = f
            if self.v3_lsd is None or any(abs(a - b) > 1e-6 for a, b in zip(lsd, self.v3_lsd)):
                self.car.set_parameters(dict(zip(_LSD, lsd)))       # OCD's parameter references: live in its LSD from the next step
                self.v3_lsd = lsd

        # --- paddles -----------------------------------------------------------------------------------------------------------
        def set_paddles(self, up, down):
            """The paddles for the next step call (paddles='external')."""
            self.v3_external = (bool(up), bool(down))

        def _paddles(self):
            if self.v3_options['paddles'] == 'external':
                return self.v3_external
            w = self.car.rear_axle_omega()
            pkt = {'actualGear': self.v3.current_gear, 'wheel_speed_rl': w, 'wheel_speed_rr': w}
            shift = self.v3_gearbox.decide(pkt, now=self.v3_t)
            return shift == 'up', shift == 'down'

        # --- physics ----------------------------------------------------------------------------------------------------------
        def _block_inertia(self, extra_i):
            """The inertia OCD turns the rear axle with: 2 I_wheel_rear + the inertia passed + its low-speed addition."""
            i_r = self.params['drivetrain.I_wheel_rear_kgm2']
            sig = self.car.signals(['drivetrain/x_vec/omega_FL_radps', 'drivetrain/x_vec/omega_FR_radps', 'drivetrain/x_vec/omega_rear_axle_radps'])
            mean = (sig[0] + sig[1] + 2.0 * sig[2]) / 4.0
            i_low = max(0.0, 15.0 * i_r * (1.0 - mean / 20.0))
            if self.v3_aid is not None:                                     # wheel_inertia_aid 'ac': the share of it left this step
                i_low = 15.0 * i_r * self.v3_aid
            return 2.0 * i_r + extra_i + 2.0 * i_low

        def v3_set_track(self, track_csv):
            """The track this backend drives (dcsrl.backend.make_knob_backend): its road file, matched on the whole centre line."""
            from .road import pick_for_track
            self.v3_track_road = pick_for_track(self.v3_roads, track_csv) if self.v3_roads else None

        def steer_wheels(self, steering_rad):
            """steering (9 Dec): the road-wheel angle the game gives for a commanded angle, measured in the game (request 007): the front
            wheels follow the command within one 40 ms decision (no lag found; OCD's actuator is set to one 2 ms step and no practical rate
            limit) at gain x the command (0.976, 0.97-0.98 at 25-50 m/s, rebuilt from the game's slip angles, local velocity and yaw rate),
            up to the game's lock (0.2993 rad: the steering calibration saturates there at command 0.5 and 1.0). None: OCD's own."""
            st_o = self.v3_options['steering']
            if st_o is None:
                return steering_rad
            return math.copysign(min(abs(steering_rad), st_o['lock_rad']), steering_rad) * st_o['gain']

        def step(self, inputs, steps=1):
            if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 10000:
                raise ValueError('steps must be an integer in [1, 10000]')
            if not (0.0 <= inputs.throttle <= 1.0 and 0.0 <= inputs.brake <= 1.0):
                raise ValueError(f'pedals must be in [0, 1]: {inputs}')
            up, dn = self._paddles()
            brakes = self.wheel_brake_torques(inputs.brake)
            self.v3_steer_now = self.steer_wheels(inputs.steering_rad)
            st = self.v3_last
            v3 = self.v3
            for _ in range(steps):
                axle_w = self.car.rear_axle_omega()
                speed = math.hypot(st['vx'], st['vy'])
                torque, extra_i, dw = v3.step(DT, gas=inputs.throttle, brake=inputs.brake, paddle_up=up, paddle_dn=dn, axle_w=axle_w,
                                              speed=speed, brake_rl_Nm=brakes[2], brake_fr_Nm=brakes[1])
                tyre = self.v3_tyre is not None and self.v3_options['tyre'] == 'ac'
                if tyre:
                    k_f, k_r, rr = self._v3_tyre_step(st['vx'])
                self._v3_set_lsd()
                if dw != 0.0:
                    self.v3_kick += dw * self._block_inertia(extra_i)
                if self.v3_kick != 0.0:
                    room = max(KICK_AXLE_TORQUE_CAP, abs(torque)) - abs(torque)
                    tk = math.copysign(min(abs(self.v3_kick) / DT, room), self.v3_kick)
                    torque += tk
                    self.v3_kick -= tk * DT
                    if abs(self.v3_kick) < 1e-9:
                        self.v3_kick = 0.0
                if self.v3_aero is not None and self.v3_options['aero'] == 'ac':
                    self._v3_aero_step(inputs, st['vx'], st)
                if tyre:                                                 # AC's wheel law in OCD's equation (module docstring)
                    k = (k_f, k_f, k_r, k_r)
                    st = self.car.step_wheels(self.steer_wheels(inputs.steering_rad), k_r * torque, [ki * (b + r) for ki, b, r in zip(k, brakes, rr)],
                                              k_r * extra_i, 1)
                else:
                    st = self.car.step_wheels(self.steer_wheels(inputs.steering_rad), torque, brakes, extra_i, 1)
                v3.after_wheels(self.car.rear_axle_omega())
                self.v3_t += DT
            self.v3_last = st
            if self.v3_road is not None and 'station_m' in self.v3_road.out:   # AC's lap: the ERS energy per lap resets at the line
                i, n = self.v3_road.out['station_m'], len(self.v3_road.grade)
                prev = getattr(self, 'v3_lap_prev', None)
                if prev is not None and prev > 0.9 * n and i < 0.1 * n:
                    v3.ers.lap_completed()
                    self.v3_laps = getattr(self, 'v3_laps', 0) + 1
                self.v3_lap_prev = i
            self._vx = st['vx']
            self._omega = self.car.rear_axle_omega()
            return st

        # --- what others read -------------------------------------------------------------------------------------------------
        @property
        def gear(self):
            """OCD's numbering (1 = first gear, 0 = neutral), as the v2 backend: AC's actualGear = gear + 1."""
            return None if self.v3 is None else self.v3.current_gear - 1

        @property
        def ers_energy_J(self):
            """MGU-K energy still allowed this lap (AC: MAX_KJ_PER_LAP - currentJ)."""
            return None if self.v3 is None else self.v3.ers.max_j - self.v3.ers.current_j

        def engine_rpm(self):
            return self.v3.engine_rpm()

        def v3_status(self):
            v = self.v3
            return {'engine_rpm': v.engine_rpm(), 'gear_ac': v.current_gear, 'clutch': v.clutch, 'clutch_open': v.clutch_open,
                    'turbo_boost': v.engine.boost, 'turbo_max_boost': v.engine.max_turbo_boost(), 'engine_torque_Nm': v.engine.out_torque,
                    'ers_charge': v.ers.charge, 'ers_input': v.ers.input, 'ers_current_kJ': v.ers.current_j * 1e-3,
                    'shifting': v.request is not None, 'kick_pending_Nms': self.v3_kick, 'diff_preload_ac_Nm': v.diff_preload,
                    **self._v3_aero_status(), **self._v3_tyre_status(),
                    **({'road_' + k: v for k, v in self.v3_road.out.items()} if self.v3_road is not None else {}),
                    **({'camber_deg': [math.degrees(l * sg) for l, sg in zip(self.v3_lean, CAMBER_LEAN_SIGN)]} if getattr(self, 'v3_lean', None) else {}),
                    **({'warp_mm': 1000.0 * self.v3_warp_z} if getattr(self, 'v3_warp', None) else {})}

        def _v3_tyre_status(self):
            t = self.v3_tyre
            if t is None or self.v3_options['tyre'] != 'ac' or not t.out:
                return {}
            o = t.out
            return {'tyre_k_front': o['k_front'], 'tyre_k_rear': o['k_rear'], 'tyre_loaded_radius_m': list(o['loaded_radius']),
                    'tyre_rr_Nm': list(o['rr_Nm']), 'tyre_nd_slip': list(o['nd_slip'])}

        def _v3_aero_status(self):
            a = self.v3_aero
            if a is None or self.v3_options['aero'] != 'ac':
                return {}
            o, w = a.out, a.by_key
            return {'aero_Fx_N': o['Fx'], 'aero_Fz_N': o['Fz'], 'aero_My_Nm': o['My'], 'rear_wing_deg': w['WING_3'].angle,
                    'front_wing_deg': w['WING_1'].angle, 'monkey_deg': w['WING_8'].angle, 'rear_wing_aoa_deg': w['WING_3'].status.get('aoa')}

        def get_telemetry(self):
            t = super().get_telemetry()
            if self.v3_aero is not None and self.v3_options['aero'] == 'ac':     # OCD's own aero is zero: report AC's
                t['aero_Fz_N'], t['aero_Fx_N'] = self.v3_aero.out['Fz'], self.v3_aero.out['Fx']
            return t

        def drive_torque_capacity(self):
            """Rear-axle torque at full pedal now (engine with the present boost, plus the ERS motor at full input), for feed-forward."""
            v = self.v3
            rpm = v.engine_rpm()
            return abs(v.ratio) * (v.engine.full_torque(rpm, v.engine.boost) + v.ers.torque_lut(rpm))

    CarV3Backend.__name__ = CarV3Backend.__qualname__ = f'CarV3Backend_{Base.__name__}'
    return CarV3Backend
