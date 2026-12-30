#!/usr/bin/env python3
"""Verification of the 'sf70h_tum' car (docs/SF70H_TUM_CAR.md). Writes docs/sf70h/results.json.

    tyres       MF5.2 force sweep (pure slip, zero camber, shipped OCD formulas from mf_52.cpp):
                peak |F|/Fz at 1/3/6/9/12 kN per axle and direction, next to TUM's linear law,
                and the slip at the peak
    build-up    QSS lap on Shanghai: AV-21 -> tyres -> + mass -> + geometry -> + ERS -> + DRS,
                with v_max and the measured ay_max / ax_brake at 15..75 m/s
    line        the full car on Track.path (safe line), the racetrack-database racing line and
                (with --tum-raceline) TUM laptime-simulation's own Shanghai raceline
    brakes      brake torque that locks the first wheel at 0 / 60 / 80 m/s (quasi-static tyre
                limit) and measured on OCD at 15 / 60 / 80 m/s, against the RL repo's 12 kN m
    stability   scripted-driver first lap, post-rig heave/roll steps against the vertical model,
                free decay, small step steer against the single-track model, ramp steer

    .venv/bin/python scripts/sf70h_checks.py [--quick] [--tum-raceline PATH]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ocd_lap import cars, qss_lap, rig, handling  # noqa: E402
from ocd_lap.aero_map import aero_coefficients  # noqa: E402
from ocd_lap.backend import OCDBackend, StartPose, Inputs  # noqa: E402
from ocd_lap.car_setup import Setup  # noqa: E402
from ocd_lap.manoeuvres import DT_CONTROL, STEPS, _speed_pedals  # noqa: E402
from ocd_lap.track import Track  # noqa: E402
from ocd_lap.translator import P  # noqa: E402

OUT = ROOT / 'docs/sf70h'
G = 9.81
RL_BRAKE_TORQUE_NM = 12000.


# ---------------------------------------------------------------- tyres
def _mf(params, wheel):
    return lambda k: float(params[P + f'z.tire_model.{wheel}.{k}'])


def mf52_fx(params, wheel, Fz, kappa):
    """Pure longitudinal force, mf_52.cpp long_force_pure_slip."""
    p = _mf(params, wheel)
    fz0 = p('LFZO') * p('FNOMIN')
    dfz = (Fz - fz0) / fz0
    kx = kappa + (p('PHX1') + p('PHX2') * dfz) * p('LHX')
    svx = Fz * (p('PVX1') + p('PVX2') * dfz) * p('LVX') * p('LMUX')
    C = p('PCX1') * p('LCX')
    D = (p('PDX1') + p('PDX2') * dfz) * p('LMUX') * Fz
    E = (p('PEX1') + p('PEX2') * dfz + p('PEX3') * dfz ** 2) * (1 - p('PEX4') * np.sign(kx)) * p('LEX')
    K = Fz * (p('PKX1') + p('PKX2') * dfz) * np.exp(p('PKX3') * dfz) * p('LKX')
    B = K / (C * D)
    return D * np.sin(C * np.arctan(B * kx - E * (B * kx - np.arctan(B * kx)))) + svx


def mf52_fy(params, wheel, Fz, alpha):
    """Pure lateral force at zero camber, mf_52.cpp lat_force_pure_slip."""
    p = _mf(params, wheel)
    fz0 = p('LFZO') * p('FNOMIN')
    dfz = (Fz - fz0) / fz0
    svy = Fz * (p('PVY1') + p('PVY2') * dfz) * p('LVY') * p('LMUY')
    K = p('PKY1') * fz0 * np.sin(p('PKY4') * np.arctan(Fz / (p('PKY2') * fz0))) * p('LKY')
    ay = alpha + (p('PHY1') + p('PHY2') * dfz) * p('LHY')
    C = p('PCY1') * p('LCY')
    D = (p('PDY1') + p('PDY2') * dfz) * p('LMUY') * Fz
    B = K / (C * D)
    E = (p('PEY1') + p('PEY2') * dfz) * (1 - p('PEY3') * np.sign(ay)) * p('LEY')
    return D * np.sin(C * np.arctan(B * ay - E * (B * ay - np.arctan(B * ay)))) + svy


def tyre_sweep(params):
    tum = cars.TUM_F1
    kappa = np.linspace(-.6, .6, 24001)
    alpha = np.linspace(-.5, .5, 20001)
    rows = []
    for axle, wheel in (('front', 'front_left'), ('rear', 'rear_left')):
        t = tum['tyres'][axle]
        for fz in (1000., 3000., 6000., 9000., 12000.):
            fx, fy = mf52_fx(params, wheel, fz, kappa), mf52_fy(params, wheel, fz, alpha)
            i_d, i_b = np.argmax(fx), np.argmin(fx)
            j_p, j_n = np.argmax(fy), np.argmin(fy)
            rows.append(dict(
                axle=axle, Fz_N=fz,
                tum_mux=t['mux'] + t['dmux_dfz'] * (fz - tum['fz_0']),
                mf_mux_drive=fx[i_d] / fz, mf_mux_brake=-fx[i_b] / fz,
                kappa_peak_drive=kappa[i_d], kappa_peak_brake=kappa[i_b],
                tum_muy=t['muy'] + t['dmuy_dfz'] * (fz - tum['fz_0']),
                mf_muy_pos=fy[j_p] / fz, mf_muy_neg=-fy[j_n] / fz,
                alpha_peak_deg=math.degrees((abs(alpha[j_p]) + abs(alpha[j_n])) / 2),
                fx_at_slip_limit_over_peak=float(min(mf52_fx(params, wheel, fz, qss_lap.SLIP_LIMIT) / fx[i_d],
                                                     -mf52_fx(params, wheel, fz, -qss_lap.SLIP_LIMIT) / -fx[i_b]))))
    return rows


# ---------------------------------------------------------------- QSS build-up
def ggv_rows(r):
    return [dict(speed_mps=d['speed_mps'], ay_max_g=d['ay_max'] / G, ax_brake_g=d['ax_brake'] / G,
                 v_brake_mps=d['v_brake'], ax_traction_g=d['ax_traction'] / G, spun=d['spun'])
            for d in r['details']]


def build_up(setup, track, quick):
    off = dict(ers=False)
    steps = [('AV-21 (shipped)', 'av21', off),
             ('tyres', cars.sf70h_partial(('tyres',)), off),
             ('+ mass', cars.sf70h_partial(('tyres', 'mass')), off),
             ('+ geometry', 'sf70h_tum', off),
             ('+ ERS', 'sf70h_tum', dict(ers=True)),
             ('+ DRS', 'sf70h_tum', dict(ers=True, drs=True))]
    speeds = (30., 60.) if quick else None    # None: each car's qss_speeds
    out, ggv = [], None
    for label, car, kw in steps:
        t0 = time.time()
        if kw is off:   # ERS / DRS reuse the full car's measured g-g-v
            ggv = qss_lap.measure_ggv(setup, speeds, car=car)
        r = qss_lap.lap_time(setup, track, car=car, ggv_data=ggv, **kw)
        e1, e2 = (qss_lap.lap_time(setup, track, car=car, ggv_data=ggv, dyn_model_exp=e, **kw)
                  for e in (1., 2.))
        out.append(dict(step=label, lap_time_s=r['lap_time_s'], lap_time_exp1_s=e1['lap_time_s'],
                        lap_time_exp2_s=e2['lap_time_s'], v_max_mps=r['v_max_mps'],
                        v_max_kmh=3.6 * r['v_max_mps'], v_min_mps=r['v_min_mps'], ggv=ggv_rows(r),
                        ers_energy_used_J=r.get('ers_energy_used_J'),
                        ers_boost_until_m=r.get('ers_boost_until_m'),
                        drs_fraction_of_lap=r.get('drs_fraction_of_lap')))
        print(f'{label:18s} {r["lap_time_s"]:8.3f} s (exp 1: {e1["lap_time_s"]:8.3f}, exp 2: '
              f'{e2["lap_time_s"]:8.3f})  v_max {3.6 * r["v_max_mps"]:6.1f} km/h '
              f'({time.time() - t0:.0f} s)', flush=True)
    return out, ggv


def solver_check(setup, track, ggv):
    """Our position-dependent FB pass with ERS/DRS off, against TUM's calc_vel_profile."""
    a = qss_lap.lap_time(setup, track, car='sf70h_tum', ggv_data=ggv, ers=False)
    # DRS with a zero factor runs the same physics through _fb_closed
    zero = cars.CarSpec(**{**cars.get('sf70h_tum').__dict__, 'drs_factor': 0.})
    b = qss_lap.lap_time(setup, track, car=zero, ggv_data=ggv, ers=False, drs=True)
    return dict(tph_calc_vel_profile_s=a['lap_time_s'], own_fb_pass_s=b['lap_time_s'],
                difference_s=b['lap_time_s'] - a['lap_time_s'])


def racing_lines(setup, track, ggv, tum_raceline):
    out = {}
    lines = {'Track.path (safe line)': None, 'racetrack-database raceline': track.reference}
    if tum_raceline:
        from ocd_lap.track import closed_path
        xy = np.loadtxt(tum_raceline, delimiter=',', comments='#')[:, :2]
        lines['TUM laptime-simulation raceline'] = closed_path(xy)
    for name, path in lines.items():
        for kw in (dict(ers=False), dict(ers=True, drs=True)):
            r = qss_lap.lap_time(setup, track, car='sf70h_tum', ggv_data=ggv, path=path, **kw)
            key = name + (' ERS+DRS' if kw['ers'] else ' no ERS/DRS')
            out[key] = dict(lap_time_s=r['lap_time_s'], v_max_kmh=3.6 * r['v_max_mps'],
                            length_m=float((track.path if path is None else path)[-1, 0]))
            print(f'{key:55s} {r["lap_time_s"]:8.3f} s', flush=True)
    return out


# ---------------------------------------------------------------- gap to TUM
def tum_limits(v, tum=cars.TUM_F1, ini_cza=(2.20, 2.68), ini_cxa=1.56):
    """TUM's own car limits at speed v (car.py tire_force_pots / calc_f_x_pot, a_x or a_y = 0):
    (ay_max, ax_brake, ax_traction) of the tyres, drag excluded, TUM's load transfers."""
    m, g, lf, lr, h = tum['m'], G, tum['lf'], tum['lr'], tum['h_cog']
    L, rho = lf + lr, tum['rho_air']
    ty = tum['tyres']

    def loads(ax, ay):
        st = np.array([lr, lr, lf, lf]) * .5 * m * g / L
        lon = np.array([-1, -1, 1, 1]) * ax * .5 * m * h / L
        lat = np.array([-1, 1, -1, 1]) * ay * np.array([lr / tum['sf'], lr / tum['sf'],
                                                         lf / tum['sr'], lf / tum['sr']]) * m * h / L
        aero = .25 * rho * v ** 2 * np.array([ini_cza[0], ini_cza[0], ini_cza[1], ini_cza[1]])
        return np.maximum(st + lon + lat + aero, 30.)

    def pot(fz, axis):
        k = 'mux' if axis == 'x' else 'muy'
        t = [ty['front'], ty['front'], ty['rear'], ty['rear']]
        return np.array([(t[i][k] + t[i][f'd{k}_dfz'] * (fz[i] - tum['fz_0'])) * fz[i]
                         for i in range(4)])

    lo, hi = 0., 100.
    for _ in range(60):          # largest ay both axles carry (TUM checks axle by axle)
        ay = (lo + hi) / 2
        fy = pot(loads(0., ay), 'y')
        ok = m * ay * lr / L <= fy[0] + fy[1] and m * ay * lf / L <= fy[2] + fy[3]
        lo, hi = (ay, hi) if ok else (lo, ay)
    ay_max = lo
    ax = 10.
    for _ in range(100):         # braking, all wheels, front axle limited by its weak side
        fx = pot(loads(-ax, 0.), 'x')
        ax = (2 * min(fx[0], fx[1]) + fx[2] + fx[3]) / m
    ax_b = ax
    ax = 5.
    for _ in range(100):         # traction, rear axle (RWD)
        fx = pot(loads(ax, 0.), 'x')
        ax = (fx[2] + fx[3]) / m
    return ay_max, ax_b, ax


def gap_to_tum(setup, track, ggv, quick):
    """Our QSS on the racing line, swapping in TUM's assumptions one at a time (no ERS/DRS)."""
    speeds = (30., 60.) if quick else cars.get('sf70h_tum').qss_speeds
    out = {}
    lap = lambda label, g, **kw: out.setdefault(label, qss_lap.lap_time(
        setup, track, car='sf70h_tum', ggv_data=g, path=track.reference, ers=False, **kw)['lap_time_s'])
    lap('ours (measured OCD g-g-v, ellipse exponent 2)', ggv)
    lap('ours, exponent 1 (diamond, as the AV-21 QSS)', ggv, dyn_model_exp=1.)
    rows = [tum_limits(v) for v in speeds]
    tum_ggv = (np.array([[v, b, a] for v, (a, b, _) in zip(speeds, rows)]),
               np.array([[v, t] for v, (_, _, t) in zip(speeds, rows)]), [])
    lap("TUM's tyre/load-transfer g-g-v in our solver", tum_ggv)
    for name, change in (('brake bias 0.60', dict(brake_bias_front=.6)),
                         ('roll stiffness front share 0.45', dict(roll_stiffness_front_share=.45))):
        g = qss_lap.measure_ggv(setup.replace(**change), speeds, car='sf70h_tum')
        out[f'ours, setup {name}'] = qss_lap.lap_time(setup.replace(**change), track, car='sf70h_tum',
                                                      ggv_data=g, path=track.reference,
                                                      ers=False)['lap_time_s']
    out['tum_limits_g'] = [dict(speed_mps=v, ay_max_g=a / G, ax_brake_g=b / G, ax_traction_g=t / G)
                           for v, (a, b, t) in zip(speeds, rows)]
    for k, val in out.items():
        if not isinstance(val, list):
            print(f'{k:55s} {val:8.3f} s', flush=True)
    return out


# ---------------------------------------------------------------- brakes
def lock_torque_quasi_static(params, setup, speed, bias, ax_g):
    """Total brake torque at which the first axle reaches its peak MF5.2 Fx (both wheels of an
    axle equal), with the load transfer of a deceleration ax_g, downforce at the static (map
    reference) ride heights."""
    m = params[P + 'mass_vehicle_kg']
    L, lf = params[P + 'wheelbase_m'], params[P + 'cog.distance_from_front_axle_m']
    h, r = params[P + 'cog.height_m'], params[P + 'tire.rolling_radius_m.front']
    rho = params[P + 'aerodynamics.air_density_kgpm3']
    cza_f, cza_r, _ = aero_coefficients(setup)
    dfz = m * ax_g * G * h / L
    fz_f = (m * G * (L - lf) / L + .5 * rho * cza_f * speed ** 2 + dfz) / 2
    fz_r = (m * G * lf / L + .5 * rho * cza_r * speed ** 2 - dfz) / 2
    kappa = np.linspace(-.6, 0, 6001)
    fx_f = -mf52_fx(params, 'front_left', fz_f, kappa).min()
    fx_r = -mf52_fx(params, 'rear_left', fz_r, kappa).min()
    # front axle torque = bias T, rear = (1 - bias) T; first axle to reach its peak
    return min(2 * fx_f * r / bias, 2 * fx_r * r / (1 - bias)), fz_f, fz_r


def lock_torque_ocd(setup, speed, car, *, ramp_s=.4, max_torque=30000., lock_slip=-.12):
    """Brake pedal ramp at `speed`; total brake torque when the first wheel passes `lock_slip`,
    and the deceleration then."""
    b = OCDBackend(powertrain='direct', max_drive_torque_Nm=8000., max_brake_torque_Nm=max_torque,
                   car=car)
    state = b.reset(setup, StartPose(0., 0., 0., speed))
    integral = 0.
    for _ in range(int(qss_lap.SETTLE_S / DT_CONTROL)):
        error = speed - state['vx']
        integral = float(np.clip(integral + error * DT_CONTROL, -5., 5.))
        state = b.step(Inputs(0., *_speed_pedals(error, integral)), STEPS)
    v_prev = state['vx']
    for k in range(int(ramp_s / .002)):
        pedal = (k + 1) * .002 / ramp_s
        state = b.step(Inputs(0., 0., pedal))
        tel = b.get_telemetry()
        if min(tel[f'kappa_{w}'] for w in ('FL', 'FR', 'RL', 'RR')) < lock_slip:
            return dict(lock_torque_Nm=pedal * max_torque, speed_at_lock_mps=state['vx'],
                        decel_g=-(state['vx'] - v_prev) / .002 / G)
        v_prev = state['vx']
    return dict(lock_torque_Nm=None)


def quasi_static_locks(car, setup, speeds=(0., 60., 80., 90.)):
    b = OCDBackend(car=car)
    b.reset(setup, StartPose(speed=0.))
    params = b.params
    rows = []
    for v in speeds:
        ax = 1.
        for _ in range(30):   # fixed point: decel of the locking torque sets the load transfer
            T, fz_f, fz_r = lock_torque_quasi_static(params, setup, v, setup.brake_bias_front, ax)
            drag = .5 * params[P + 'aerodynamics.air_density_kgpm3'] * params[P + 'aerodynamics.c_d'] \
                * params[P + 'aerodynamics.A_m2'] * v ** 2
            ax = (T / params[P + 'tire.rolling_radius_m.front'] + drag) / params[P + 'mass_vehicle_kg'] / G
        rows.append(dict(speed_mps=v, lock_torque_Nm=T, decel_g=ax, Fz_front_N=fz_f,
                         Fz_rear_N=fz_r, locks_with_12kNm=bool(T < RL_BRAKE_TORQUE_NM)))
    return rows, params


def brakes(setup):
    rows, params = quasi_static_locks('sf70h_tum', setup)
    out = dict(rl_total_brake_torque_Nm=RL_BRAKE_TORQUE_NM, brake_bias_front=setup.brake_bias_front,
               max_decel_from_12kNm_g=RL_BRAKE_TORQUE_NM / params[P + 'tire.rolling_radius_m.front']
               / params[P + 'mass_vehicle_kg'] / G, quasi_static=rows,
               quasi_static_av21=quasi_static_locks('av21', setup)[0], ocd=[])
    for v in (15., 60., 80.):
        out['ocd'].append(dict(speed_mps=v, **lock_torque_ocd(setup, v, 'sf70h_tum')))
    return out


def brake_measurement(setup, track):
    """How the QSS brake measurement (12 kN m ramp, peak stored at the ramp's start speed) moves
    the full car's lap (TUM raceline, ERS + DRS)."""
    out = {}
    for torque in (12000., 20000., 30000.):
        ggv, trac, det = qss_lap.measure_ggv(setup, car='sf70h_tum', brake_torque_Nm=torque)
        at_v_brake = np.column_stack([ggv[:, 0], np.interp(ggv[:, 0], [d['v_brake'] for d in det],
                                                           ggv[:, 1]), ggv[:, 2]])
        row = dict(ax_brake_g=(ggv[:, 1] / G).tolist(), v_brake_mps=[d['v_brake'] for d in det])
        for label, g in (('labelled_at_start_speed', ggv), ('at_measured_speed', at_v_brake)):
            row[label + '_lap_s'] = qss_lap.lap_time(
                setup, track, car='sf70h_tum', ggv_data=(g, trac, det), ers=True, drs=True,
                path=track.reference)['lap_time_s']
        out[str(int(torque))] = row
        print(f'brake ramp {torque:.0f} N m: {row["labelled_at_start_speed_lap_s"]:.3f} s, '
              f'peaks at measured speed {row["at_measured_speed_lap_s"]:.3f} s', flush=True)
    return out


# ---------------------------------------------------------------- stability
def stability(setup, quick):
    from ocd_lap.simulation import drive
    out = {}
    if not quick:
        summary, _ = drive('Shanghai', 12., setup=None, backend=OCDBackend(car='sf70h_tum'),
                           out=ROOT / 'results' / 'Shanghai_sf70h_tum')
        out['first_lap'] = {k: summary[k] for k in ('status', 'lap_time_s', 'max_deviation_m',
                                                   'max_rear_slip', 'max_speed_mps')}
        print('first lap', out['first_lap'], flush=True)
    out['rig'] = {p: rig.step_test(setup, p, duration_s=1., car='sf70h_tum')['max_state_error_vs_reference']
                  for p in ('heave', 'roll', 'pitch')}
    d = rig.free_decay(setup, car='sf70h_tum')
    out['free_decay'] = {k: d[k] for k in ('measured_zeta', 'analytic_zeta', 'measured_damped_freq_hz',
                                           'analytic_damped_freq_hz')}
    s = handling.step_steer(setup, duration_s=3., car='sf70h_tum')
    out['step_steer_40mps'] = dict(yaw_gain=s['yaw_gain'], single_track_yaw_gain=s['single_track']['yaw_gain'],
                                   overshoot_pct=s['yaw_rate']['overshoot_pct'],
                                   understeer_gradient_deg_per_g_linear=s['single_track']['understeer_gradient_deg_per_g'])
    out['ramp_steer'] = {str(v): handling.ramp_steer(setup, v, rate_radps=.03, car='sf70h_tum')
                         for v in ((30.,) if quick else (30., 60.))}
    print('stability', json.dumps(out, default=float)[:600], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--quick', action='store_true', help='2 speeds, no first lap (smoke run)')
    ap.add_argument('--tum-raceline', help="optional: TUM laptime-simulation's Shanghai raceline (byte-identical to "
                    "vendor/racetrack-database/racelines/Shanghai.csv, so this only re-checks that)")
    ap.add_argument('--only', nargs='*', default=None)
    args = ap.parse_args()
    setup = Setup()
    track = Track('Shanghai')
    b = OCDBackend(car='sf70h_tum')
    b.reset(setup, StartPose(speed=0.))
    res = dict(car='sf70h_tum', setup='Setup() defaults')
    want = lambda k: args.only is None or k in args.only
    if want('tyres'):
        res['tyres'] = tyre_sweep(b.params)
        for r in res['tyres']:
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    if want('build_up') or want('line'):
        res['build_up'], ggv = build_up(setup, track, args.quick)
        res['solver_check'] = solver_check(setup, track, ggv)
        print('solver check', res['solver_check'])
        res['racing_line'] = racing_lines(setup, track, ggv, args.tum_raceline)
        res['gap_to_tum'] = gap_to_tum(setup, track, ggv, args.quick)
    if want('brakes'):
        res['brakes'] = brakes(setup)
        res['brake_measurement'] = brake_measurement(setup, track)
        print(json.dumps(res['brakes'], indent=1, default=float))
    if want('stability'):
        res['stability'] = stability(setup, args.quick)
    out = OUT / ('quick' if args.quick else '')
    out.mkdir(parents=True, exist_ok=True)
    name = 'results.json' if args.only is None else f'results_{"_".join(args.only)}.json'
    (out / name).write_text(json.dumps(res, indent=1, default=float))
    print('wrote', out / name)


if __name__ == '__main__':
    main()
