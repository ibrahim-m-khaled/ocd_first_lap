#!/usr/bin/env python3
"""Stage 6: verification tests (control-systems style) and a full knob-sensitivity sweep.

Part A  post rig (car at rest, road input per wheel, OCD patch 0002)
  A1 OCD vs an independent re-derivation of its vertical equations (step inputs, 4 patterns)
  A2 free decay (bounce test): log-decrement damping and frequency vs the analytic heave mode
  A3 sine-dwell Bode (heave and pitch) vs the analytic transfer functions
  A4 energy balance with exact dissipation; damper law check on OCD's own damper signals
  A5 asymmetric / velocity-dependent dampers: energy per cycle vs describing-function theory,
     damper jacking, and the knobs' effect on comfort, road holding and workspace
Part B  steering (car moving, ISO 7401 style)
  B1 small step steer and B2 sine-steer Bode vs the linear single-track model
Part C  every knob at its min and max: handling, ride and QSS lap-time deltas (shipped OCD)
Part D  the same sweep on the AC-aligned variant (ac_model.ac_aligned_overrides)

Pass/fail tolerances are fixed in RULES below; they were set after smoke tests of the default
setup and before the full run. Writes docs/stage6/{stage6.json, results.md, *.png}; --quick writes
to docs/stage6/quick/ instead, so it never replaces the full results.
Run:  .venv/bin/python scripts/stage6_checks.py [--quick]
"""
import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ocd_lap import rig, handling, qss_lap, ac_model  # noqa: E402
from ocd_lap.backend import OCDBackend, StartPose, Inputs, WHEELS  # noqa: E402
from ocd_lap.car_setup import Setup, KNOBS       # noqa: E402
from ocd_lap.evaluate import code_version        # noqa: E402
from ocd_lap.track import Track                  # noqa: E402
from ocd_lap.vertical_model import VerticalModel, four_way_force  # noqa: E402

OUT = ROOT / 'docs/stage6'
# Code that produces the Stage 6 numbers, hashed into stage6.json next to evaluate.code_version()
STAGE6_SOURCES = ('ocd_lap/rig.py', 'ocd_lap/vertical_model.py', 'ocd_lap/handling.py',
                  'ocd_lap/qss_lap.py', 'ocd_lap/ac_model.py', 'ocd_lap/manoeuvres.py',
                  'ocd_lap/backend.py', 'ocd_lap/translator.py', 'ocd_lap/aero_map.py',
                  'ocd_lap/powertrain.py', 'ocd_lap/car_setup.py', 'src/binding.cpp',
                  'scripts/stage6_checks.py')
BASE = Setup()
ASYM = BASE.replace(rebound_bump_ratio=2., fast_slow_ratio=.5)
HEAVE4 = ASYM.replace(heave_freq_front_hz=5., heave_freq_rear_hz=5., heave_damping_ratio=.4)
BLUE, ORANGE, INK, MUTED = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e'
RULES = dict(
    a1_state_error=1e-5,        # m or rad, OCD vs reference, all step patterns
    a2_zeta_abs=.005, a2_freq_rel=.01,
    a3_gain_rel=.02, a3_phase_deg=2.,
    a4_relative_residual=1e-6, a4_law_abs_N=1e-9,
    a5_df_rel=.05,              # describing-function energy vs exact
    b1_yaw_gain_rel=.08, b1_response_time_s=.03,
    b2_gain_rel=.08, b2_phase_deg=5.,
)


def verdict(ok):
    return 'PASS' if ok else 'FAIL'


# --- Part A: post rig ------------------------------------------------------------------------
def a1_reference():
    rows = []
    for setup, name in ((BASE, 'default (linear dampers)'), (ASYM, 'asymmetric four-way'),
                        (HEAVE4, 'four-way + heave 5 Hz, four-way heave dampers')):
        for p in rig.PATTERNS:
            r = rig.step_test(setup, p)
            rows.append(dict(setup=name, pattern=p, output=r['output'],
                             max_error=r['max_state_error_vs_reference'],
                             ocd=r['ocd'], reference=r['reference'], linear=r['linear'],
                             min_tyre_load_N=r['min_tyre_load_N'], trace=r['trace']))
    worst = max(r['max_error'] for r in rows)
    return dict(rows=rows, worst=worst, result=verdict(worst < RULES['a1_state_error']))


def a2_free_decay():
    rows = []
    for zeta in (.1, .2, .4):
        s = BASE.replace(damping_ratio_front=zeta, damping_ratio_rear=zeta)
        d = rig.free_decay(s)
        d.pop('trace')
        d['knob_zeta'] = zeta
        rows.append(d)
    ok = all(r['measured_zeta'] is not None and abs(r['measured_zeta'] - r['analytic_zeta']) < RULES['a2_zeta_abs']
             and abs(r['measured_damped_freq_hz'] / r['analytic_damped_freq_hz'] - 1) < RULES['a2_freq_rel']
             for r in rows[:2])  # zeta 0.4: too few peaks for a log decrement, reported only
    return dict(rows=rows, result=verdict(ok))


def a3_bode(freqs):
    out = {}
    worst_g = worst_p = 0.
    for pattern, outs in (('heave', ('heave_acc_mps2', 'dFz_FL_N', 'bump_FL_m')),
                          ('pitch', ('pitch_rad', 'dFz_FL_N', 'bump_RL_m'))):
        rows, analytic, sampled, _ = rig.bode(BASE, freqs, pattern=pattern, amplitude_m=.001,
                                              outputs_=outs)
        for o in outs:
            sim = np.array([r[o] for r in rows])
            an = sampled[o]
            g = np.abs(np.abs(sim) / np.abs(an) - 1)
            p = np.abs(np.degrees(np.angle(sim / an)))
            worst_g, worst_p = max(worst_g, g.max()), max(worst_p, p.max())
            cont = analytic[o]
            out[f'{pattern}:{o}'] = dict(
                f=list(freqs), sim=sim, analytic=cont, sampled_analytic=an,
                max_gain_err=float(g.max()), max_phase_err_deg=float(p.max()),
                sampling_vs_continuous_gain=float(np.abs(np.abs(an) / np.abs(cont) - 1).max()),
                sampling_vs_continuous_phase_deg=float(np.abs(np.degrees(np.angle(an / cont))).max()))
    return dict(curves=out, worst_gain_rel=float(worst_g), worst_phase_deg=float(worst_p),
                result=verdict(worst_g < RULES['a3_gain_rel'] and worst_p < RULES['a3_phase_deg']))


def a4_energy():
    rows = []
    for setup, name in ((BASE, 'linear'), (ASYM, 'asymmetric four-way'),
                        (HEAVE4, 'four-way + four-way heave')):
        for f in (2., 8., 20.):
            r = rig.energy_check(setup, f)
            r['setup'] = name
            rows.append(r)
    # Damper law: OCD's own logged damper force vs speed (same RK stage, so a consistent pair)
    backend = OCDBackend()
    backend.reset(ASYM, StartPose(speed=0.))
    L = dict(FL='front_left', FR='front_right', RL='rear_left', RR='rear_right')
    names = ([f'vehicle_dynamics/imr/suspension_damper_compression_speed_mps/{L[w]}' for w in WHEELS]
             + [f'vehicle_dynamics/imr/suspension_damper_force_N/{L[w]}' for w in WHEELS])
    vm = VerticalModel(backend.params)
    law_err, v_seen = 0., []
    for k in range(1500):
        z = .01 * math.sin(2 * math.pi * 6 * k * .002)
        backend.set_road([z, -z, -z, z])
        backend.step(Inputs(0., 0., 0.))
        s = np.array(backend.car.signals(names))
        fw = vm.fw
        law = four_way_force(s[:4], fw['bump_slow_Nspm'], fw['bump_fast_Nspm'], fw['rebound_slow_Nspm'],
                             fw['rebound_fast_Nspm'], fw['knee_speed_mps'])
        law_err = max(law_err, float(np.abs(s[4:] - law).max()))
        v_seen += list(s[:4])
    worst = max(abs(r['relative_residual']) for r in rows)
    return dict(rows=rows, worst_relative_residual=worst, damper_law_max_error_N=law_err,
                damper_speed_range_mps=[float(min(v_seen)), float(max(v_seen))],
                result=verdict(worst < RULES['a4_relative_residual'] and law_err < RULES['a4_law_abs_N']))


def describing_energy(V, w, fw, i):
    """Energy per cycle of the four-way law for a damper speed V sin(theta) (first harmonic)."""
    th = np.linspace(0, 2 * math.pi, 4001)
    v = V * np.sin(th)
    F = four_way_force(v, fw['bump_slow_Nspm'][i], fw['bump_fast_Nspm'][i], fw['rebound_slow_Nspm'][i],
                       fw['rebound_fast_Nspm'][i], fw['knee_speed_mps'][i])
    return float(np.trapezoid(F * v, th) / w)


def a5_asymmetric():
    cases = []
    for label, s in (('linear ρ=1', BASE), ('ρ=2', BASE.replace(rebound_bump_ratio=2.)),
                     ('ρ=3', BASE.replace(rebound_bump_ratio=3.)),
                     ('ρ=2, fast/slow 0.5', ASYM), ('ρ=1, fast/slow 0.3', BASE.replace(fast_slow_ratio=.3))):
        for f in (2., 12.):
            e = rig.energy_check(s, f, amplitude_m=.003)
            d = rig.sine_dwell(s, f, amplitude_m=.003)
            backend = OCDBackend()
            backend.reset(s, StartPose(speed=0.))
            vm = VerticalModel(backend.params)
            V = d['damper_speed_amplitude_mps']
            df = [describing_energy(V[i], 2 * math.pi * f, vm.fw, i) for i in range(4)]
            exact = e['damper_energy_per_cycle_corner_J']
            cases.append(dict(case=label, f_hz=f, damper_speed_amplitude_mps=V,
                              energy_exact_J=float(sum(exact)), energy_describing_J=float(sum(df)),
                              df_rel_error=float(sum(df) / sum(exact) - 1),
                              body_mean_offset_mm=1e3 * d['body_mean_offset_m'],
                              min_tyre_load_N=e['min_tyre_load_N']))
    ok_df = all(abs(c['df_rel_error']) < RULES['a5_df_rel'] for c in cases)
    jack = {c['case']: c['body_mean_offset_mm'] for c in cases if c['f_hz'] == 12.}
    ok_jack = jack['ρ=3'] < jack['ρ=2'] < 0 and abs(jack['linear ρ=1']) < .05
    sweep = []
    for z in (.1, .2, .3, .5, .7, 1.):
        s = BASE.replace(damping_ratio_front=z, damping_ratio_rear=z)
        r = rig.random_road(s)
        backend = OCDBackend()
        backend.reset(s, StartPose(speed=0.))
        modes = {m[2]: m for m in VerticalModel(backend.params).modes()}
        sweep.append(dict(zeta_knob=z, heave_mode_zeta=modes['heave'][1],
                          rms_heave_acc=r['rms_heave_acc_mps2'], rms_load=r['rms_tyre_load_ratio_mean'],
                          rms_bump_mm=1e3 * float(np.mean(list(r['rms_bump_m'].values())))))
    for rho in (1., 2., 3.):
        r = rig.random_road(BASE.replace(rebound_bump_ratio=rho))
        sweep.append(dict(rebound_bump_ratio=rho, rms_heave_acc=r['rms_heave_acc_mps2'],
                          rms_load=r['rms_tyre_load_ratio_mean'],
                          rms_bump_mm=1e3 * float(np.mean(list(r['rms_bump_m'].values())))))
    zs = [r for r in sweep if 'zeta_knob' in r]
    ok_travel = all(b['rms_bump_mm'] < a['rms_bump_mm'] for a, b in zip(zs, zs[1:]))
    return dict(cases=cases, describing_ok=verdict(ok_df), jacking=jack, jacking_ok=verdict(ok_jack),
                ride_sweep=sweep, travel_monotonic=verdict(ok_travel),
                result=verdict(ok_df and ok_jack and ok_travel))


# --- Part B: steering ------------------------------------------------------------------------
def b_steering(freqs):
    st = handling.step_steer(BASE, keep_trace=True)
    g_err = st['yaw_gain'] / st['single_track']['yaw_gain'] - 1
    rt_err = st['yaw_rate']['response_time_s'] - st['single_track']['yaw_rate']['response_time_s']
    rows, analytic, model = handling.steer_bode(BASE, freqs)
    sim = np.array([r['gains']['yaw_rate'] for r in rows])
    an = analytic['yaw_rate']
    ge = np.abs(np.abs(sim) / np.abs(an) - 1)
    pe = np.abs(np.degrees(np.angle(sim / an)))
    limit = handling.step_steer(BASE, steer_rad=.035)
    return dict(step=st, step_limit=limit, yaw_gain_rel_error=float(g_err),
                response_time_error_s=float(rt_err),
                b1=verdict(abs(g_err) < RULES['b1_yaw_gain_rel'] and abs(rt_err) < RULES['b1_response_time_s']),
                bode=dict(f=list(freqs), sim=sim, analytic=an, ay_sim=np.array([r['gains']['ay'] for r in rows]),
                          ay_analytic=analytic['ay'], max_gain_err=float(ge.max()),
                          max_phase_err_deg=float(pe.max())),
                b2=verdict(ge.max() < RULES['b2_gain_rel'] and pe.max() < RULES['b2_phase_deg']),
                single_track=dict(C_f=model.C_f, C_r=model.C_r,
                                  understeer_deg_per_g=math.degrees(model.understeer_gradient_rad_per_mps2) * 9.81))


# --- Part C: knob sweep ----------------------------------------------------------------------
def metrics(setup, track, ov=None):
    small = handling.step_steer(setup, overrides=ov)
    big = handling.step_steer(setup, steer_rad=.035, overrides=ov)
    sine = handling.sine_steer(setup, 1., overrides=ov)
    ramp = handling.ramp_steer(setup, 30., overrides=ov)
    backend = OCDBackend(overrides=ov)
    backend.reset(setup, StartPose(speed=0.))
    modes = {m[2]: m for m in VerticalModel(backend.params).modes()}
    road = rig.random_road(setup, overrides=ov)
    lap = qss_lap.lap_time(setup, track, overrides=ov)
    g1 = sine['gains']['yaw_rate']
    d = {g['speed_mps']: g for g in lap['details']}
    return {
        'yaw gain [1/s]': small['yaw_gain'],
        'yaw response time [s]': small['yaw_rate']['response_time_s'],
        'yaw overshoot near limit [%]': big['yaw_rate']['overshoot_pct'],
        'yaw phase @1 Hz [deg]': math.degrees(np.angle(g1)),
        'yaw gain @1 Hz / steady': abs(g1) / small['yaw_gain'],
        'roll gradient [deg/g]': small['roll_gain_deg_per_mps2'] * 9.81,
        'understeer gradient @30 m/s [deg/g]': ramp['understeer_gradient_deg_per_g'],
        'heave f [Hz]': modes['heave'][0], 'heave ζ': modes['heave'][1],
        'pitch f [Hz]': modes['pitch'][0], 'pitch ζ': modes['pitch'][1],
        'roll f [Hz]': modes['roll'][0], 'roll ζ': modes['roll'][1],
        'RMS heave acc [m/s²]': road['rms_heave_acc_mps2'],
        'RMS tyre load / static (Eq. 34)': road['rms_tyre_load_ratio_mean'],
        'RMS bump travel [mm]': 1e3 * float(np.mean(list(road['rms_bump_m'].values()))),
        'a_y max @30 m/s [m/s²]': d[30.]['ay_max'], 'a_y max @60 m/s [m/s²]': d[60.]['ay_max'],
        'a_x brake max @45 m/s [m/s²]': d[45.]['ax_brake'],
        'top speed (QSS) [m/s]': lap['v_max_mps'],
        'QSS lap Shanghai [s]': lap['lap_time_s'],
    }


# A change smaller than this (absolute) counts as "no effect"
NOISE = {'yaw gain [1/s]': .01, 'yaw response time [s]': .002, 'yaw overshoot near limit [%]': .1,
         'yaw phase @1 Hz [deg]': .1, 'yaw gain @1 Hz / steady': .001, 'roll gradient [deg/g]': .002,
         'understeer gradient @30 m/s [deg/g]': .01, 'heave f [Hz]': .01, 'heave ζ': .002,
         'pitch f [Hz]': .01, 'pitch ζ': .002, 'roll f [Hz]': .01, 'roll ζ': .002,
         'RMS heave acc [m/s²]': .005, 'RMS tyre load / static (Eq. 34)': .001,
         'RMS bump travel [mm]': .01, 'a_y max @30 m/s [m/s²]': .05, 'a_y max @60 m/s [m/s²]': .05,
         'a_x brake max @45 m/s [m/s²]': .05, 'top speed (QSS) [m/s]': .05, 'QSS lap Shanghai [s]': .02}


def c_sweep(track, quick=False, ov=None):
    base = metrics(BASE, track, ov)
    knobs = KNOBS[:4] if quick else KNOBS
    rows = []
    for k in knobs:
        lo = metrics(BASE.replace(**{k.name: k.low}), track, ov)
        hi = metrics(BASE.replace(**{k.name: k.high}), track, ov)
        delta = {m: (None if lo[m] is None or hi[m] is None else hi[m] - lo[m]) for m in base}
        effect = [m for m, v in delta.items() if v is not None and abs(v) > NOISE[m]]
        rows.append(dict(knob=k.name, low=k.low, high=k.high, unit=k.unit, low_metrics=lo,
                         high_metrics=hi, delta=delta, metrics_with_effect=effect))
    return dict(base=base, rows=rows)


# --- plots -----------------------------------------------------------------------------------
def style(ax):
    ax.grid(True, color='#e4e3df', linewidth=.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_bode(a3, b, path):
    """Dots: OCD. Dashed: the exact sampled-rig model the A3 check uses (steer: single-track).
    OCD's phase is drawn on the model's branch (model phase + their difference)."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    panels = [('heave:heave_acc_mps2', 'Heave: body accel / road [1/s²]'),
              ('heave:dFz_FL_N', 'Heave: FL tyre load / road [N/m]'),
              ('pitch:pitch_rad', 'Pitch: pitch / road [rad/m]')]
    curves = [(a3['curves'][k]['f'], a3['curves'][k]['sampled_analytic'], a3['curves'][k]['sim'], t,
               'model (linear 7-DOF, sampled rig)', 'OCD sine dwell') for k, t in panels]
    bd = b['bode']
    curves.append((bd['f'], bd['analytic'], bd['sim'], 'Steer: yaw rate / steer at 40 m/s [1/s]',
                   'single-track model', 'OCD sine steer'))
    for col, (f, an, sim, title, l_an, l_sim) in enumerate(curves):
        an, sim = np.asarray(an), np.asarray(sim)
        ph = np.degrees(np.unwrap(np.angle(an)))
        axes[0, col].loglog(f, np.abs(an), '--', color=ORANGE, lw=2, label=l_an)
        axes[0, col].loglog(f, np.abs(sim), 'o', color=BLUE, ms=6, label=l_sim)
        axes[1, col].semilogx(f, ph, '--', color=ORANGE, lw=2)
        axes[1, col].semilogx(f, ph + np.degrees(np.angle(sim / an)), 'o', color=BLUE, ms=6)
        axes[0, col].set_title(title, fontsize=10, color=INK)
        axes[1, col].set_xlabel('frequency [Hz]', fontsize=9)
    axes[1, 0].set_ylabel('phase [deg]', fontsize=9)
    axes[0, 0].set_ylabel('gain', fontsize=9)
    for ax in axes.flat:
        style(ax)
    axes[0, 0].legend(fontsize=8, frameon=False)
    axes[0, 3].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sweep(res, path, metric='QSS lap Shanghai [s]'):
    """Δ(metric) from knob min to max, shipped OCD vs the AC-aligned variant."""
    rows_c, rows_d = res['c']['rows'], res['d']['sweep']['rows']
    names = [r['knob'] for r in rows_c]
    dc = np.array([r['delta'][metric] for r in rows_c], float)
    dd = np.array([r['delta'][metric] for r in rows_d], float)
    order = np.argsort(-np.maximum(np.abs(dc), np.abs(dd)))
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(y - .2, dc[order], height=.38, color=BLUE, label='shipped OCD tyre, roll centre 0.2 m')
    ax.barh(y + .2, dd[order], height=.38, color=ORANGE,
            label='AC-aligned (placeholder LS_EXP 0.8, roll centre 0.05 m)')
    ax.set_yticks(y, [names[i] for i in order], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=.8)
    ax.set_xlabel(f'Δ {metric}, knob min → max (negative = faster)', fontsize=9)
    ax.set_title('QSS lap-time sensitivity per knob (Shanghai)', fontsize=10, color=INK)
    style(ax)
    ax.legend(fontsize=8, frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_steps(a1, b, path):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, p in zip(axes[:3], ('heave', 'pitch', 'roll')):
        r = next(r for r in a1['rows'] if r['pattern'] == p and r['setup'].startswith('default'))
        tr = r['trace']
        ax.plot(tr['t'], tr['linear'], '--', color=ORANGE, lw=2, label='analytic (linear)')
        ax.plot(tr['t'], tr['ocd'], color=BLUE, lw=1.2, label='OCD')
        ax.set_xlim(0, 1.5)
        ax.set_title(f'5 mm road step, {p} pattern: {r["output"]}', fontsize=9, color=INK)
        ax.set_xlabel('time [s]', fontsize=9)
    tr = b['step']['trace']
    axes[3].plot(tr['t'], tr['yaw_rate_single_track'], '--', color=ORANGE, lw=2, label='single-track model')
    axes[3].plot(tr['t'], tr['yaw_rate'], color=BLUE, lw=1.2, label='OCD')
    axes[3].set_xlim(.8, 2.)
    axes[3].set_title('0.01 rad step steer at 40 m/s: yaw rate [rad/s]', fontsize=9, color=INK)
    axes[3].set_xlabel('time [s]', fontsize=9)
    for ax in axes:
        style(ax)
    axes[0].legend(fontsize=8, frameon=False)
    axes[3].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_damper(a5, path):
    backend = OCDBackend()
    backend.reset(ASYM, StartPose(speed=0.))
    fw = VerticalModel(backend.params).fw
    v = np.linspace(-.4, .4, 401)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    lin = four_way_force(v, *(fw[k][0] for k in ('bump_slow_Nspm', 'bump_slow_Nspm', 'bump_slow_Nspm',
                                                  'bump_slow_Nspm', 'knee_speed_mps')))
    axes[0].plot(v, lin, '--', color=ORANGE, lw=2, label='linear (ρ=1)')
    axes[0].plot(v, four_way_force(v, fw['bump_slow_Nspm'][0], fw['bump_fast_Nspm'][0],
                                   fw['rebound_slow_Nspm'][0], fw['rebound_fast_Nspm'][0],
                                   fw['knee_speed_mps'][0]), color=BLUE, lw=2, label='ρ=2, fast/slow 0.5')
    axes[0].set_xlabel('damper speed [m/s] (+ = rebound)', fontsize=9)
    axes[0].set_title('Front damper force [N]', fontsize=10, color=INK)
    axes[0].legend(fontsize=8, frameon=False)
    sw = [r for r in a5['ride_sweep'] if 'zeta_knob' in r]
    z = [r['zeta_knob'] for r in sw]
    axes[1].plot(z, [r['rms_load'] for r in sw], 'o-', color=BLUE, lw=2, label='RMS tyre load / static')
    axes[1].set_xlabel('damping-ratio knob ζ (F = R)', fontsize=9)
    axes[1].set_title('Road holding on ISO 8608 class A, 50 m/s', fontsize=10, color=INK)
    axes[2].plot(z, [r['rms_bump_mm'] for r in sw], 'o-', color=BLUE, lw=2)
    axes[2].set_xlabel('damping-ratio knob ζ (F = R)', fontsize=9)
    axes[2].set_title('Workspace: RMS bump travel [mm]', fontsize=10, color=INK)
    for ax in axes:
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --- report ----------------------------------------------------------------------------------
def fmt(x, n=4):
    if x is None:
        return '—'
    if isinstance(x, complex):
        return f'{abs(x):.4g}∠{math.degrees(np.angle(x)):.1f}°'
    return f'{x:.{n}g}'


GROUPS = {
    'Handling (40 m/s steps and 1 Hz sine; 30 m/s ramp)': (
        'yaw gain [1/s]', 'yaw response time [s]', 'yaw overshoot near limit [%]',
        'yaw phase @1 Hz [deg]', 'yaw gain @1 Hz / steady', 'roll gradient [deg/g]',
        'understeer gradient @30 m/s [deg/g]'),
    'Ride (analytic modes of the verified model; ISO 8608 class A road at 50 m/s on the rig)': (
        'heave f [Hz]', 'heave ζ', 'pitch f [Hz]', 'pitch ζ', 'roll f [Hz]', 'roll ζ',
        'RMS heave acc [m/s²]', 'RMS tyre load / static (Eq. 34)', 'RMS bump travel [mm]'),
    'Limits and QSS lap (Shanghai safe line)': (
        'a_y max @30 m/s [m/s²]', 'a_y max @60 m/s [m/s²]', 'a_x brake max @45 m/s [m/s²]',
        'top speed (QSS) [m/s]', 'QSS lap Shanghai [s]'),
}


def sweep_tables(sweep):
    lines = []
    for title, cols in GROUPS.items():
        lines += [f'**{title}** — Δ = value at knob max − value at knob min; · = |Δ| below the '
                  'noise threshold in `NOISE`', '',
                  '| Knob (min → max) | ' + ' | '.join(cols) + ' |',
                  '|---|' + '---:|' * len(cols)]
        lines.append('| *default setup value* | ' + ' | '.join(fmt(sweep['base'][c]) for c in cols) + ' |')
        for r in sweep['rows']:
            cells = []
            for c in cols:
                d = r['delta'][c]
                cells.append('—' if d is None else '·' if abs(d) <= NOISE[c] else f'{d:+.3g}')
            lines.append(f"| {r['knob']} ({fmt(r['low'])} → {fmt(r['high'])}) | " + ' | '.join(cells) + ' |')
        lines.append('')
    return lines


def render(res):
    a1, a2, a3, a4, a5, b = (res[k] for k in ('a1', 'a2', 'a3', 'a4', 'a5', 'b'))
    L = ['# Stage 6 results (generated by scripts/stage6_checks.py)', '',
         f"Run UTC: {res['run_utc']}; code fingerprint: `{res['code_version']}`; Stage 6 sources: "
         f"`{res.get('stage6_sources_sha256', '?')[:12]}` (sha256 over STAGE6_SOURCES + patches). "
         'Narrative and interpretation: [stage6.md](stage6.md).', '',
         '| Check | Rule | Measured | Result |', '|---|---|---|---|',
         f"| A1 OCD vs independent re-derivation, 5 mm road steps (heave/pitch/roll/warp; linear, asymmetric four-way, four-way heave) | max state error < {RULES['a1_state_error']:g} | {a1['worst']:.2e} | {a1['result']} |",
         f"| A2 free decay (bounce test) vs analytic heave mode | abs(Δζ) < {RULES['a2_zeta_abs']}, abs(Δf)/f < {RULES['a2_freq_rel']:.0%} | " + '; '.join(f"knob ζ {r['knob_zeta']}: ζ {fmt(r['measured_zeta'], 3)} vs {fmt(r['analytic_zeta'], 3)}, f_d {fmt(r['measured_damped_freq_hz'], 4)} vs {fmt(r['analytic_damped_freq_hz'], 4)} Hz" for r in a2['rows']) + f" | {a2['result']} |",
         f"| A3 sine-dwell Bode 0.5–30 Hz (heave, pitch; body, tyre load, travel) vs exact sampled-rig transfer function | gain < {RULES['a3_gain_rel']:.0%}, phase < {RULES['a3_phase_deg']}° | {a3['worst_gain_rel']:.2%}, {a3['worst_phase_deg']:.2f}° | {a3['result']} |",
         f"| A4 energy balance, exact dissipation (2/8/20 Hz, three damper configurations) | abs(residual) / W_damper < {RULES['a4_relative_residual']:g}; damper law < {RULES['a4_law_abs_N']:g} N | {a4['worst_relative_residual']:.1e}; law {a4['damper_law_max_error_N']:.1e} N | {a4['result']} |",
         f"| A5 asymmetric dampers: describing-function energy, jacking direction, travel vs ζ | DF within {RULES['a5_df_rel']:.0%}; ρ>1 jacks down, more for ρ=3; RMS travel falls with ζ | DF {a5['describing_ok']}; jacking {', '.join(f'{k} {v:+.2f} mm' for k, v in a5['jacking'].items())}; travel {a5['travel_monotonic']} | {a5['result']} |",
         f"| B1 0.01 rad step steer, 40 m/s, vs single-track model | yaw gain < {RULES['b1_yaw_gain_rel']:.0%}, response time < {RULES['b1_response_time_s']} s | gain {b['yaw_gain_rel_error']:+.1%}, response time {b['response_time_error_s']:+.3f} s | {b['b1']} |",
         f"| B2 sine-steer Bode 0.1–5 Hz vs single-track model | gain < {RULES['b2_gain_rel']:.0%}, phase < {RULES['b2_phase_deg']}° | {b['bode']['max_gain_err']:.1%}, {b['bode']['max_phase_err_deg']:.1f}° | {b['b2']} |",
         '', '## A5 — asymmetric and velocity-dependent dampers', '',
         '| Damper | f [Hz] | damper speed amplitude F/R [m/s] | energy/cycle exact [J] | describing function [J] | error | body mean offset [mm] | min tyre load [N] |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in a5['cases']:
        V = c['damper_speed_amplitude_mps']
        L.append(f"| {c['case']} | {c['f_hz']:g} | {V[0]:.3f} / {V[2]:.3f} | {c['energy_exact_J']:.2f} | {c['energy_describing_J']:.2f} | {c['df_rel_error']:+.1%} | {c['body_mean_offset_mm']:+.3f} | {c['min_tyre_load_N']:.0f} |")
    L += ['', '| Ride knob | heave-mode ζ | RMS heave acc [m/s²] | RMS tyre load / static | RMS bump travel [mm] |',
          '|---|---:|---:|---:|---:|']
    for r in a5['ride_sweep']:
        knob = f"ζ knob {r['zeta_knob']}" if 'zeta_knob' in r else f"rebound/bump {r['rebound_bump_ratio']}"
        L.append(f"| {knob} | {fmt(r.get('heave_mode_zeta'), 3)} | {r['rms_heave_acc']:.3f} | {r['rms_load']:.4f} | {r['rms_bump_mm']:.3f} |")
    st = b['step']
    L += ['', '## B — steering', '',
          f"Single-track model at the measured loads: C_f {b['single_track']['C_f']:.0f} N/rad, C_r {b['single_track']['C_r']:.0f} N/rad, understeer gradient {b['single_track']['understeer_deg_per_g']:.3f} deg/g.", '',
          '| Step steer, 40 m/s | yaw gain [1/s] | response time [s] | peak response time [s] | overshoot [%] |', '|---|---:|---:|---:|---:|',
          f"| OCD 0.01 rad | {st['yaw_gain']:.3f} | {st['yaw_rate']['response_time_s']:.3f} | {fmt(st['yaw_rate']['peak_response_time_s'], 3)} | {st['yaw_rate']['overshoot_pct']:.2f} |",
          f"| single-track 0.01 rad | {st['single_track']['yaw_gain']:.3f} | {st['single_track']['yaw_rate']['response_time_s']:.3f} | {fmt(st['single_track']['yaw_rate']['peak_response_time_s'], 3)} | {st['single_track']['yaw_rate']['overshoot_pct']:.2f} |",
          f"| OCD 0.035 rad (near limit, a_y {b['step_limit']['ay']['steady']:.1f} m/s²) | {b['step_limit']['yaw_gain']:.3f} | {b['step_limit']['yaw_rate']['response_time_s']:.3f} | {fmt(b['step_limit']['yaw_rate']['peak_response_time_s'], 3)} | {b['step_limit']['yaw_rate']['overshoot_pct']:.2f} |",
          '', '## C — knob sweep, shipped OCD tyre and roll centre', '']
    L += sweep_tables(res['c'])
    L += ['## D — knob sweep, AC-aligned variant (PLACEHOLDER tyre LS_EXP 0.8, roll centre 0.05 m)', '']
    L += sweep_tables(res['d']['sweep'])
    L += ['![Lap sensitivity](lap_sensitivity.png)', '', '![Bode](bode.png)', '', '![Steps](steps.png)', '',
          '![Dampers](dampers.png)', '']
    return '\n'.join(L)


def to_json(o):
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_json(o.tolist())
    if isinstance(o, complex):
        return dict(re=o.real, im=o.imag)
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def plot_all(res, steps=True):
    plot_bode(res['a3'], res['b'], OUT / 'bode.png')
    if steps:
        plot_steps(res['a1'], res['b'], OUT / 'steps.png')
    plot_damper(res['a5'], OUT / 'dampers.png')
    plot_sweep(res, OUT / 'lap_sensitivity.png')


def sources_digest():
    import hashlib
    h = hashlib.sha256()
    for rel in STAGE6_SOURCES + tuple(str(p.relative_to(ROOT)) for p in sorted((ROOT / 'patches').glob('*.patch'))):
        h.update(rel.encode() + b'\0' + (ROOT / rel).read_bytes())
    return h.hexdigest()


def from_json(o):
    if isinstance(o, dict):
        if set(o) == {'re', 'im'}:
            return complex(o['re'], o['im'])
        return {k: from_json(v) for k, v in o.items()}
    if isinstance(o, list):
        return [from_json(v) for v in o]
    return o


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='4 knobs only in Part C')
    ap.add_argument('--replot', action='store_true',
                    help='redraw the figures (except the step traces) and results.md from stage6.json')
    args = ap.parse_args()
    if args.replot:
        res = from_json(json.loads((OUT / 'stage6.json').read_text()))
        plot_all(res, steps=False)
        (OUT / 'results.md').write_text(render(res))
        return
    if args.quick:
        OUT = OUT / 'quick'
    OUT.mkdir(parents=True, exist_ok=True)
    track = Track('Shanghai', 20.)
    res = dict(run_utc=datetime.now(timezone.utc).isoformat(), code_version=code_version(),
               stage6_sources_sha256=sources_digest(), rules=RULES)
    res['a1'] = a1_reference()
    print('A1', res['a1']['result'], res['a1']['worst'])
    res['a2'] = a2_free_decay()
    print('A2', res['a2']['result'])
    freqs = [.5, 1., 2., 3., 4., 6., 8., 10., 15., 20., 25., 30.]
    res['a3'] = a3_bode(freqs)
    print('A3', res['a3']['result'], res['a3']['worst_gain_rel'], res['a3']['worst_phase_deg'])
    res['a4'] = a4_energy()
    print('A4', res['a4']['result'], res['a4']['worst_relative_residual'], res['a4']['damper_law_max_error_N'])
    res['a5'] = a5_asymmetric()
    print('A5', res['a5']['result'])
    res['b'] = b_steering([.1, .2, .5, 1., 1.5, 2., 3., 4., 5.])
    print('B', res['b']['b1'], res['b']['b2'])
    res['c'] = c_sweep(track, quick=args.quick)
    print('C done (shipped OCD tyre and roll centre)')
    backend = OCDBackend()
    backend.reset(BASE, StartPose(speed=0.))
    ov = ac_model.ac_aligned_overrides(backend.params)
    res['d'] = dict(overrides=ov, ls_exp=.8, roll_centre_m=ac_model.ROLL_CENTRE_PLACEHOLDER_M,
                    sweep=c_sweep(track, quick=args.quick, ov=ov))
    print('D done (AC-aligned variant)')
    plot_all(res)
    for r in res['a1']['rows']:
        r.pop('trace')
    res['b']['step'].pop('trace')
    (OUT / 'stage6.json').write_text(json.dumps(to_json(res), indent=1))
    (OUT / 'results.md').write_text(render(res))
    print('wrote', OUT / 'stage6.json')


if __name__ == '__main__':
    main()
