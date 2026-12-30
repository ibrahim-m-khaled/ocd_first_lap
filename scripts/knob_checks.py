#!/usr/bin/env python3
"""Stage 4: check that each setup knob moves the car in the expected direction.

Original numeric pass/fail rules are retained. The aero verdict is PARTIAL when its original
rule passes: that rule never established the requested "little change at low speed" claim.
Writes docs/stage4/knob_checks.md, docs/stage4/knob_checks.json and plots.
Run:  .venv/bin/python scripts/knob_checks.py [--no-shanghai]
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ocd_lap import manoeuvres as man          # noqa: E402
from ocd_lap.backend import OCDBackend, StartPose, Inputs  # noqa: E402
from ocd_lap.car_setup import Setup            # noqa: E402
from ocd_lap.evaluate import evaluate_setup, code_version    # noqa: E402
from ocd_lap.provenance import capture_provenance  # noqa: E402
from ocd_lap.translator import SUSP            # noqa: E402
from ocd_lap.simulation import drive           # noqa: E402
from ocd_lap.track import file_hash            # noqa: E402

# lap.csv of the CLI Shanghai lap before the OCD patch (Stage 1/2, QA-verified).
PRE_PATCH_LAP_SHA256 = 'd47063dec5a9fef410e3d382ad632327ab2cc8951ebaae4c5c098522c6d1f1ef'

OUT = ROOT / 'docs/stage4'
BASE = Setup()


def row(knob, change, expected, measured, passed, valid=True):
    """`valid` False means the manoeuvre itself did not run as intended (result INVALID)."""
    return dict(knob=knob, change=change, expected=expected, measured=measured,
                result='INVALID' if not valid else 'PASS' if passed else 'FAIL')


def on_circle(results, tolerance_m=2.):
    return all(r['max_radius_error_m'] < tolerance_m for r in results.values())


def arb_share():
    r = {chi: man.constant_radius(BASE.replace(roll_stiffness_front_share=chi), 60., 26.)
         for chi in (.40, .75)}
    a, b = r[.40]['balance_deg'], r[.75]['balance_deg']
    return row('roll_stiffness_front_share', '0.40 → 0.75',
               'more understeer near the limit (balance ↑)',
               f"balance {a:+.4f}° → {b:+.4f}° at a_y {r[.75]['ay_mps2']:.1f} m/s² (R 60 m)",
               b > a, on_circle(r)), r


def brake_bias():
    r = {beta: man.straight_braking(BASE.replace(brake_bias_front=beta), 40., .6)
         for beta in (.45, .70)}
    first = lambda d: ('front' if d['rear_lock_s'] is None or (d['front_lock_s'] is not None and
                       d['front_lock_s'] < d['rear_lock_s']) else 'rear') \
        if (d['front_lock_s'] or d['rear_lock_s']) else 'none'
    fa, fb = first(r[.45]), first(r[.70])
    return row('brake_bias_front', '0.45 → 0.70', 'front wheels lock first',
               f'first to lock: {fa} → {fb} (40 m/s, 4800 N m total)',
               fb == 'front' and fa != 'front'), r


def aero_share():
    cases = dict(low=(40., 19.5), high=(250., 50.))
    r = {f'{k} {s}': man.constant_radius(BASE.replace(aero_front_share=s), *cases[k])
         for k in cases for s in (.35, .55)}
    d = {k: r[f'{k} 0.55']['balance_deg'] - r[f'{k} 0.35']['balance_deg'] for k in cases}
    result = row('aero_front_share', '0.35 → 0.55',
               'less understeer at high speed, little change at low speed',
               f"Δbalance {d['high']:+.4f}° at 50 m/s, {d['low']:+.4f}° at 19.5 m/s",
               d['high'] < 0 and abs(d['high']) > abs(d['low']), on_circle(r))
    result['original_rule_result'] = result['result']
    if result['result'] == 'PASS':
        result['result'] = 'PARTIAL'
    result['note'] = ('The original rule checks only high-speed direction and a larger magnitude '
                      'than at low speed. No acceptance bound for "little change" was specified; '
                      'the full requested behaviour is not validated.')
    return result, r


def damping():
    r = {z: man.step_steer(BASE.replace(damping_ratio_front=z, damping_ratio_rear=z), 25., .04,
                         include_trace=True)
         for z in (.15, .70)}
    a, b = r[.15], r[.70]
    ss = abs(b['final_yaw_rate'] / a['final_yaw_rate'] - 1)
    return row('damping_ratio (F and R)', '0.15 → 0.70',
               'lower yaw overshoot; steady state within 2 %',
               f"overshoot {a['overshoot']:.2%} → {b['overshoot']:.2%}; steady yaw rate Δ {ss:.2%}"
               f" (info: roll overshoot {a['roll_overshoot']:.1%} → {b['roll_overshoot']:.1%})",
               b['overshoot'] < a['overshoot'] and ss < .02), r


def heave():
    r = {f: man.accel_brake_cycles(BASE.replace(heave_freq_front_hz=f, heave_freq_rear_hz=f,
                                                heave_damping_ratio=.3 if f else 0.))
         for f in (0., 6.)}
    a, b = r[0.]['ride_height_variation_m2'], r[6.]['ride_height_variation_m2']
    return row('heave_freq (F and R)', '0 → 6 Hz (ζ_h 0.3)', 'lower ride-height variation V_h',
               f'V_h {a:.3e} → {b:.3e} m² (accel/brake 20↔60 m/s)', b < a,
               all(x['completed'] for x in r.values())), r


def packers():
    gap = .008
    setups = {'none': BASE.replace(aero_level=1.),
              'gap': BASE.replace(aero_level=1., packer_gap_front_m=gap, packer_gap_rear_m=gap)}
    r = {k: man.accel_brake_cycles(s) for k, s in setups.items()}
    free = max(r['none']['max_bump_front_m'], r['none']['max_bump_rear_m'])
    capped = max(r['gap']['max_bump_front_m'], r['gap']['max_bump_rear_m'])
    return row('packer_gap (F and R)', f'0.10 → {gap} m', 'bump travel capped at the gap (+3 mm)',
               f'max bump {free * 1e3:.1f} → {capped * 1e3:.1f} mm',
               free > gap and capped <= gap + .003, all(x['completed'] for x in r.values())), r


def final_drive():
    r = {fd: man.straight_acceleration(BASE.replace(final_drive_ratio=fd)) for fd in (1.0, .85)}
    a, b = r[1.0], r[.85]
    return row('final_drive_ratio', '1.00 → 0.85 (longer)',
               'higher top speed, slower acceleration',
               f"top speed {a['top_speed_mps']:.2f} → {b['top_speed_mps']:.2f} m/s; "
               f"40→60 m/s {a['time_from_to_s']:.2f} → {b['time_from_to_s']:.2f} s "
               f"(info: 21→40 m/s {a['time_low_s']:.2f} → {b['time_low_s']:.2f} s)",
               b['top_speed_mps'] > a['top_speed_mps'] and b['time_from_to_s'] > a['time_from_to_s']), r


def features_off():
    """Each C++ element switched off (or neutral) must give exactly the original behaviour."""
    def trace(overrides, setup=BASE):
        backend = OCDBackend(powertrain='engine', overrides=overrides)
        backend.reset(setup, StartPose(speed=25.))
        out = []
        for k in range(1500):
            s = backend.step(Inputs(.04 if k > 100 else 0., .05, 0.))
            t = backend.get_telemetry()
            out.append([s['x'], s['y'], s['yaw_rate'], t['heave_m'], t['roll_rad']])
        return np.array(out)
    # Translate the default setup, then switch each element off afterwards via overrides.
    off = {SUSP + 'four_way_damper.enabled': 0., SUSP + 'heave.enabled': 0.,
           SUSP + 'packer.enabled': 0.}
    ref = trace(off)
    diffs = {
        'four-way (ratios 1) vs linear': np.abs(trace({SUSP + 'heave.enabled': 0.,
                                                       SUSP + 'packer.enabled': 0.}) - ref).max(),
        'heave on at 0 Hz vs off': np.abs(trace({**off, SUSP + 'heave.enabled': 1.}) - ref).max(),
        'packers on, 0.10 m gap vs off': np.abs(trace({**off, SUSP + 'packer.enabled': 1.}) - ref).max(),
    }
    lap, _ = drive('Shanghai', 12.)  # the CLI lap: OCD's shipped car, patch built, all off
    same_csv = file_hash(ROOT / 'results/Shanghai/lap.csv') == PRE_PATCH_LAP_SHA256
    exact = [k for k, v in diffs.items() if k != 'four-way (ratios 1) vs linear' and v == 0.]
    passed = len(exact) == 2 and diffs['four-way (ratios 1) vs linear'] < 1e-9 and same_csv
    return row('C++ elements off', 'enabled = 0 / neutral', 'identical to original OCD',
               '; '.join(f'{k}: max |Δ| {v:.1e}' for k, v in diffs.items())
               + f"; CLI lap {lap['lap_time_s']:.2f} s, lap.csv byte-identical to pre-patch: "
               f"{'yes' if same_csv else 'NO'}", passed), \
        dict({k: float(v) for k, v in diffs.items()}, lap_csv_identical=same_csv)


def shanghai(pairs, vmax=20.):
    """evaluate_setup on Shanghai for each knob change (informational)."""
    out = {}
    for name, (a, b) in pairs.items():
        ra, rb = evaluate_setup(a, vmax=vmax), evaluate_setup(b, vmax=vmax)
        out[name] = {k: dict(lap_time_s=r['lap_time_s'], completed=r['completed'], **(r['metrics'] or {}))
                     for k, r in (('before', ra), ('after', rb))}
    return out


def plots(raw):
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for z, r in raw['damping'].items():
        trace = r['trace']
        ax[0].plot(trace['time_s'], trace['yaw_rate_radps'], label=f'ζ = {z}')
    ax[0].set(title='Measured step steer, speed held at 25 m/s', xlabel='time [s]',
              ylabel='yaw rate [rad/s]')
    ax[0].legend()
    for label, r in raw['heave'].items():
        ax[1].bar(f'heave {label} Hz', r['ride_height_variation_m2'] * 1e6)
    ax[1].set(title='Ride-height variation, accel/brake cycles', ylabel='V_h [mm²]')
    for label, r in raw['packers'].items():
        ax[2].bar(f'packers: {label}', max(r['max_bump_front_m'], r['max_bump_rear_m']) * 1e3)
    ax[2].axhline(8, color='k', ls='--', lw=1, label='gap 8 mm')
    ax[2].set(title='Max bump travel, aero level 1', ylabel='mm')
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / 'knob_checks.png', dpi=120)


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--no-shanghai', action='store_true', help='skip the evaluate_setup runs')
    p.add_argument('--out', type=Path, default=OUT, help='directory for the table, raw data and plot')
    args = p.parse_args()
    OUT = args.out.resolve()
    provenance = dict(created_utc=datetime.now(timezone.utc).isoformat(), code_version=code_version(capture_provenance('Shanghai')),
                      source_sha256={p: file_hash(ROOT / p) for p in
                                     ('scripts/knob_checks.py', 'ocd_lap/manoeuvres.py')},
                      shanghai_included=not args.no_shanghai)
    checks = dict(arb=arb_share, brake=brake_bias, aero=aero_share, damping=damping, heave=heave,
                  packers=packers, final_drive=final_drive, off=features_off)
    rows, raw = [], {}
    for name, fn in checks.items():
        r, raw[name] = fn()
        rows.append(r)
        print(f"{r['result']}  {r['knob']}: {r['measured']}", flush=True)
    pairs = {
        'roll_stiffness_front_share': (BASE.replace(roll_stiffness_front_share=.40),
                                       BASE.replace(roll_stiffness_front_share=.75)),
        'brake_bias_front': (BASE.replace(brake_bias_front=.45), BASE.replace(brake_bias_front=.70)),
        'aero_front_share': (BASE.replace(aero_front_share=.35), BASE.replace(aero_front_share=.55)),
        'damping_ratio': (BASE.replace(damping_ratio_front=.15, damping_ratio_rear=.15),
                          BASE.replace(damping_ratio_front=.7, damping_ratio_rear=.7)),
        'heave_freq': (BASE, BASE.replace(heave_freq_front_hz=6., heave_freq_rear_hz=6.,
                                          heave_damping_ratio=.3)),
        'packer_gap': (BASE, BASE.replace(packer_gap_front_m=.008, packer_gap_rear_m=.008)),
        'final_drive_ratio': (BASE, BASE.replace(final_drive_ratio=.85)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    # Never combine newly generated checks with an older, potentially incompatible lap section.
    lap = {} if args.no_shanghai else shanghai(pairs)
    # The step-steer traces only feed the plot; keep them out of the committed JSON.
    stored = dict(raw, damping={z: {k: v for k, v in r.items() if k != 'trace'}
                                for z, r in raw['damping'].items()})
    (OUT / 'knob_checks.json').write_text(json.dumps(dict(rows=rows, raw=stored, shanghai=lap,
                                                       provenance=provenance),
                                                     indent=2, default=float, allow_nan=False))
    plots(raw)
    lines = ['# Stage 4 — knob direction checks', '',
             'Generated by `scripts/knob_checks.py`. Original numeric acceptance rules are retained. '
             'PARTIAL means one part of the requested behaviour was not validated.',
             '', f"Run UTC: {provenance['created_utc']}; code fingerprint: `{provenance['code_version']}`.",
             '', '| Knob | Change | Expected | Measured | Result |', '|---|---|---|---|---|']
    lines += [f"| {r['knob']} | {r['change']} | {r['expected']} | {r['measured']} | {r['result']} |"
              for r in rows]
    lines += ['', *[f"- **{r['knob']}:** {r['note']}" for r in rows if 'note' in r]]
    if lap:
        lines += ['', '## evaluate_setup on Shanghai (20 m/s cap, informational)', '',
                  '| Knob change | Lap [s] before → after | Λ_z | V_h [m²] | balance [°] |',
                  '|---|---|---|---|---|']
        def pair(d, key, spec):  # 'n/a' where a lap failed or its metrics are invalid
            f = lambda r: 'n/a' if r.get(key) is None else format(r[key], spec)
            return f"{f(d['before'])} → {f(d['after'])}"
        for name, d in lap.items():
            lines.append(f"| {name} | {pair(d, 'lap_time_s', '.2f')} | "
                         f"{pair(d, 'tyre_load_variation', '.4f')} | "
                         f"{pair(d, 'ride_height_variation_m2', '.2e')} | "
                         f"{pair(d, 'balance_deg', '+.4f')} |")
    lines += ['', '![knob checks](knob_checks.png)', '']
    (OUT / 'knob_checks.md').write_text('\n'.join(lines))
    print(f"{sum(r['result'] == 'PASS' for r in rows)}/{len(rows)} checks pass")
    if args.no_shanghai:
        print('(Shanghai section omitted; no older results reused)')


if __name__ == '__main__':
    main()
