"""evaluate_setup: drive a setup with the scripted driver and measure the chassis.

The lap measurements are the critic's later targets:
    tyre-load variation   Lambda_z = sum_i Var(F_z,i) / mean(F_z,i)^2   over the 4 tyres
    ride-height variation V_h      = Var(h_F) + Var(h_R)
    roll and pitch        max and mean of |angle|
    balance               mean(|alpha_front| - |alpha_rear|) where |a_y| > CORNER_AY;
                          positive = understeer
    wheel lift            fraction of samples with any F_z < LIFT_N (validity flag, not a target)
Telemetry is sampled once per control tick. F_z, suspension travel and ride heights are OCD
intermediate results from the last integrator stage, roll/pitch/slip angles are the end-of-step
state; both refer to the same time. a_y is approximated by v_x * yaw rate.
"""
import argparse
import hashlib
import json
import numpy as np
import math
from .car_setup import Setup, KNOBS
from .backend import OCDBackend
from pathlib import Path
from .simulation import drive, ROOT, validate_run_inputs
from .track import file_hash
from .translator import CarGeometry, roll_stiffness, SUSP, P
from .provenance import capture_provenance, provenance_digest

CORNER_AY = 2.       # [m/s^2] samples counted as cornering for the balance measure
SETTLE_S = 1.        # [s] start-up transient excluded from the measurements
LIFT_N = 50.         # [N] a tyre below this load counts as lifted


def code_version(provenance=None):
    """Source, model, native binary and runtime identity used for this run."""
    return provenance_digest(provenance if provenance is not None else capture_provenance())[:12]


def lap_metrics(samples):
    """Measurements over all samples after SETTLE_S; None if there are fewer than two."""
    kept = [s for s in samples if s['time_s'] > SETTLE_S]
    if len(kept) < 2:
        return None
    t = {k: np.array([s[k] for s in kept]) for k in kept[0]}
    required = ['time_s', 'roll_rad', 'pitch_rad', 'ay_mps2', 'ride_height_front_m',
                'ride_height_rear_m'] + [f'{prefix}_{w}_{unit}'
                for prefix, unit in (('Fz', 'N'), ('alpha', 'rad'))
                for w in ('FL', 'FR', 'RL', 'RR')]
    if not all(np.isfinite(t[k]).all() for k in required):
        return dict(valid=False, warnings=['Nonfinite chassis telemetry; metrics are undefined'],
                    samples=len(kept), tyre_load_variation=None, ride_height_variation_m2=None,
                    roll_max_deg=None, roll_mean_deg=None, pitch_max_deg=None, pitch_mean_deg=None,
                    balance_deg=None, corner_fraction=None, min_wheel_load_N=None,
                    wheel_lift_fraction=None)
    fz = [t[f'Fz_{w}_N'] for w in ('FL', 'FR', 'RL', 'RR')]
    load_valid = all(abs(f.mean()) > 1e-12 for f in fz)
    lifted = np.min(fz, axis=0) < LIFT_N
    roll, pitch = np.degrees(np.abs(t['roll_rad'])), np.degrees(np.abs(t['pitch_rad']))
    corner = np.abs(t['ay_mps2']) > CORNER_AY
    front = (np.abs(t['alpha_FL_rad']) + np.abs(t['alpha_FR_rad'])) / 2
    rear = (np.abs(t['alpha_RL_rad']) + np.abs(t['alpha_RR_rad'])) / 2
    return dict(
        valid=load_valid,
        warnings=[] if load_valid else ['Zero mean wheel load; normalized tyre-load variation is undefined'],
        tyre_load_variation=float(sum(f.var() / f.mean() ** 2 for f in fz)) if load_valid else None,
        ride_height_variation_m2=float(t['ride_height_front_m'].var() + t['ride_height_rear_m'].var()),
        roll_max_deg=float(roll.max()), roll_mean_deg=float(roll.mean()),
        pitch_max_deg=float(pitch.max()), pitch_mean_deg=float(pitch.mean()),
        balance_deg=float(np.degrees((front - rear)[corner].mean())) if corner.any() else None,
        corner_fraction=float(corner.mean()),
        min_wheel_load_N=float(np.min(fz)), wheel_lift_fraction=float(lifted.mean()),
        samples=int(len(t['time_s'])))


def effective_suspension(params):
    """What the car actually got after clamping, and ride frequencies with the tyre in series."""
    car = CarGeometry.from_params(params)
    k_phi, chi = roll_stiffness(params)
    out = dict(roll_stiffness_Nm_per_rad=k_phi, roll_stiffness_front_share=chi)
    for axle, m in zip(('front', 'rear'), car.corner_sprung_mass_kg):
        k_w = params[SUSP + f'vehicle_spring_stiffness_Npm.{axle}']
        k_t = params[P + f'tire.spring_stiffness_Npm.{axle}']
        out[f'ride_freq_with_tyre_{axle}_hz'] = math.sqrt(k_w * k_t / (k_w + k_t) / m) / (2 * math.pi)
    return out


def run_id(setup, track, n_laps, vmax, max_time, *, provenance=None):
    if provenance is None:
        provenance = capture_provenance(track)
    key = json.dumps(dict(setup=setup.to_dict(), track=track, n_laps=n_laps, vmax=vmax,
                          max_time=max_time, provenance=provenance_digest(provenance)), sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def evaluate_setup(setup, track='Shanghai', n_laps=1, *, vmax=12., max_time=2000., out_root=None):
    """Drive `n_laps` laps on `setup`; return and save a result dict (result.json).

    Runs are stored under results/setups/<track>/<run id>; the id hashes the setup, the run
    settings and the source code, so only an identical request with identical code reuses a
    folder. lap_time_s is the mean lap time, excluding the rolling-start first lap when
    n_laps > 1. Not safe for two processes evaluating the same request at once.
    """
    n_laps = validate_run_inputs(n_laps, max_time)
    provenance = capture_provenance(track)
    version = code_version(provenance)
    rid = run_id(setup, track, n_laps, vmax, max_time, provenance=provenance)
    out = Path(out_root or ROOT / 'results/setups') / track / rid
    summary, samples = drive(track, vmax, max_time=max_time, setup=setup, n_laps=n_laps,
                             out=out, telemetry=True, backend=OCDBackend(powertrain='engine'),
                             provenance=provenance)
    completed = summary['status'] == 'completed'
    result = dict(
        run_id=rid, track=track, n_laps=n_laps, vmax_mps=vmax,
        completed=completed, status=summary['status'],
        lap_time_s=float(np.mean(summary['lap_times_s'][1:] or summary['lap_times_s']))
        if completed else None,
        lap_times_s=summary['lap_times_s'], elapsed_s=summary['lap_time_s'],
        max_deviation_m=summary['max_deviation_m'],
        metrics=lap_metrics(samples),
        effective=effective_suspension(json.loads((out / 'parameters.json').read_text())),
        setup=setup.to_dict(), setup_normalized=setup.to_normalized().tolist(),
        knob_order=[k.name for k in KNOBS],
        setup_warnings=summary['setup_warnings'], wall_time_s=summary['wall_time_s'],
        code_version=version, source_sha256=summary['source_sha256'], provenance=provenance)
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def main():
    p = argparse.ArgumentParser(description='Evaluate the default setup (or a JSON setup file).')
    p.add_argument('--track', default='Shanghai')
    p.add_argument('--laps', type=int, default=1)
    p.add_argument('--max-speed', type=float, default=12.)
    p.add_argument('--setup', help='JSON file of knob values; missing knobs keep defaults')
    args = p.parse_args()
    setup = Setup(**json.loads(open(args.setup).read())) if args.setup else Setup()
    result = evaluate_setup(setup, args.track, args.laps, vmax=args.max_speed)
    print(json.dumps({k: v for k, v in result.items() if k not in ('setup', 'setup_normalized',
                                                                   'knob_order')}, indent=2))
