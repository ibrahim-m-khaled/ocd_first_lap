#!/usr/bin/env python3
"""Conservative scripted driving of the OCD vehicle equations (patched elements off by default)."""
import argparse
import csv
import json
import time
import operator
import numpy as np
from .track import Track, ROOT, file_hash, PLANNING
import trajectory_planning_helpers as tph
from shapely.geometry import Point
from .backend import OCDBackend, StartPose, DT
from .driver import ScriptedDriver, CONTROL_DT
from . import cars

CONTROL_STEPS = round(CONTROL_DT / DT)
SOURCES = ['src/binding.cpp', 'CMakeLists.txt', 'requirements.txt', 'ocd_lap/simulation.py',
           'ocd_lap/track.py', 'ocd_lap/backend.py', 'ocd_lap/driver.py', 'ocd_lap/translator.py',
           'ocd_lap/car_setup.py', 'ocd_lap/aero_map.py', 'ocd_lap/powertrain.py']

def make_backend(car='av21'):
    return OCDBackend(car=car)

def make_car(x=0., y=0., yaw=0., speed=5.):
    """Raw OCD car with the unmodified shipped parameters (used by the smoke test)."""
    backend = make_backend()
    backend.reset(None, StartPose(x, y, yaw, speed))
    return backend.car, backend.params

def validate_run_inputs(n_laps, max_time):
    """Reject invalid horizons before building a track or creating result files."""
    if isinstance(n_laps, bool):
        raise ValueError('n_laps must be a positive integer')
    try:
        n_laps = operator.index(n_laps)
    except TypeError as error:
        raise ValueError('n_laps must be a positive integer') from error
    if n_laps < 1:
        raise ValueError('n_laps must be a positive integer')
    if not np.isfinite(max_time) or max_time <= 0.:
        raise ValueError('max_time must be finite and positive')
    return n_laps

def smoke():
    car, _ = make_car()
    state = car.step(0., 150., 0., 2500)
    if not (all(np.isfinite(list(state.values()))) and state['vx'] > 5. and state['x'] > 25.):
        raise RuntimeError(f'Straight-line smoke test failed: {state}')
    print('Five-second straight-line smoke test:', json.dumps(state, indent=2))
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/smoke.json').write_text(json.dumps(state, indent=2))

def drive(name, vmax, *, max_time=2000., setup=None, n_laps=1, out=None, telemetry=False,
          backend=None, provenance=None):
    """Drive `n_laps` laps with the scripted driver; write lap.csv and summary.json to `out`.

    `setup` None keeps OCD's shipped car exactly. With `telemetry`, chassis measurements are
    sampled at every control tick and returned (and written to telemetry.csv).
    `lap_time_s` is the elapsed time at the control tick that completes the run (the Stage 0
    definition); `lap_times_s` interpolates each line crossing between control ticks.
    Returns (summary, telemetry rows).
    """
    n_laps = validate_run_inputs(n_laps, max_time)
    track = Track(name, vmax)
    if provenance is None:
        from .provenance import capture_provenance
        provenance = capture_provenance(name)
    initial_speed = min(5., track.speed[0])
    backend = backend or make_backend()
    state = backend.reset(setup, StartPose(*track.path[0, 1:], track.yaw0, initial_speed))
    metadata = backend.run_metadata()
    params = metadata.get('parameters', {})
    spec = getattr(backend, 'spec', None)
    # only another car passes its footprint, so Track-like objects without the argument still work
    footprint = () if spec is None or spec.name == 'av21' else (spec.footprint,)
    if not track.contains_car(state['x'], state['y'], state['yaw'], *footprint):
        raise RuntimeError('Start footprint outside track')
    limits = backend.control_limits()
    driver = ScriptedDriver(track, max_drive_torque_Nm=limits['drive_torque_Nm'],
                            max_brake_torque_Nm=limits['brake_torque_Nm'], car=spec or 'av21')
    driver.reset()
    rows, samples, lap_times = [], [], []
    progress, previous_s, elapsed = 0., 0., 0.
    tick_progress, tick_time = 0., 0.  # previous control tick, for interpolated lap times
    start_wall = time.monotonic()
    status = 'timeout'
    max_deviation = 0.
    original_s = None
    max_original_deviation = 0.
    min_center_clearance = float('inf')
    settled_max_slip = 0.
    min_speed, max_speed, max_slip = initial_speed, initial_speed, 0.
    out = out or ROOT / 'results' / name
    out.mkdir(parents=True, exist_ok=True)
    (out / 'parameters.json').write_text(json.dumps(params, indent=2))
    physics_steps = 0
    while elapsed < max_time:
        s, deviation = track.match([state['x'], state['y']], previous_s)
        increment = (s - previous_s + track.length / 2) % track.length - track.length / 2
        if abs(increment) > 2.:
            raise RuntimeError('Implausible path matching jump')
        progress += increment
        previous_s = s
        inputs, target, torque, brake = driver.act(state, s, backend.drive_torque_capacity())
        steer = inputs.steering_rad
        slip = max(abs(state['slip_rl']), abs(state['slip_rr']))
        original_s, original_deviation = tph.path_matching_global.path_matching_global(
            track.reference, np.array([state['x'], state['y']]),
            s_expected=original_s, s_range=20., no_interp_values=101)
        center_clearance = track.polygon.boundary.distance(Point(state['x'], state['y']))
        max_original_deviation = max(max_original_deviation, original_deviation)
        min_center_clearance = min(min_center_clearance, center_clearance)
        if elapsed > 1.:
            settled_max_slip = max(settled_max_slip, slip)
        record = dict(original_deviation_m=original_deviation, center_clearance_m=center_clearance, time_s=elapsed, distance_m=progress, target_mps=target,
                      deviation_m=deviation, steering_rad=steer, torque_Nm=torque,
                      brake_per_wheel_Nm=brake, **state)
        rows.append(record)
        if telemetry and elapsed > 0.:
            samples.append(dict(time_s=elapsed, distance_m=progress, vx=state['vx'],
                                ay_mps2=state['vx'] * state['yaw_rate'], **backend.get_telemetry()))
        max_deviation = max(max_deviation, abs(deviation))
        if progress >= (len(lap_times) + 1) * track.length:
            line = (len(lap_times) + 1) * track.length
            crossing = tick_time + (elapsed - tick_time) * (line - tick_progress) / max(
                progress - tick_progress, 1e-12)
            lap_times.append(crossing - sum(lap_times))
            if hasattr(backend, 'refill_ers'):
                backend.refill_ers()   # ERS energy is a per-lap budget
        tick_progress, tick_time = progress, elapsed
        if len(lap_times) >= n_laps:
            status = 'completed'
            break
        for _ in range(CONTROL_STEPS):
            state = backend.step(inputs)
            physics_steps += 1
            elapsed += DT
            if not all(np.isfinite(list(state.values()))):
                status = 'nonfinite'
                break
            min_speed, max_speed = min(min_speed, state['vx']), max(max_speed, state['vx'])
            max_slip = max(max_slip, abs(state['slip_rl']), abs(state['slip_rr']))
            if not track.contains_car(state['x'], state['y'], state['yaw'], *footprint):
                status = 'left_track'
                break
        if status in ('left_track', 'nonfinite'):
            break
        if len(rows) % 5000 == 0:
            print(f'{name}: {progress/track.length:.0%}, {elapsed:.1f} s, deviation {deviation:.2f} m', flush=True)
    # Terminal samples need fresh geometry, including failures between control ticks.
    if rows[-1]['time_s'] < elapsed:
        terminal = dict(rows[-1], time_s=elapsed, **state)
        if all(np.isfinite(list(state.values()))):
            s, deviation = track.match([state['x'], state['y']], previous_s)
            progress += (s - previous_s + track.length / 2) % track.length - track.length / 2
            _, original_deviation = tph.path_matching_global.path_matching_global(
                track.reference, np.array([state['x'], state['y']]),
                s_expected=original_s, s_range=20., no_interp_values=101)
            clearance = track.polygon.boundary.distance(Point(state['x'], state['y']))
            terminal.update(distance_m=progress, deviation_m=deviation,
                            original_deviation_m=original_deviation, center_clearance_m=clearance)
            max_deviation = max(max_deviation, deviation)
            max_original_deviation = max(max_original_deviation, original_deviation)
            min_center_clearance = min(min_center_clearance, clearance)
        else:
            for key in ('distance_m', 'deviation_m', 'original_deviation_m', 'center_clearance_m'):
                terminal[key] = None  # Geometry is undefined for a nonfinite state.
        rows.append(terminal)
    with (out / 'lap.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    if telemetry and samples:
        with (out / 'telemetry.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=samples[0].keys())
            writer.writeheader(); writer.writerows(samples)
    summary = dict(track=name, status=status, lap_time_s=elapsed, lap_times_s=lap_times,
                   n_laps=n_laps, setup_warnings=metadata.get('warnings', []), distance_m=progress,
                   track_length_m=track.length, max_deviation_m=max_deviation,
                   max_original_racing_line_deviation_m=max_original_deviation,
                   min_center_clearance_m=min_center_clearance,
                   max_rear_slip_after_first_second=settled_max_slip,
                   min_speed_mps=min_speed, max_speed_mps=max_speed, max_rear_slip=max_slip,
                   exit_position=None if status in ('completed', 'nonfinite') else [state['x'], state['y']],
                   max_speed_target_mps=vmax, integration_step_s=DT,
                   control_step_s=CONTROL_DT, physics_steps=physics_steps,
                   planning=PLANNING,
                   safe_line_sha256=file_hash(track.cache),
                   track_data_sha256=file_hash(ROOT / 'vendor/racetrack-database/tracks' / f'{name}.csv'),
                   boundary_check='4.2 x 2.0 m footprint at every 0.002 s step',
                   wall_time_s=time.monotonic()-start_wall)
    summary['source_sha256'] = provenance['source_sha256']
    summary['provenance'] = provenance
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary, samples

def run(name, vmax, *, max_time=2000., car='av21'):
    """CLI lap: OCD's shipped car (or `car`), one lap; exit code 1 unless completed.
    Another car writes to results/<track>_<car>, so the Stage 0 baseline files stay untouched."""
    out = None if car == 'av21' else ROOT / 'results' / f'{name}_{car}'
    summary, _ = drive(name, vmax, max_time=max_time, backend=make_backend(car), out=out)
    print(json.dumps(summary, indent=2), flush=True)
    if summary['status'] != 'completed':
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--track', default='Shanghai')
    p.add_argument('--max-speed', type=float, default=12.)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--car', default='av21', choices=sorted(cars.CARS),
                   help="'av21' (shipped OCD car, default) or 'sf70h_tum'")
    args = p.parse_args()
    smoke() if args.smoke else run(args.track, args.max_speed, car=args.car)
