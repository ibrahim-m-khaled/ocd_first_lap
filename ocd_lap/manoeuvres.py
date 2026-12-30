"""Short deterministic manoeuvres for checking that each setup knob acts in the right direction.

All of them talk to the car only through the `VehicleBackend` interface (OCDBackend with the
engine powertrain and the setup applied).
Speeds are held by a PI loop on throttle and brake; paths are followed with pure pursuit.
"""
import math
import numpy as np
from .backend import OCDBackend, StartPose, Inputs, DT

DT_CONTROL = .02
STEPS = 10


def _speed_pedals(error, integral):
    """PI on speed error -> (throttle, brake) fractions."""
    u = .4 * error + .2 * integral
    return (min(1., max(0., u)), min(1., max(0., -u)))


def _sample(backend, state):
    t = backend.get_telemetry()
    front = (abs(t['alpha_FL_rad']) + abs(t['alpha_FR_rad'])) / 2
    rear = (abs(t['alpha_RL_rad']) + abs(t['alpha_RR_rad'])) / 2
    return dict(state, **t, balance_deg=math.degrees(front - rear),
                ay_mps2=state['vx'] * state['yaw_rate'])


def constant_radius(setup, radius_m, speed_mps, *, duration_s=20., settle_s=10., **backend_kw):
    """Hold `speed_mps` on a left-hand circle of `radius_m`. Returns steady-state means of
    balance (|alpha_F| - |alpha_R|, deg, positive = understeer), steering, lateral
    acceleration and front/rear load share, plus whether the car stayed on the circle."""
    backend = OCDBackend(powertrain='engine', **backend_kw)
    state = backend.reset(setup, StartPose(0., -radius_m, 0., speed_mps))
    rear_axle_m, wheelbase_m = backend.spec.rear_axle_m, backend.spec.wheelbase_m
    integral, rows, max_error = 0., [], 0.
    for k in range(int(duration_s / DT_CONTROL)):
        x, y, yaw = state['x'], state['y'], state['yaw']
        rear = np.array([x, y]) - rear_axle_m * np.array([math.cos(yaw), math.sin(yaw)])
        phi = math.atan2(rear[1], rear[0])
        lookahead = 3. + .35 * state['vx']
        goal = radius_m * np.array([math.cos(phi + lookahead / radius_m),
                                    math.sin(phi + lookahead / radius_m)])
        d = goal - rear
        alpha = math.atan2(d[1], d[0]) - yaw
        steer = float(np.clip(math.atan2(2 * wheelbase_m * math.sin(alpha), np.linalg.norm(d)),
                              -.6, .6))
        error = speed_mps - state['vx']
        integral = float(np.clip(integral + error * DT_CONTROL, -5., 5.))
        throttle, brake = _speed_pedals(error, integral)
        state = backend.step(Inputs(steer, throttle, brake), STEPS)
        if k * DT_CONTROL >= settle_s:
            rows.append(dict(_sample(backend, state), steer=state['steer_actual']))
        max_error = max(max_error, abs(math.hypot(state['x'], state['y']) - radius_m))
    m = lambda key: float(np.mean([r[key] for r in rows]))
    fz = lambda keys: float(np.mean([sum(r[f'Fz_{w}_N'] for w in keys) for r in rows]))
    return dict(balance_deg=m('balance_deg'), steer_deg=math.degrees(m('steer')),
                ay_mps2=m('ay_mps2'), speed_mps=m('vx'), max_radius_error_m=max_error,
                front_load_share=fz(('FL', 'FR')) / (fz(('FL', 'FR')) + fz(('RL', 'RR'))))


def step_steer(setup, speed_mps, steer_rad, *, duration_s=4., include_trace=False, **backend_kw):
    """Straight at `speed_mps`, then a steering step at t = 0.5 s with speed held.
    Returns yaw-rate and roll-angle overshoot (peak / final - 1), peak and final yaw rate."""
    backend = OCDBackend(powertrain='engine', **backend_kw)
    state = backend.reset(setup, StartPose(0., 0., 0., speed_mps))
    integral, yaw_rates, rolls, times = 0., [], [], []
    for k in range(int(duration_s / DT_CONTROL)):
        steer = steer_rad if k * DT_CONTROL >= .5 else 0.
        error = speed_mps - state['vx']
        integral = float(np.clip(integral + error * DT_CONTROL, -5., 5.))
        throttle, brake = _speed_pedals(error, integral)
        for j in range(STEPS):  # yaw rate at the physics rate, to catch the peak
            state = backend.step(Inputs(steer, throttle, brake))
            if k * DT_CONTROL >= .5:
                yaw_rates.append(state['yaw_rate'])
                rolls.append(backend.get_telemetry()['roll_rad'])
                times.append(k * DT_CONTROL + (j + 1) * DT)
    final = float(np.mean(yaw_rates[-250:]))
    peak = float(max(yaw_rates, key=abs))
    roll_final = float(np.mean(rolls[-250:]))
    result = dict(overshoot=peak / final - 1, peak_yaw_rate=peak, final_yaw_rate=final,
                  roll_overshoot=float(max(rolls, key=abs)) / roll_final - 1)
    if include_trace:
        result['trace'] = dict(time_s=times, yaw_rate_radps=yaw_rates, roll_rad=rolls)
    return result


def straight_braking(setup, speed_mps, brake_pedal, *, max_brake_torque_Nm=8000., lock_slip=-.2,
                     duration_s=6., **backend_kw):
    """Brake from `speed_mps` in a straight line. Returns the time each axle first exceeds
    `lock_slip` (None if it never locks) and the stopping distance."""
    backend = OCDBackend(powertrain='engine', max_brake_torque_Nm=max_brake_torque_Nm, **backend_kw)
    state = backend.reset(setup, StartPose(0., 0., 0., speed_mps))
    lock = dict(front=None, rear=None)
    t = 0.
    while t < duration_s and state['vx'] > 1.:
        state = backend.step(Inputs(0., 0., brake_pedal))
        t += DT
        tel = backend.get_telemetry()
        for axle, wheels in (('front', ('FL', 'FR')), ('rear', ('RL', 'RR'))):
            if lock[axle] is None and min(tel[f'kappa_{w}'] for w in wheels) < lock_slip:
                lock[axle] = t
    return dict(front_lock_s=lock['front'], rear_lock_s=lock['rear'], distance_m=state['x'],
                stop_time_s=t)


def straight_acceleration(setup, *, v_start=20., v_from=40., v_to=60., duration_s=60.,
                          **backend_kw):
    """Full throttle on a straight with simple traction control. Returns the time from v_from to
    v_to, from v_start + 1 m/s to v_from, and the speed reached after `duration_s` (top speed).
    Crossing times are interpolated between control ticks."""
    backend = OCDBackend(powertrain='engine', **backend_kw)
    state = backend.reset(setup, StartPose(0., 0., 0., v_start))
    t, v = 0., state['vx']
    cross = dict(low=None, from_=None, to=None)
    levels = dict(low=v_start + 1., from_=v_from, to=v_to)
    throttle = 1.
    while t < duration_s:
        slip = max(abs(state['slip_rl']), abs(state['slip_rr']))
        throttle = min(1., throttle + .05) if slip < .08 else max(0., throttle - .2)
        state = backend.step(Inputs(0., throttle, 0.), STEPS)
        for key, level in levels.items():
            if cross[key] is None and state['vx'] >= level:
                cross[key] = t + DT_CONTROL * (level - v) / max(state['vx'] - v, 1e-12)
        t, v = t + DT_CONTROL, state['vx']
    t_low, t_from, t_to = cross['low'], cross['from_'], cross['to']
    return dict(time_from_to_s=None if t_to is None or t_from is None else t_to - t_from,
                time_low_s=None if t_low is None or t_from is None else t_from - t_low,
                top_speed_mps=state['vx'])


def accel_brake_cycles(setup, *, cycles=3, v_low=20., v_high=60., **backend_kw):
    """Repeated full-throttle / full-brake cycles on a straight (pitch and aero load changes).
    Returns ride-height variation V_h and max bump travel per axle."""
    backend = OCDBackend(powertrain='engine', max_brake_torque_Nm=6000., **backend_kw)
    state = backend.reset(setup, StartPose(0., 0., 0., v_low))
    hf, hr, bump_f, bump_r, completed = [], [], 0., 0., True
    for _ in range(cycles):
        for pedal_on, done in (('throttle', lambda s: s['vx'] >= v_high),
                               ('brake', lambda s: s['vx'] <= v_low)):
            t = 0.
            while not done(state):
                if t >= 60.:
                    completed = False
                    break
                slip = max(abs(state['slip_rl']), abs(state['slip_rr']))
                pedal = 1. if pedal_on == 'brake' else (1. if slip < .1 else .3)
                state = backend.step(Inputs(0., pedal if pedal_on == 'throttle' else 0.,
                                            pedal if pedal_on == 'brake' else .0), STEPS)
                t += DT_CONTROL
                tel = backend.get_telemetry()
                hf.append(tel['ride_height_front_m'])
                hr.append(tel['ride_height_rear_m'])
                bump_f = max(bump_f, tel['bump_FL_m'], tel['bump_FR_m'])
                bump_r = max(bump_r, tel['bump_RL_m'], tel['bump_RR_m'])
    return dict(completed=completed, ride_height_variation_m2=float(np.var(hf) + np.var(hr)),
                min_ride_height_front_m=float(min(hf)), min_ride_height_rear_m=float(min(hr)),
                max_bump_front_m=bump_f, max_bump_rear_m=bump_r)
