"""Quasi-steady-state (QSS) lap time from a g-g-v diagram measured on OCD for one setup.

The scripted driver never reaches the limit (README, Stage 2), so its lap time cannot rank
setups. The standard alternative is a QSS lap: measure the car's limits, then let TUM's
`calc_vel_profile` (forward/backward pass) find the fastest speed profile on the line.

Measured per speed v on OCD (direct axle torque, no gearbox; driver-free open-loop tests):
    ay_max(v)        peak lateral acceleration in a slow ramp steer (handling.ramp_steer)
    ax_brake(v)      peak tyre deceleration in a fast brake-pedal ramp, before the first wheel
                     passes -12 % slip (depends on brake bias), aero drag removed
    ax_traction(v)   peak tyre acceleration in a throttle ramp before rear slip passes 12 %
Engine limit: the TUM F1 engine through the best of the 8 gears (final drive knob).
A QSS lap has no suspension transients on the track (Leyton-Romero & Limebeer 2026, Sec. 1;
Masouleh & Limebeer 2016, Sec. III). The limits themselves are measured in short open-loop
manoeuvres, though: the 0.6 s brake ramp includes pitch dynamics, so dampers can shift ax_brake
and through it the lap time slightly. A QSS lap also knows nothing about yaw stability.
TUM's ggv takes one ax_max for both signs; braking is used there, and acceleration is limited
by ax_max_machines = min(engine, traction).

ERS and DRS (cars.CarSpec.ers / drs_factor) make the machine limit and the drag depend on the
position on the lap, which TUM's calc_vel_profile cannot take. With either switched on, the
same forward/backward pass runs here with a per-point machine table and drag (`_fb_closed`),
using tph's own `calc_ax_poss` for every point:
    ERS  first come, first boost (TUM em_strategy 'FCFB'): from the start line on, at or above
         vel_min_e_motor, until the lap's energy (4 MJ) is used up. As in TUM's
         calc_torque_distr, only the acceleration above the engine-only machine limit is
         charged (nothing where traction already limits), at crank power / eta_e_motor.
         Recuperation is not modelled (TUM's default has it on).
    DRS  drag x (1 - drs_factor) in the DRS zones while accelerating; full drag when braking
         (as TUM's lap.py).
"""
import numpy as np
import trajectory_planning_helpers as tph
from . import cars
from .backend import OCDBackend, StartPose, Inputs
from .handling import ramp_steer
from .manoeuvres import DT_CONTROL, STEPS, _speed_pedals
from .powertrain import Powertrain, F1_SHANGHAI
from .translator import P

SPEEDS = (15., 30., 45., 60., 75.)
SLIP_LIMIT = .12
SETTLE_S = 1.5
ETA_G = F1_SHANGHAI['eta_g']    # gearbox efficiency between the crank and the wheels


def _longitudinal_limit(setup, speed_mps, mode, ramp_s=.6, overrides=None, car='av21',
                        slip_limit=SLIP_LIMIT, brake_torque_Nm=12000.):
    """Peak tyre acceleration (+) or deceleration (-) along a pedal ramp, before slip > limit."""
    backend = OCDBackend(powertrain='direct', max_drive_torque_Nm=8000.,
                         max_brake_torque_Nm=brake_torque_Nm, overrides=overrides, car=car)
    state = backend.reset(setup, StartPose(0., 0., 0., speed_mps))
    integral = 0.
    for _ in range(int(SETTLE_S / DT_CONTROL)):  # settle on the aero load at constant speed
        error = speed_mps - state['vx']
        integral = float(np.clip(integral + error * DT_CONTROL, -5., 5.))
        state = backend.step(Inputs(0., *_speed_pedals(error, integral)), STEPS)
    best, v_best, v_prev = 0., state['vx'], state['vx']
    for k in range(int(3 * ramp_s / DT_CONTROL)):
        pedal = min(1., (k + 1) * DT_CONTROL / ramp_s)
        inputs = Inputs(0., pedal, 0.) if mode == 'traction' else Inputs(0., 0., pedal)
        state = backend.step(inputs, STEPS)
        tel = backend.get_telemetry()
        slip = [tel[f'kappa_{w}'] for w in (('RL', 'RR') if mode == 'traction' else ('FL', 'FR', 'RL', 'RR'))]
        if (max(slip) if mode == 'traction' else -min(slip)) > slip_limit:
            break
        a = (state['vx'] - v_prev) / DT_CONTROL - tel['aero_Fx_N'] / backend.params[P + 'mass_vehicle_kg']
        v_prev = state['vx']
        if abs(a) > abs(best):
            best, v_best = a, state['vx']
    return abs(best), v_best


def measure_ggv(setup, speeds=None, *, overrides=None, car='av21', slip_limit=SLIP_LIMIT,
                brake_torque_Nm=None):
    """Rows [v, ax_brake, ay_max] for TUM's ggv, plus traction rows [v, ax_traction].
    `speeds` defaults to the car's qss_speeds (SPEEDS for 'av21'). The brake ramp goes up to
    `brake_torque_Nm` in total (None: the car's `brake_torque_Nm`, else 12 kN m as before); its
    peak is stored at the ramp's start speed v, although it is reached lower (details: v_brake)."""
    spec = cars.get(car)
    speeds = spec.qss_speeds if speeds is None else speeds
    if brake_torque_Nm is None:
        brake_torque_Nm = spec.brake_torque_Nm or 12000.
    ggv, traction, details = [], [], []
    for v in speeds:
        lat = ramp_steer(setup, v, rate_radps=.03, overrides=overrides, car=car)
        brake, v_b = _longitudinal_limit(setup, v, 'brake', overrides=overrides, car=car,
                                         slip_limit=slip_limit, brake_torque_Nm=brake_torque_Nm)
        trac, v_t = _longitudinal_limit(setup, v, 'traction', overrides=overrides, car=car,
                                        slip_limit=slip_limit)
        ggv.append((v, brake, lat['max_ay_mps2']))
        traction.append((v_t, trac))
        details.append(dict(speed_mps=v, ay_max=lat['max_ay_mps2'], ax_brake=brake, v_brake=v_b,
                            ax_traction=trac, v_traction=v_t,
                            understeer_gradient_deg_per_g=lat['understeer_gradient_deg_per_g'],
                            spun=lat['spun']))
    return np.array(ggv), np.array(traction), details


def machine_limit(setup, params, speeds, ers=None, *, with_power=False):
    """Engine-limited acceleration [m/s^2] at each speed, best gear, no drag and no rotating-mass
    factor (slightly optimistic). With `ers` the electric motor's full-throttle torque is added
    (energy not checked here); `with_power` also returns its mechanical power [W] per speed."""
    m = params[P + 'mass_vehicle_kg']
    r = params[P + 'tire.rolling_radius_m.rear']
    pt = Powertrain(final_drive=setup.final_drive_ratio, vehicle_mass_kg=m, wheel_radius_m=r,
                    wheel_inertia_kgm2=2 * (params['drivetrain.I_wheel_front_kgm2']
                                            + params['drivetrain.I_wheel_rear_kgm2']), ers=ers)
    out, power = [], []
    for v in speeds:
        omega = v / r
        gears = [g for g in range(len(pt.ratios)) if pt.rpm(omega, g) <= 1.2 * pt.d['n_end']]
        if ers is None:
            torques = [pt.d['eta_g'] * pt.ratios[g] * pt.engine_torque_Nm(pt.rpm(omega, g))
                       for g in gears]
            out.append(max(torques, default=0.) / r / m)
            continue
        best = max(((pt.d['eta_g'] * pt.ratios[g] * (pt.engine_torque_Nm(pt.rpm(omega, g))
                                                      + pt.e_motor_torque_Nm(pt.rpm(omega, g), v)),
                     g) for g in gears), default=(0., None))
        out.append(best[0] / r / m)
        rpm = pt.rpm(omega, best[1]) if best[1] is not None else 0.
        power.append(pt.e_motor_torque_Nm(rpm, v) * 2 * np.pi * rpm / 60)
    return (np.array(out), np.array(power)) if with_power else np.array(out)


def path_curvature(path):
    """Curvature and element lengths of a closed (s, x, y) path, as Track computes them."""
    el = np.diff(path[:, 0])
    _, kappa = tph.calc_head_curv_num.calc_head_curv_num(path[:-1, 1:], el, True)
    return kappa, el


def drs_mask(path, zones_m, reference):
    """Points of `path` inside DRS zones given as distances along `reference` (both closed
    (s, x, y) arrays); zones may wrap over the start line."""
    s_on_path = []
    for d in np.ravel(zones_m):
        xy = [np.interp(d % reference[-1, 0], reference[:, 0], reference[:, i]) for i in (1, 2)]
        s_on_path.append(path[np.argmin(np.hypot(*(path[:-1, 1:] - xy).T)), 0])
    s, mask = path[:-1, 0], np.zeros(len(path) - 1, bool)
    for a, b in zip(s_on_path[::2], s_on_path[1::2]):
        mask |= (s >= a) & (s <= b) if a <= b else (s >= a) | (s <= b)
    return mask


def _initial_profile(radii, ggv, v_max):
    """Lateral-limit speed per point (the same fixed point iteration as tph's closed solver)."""
    v = np.sqrt(np.amin(ggv[:, 2]) * radii)
    for _ in range(100):
        prev = v
        v = np.sqrt(np.interp(v, ggv[:, 0], ggv[:, 2]) * radii)
        if np.max(np.abs(v / prev - 1.)) < .005:
            break
    return np.minimum(v, v_max)


def _fb_closed(kappa, el, ggv, machines, drag_acc, drag_dec, m, v_max, dyn_model_exp=1.):
    """Closed-lap forward/backward pass with per-point machine tables (`machines[i]`, rows
    [v, ax]) and accelerating drag `drag_acc[i]`; braking uses `drag_dec`. Two laps are swept
    in each direction and the second is kept, as in tph's closed solver. Backwards, the step from
    k to k - 1 uses that segment's length (tph uses the next one; equal on a uniform grid)."""
    n = len(kappa)
    radii = np.abs(np.divide(1., kappa, out=np.full(n, np.inf), where=kappa != 0.))
    v = np.tile(_initial_profile(radii, ggv, v_max), 2)
    idx = np.tile(np.arange(n), 2)
    for k in range(2 * n - 1):
        i = idx[k]
        a = tph.calc_vel_profile.calc_ax_poss(
            vx_start=v[k], radius=radii[i], ggv=ggv, mu=1., dyn_model_exp=dyn_model_exp,
            drag_coeff=drag_acc[i], m_veh=m, ax_max_machines=machines[i], mode='accel_forw')
        v[k + 1] = min(v[k + 1], np.sqrt(max(0., v[k] ** 2 + 2 * a * el[i])))
    v = np.tile(v[n:], 2)
    for k in range(2 * n - 1, 0, -1):     # backwards: from point k to k - 1
        i, j = idx[k], idx[k - 1]
        ax = lambda vel, p: tph.calc_vel_profile.calc_ax_poss(
            vx_start=vel, radius=radii[p], ggv=ggv, mu=1., dyn_model_exp=dyn_model_exp,
            drag_coeff=drag_dec, m_veh=m, mode='decel_backw')
        v_prev = np.sqrt(v[k] ** 2 + 2 * ax(v[k], i) * el[j])
        v_prev = min(v_prev, np.sqrt(v[k] ** 2 + 2 * ax(v_prev, j) * el[j]))
        v[k - 1] = min(v[k - 1], v_prev)
    return v[n:]


def _time(v, el):
    return tph.calc_t_profile.calc_t_profile(vx_profile=np.r_[v, v[0]], el_lengths=el)


def lap_time(setup, track, *, overrides=None, ggv_data=None, car='av21', ers=None, drs=False,
             path=None, slip_limit=SLIP_LIMIT, dyn_model_exp=None):
    """QSS lap time on `track` (a Track: its safe line and curvature).

    car: cars.CARS name; ers: the car's ERS (FCFB, per-lap energy; None = on if the car has one,
    as in OCDBackend); drs: TUM's DRS zones (Shanghai only, off by default); path: a closed
    (s, x, y) line to drive instead of track.path (e.g. track.reference, the racetrack-database
    racing line, byte-identical to TUM's Shanghai raceline); dyn_model_exp: how ax and ay
    limits combine, (ax/ax_max)^e + (ay/ay_max)^e <= 1 (default: the car's; 1 for 'av21', TUM's
    tire_model_exp 2 for 'sf70h_tum')."""
    spec = cars.get(car)
    ers = spec.ers is not None if ers is None else ers
    exp = spec.qss_dyn_model_exp if dyn_model_exp is None else dyn_model_exp
    if ers and spec.ers is None or drs and spec.drs_factor is None:
        raise ValueError(f'car {spec.name!r} has no {"ERS" if ers else "DRS"}')
    if drs and track.name != 'Shanghai':
        raise ValueError('DRS zones are only defined for Shanghai (TUM track_pars.ini)')
    ggv, traction, details = ggv_data or measure_ggv(setup, overrides=overrides, car=car,
                                                     slip_limit=slip_limit)
    backend = OCDBackend(overrides=overrides, car=car)
    backend.reset(setup, StartPose(speed=0.))
    params = backend.params
    if path is None:
        path, kappa = track.path, track.curvature
        el = np.diff(path[:, 0])
    else:
        kappa, el = path_curvature(path)
    ggv_full = np.vstack([[0., ggv[0, 1], ggv[0, 2]], ggv, [100., ggv[-1, 1], ggv[-1, 2]]])
    drag = .5 * params[P + 'aerodynamics.air_density_kgpm3'] * params[P + 'aerodynamics.c_d'] \
        * params[P + 'aerodynamics.A_m2']
    m = params[P + 'mass_vehicle_kg']
    out = dict(car=spec.name, ers=bool(ers), drs=bool(drs))
    if not ers and not drs:
        v_grid = np.arange(0., 101., 5.)
        engine = machine_limit(setup, params, v_grid)
        trac = np.interp(v_grid, traction[:, 0], traction[:, 1])
        ax_machines = np.column_stack([v_grid, np.minimum(engine, trac)])
        v = tph.calc_vel_profile.calc_vel_profile(
            ax_max_machines=ax_machines, kappa=kappa, el_lengths=el, closed=True,
            drag_coeff=drag, m_veh=m, ggv=ggv_full, v_max=100., dyn_model_exp=exp)
    else:
        v_grid = np.arange(0., 100.5, .5)   # fine grid: the motor switches on at vel_min
        trac = np.interp(v_grid, traction[:, 0], traction[:, 1])
        off = np.column_stack([v_grid, np.minimum(machine_limit(setup, params, v_grid), trac)])
        on, em_power = off, np.zeros_like(v_grid)
        if ers:
            engine_em, em_power = machine_limit(setup, params, v_grid, spec.ers, with_power=True)
            on = np.column_stack([v_grid, np.minimum(engine_em, trac)])
        drag_acc = np.full(len(kappa), drag)
        if drs:
            zones = drs_mask(path, cars.TUM_DRS_ZONES_SHANGHAI_M, track.reference)
            drag_acc[zones] *= 1. - spec.drs_factor
            out['drs_fraction_of_lap'] = float(el[zones].sum() / el.sum())
        boost = np.full(len(kappa), bool(ers))
        for iteration in range(20):
            v = _fb_closed(kappa, el, ggv_full, [on if b else off for b in boost], drag_acc,
                           drag, m, 100., exp)
            if not ers:
                break
            # FCFB: the motor supplies the acceleration above the engine-only machine limit
            nxt = np.r_[v[1:], v[0]]
            a = (nxt ** 2 - v ** 2) / (2 * el)
            extra = a + drag_acc * v ** 2 / m - np.interp(v, off[:, 0], off[:, 1])
            crank = np.clip(extra * m * v / ETA_G, 0., np.interp(v, v_grid, em_power))
            dt = 2 * el / (v + nxt)
            used = np.where(boost & (a > 0.), crank / spec.ers['eta_e_motor'] * dt, 0.)
            before = np.r_[0., np.cumsum(used)[:-1]]
            new = boost & (before < spec.ers['energy_per_lap_J'])   # only ever switches off
            last = np.nonzero(new)[0]
            out.update(ers_energy_used_J=float(used[new].sum()), ers_iterations=iteration + 1,
                       ers_converged=bool(np.array_equal(new, boost)),
                       ers_boost_until_m=float(path[last[-1], 0]) if len(last) else 0.)
            if np.array_equal(new, boost):
                break
            boost = new
    t = _time(v, el)
    out.update(lap_time_s=float(t[-1]), v_min_mps=float(v.min()), v_max_mps=float(v.max()),
               v_mean_mps=float((path[-1, 0] - path[0, 0]) / t[-1]), ggv=ggv.tolist(),
               traction=traction.tolist(), details=details, drag_coeff=drag, v_profile=v,
               s_m=path[:-1, 0])
    if spec.name == 'av21' and not ers and not drs:
        for k in ('car', 'ers', 'drs', 'v_profile', 's_m'):   # the Stage 6 record's keys
            out.pop(k)
    return out
