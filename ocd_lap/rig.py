"""Virtual post rig on the real OCD model (car at rest, road height per wheel via patch 0002).

Each test drives `OCDBackend` through `set_road`, logs OCD's own state vector at 500 Hz, and
compares it with `VerticalModel`, an independent re-derivation of the same equations:
    step_test     road step (bump) in a heave / pitch / roll / warp pattern: time-domain metrics
    sine_dwell    one frequency: first-harmonic gains, damper energy per cycle, energy balance,
                  mean body offset (damper jacking)
    bode          sine dwells over a frequency list, against the analytic transfer function
    free_decay    body released from a displaced position: log decrement vs. analytic mode
    random_road   ISO 8608 road at a given speed (rear = front delayed by the wheelbase):
                  comfort, road holding (normalised RMS tyre-load variation) and workspace
"""
import math
import numpy as np
from scipy.integrate import simpson, solve_ivp
from scipy.linalg import expm
from .backend import OCDBackend, StartPose, Inputs, DT, WHEELS
from .vertical_model import VerticalModel, four_way_force

PATTERNS = {'heave': (1., 1., 1., 1.), 'pitch': (1., 1., -1., -1.), 'roll': (1., -1., 1., -1.),
            'warp': (1., -1., -1., 1.)}
# Output reported for each pattern's step response
RESPONSE = {'heave': 'heave_m', 'pitch': 'pitch_rad', 'roll': 'roll_rad', 'warp': 'dFz_FL_N'}
_X = ('z_m', 'phi_rad', 'theta_rad', 'z_w_FL_m', 'z_w_FR_m', 'z_w_RL_m', 'z_w_RR_m', 'v_z_mps',
      'phi_dot_radps', 'theta_dot_radps', 'v_z_w_FL_mps', 'v_z_w_FR_mps', 'v_z_w_RL_mps',
      'v_z_w_RR_mps')
STATE_SIGNALS = ['vehicle_dynamics/x_vec/' + k for k in _X]


def run(setup, road, ext=None, *, overrides=None, car='av21'):
    """Hold road[k] (N x 4) and ext[k] (N x 3: F_z, M_x, M_y) for physics step k.
    Returns (states at the step ends (N x 14), VerticalModel of the applied parameters)."""
    backend = OCDBackend(overrides=overrides, car=car)
    backend.reset(setup, StartPose(speed=0.))
    road = np.asarray(road, float)
    ext = np.zeros((len(road), 3)) if ext is None else np.asarray(ext, float)
    x = np.empty((len(road), 14))
    for k in range(len(road)):
        backend.set_road(road[k], (0., 0., ext[k, 0]), (ext[k, 1], ext[k, 2], 0.))
        backend.step(Inputs(0., 0., 0.))
        x[k] = backend.car.signals(STATE_SIGNALS)
    return x, VerticalModel(backend.params)


def outputs(vm, x, road):
    """Ride metrics from states: body DOF, bump travel, dynamic tyre load, damper speed/force."""
    q, qd = x[:, :7], x[:, 7:]
    v = qd @ vm.G.T
    out = dict(heave_m=q[:, 0], roll_rad=q[:, 1], pitch_rad=q[:, 2],
               heave_acc_mps2=np.gradient(qd[:, 0], DT))
    for i, w in enumerate(WHEELS):
        out[f'bump_{w}_m'] = -(q @ vm.G[i])
        out[f'dFz_{w}_N'] = -vm.c_t[i] * (q[:, 3 + i] - road[:, i])
        out[f'damper_v_{w}_mps'] = v[:, i]
    out['damper_F_N'] = damper_force(vm, v)
    return out


def min_tyre_load(vm, out, keep):
    """Smallest tyre load [N] in `keep`; <= 0 means a wheel left the road (nonlinear)."""
    static = vm.c_t * vm.t0
    return float(min((static[i] + out[f'dFz_{w}_N'][keep]).min() for i, w in enumerate(WHEELS)))


def heave_damper_power(vm, v):
    """Power [W] dissipated by both heave dampers: axle force x mean axle damper speed."""
    p = 0.
    for i, (j, k) in enumerate(((0, 1), (2, 3))):
        va = .5 * (v[j] + v[k])
        if vm.heave_four_way:
            p += float(four_way_force(va, *(vm.hfw[key][i] for key in (
                'bump_slow_Nspm', 'bump_fast_Nspm', 'rebound_slow_Nspm', 'rebound_fast_Nspm',
                'knee_speed_mps')))) * va
        else:
            p += vm.d_h[i] * va * va
    return p


def damper_force(vm, v):
    if vm.four_way:
        fw = vm.fw
        return four_way_force(v, fw['bump_slow_Nspm'], fw['bump_fast_Nspm'],
                              fw['rebound_slow_Nspm'], fw['rebound_fast_Nspm'], fw['knee_speed_mps'])
    return vm.d_lin * v


def linear_zoh(vm, road, ext=None):
    """Exact zero-order-hold response of the linear model (same input timing as the rig)."""
    A, B = vm.state_space()
    n = A.shape[0]
    big = expm(np.block([[A, B], [np.zeros((7, n + 7))]]) * DT)
    Ad, Bd = big[:n, :n], big[:n, n:]
    u = np.zeros((len(road), 7))
    u[:, :4] = road
    if ext is not None:
        u[:, 4:] = ext
    x, out = np.zeros(n), np.empty((len(road), n))
    for k in range(len(road)):
        x = Ad @ x + Bd @ u[k]
        out[k] = x
    return out


def step_metrics(t, y, t0):
    """Rise time (10-90 %), peak time, overshoot and 2 % settling time of a step response."""
    final = float(np.mean(y[t > t[-1] - .2]))
    after = t >= t0
    tt, yy = t[after] - t0, y[after] / final
    i_peak = int(np.argmax(yy))
    rise = tt[np.argmax(yy >= .9)] - tt[np.argmax(yy >= .1)]
    outside = np.nonzero(np.abs(yy - 1) > .02)[0]
    if not len(outside):
        settle = 0.
    elif outside[-1] + 1 < len(tt):
        settle = float(tt[outside[-1] + 1])
    else:
        settle = None  # still outside the 2 % band at the end of the run
    return dict(final=final, rise_time_s=float(rise), peak_time_s=float(tt[i_peak]),
                overshoot_pct=float(100 * (yy[i_peak] - 1)), settling_time_s=settle)


def step_test(setup, pattern='heave', amplitude_m=.005, duration_s=5., t0=.1, overrides=None,
              car='av21'):
    """Road step of `amplitude_m` in `pattern` at t0. Returns metrics for OCD, the nonlinear
    reference and the linear model, the max OCD-reference state error, and traces."""
    n = int(round(duration_s / DT))
    t = (np.arange(n) + 1) * DT
    road = np.outer((t > t0).astype(float), PATTERNS[pattern]) * amplitude_m
    x, vm = run(setup, road, overrides=overrides, car=car)
    ref = vm.simulate(road, DT)
    lin = linear_zoh(vm, road)
    name = RESPONSE[pattern]
    pick = lambda xs: outputs(vm, xs, road)[name]
    res = dict(pattern=pattern, amplitude_m=amplitude_m, output=name,
               ocd=step_metrics(t, pick(x), t0), reference=step_metrics(t, pick(ref), t0),
               linear=step_metrics(t, pick(lin), t0),
               max_state_error_vs_reference=float(np.abs(x[:, :7] - ref[:, :7]).max()),
               max_state_error_vs_linear=float(np.abs(x[:, :7] - lin[:, :7]).max()),
               min_tyre_load_N=min_tyre_load(vm, outputs(vm, x, road), slice(None)))
    res['trace'] = dict(t=t, ocd=pick(x), linear=pick(lin))
    return res


def harmonic(t, y, f):
    """Mean and first-harmonic complex amplitude of y(t) at frequency f (least squares)."""
    w = 2 * math.pi * f
    basis = np.column_stack([np.ones_like(t), np.cos(w * t), np.sin(w * t)])
    c = np.linalg.lstsq(basis, y, rcond=None)[0]
    return c[0], c[1] - 1j * c[2]  # y ~ mean + Re(A e^{jwt})


def sine_dwell(setup, f_hz, *, pattern='heave', amplitude_m=.002, settle_cycles=None,
               cycles=10, overrides=None, keep_trace=False, car='av21'):
    """Sinusoidal road at f_hz. Uses the last `cycles` whole cycles after settling. Damper work
    (corners + heave) is Simpson-integrated from 500 Hz samples, so the energy residual here is a
    quadrature check only; `energy_check` integrates it exactly."""
    settle_s = max(2.5, (settle_cycles or 0) / f_hz)
    n_settle = int(round(settle_s / DT))
    n_meas = int(round(cycles / f_hz / DT))
    n = n_settle + n_meas
    tk = np.arange(n) * DT  # road[k] is held on [tk, tk + DT]; the state is logged at tk + DT
    road = np.outer(amplitude_m * np.sin(2 * math.pi * f_hz * (tk + DT / 2)), PATTERNS[pattern])
    x, vm = run(setup, road, overrides=overrides, car=car)
    t = tk + DT
    meas = slice(n_settle, n)
    out = outputs(vm, x, road)
    road_c = harmonic(tk[meas] + DT / 2, road[meas, 0], f_hz)[1]  # held value = midpoint sample
    gains = {}
    for key, y in out.items():
        if key == 'damper_F_N':
            continue
        mean, amp = harmonic(t[meas], y[meas], f_hz)
        gains[key] = dict(gain=complex(amp / road_c), mean=float(mean))
    # Energy over the measured cycles: E(end) - E(start) = W_road - W_damper + W_phantom
    q, qd = x[:, :7], x[:, 7:]
    i0, i1 = n_settle - 1, n - 1
    E = lambda k, r: vm.energy(q[k], qd[k], r)
    w_road = sum(E(k, road[k + 1]) - E(k, road[k]) for k in range(i0, i1))
    v = out['damper_v_FL_mps'], out['damper_v_FR_mps'], out['damper_v_RL_mps'], out['damper_v_RR_mps']
    p_damp = np.sum(out['damper_F_N'] * np.column_stack(v), axis=1) + np.array(
        [heave_damper_power(vm, vk) for vk in np.column_stack(v)])
    R = np.array([vm.suspension_force(q[k], qd[k]) for k in range(i0, i1 + 1)])
    p_ph = np.array([vm.phantom_power(qd[k], R[j]) for j, k in enumerate(range(i0, i1 + 1))])
    w_damp = float(simpson(p_damp[i0:i1 + 1], dx=DT))
    w_ph = float(simpson(p_ph, dx=DT))
    dE = E(i1, road[i1]) - E(i0, road[i0])
    per_corner = [float(simpson((out['damper_F_N'][:, i] * v[i])[i0:i1 + 1], dx=DT)) / cycles
                  for i in range(4)]
    res = dict(f_hz=f_hz, pattern=pattern, amplitude_m=amplitude_m, gains=gains,
               damper_energy_per_cycle_J=w_damp / cycles, damper_energy_per_cycle_corner_J=per_corner,
               road_work_per_cycle_J=w_road / cycles, phantom_work_per_cycle_J=w_ph / cycles,
               energy_change_J=dE,
               energy_residual_J=dE - (w_road - w_damp + w_ph),
               energy_residual_without_phantom_J=dE - (w_road - w_damp),
               damper_speed_amplitude_mps=[float(abs(harmonic(t[meas], vi[meas], f_hz)[1])) for vi in v],
               body_mean_offset_m=gains['heave_m']['mean'],
               min_tyre_load_N=min_tyre_load(vm, out, meas))
    if keep_trace:
        res['trace'] = dict(t=t, road=road, x=x, damper_F_N=out['damper_F_N'], damper_v=np.column_stack(v))
    return res


def bode(setup, freqs, *, pattern='heave', amplitude_m=.002, outputs_=('heave_acc_mps2', 'dFz_FL_N',
         'bump_FL_m'), overrides=None, damping='bump'):
    """Sine-dwell gains vs the linear model's transfer function at each frequency."""
    rows = []
    for f in freqs:
        r = sine_dwell(setup, f, pattern=pattern, amplitude_m=amplitude_m, overrides=overrides)
        row = dict(f_hz=f, damper_energy_per_cycle_J=r['damper_energy_per_cycle_J'],
                   energy_residual_J=r['energy_residual_J'])
        for o in outputs_:
            row[o] = r['gains'][o]['gain']
        rows.append(row)
    backend = OCDBackend(overrides=overrides)
    backend.reset(setup, StartPose(speed=0.))
    vm = VerticalModel(backend.params, damping=damping)
    u = np.r_[PATTERNS[pattern], 0., 0., 0.]
    f = np.asarray(freqs)
    analytic = {o: vm.freqresp(f, u, o) for o in outputs_}
    # Exact sampled-rig reference; the logged acceleration is a central difference of v_z
    sampled = {}
    for o in outputs_:
        if o == 'heave_acc_mps2':
            sampled[o] = vm.freqresp_zoh(f, u, 'heave_vel_mps', DT) * 1j * np.sin(2 * np.pi * f * DT) / DT
        else:
            sampled[o] = vm.freqresp_zoh(f, u, o, DT)
    return rows, analytic, sampled, vm


def free_decay(setup, *, z0_m=-.01, duration_s=4., overrides=None, car='av21'):
    """Body released `z0_m` from static (wheels at static). Damped frequency and damping
    ratio from the log decrement of successive body-heave peaks, plus the analytic heave mode."""
    ov = dict(overrides or {})
    ov['initial_state.vehicle_dynamics.z_m'] = z0_m
    n = int(round(duration_s / DT))
    x, vm = run(setup, np.zeros((n, 4)), overrides=ov, car=car)
    t = (np.arange(n) + 1) * DT
    z = x[:, 0] - np.mean(x[-200:, 0])
    peaks = [k for k in range(1, n - 1) if abs(z[k]) >= abs(z[k - 1]) and abs(z[k]) > abs(z[k + 1])
             and abs(z[k]) > 1e-3 * abs(z0_m)]
    # Alternate-sign extrema: one full period between peaks of the same sign
    same = [k for k in peaks if np.sign(z[k]) == np.sign(z[peaks[0]])] if peaks else []
    zeta = f_d = None
    if len(same) >= 2:
        delta = np.mean(np.log(np.abs(z[same[:-1]]) / np.abs(z[same[1:]])))
        zeta = float(delta / math.sqrt(4 * math.pi ** 2 + delta ** 2))
        f_d = float(1 / np.mean(np.diff(t[same])))
    heave = next(m for m in vm.modes() if m[2] == 'heave')
    return dict(measured_zeta=zeta, measured_damped_freq_hz=f_d, n_peaks=len(same),
                analytic_natural_freq_hz=heave[0], analytic_zeta=heave[1],
                analytic_damped_freq_hz=heave[0] * math.sqrt(max(0., 1 - heave[1] ** 2)),
                trace=dict(t=t, z=x[:, 0]))


def iso8608_road(speed_mps, duration_s, wheelbase_m, *, gd_n0=16e-6, seed=0, n_waves=400,
                 band=(.01, 10.)):
    """Left and right ISO 8608 profiles (PSD G_d(n) = gd_n0 (n/0.1)^-2, class A = 16e-6 m^3),
    sums of sinusoids with seeded random phases. Rear wheels see the front profile delayed by
    wheelbase / speed. Returns road (N x 4) sampled at the step midpoints."""
    rng = np.random.default_rng(seed)
    n_sp = np.geomspace(*band, n_waves)               # spatial frequency [cycles/m]
    dn = np.gradient(n_sp)
    amp = np.sqrt(2 * gd_n0 * (n_sp / .1) ** -2 * dn)
    phases = rng.uniform(0, 2 * math.pi, (2, n_waves))
    s = (np.arange(int(round(duration_s / DT))) + .5) * DT * speed_mps
    prof = lambda side, ss: np.sin(2 * math.pi * np.outer(ss, n_sp) + phases[side]) @ amp
    return np.column_stack([prof(0, s), prof(1, s), prof(0, s - wheelbase_m), prof(1, s - wheelbase_m)])


def random_road(setup, *, speed_mps=50., duration_s=12., settle_s=2., gd_n0=16e-6, seed=0,
                overrides=None):
    """Ride, road-holding and workspace metrics on an ISO 8608 road (simulated on the rig)."""
    backend = OCDBackend(overrides=overrides)
    backend.reset(setup, StartPose(speed=0.))
    road = iso8608_road(speed_mps, duration_s, VerticalModel(backend.params).l, gd_n0=gd_n0, seed=seed)
    x, vm = run(setup, road, overrides=overrides)
    out = outputs(vm, x, road)
    keep = slice(int(settle_s / DT), None)
    static = vm.c_t * vm.t0  # static tyre loads
    lam = {w: float(np.std(out[f'dFz_{w}_N'][keep]) / static[i]) for i, w in enumerate(WHEELS)}
    return dict(rms_heave_acc_mps2=float(np.std(out['heave_acc_mps2'][keep])),
                rms_tyre_load_ratio=lam,   # Leyton-Romero & Limebeer (2026) Eq. (34) per corner
                rms_tyre_load_ratio_mean=float(np.mean(list(lam.values()))),
                rms_bump_m={w: float(np.std(out[f'bump_{w}_m'][keep])) for w in WHEELS},
                rms_pitch_rad=float(np.std(out['pitch_rad'][keep])),
                rms_roll_rad=float(np.std(out['roll_rad'][keep])),
                min_tyre_load_N=min_tyre_load(vm, out, keep))


def energy_check(setup, f_hz, *, pattern='heave', amplitude_m=.002, duration_s=4., measure_s=2.,
                 overrides=None, car='av21'):
    """Energy balance over the last `measure_s`: E(end) - E(start) = W_road - W_damper + W_phantom.

    W_damper and W_phantom are integrated exactly inside the reference ODE (extra states), so the
    residual tests the equations, not quadrature; OCD's own states are compared with the same
    reference. W_damper includes the heave dampers. The OCD-sampled corner-damper work (Simpson
    at 500 Hz) is reported alongside."""
    n = int(round(duration_s / DT))
    tk = np.arange(n) * DT
    road = np.outer(amplitude_m * np.sin(2 * math.pi * f_hz * (tk + DT / 2)), PATTERNS[pattern])
    x, vm = run(setup, road, overrides=overrides, car=car)
    y, ref = np.zeros(14 + 6), np.empty((n, 20))
    for k in range(n):
        def rhs(t, s, r=road[k]):
            q, qd = s[:7], s[7:14]
            v = vm.G @ qd
            P = damper_force(vm, v) * v
            return np.r_[vm.rhs(s[:14], r), P, heave_damper_power(vm, v),
                         vm.phantom_power(qd, vm.suspension_force(q, qd))]
        y = solve_ivp(rhs, (0., DT), y, method='DOP853', rtol=1e-11, atol=1e-13).y[:, -1]
        ref[k] = y
    i0, i1 = n - int(round(measure_s / DT)) - 1, n - 1
    q, qd = ref[:, :7], ref[:, 7:14]
    E = lambda k, r: vm.energy(q[k], qd[k], r)
    w_road = sum(E(k, road[k + 1]) - E(k, road[k]) for k in range(i0, i1))
    w_corner = ref[i1, 14:18] - ref[i0, 14:18]
    w_heave = float(ref[i1, 18] - ref[i0, 18])
    w_damp, w_ph = float(w_corner.sum()) + w_heave, float(ref[i1, 19] - ref[i0, 19])
    dE = E(i1, road[i1]) - E(i0, road[i0])
    v = x[:, 7:] @ vm.G.T
    sampled = float(simpson(np.sum(damper_force(vm, v) * v, axis=1)[i0:i1 + 1], dx=DT))
    cycles = measure_s * f_hz
    return dict(f_hz=f_hz, pattern=pattern, amplitude_m=amplitude_m,
                max_state_error_ocd_vs_reference=float(np.abs(x[:, :7] - q).max()),
                damper_energy_per_cycle_J=w_damp / cycles,
                damper_energy_per_cycle_corner_J=list(w_corner / cycles),
                heave_damper_energy_per_cycle_J=w_heave / cycles,
                ocd_sampled_damper_energy_per_cycle_J=sampled / cycles,
                road_work_per_cycle_J=w_road / cycles, phantom_work_per_cycle_J=w_ph / cycles,
                energy_change_J=dE, energy_residual_J=dE - (w_road - w_damp + w_ph),
                relative_residual=(dE - (w_road - w_damp + w_ph)) / max(w_damp, 1e-12),
                min_tyre_load_N=min_tyre_load(vm, outputs(vm, x, road), slice(i0, None)))
