"""Steering tests on the moving OCD car (ISO 7401 style) and an analytic single-track model.

    step_steer        steering step at constant speed: yaw-rate / lateral-acceleration / roll
                      gains, response time, peak response time, overshoot, settling time
    sine_steer        one steering frequency: first-harmonic gain and phase of yaw rate, a_y, roll
    steer_bode        sine_steer over a frequency list, against `SingleTrack`
    ramp_steer        slowly increasing steer at constant speed: understeer gradient and max a_y
    SingleTrack       linear bicycle model built from the same OCD parameters: lagged slip angles
                      (OCD: T = 0.2 m / v_x), the PT1 steering actuator, MF5.2 cornering stiffness
                      at the measured wheel loads

Speed is held by the same PI on throttle/brake as the Stage 4 manoeuvres, with OCD's direct
axle torque (no gearbox, so no shift transients in the response).
"""
import math
import numpy as np
from scipy.linalg import expm
from .backend import OCDBackend, StartPose, Inputs, DT, WHEELS
from .manoeuvres import _speed_pedals, DT_CONTROL, STEPS
from .translator import P
from .rig import harmonic

BACKEND = dict(powertrain='direct', max_drive_torque_Nm=4000., max_brake_torque_Nm=4000.)


def _drive(setup, speed_mps, steer_fn, duration_s, *, overrides=None, sample_every=1, car='av21'):
    """Hold `speed_mps` while commanding steer_fn(t). Logs at the physics rate (every
    `sample_every` steps): time, commanded and actual steer, yaw rate, a_y, roll, slip angle,
    wheel loads."""
    backend = OCDBackend(overrides=overrides, car=car, **BACKEND)
    state = backend.reset(setup, StartPose(0., 0., 0., speed_mps))
    integral, rows = 0., []
    n = int(round(duration_s / DT_CONTROL))
    for k in range(n):
        error = speed_mps - state['vx']
        integral = float(np.clip(integral + error * DT_CONTROL, -5., 5.))
        throttle, brake = _speed_pedals(error, integral)
        for j in range(STEPS):
            t = k * DT_CONTROL + j * DT
            cmd = steer_fn(t + DT / 2)
            state = backend.step(Inputs(cmd, throttle, brake))
            if (k * STEPS + j) % sample_every == 0:
                tel = backend.get_telemetry()
                rows.append((t + DT, cmd, state['steer_actual'], state['yaw_rate'], state['vx'],
                             state['vy'], tel['roll_rad'],
                             *[tel[f'Fz_{w}_N'] for w in WHEELS]))
    a = np.array(rows)
    out = dict(t=a[:, 0], steer_cmd=a[:, 1], steer=a[:, 2], yaw_rate=a[:, 3], vx=a[:, 4],
               vy=a[:, 5], roll=a[:, 6], Fz=a[:, 7:11], params=backend.params)
    out['ay'] = np.gradient(out['vy'], out['t']) + out['yaw_rate'] * out['vx']
    out['beta'] = np.arctan2(out['vy'], out['vx'])
    return out


def cornering_stiffness(params, wheel, Fz):
    """MF5.2 pure-slip cornering stiffness K_y [N/rad] at load Fz and zero camber (mf_52.cpp)."""
    p = lambda k: float(params[P + f'z.tire_model.{wheel}.{k}'])
    fz0 = p('FNOMIN') * p('LFZO')
    return abs(p('PKY1') * fz0 * math.sin(p('PKY4') * math.atan(Fz / (p('PKY2') * fz0))) * p('LKY'))


class SingleTrack:
    """Linear bicycle model, x = [v_y, r, delta, alpha_f, alpha_r], u = commanded steer."""

    def __init__(self, params, speed_mps, Fz):
        g = lambda k: float(params[P + k])
        self.v = speed_mps
        self.m, self.I_z = g('mass_vehicle_kg'), g('moment_of_inertia_kgpm2.z')
        self.l_f = g('cog.distance_from_front_axle_m')
        self.l_r = g('wheelbase_m') - self.l_f
        self.T_sa = float(params['steering_actuator.T_PT1'])
        self.tau = .2 / min(max(speed_mps, 10.), 100.)  # OCD lateral slip lag
        names = ('front_left', 'front_right', 'rear_left', 'rear_right')
        k = [cornering_stiffness(params, w, f) for w, f in zip(names, Fz)]
        self.C_f, self.C_r = k[0] + k[1], k[2] + k[3]
        m, I, lf, lr, v, tau = self.m, self.I_z, self.l_f, self.l_r, self.v, self.tau
        self.A = np.array([
            [0., -v, 0., self.C_f / m, self.C_r / m],
            [0., 0., 0., lf * self.C_f / I, -lr * self.C_r / I],
            [0., 0., -1 / self.T_sa, 0., 0.],
            [-1 / (v * tau), -lf / (v * tau), 1 / tau, -1 / tau, 0.],
            [-1 / (v * tau), lr / (v * tau), 0., 0., -1 / tau]])
        self.B = np.array([0., 0., 1 / self.T_sa, 0., 0.])

    @property
    def understeer_gradient_rad_per_mps2(self):
        L = self.l_f + self.l_r
        return self.m / L * (self.l_r / self.C_f - self.l_f / self.C_r)

    def yaw_gain_ss(self):
        L = self.l_f + self.l_r
        return self.v / (L + self.understeer_gradient_rad_per_mps2 * self.v ** 2)

    def outputs(self):
        """(C, D) rows for yaw rate and lateral acceleration a_y = v_y_dot + v r."""
        r = np.array([0., 1., 0., 0., 0.])
        ay = self.A[0] + self.v * r
        return dict(yaw_rate=(r, 0.), ay=(ay, self.B[0]))

    def freqresp(self, f_hz, output='yaw_rate'):
        c, d = self.outputs()[output]
        return np.array([c @ np.linalg.solve(2j * math.pi * f * np.eye(5) - self.A, self.B) + d
                         for f in np.atleast_1d(f_hz)])

    def step(self, t, amplitude, t0):
        """Response to a steer command step at t0 (exact discretisation on the t grid)."""
        dt = t[1] - t[0]
        big = expm(np.block([[self.A, self.B[:, None]], [np.zeros((1, 6))]]) * dt)
        Ad, Bd = big[:5, :5], big[:5, 5]
        x, out = np.zeros(5), dict(yaw_rate=[], ay=[])
        for ti in t:
            u = amplitude if ti - dt / 2 >= t0 else 0.
            x = Ad @ x + Bd * u
            for key, (c, d) in self.outputs().items():
                out[key].append(c @ x + d * u)
        return {k: np.array(v) for k, v in out.items()}


def iso7401_metrics(t, y, t_half_steer, t0):
    """Response time (50 % steer -> 90 % of steady state), peak response time, overshoot and 2 %
    settling time, after ISO 7401."""
    final = float(np.mean(y[t > t[-1] - .5]))
    yy = y / final
    after = t >= t0
    i_peak = int(np.argmax(np.where(after, yy, -np.inf)))
    t90 = t[np.argmax(after & (yy >= .9))]
    outside = np.nonzero(after & (np.abs(yy - 1) > .02))[0]
    settle = float(t[outside[-1] + 1] - t_half_steer) if len(outside) and outside[-1] + 1 < len(t) else None
    overshoot = float(100 * (yy[i_peak] - 1))
    return dict(steady=final, response_time_s=float(t90 - t_half_steer),
                # without a real overshoot the "peak" is numerical noise on the final value
                peak_response_time_s=float(t[i_peak] - t_half_steer) if overshoot > .1 else None,
                overshoot_pct=overshoot, settling_time_s=settle)


def step_steer(setup, speed_mps=40., steer_rad=.01, *, t0=1., duration_s=5., overrides=None,
               keep_trace=False, car='av21'):
    r = _drive(setup, speed_mps, lambda t: steer_rad if t >= t0 else 0., duration_s,
               overrides=overrides, car=car)
    t = r['t']
    t_half = t[np.argmax(np.abs(r['steer']) >= .5 * abs(steer_rad))]
    pre = t < t0
    Fz = r['Fz'][pre][-50:].mean(axis=0)
    st = SingleTrack(r['params'], float(np.mean(r['vx'][pre][-50:])), Fz)
    lin = st.step(t - DT / 2, steer_rad, t0)
    m = dict(speed_mps=speed_mps, steer_rad=steer_rad,
             yaw_rate=iso7401_metrics(t, r['yaw_rate'], t_half, t0),
             ay=iso7401_metrics(t, r['ay'], t_half, t0),
             roll_gain_deg_per_mps2=math.degrees(np.mean(r['roll'][t > t[-1] - .5]))
             / float(np.mean(r['ay'][t > t[-1] - .5])),
             max_sideslip_deg=math.degrees(float(np.abs(r['beta']).max())),
             single_track=dict(yaw_rate=iso7401_metrics(t, lin['yaw_rate'], t_half, t0),
                               C_f=st.C_f, C_r=st.C_r,
                               understeer_gradient_deg_per_g=math.degrees(st.understeer_gradient_rad_per_mps2) * 9.81))
    m['yaw_gain'] = m['yaw_rate']['steady'] / steer_rad
    m['single_track']['yaw_gain'] = m['single_track']['yaw_rate']['steady'] / steer_rad
    if keep_trace:
        m['trace'] = dict(t=t, yaw_rate=r['yaw_rate'], ay=r['ay'], roll=r['roll'], steer=r['steer'],
                          yaw_rate_single_track=lin['yaw_rate'])
    return m


def sine_steer(setup, f_hz, *, speed_mps=40., amplitude_rad=.01, settle_s=3., cycles=4,
               overrides=None, car='av21'):
    duration = settle_s + cycles / f_hz
    r = _drive(setup, speed_mps, lambda t: amplitude_rad * math.sin(2 * math.pi * f_hz * t),
               duration, overrides=overrides, car=car)
    t = r['t']
    keep = t >= duration - cycles / f_hz
    ref = harmonic(t[keep], r['steer_cmd'][keep], f_hz)[1]
    g = {k: complex(harmonic(t[keep], r[k][keep], f_hz)[1] / ref)
         for k in ('yaw_rate', 'ay', 'roll', 'steer')}
    Fz = r['Fz'][t < 1.][-50:].mean(axis=0)
    return dict(f_hz=f_hz, gains=g, Fz=Fz, params=r['params'], speed=float(np.mean(r['vx'])))


def steer_bode(setup, freqs, *, speed_mps=40., amplitude_rad=.01, overrides=None, car='av21'):
    rows = [sine_steer(setup, f, speed_mps=speed_mps, amplitude_rad=amplitude_rad,
                       overrides=overrides, car=car) for f in freqs]
    st = SingleTrack(rows[0]['params'], speed_mps, rows[0]['Fz'])
    analytic = {k: st.freqresp(np.asarray(freqs), k) for k in ('yaw_rate', 'ay')}
    for r in rows:
        r.pop('params')
    return rows, analytic, st


def ramp_steer(setup, speed_mps, *, rate_radps=.02, max_steer_rad=.4, overrides=None, car='av21'):
    """Steer increased at `rate_radps` at constant speed (quasi-steady). Returns the understeer
    gradient fitted below 40 % of the peak a_y, the peak a_y and the steer at the peak.
    Stops after the car spins (|beta| > 15 deg) or the speed drops by > 10 %."""
    duration = 1.5 + max_steer_rad / rate_radps
    r = _drive(setup, speed_mps, lambda t: rate_radps * max(0., t - 1.5), duration,
               overrides=overrides, sample_every=5, car=car)
    ok = (np.abs(r['beta']) < math.radians(15)) & (r['vx'] > .9 * speed_mps)
    end = np.argmin(ok) if not ok.all() else len(ok)
    ay = np.convolve(r['ay'][:end], np.ones(25) / 25, mode='same')  # 0.25 s moving average
    i = int(np.argmax(ay))
    L = float(r['params'][P + 'wheelbase_m'])
    lin = (ay > .3) & (ay < .4 * ay[i])
    lin[:5] = False
    under = None
    if lin.sum() > 10:
        # delta = L / R + K a_y with R = v^2 / a_y  ->  K from a linear fit
        x = ay[lin]
        y = r['steer'][:end][lin] - L * x / r['vx'][:end][lin] ** 2
        under = float(np.polyfit(x, y, 1)[0])
    return dict(speed_mps=speed_mps, max_ay_mps2=float(ay[i]),
                steer_at_max_deg=math.degrees(float(r['steer'][i])),
                understeer_gradient_deg_per_g=None if under is None else math.degrees(under) * 9.81,
                spun=bool(not ok.all()))
