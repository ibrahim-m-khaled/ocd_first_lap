"""Independent re-derivation of OCD's vertical (ride) model at standstill, for verification.

OCD's double-track model (vehicle_dynamics_equations_impl.hpp) has 7 vertical DOF
q = [z, phi, theta, z_FL, z_FR, z_RL, z_RR] (body heave, roll, pitch; wheel heave; z up).
At rest the tyres make no horizontal force, so the anti-roll/anti-pitch terms vanish and

    suspension extension    s = G q - s0         (OCD suspension_spring_compression_m)
    damper speed            v = G q_dot
    suspension force        R = c s + F_d(v) + ARB + heave + packer      (OCD sign: + = pull)
    body                    M_b q_b_dd = -H_b^T R + [-m_s g + F_z, M_x, M_y + m_s g (l_f - l_fs)]
    wheel i                 m_t z_i_dd = R_i - T_i - m_t g,   T_i = min(c_t (z_i - z_road,i - t0), -0.001)

G and H differ in one place: OCD measures pitch travel at the sprung-mass lever arms l_fs, l_rs
but applies the pitch moment at the full-car lever arms l_f, l_r. This module keeps that exactly,
so `phantom_power` gives the (small) non-conservative power it creates.

The linear model uses the slow bump damper (`damping='bump'`) or the mean of bump and rebound
(`'mean'`, the first-harmonic equivalent of a knee-less asymmetric damper).
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
from .translator import P, SUSP

G_CONST = 9.81  # OCD's G_CONST
WHEELS = ('FL', 'FR', 'RL', 'RR')


def four_way_force(v, bump_slow, bump_fast, rebound_slow, rebound_fast, v_knee):
    """OCD patch 0001 damper law, written again from its specification (v > 0 = rebound)."""
    v = np.asarray(v, dtype=float)
    slow = np.where(v > 0, rebound_slow, bump_slow)
    fast = np.where(v > 0, rebound_fast, bump_fast)
    av = np.abs(v)
    return np.sign(v) * np.where(av < v_knee, slow * av, slow * v_knee + fast * (av - v_knee))


class VerticalModel:
    def __init__(self, params, damping='bump'):
        g = lambda k: float(params[P + k])
        s = lambda k: float(params[SUSP + k])
        self.m, self.l, self.l_f = g('mass_vehicle_kg'), g('wheelbase_m'), g('cog.distance_from_front_axle_m')
        self.m_t = np.array([g('mass_wheel_kg.front')] * 2 + [g('mass_wheel_kg.rear')] * 2)
        b_f, b_r = g('track_width_m.front'), g('track_width_m.rear')
        self.I_x, self.I_y = g('moment_of_inertia_kgpm2.x'), g('moment_of_inertia_kgpm2.y')
        self.m_s = self.m - self.m_t.sum()
        self.l_r = self.l - self.l_f
        self.l_rs = (self.m * self.l_r - 2 * self.m_t[0] * self.l) / self.m_s
        self.l_fs = self.l - self.l_rs
        self.c = np.array([s('vehicle_spring_stiffness_Npm.front')] * 2
                          + [s('vehicle_spring_stiffness_Npm.rear')] * 2)
        self.c_t = np.array([g('tire.spring_stiffness_Npm.front')] * 2
                            + [g('tire.spring_stiffness_Npm.rear')] * 2)
        self.c_ar = (s('antirollbar_virtual_spring_stiffness_Npm.front'),
                     s('antirollbar_virtual_spring_stiffness_Npm.rear'))
        on = lambda k: float(params.get(SUSP + k, 0.)) > .5
        self.four_way = on('four_way_damper.enabled')
        self.heave = on('heave.enabled')
        self.packer = on('packer.enabled')
        axle = lambda k: [params.get(SUSP + f'{k}.{a}', 0.) for a in ('front', 'rear')]
        self.d_lin = np.array([s('vehicle_damper_coefficient_Nspm.front')] * 2
                              + [s('vehicle_damper_coefficient_Nspm.rear')] * 2)
        fw = {k: np.repeat(axle('four_way_damper.' + k), 2) for k in
              ('bump_slow_Nspm', 'bump_fast_Nspm', 'rebound_slow_Nspm', 'rebound_fast_Nspm',
               'knee_speed_mps')}
        self.fw = fw
        self.c_h, self.d_h = (axle('heave.spring_stiffness_Npm'), axle('heave.damper_coefficient_Nspm'))
        if not self.heave:
            self.c_h = self.d_h = [0., 0.]
        self.heave_four_way = self.heave and on('heave.four_way_damper.enabled')
        self.hfw = {k: axle('heave.four_way_damper.' + k) for k in
                    ('bump_slow_Nspm', 'bump_fast_Nspm', 'rebound_slow_Nspm', 'rebound_fast_Nspm',
                     'knee_speed_mps')}
        if self.heave_four_way:
            # linear model: slow bump (or the bump/rebound mean), as for the corner dampers
            self.d_h = {'bump': self.hfw['bump_slow_Nspm'],
                        'mean': [(b + r) / 2 for b, r in zip(self.hfw['bump_slow_Nspm'],
                                                              self.hfw['rebound_slow_Nspm'])]}[damping]
        self.packer_gap = np.repeat(axle('packer.gap_m'), 2)
        self.packer_k = np.repeat(axle('packer.stiffness_Npm'), 2)
        # Standstill compressions (OCD calculate_*_initial_compression_m)
        self.s0 = np.array([self.m_s * G_CONST * self.l_rs / (2 * self.c[0] * self.l)] * 2
                           + [self.m_s * G_CONST * self.l_fs / (2 * self.c[2] * self.l)] * 2)
        self.t0 = np.array([self.m * G_CONST * self.l_r / (2 * self.l) / self.c_t[0]] * 2
                           + [self.m * G_CONST * self.l_f / (2 * self.l) / self.c_t[2]] * 2)
        half = np.array([b_f, b_f, b_r, b_r]) / 2
        sgn = np.array([1., -1., 1., -1.])
        self.G = np.zeros((4, 7))
        self.G[:, 0] = 1.
        self.G[:, 1] = sgn * half
        self.G[:, 2] = [-self.l_fs, -self.l_fs, self.l_rs, self.l_rs]
        self.G[range(4), range(3, 7)] = -1.
        self.H = self.G.copy()
        self.H[:, 2] = [-self.l_f, -self.l_f, self.l_r, self.l_r]
        self.M = np.r_[self.m_s, self.I_x, self.I_y, self.m_t]
        # Linear force matrices acting on G q (travel from static) and G q_dot
        K = np.diag(self.c)
        C = np.diag(self.d_lin)
        if self.four_way:
            slow = {'bump': self.fw['bump_slow_Nspm'],
                    'mean': (self.fw['bump_slow_Nspm'] + self.fw['rebound_slow_Nspm']) / 2}[damping]
            C = np.diag(slow)
        for i, (j, k) in enumerate(((0, 1), (2, 3))):
            K[np.ix_([j, k], [j, k])] += .5 * self.c_ar[i] * np.array([[1, -1], [-1, 1]])
            K[np.ix_([j, k], [j, k])] += .25 * self.c_h[i] * np.ones((2, 2))
            C[np.ix_([j, k], [j, k])] += .25 * self.d_h[i] * np.ones((2, 2))
        self.K, self.C = K, C

    # --- linear model -------------------------------------------------------------------------
    def state_space(self):
        """x = [q, q_dot] (14), u = [z_road FL, FR, RL, RR, F_z, M_x, M_y] (7)."""
        Minv = np.diag(1 / self.M)
        Kq = self.H.T @ self.K @ self.G
        Kq[3:, 3:] += np.diag(self.c_t)
        Cq = self.H.T @ self.C @ self.G
        A = np.block([[np.zeros((7, 7)), np.eye(7)], [-Minv @ Kq, -Minv @ Cq]])
        Bq = np.zeros((7, 7))
        Bq[3:, :4] = np.diag(self.c_t)
        Bq[:3, 4:] = np.eye(3)
        B = np.vstack([np.zeros((7, 7)), Minv @ Bq])
        return A, B

    def outputs(self):
        """Linear output maps y = Cy x + Dy u for the usual ride metrics."""
        n = 14
        out = {}
        e = lambda i: np.eye(n)[i]
        out['heave_m'] = (e(0), np.zeros(7))
        out['heave_vel_mps'] = (e(7), np.zeros(7))
        out['roll_rad'] = (e(1), np.zeros(7))
        out['pitch_rad'] = (e(2), np.zeros(7))
        for i, w in enumerate(WHEELS):
            # bump travel from static, positive in bump = -(G q)
            out[f'bump_{w}_m'] = (np.r_[-self.G[i], np.zeros(7)], np.zeros(7))
            # dynamic tyre load: Fz = -c_t (z_w - z_road - t0) -> dFz = -c_t (z_w - z_road)
            d = np.zeros(7)
            d[i] = self.c_t[i]
            out[f'dFz_{w}_N'] = (-self.c_t[i] * e(3 + i), d)
        A, B = self.state_space()
        out['heave_acc_mps2'] = (A[7], B[7])
        return out

    def modes(self):
        """Eigen-modes sorted by frequency: (f_n [Hz], zeta, dominant DOF name)."""
        A, _ = self.state_space()
        lam, vec = np.linalg.eig(A)
        names = ('heave', 'roll', 'pitch', 'hop_FL', 'hop_FR', 'hop_RL', 'hop_RR')
        modes = []
        for l, v in zip(lam, vec.T):
            if l.imag <= 0:
                continue
            wn = abs(l)
            amp = np.abs(v[:7]) * np.sqrt(self.M)  # kinetic-energy weighted
            name = names[int(np.argmax(amp))]
            if name.startswith('hop'):  # left/right pairs: in phase = axle hop, opposite = tramp
                a = 'front' if name[-2] == 'F' else 'rear'
                j = 3 if a == 'front' else 5
                same = np.real(v[j] * np.conj(v[j + 1])) > 0
                name = f'hop_{a}_{"in_phase" if same else "anti_phase"}'
            modes.append((wn / 2 / math.pi, -l.real / wn, name))
        return sorted(modes)

    def freqresp(self, f_hz, u_dir, output):
        """Complex gain from input direction u_dir (7) to `output` at f_hz."""
        A, B = self.state_space()
        cy, dy = self.outputs()[output]
        s = 2j * math.pi * np.atleast_1d(f_hz)
        b = B @ np.asarray(u_dir, float)
        return np.array([cy @ np.linalg.solve(si * np.eye(14) - A, b) + dy @ u_dir for si in s])

    def freqresp_zoh(self, f_hz, u_dir, output, dt):
        """Exact gain of the sampled rig: input u_k = Re(U e^{jw(t_k + dt/2)}) held on
        [t_k, t_k + dt], output read at t_k + dt with the held input (the OCD rig's timing)."""
        from scipy.linalg import expm
        A, B = self.state_space()
        big = expm(np.block([[A, B], [np.zeros((7, 21))]]) * dt)
        Ad, Bd = big[:14, :14], big[:14, 14:]
        cy, dy = self.outputs()[output]
        b = Bd @ np.asarray(u_dir, float)
        out = []
        for f in np.atleast_1d(f_hz):
            w = 2 * math.pi * f
            X = np.linalg.solve(np.exp(1j * w * dt) * np.eye(14) - Ad, b) * np.exp(1j * w * dt / 2)
            out.append(cy @ X + (dy @ u_dir) * np.exp(-1j * w * dt / 2))
        return np.array(out)

    # --- nonlinear reference (four-way dampers, packers, tyre lift-off) -----------------------
    def suspension_force(self, q, qd):
        travel = self.G @ q             # = s + s0 (extension from static)
        v = self.G @ qd
        R = self.c * (travel - self.s0)
        if self.four_way:
            R += four_way_force(v, self.fw['bump_slow_Nspm'], self.fw['bump_fast_Nspm'],
                                self.fw['rebound_slow_Nspm'], self.fw['rebound_fast_Nspm'],
                                self.fw['knee_speed_mps'])
        else:
            R += self.d_lin * v
        for i, (j, k) in enumerate(((0, 1), (2, 3))):
            arb = .5 * self.c_ar[i] * (travel[j] - travel[k])
            R[j] += arb
            R[k] -= arb
            v_axle = .5 * (v[j] + v[k])
            if self.heave_four_way:
                damp = float(four_way_force(v_axle, *(self.hfw[key][i] for key in (
                    'bump_slow_Nspm', 'bump_fast_Nspm', 'rebound_slow_Nspm', 'rebound_fast_Nspm',
                    'knee_speed_mps'))))
            else:
                damp = self.d_h[i] * v_axle
            h = .5 * (self.c_h[i] * .5 * (travel[j] + travel[k]) + damp)
            R[j] += h
            R[k] += h
        if self.packer:
            R -= self.packer_k * np.maximum(0., -travel - self.packer_gap)
        return R

    def tyre_force(self, q, road):
        return np.minimum(self.c_t * (q[3:] - road - self.t0), -.001)

    def rhs(self, x, road, ext=(0., 0., 0.)):
        q, qd = x[:7], x[7:]
        R = self.suspension_force(q, qd)
        Q = -self.H.T @ R
        Q[0] += -self.m_s * G_CONST + ext[0]
        Q[1] += ext[1]
        Q[2] += self.m_s * G_CONST * (self.l_f - self.l_fs) + ext[2]
        Q[3:] += -self.tyre_force(q, road) - self.m_t * G_CONST
        return np.r_[qd, Q / self.M]

    def simulate(self, road_steps, dt, ext_steps=None, rtol=1e-10, atol=1e-12):
        """Integrate with the same zero-order hold as the OCD rig: road_steps[k] (4) and
        ext_steps[k] (3) are held on [k dt, (k+1) dt]. Returns states at the step ends (N, 14)."""
        x = np.zeros(14)
        out = np.empty((len(road_steps), 14))
        for k, road in enumerate(road_steps):
            ext = (0., 0., 0.) if ext_steps is None else ext_steps[k]
            sol = solve_ivp(lambda t, y: self.rhs(y, road, ext), (0., dt), x, method='DOP853',
                            rtol=rtol, atol=atol)
            x = sol.y[:, -1]
            out[k] = x
        return out

    # --- energy -------------------------------------------------------------------------------
    def energy(self, q, qd, road):
        """Mechanical energy [J] with the standard potentials (gravity, springs, bars, heave,
        packers, tyres in contact) plus the potential of OCD's constant pitch moment."""
        travel = self.G @ q
        s = travel - self.s0
        e = .5 * self.M @ qd ** 2
        e += .5 * self.c @ s ** 2
        for i, (j, k) in enumerate(((0, 1), (2, 3))):
            e += .25 * self.c_ar[i] * (travel[j] - travel[k]) ** 2
            e += .5 * self.c_h[i] * (.5 * (travel[j] + travel[k])) ** 2
        if self.packer:
            e += .5 * self.packer_k @ np.maximum(0., -travel - self.packer_gap) ** 2
        tyre = np.minimum(q[3:] - road - self.t0, 0.)
        e += .5 * self.c_t @ tyre ** 2
        e += G_CONST * (self.m_s * q[0] + self.m_t @ q[3:])
        e -= self.m_s * G_CONST * (self.l_f - self.l_fs) * q[2]
        return e

    def phantom_power(self, qd, R):
        """Power of the pitch lever-arm mismatch: -(H - G)^T R . q_dot [W]."""
        return -qd @ ((self.H - self.G).T @ R)
