"""Engine + gearbox + final drive, updated by the backend at each physics step (OCD has neither).

Engine and gearbox data are TUM laptime-simulation `F1_Shanghai.ini` (commit afa0aa7):
https://github.com/TUMFTM/laptime-simulation/blob/afa0aa710adb9fdd23fa3d6fbdd6a13664253616/laptimesim/input/vehicles/F1_Shanghai.ini
The file gives power, not a torque table: as in TUM's car_hybrid.py, full-load power is the cubic
through P(n_begin) = P(n_end) = pow_max - pow_diff, P(n_max) = pow_max, dP/dn(n_max) = 0.
`i_trans` there is wheel revs per engine rev (overall, no separate final drive), so the overall
engine/wheel ratio here is final_drive / i_trans.

Optional ERS (`ers`, see cars.TUM_ERS), after TUM's car_hybrid.py: the electric motor adds
min(pow_e_motor / (2 pi n), torque_e_motor_max) at the crankshaft, through the same gearbox, when
the car is at or above vel_min_e_motor and the lap's energy store is not empty. Energy drawn is
the motor's mechanical power / eta_e_motor. Simplifications against TUM: the motor's share of
every throttle request is delivered (TUM only boosts the part above the engine's torque), and
there is no recuperation (no MGU-K braking or turbocharger harvest), so the 4 MJ is all there is.
"""
import math
import numpy as np

F1_SHANGHAI = dict(
    pow_max=575e3, pow_diff=41e3, n_begin=10500., n_max=11400., n_end=12200.,   # W, rpm
    i_trans=(0.04, 0.070, 0.095, 0.117, 0.143, 0.172, 0.190, 0.206),
    n_shift=(10000., 11800., 11800., 11800., 11800., 11800., 11800., 13000.),  # rpm
    e_i=(1.16, 1.11, 1.09, 1.08, 1.08, 1.08, 1.07, 1.07),  # torsional mass factor per gear
    eta_g=0.96)
DOWNSHIFT_HYSTERESIS_RPM = 1000.
MIN_SHIFT_INTERVAL_S = 0.1   # no shift sooner than this after the previous one


class Powertrain:
    """Full-load engine curve, automatic gearbox and final drive.

    final_drive: multiplier on every overall ratio; < 1 is "longer" (higher top speed).
    Engine inertia reflected to the rear axle is derived from TUM's torsional mass factor:
    (e_i - 1) m r^2 counts all rotating parts, so the wheel inertias OCD already has are
    subtracted; the rest scales with final_drive^2. (TUM's e_i belongs to a 733 kg car with
    0.33 m tyres; applying it to the OCD car is an approximation.)
    """

    def __init__(self, *, final_drive=1., vehicle_mass_kg, wheel_radius_m, wheel_inertia_kgm2,
                 data=F1_SHANGHAI, ers=None):
        self.d = data
        self.ers = ers
        self.wheel_radius_m = wheel_radius_m
        self.ers_energy_J = ers['energy_per_lap_J'] if ers else 0.
        self._em_crank_Nm = self._em_rpm = 0.
        self.ratios = final_drive / np.asarray(data['i_trans'])
        p_begend = data['pow_max'] - data['pow_diff']
        nb, nm, ne = data['n_begin'], data['n_max'], data['n_end']
        a = np.array([[nb ** 3, nb ** 2, nb, 1], [3 * nm ** 2, 2 * nm, 1, 0],
                      [nm ** 3, nm ** 2, nm, 1], [ne ** 3, ne ** 2, ne, 1]])
        self.power_coeffs = np.linalg.solve(a, [p_begend, 0., data['pow_max'], p_begend])
        self.engine_inertia_kgm2 = [
            final_drive ** 2 * max(0., (e - 1) * vehicle_mass_kg * wheel_radius_m ** 2
                                   - wheel_inertia_kgm2) for e in data['e_i']]
        self.gear = 0
        self.since_shift_s = MIN_SHIFT_INTERVAL_S

    def reset(self):
        self.gear = 0
        self.since_shift_s = MIN_SHIFT_INTERVAL_S
        self.refill_ers()

    def refill_ers(self):
        self.ers_energy_J = self.ers['energy_per_lap_J'] if self.ers else 0.

    def e_motor_torque_Nm(self, rpm, speed_mps, *, energy_J=None):
        """Crankshaft torque the electric motor adds at full throttle (TUM torque_e_motor)."""
        e = self.ers
        energy = self.ers_energy_J if energy_J is None else energy_J
        if not e or energy <= 0. or speed_mps < e['vel_min_e_motor_mps'] or rpm <= 0.:
            return 0.
        return min(e['pow_e_motor_W'] / (2 * math.pi * rpm / 60), e['torque_e_motor_max_Nm'])

    def draw_ers(self, throttle, dt_s):
        """Take the motor's energy for `dt_s` at this throttle (after a step at the capacity last
        returned by axle_torque_capacity_Nm)."""
        if self.ers and self._em_crank_Nm > 0.:
            power = self._em_crank_Nm * 2 * math.pi * self._em_rpm / 60
            self.ers_energy_J = max(0., self.ers_energy_J
                                    - throttle * power * dt_s / self.ers['eta_e_motor'])

    def engine_torque_Nm(self, rpm):
        """Full-load torque. TUM clips rpm to [0.75 n_begin, 1.2 n_end]; below that we hold the
        torque constant (clutch slip) instead of letting P/omega grow without bound."""
        n = float(np.clip(rpm, .75 * self.d['n_begin'], 1.2 * self.d['n_end']))
        power = max(0., float(np.polyval(self.power_coeffs, n)))
        return power / (2 * math.pi * n / 60)

    def rpm(self, axle_omega_radps, gear=None):
        return axle_omega_radps * 60 / (2 * math.pi) * self.ratios[self.gear if gear is None else gear]

    def update_gear(self, axle_omega_radps, dt_s=0.):
        """Upshift above the TUM shift rpm; downshift when the lower gear would sit well below its
        own shift rpm (hysteresis avoids hunting). At most one shift per MIN_SHIFT_INTERVAL_S;
        shifts are instantaneous (no torque interruption)."""
        self.since_shift_s += dt_s
        if self.since_shift_s < MIN_SHIFT_INTERVAL_S:
            return self.gear
        gear = self.gear
        if gear < len(self.ratios) - 1 and self.rpm(axle_omega_radps) > self.d['n_shift'][gear]:
            self.gear += 1
        elif gear > 0 and (self.rpm(axle_omega_radps, gear - 1)
                           < self.d['n_shift'][gear - 1] - DOWNSHIFT_HYSTERESIS_RPM):
            self.gear -= 1
        if self.gear != gear:
            self.since_shift_s = 0.
        return self.gear

    def axle_torque_capacity_Nm(self, axle_omega_radps, speed_mps=None):
        """Rear-axle torque at full throttle in the current gear (engine, plus ERS if any).
        `speed_mps` (vehicle speed) gates the ERS; wheel speed is used if it is not given."""
        if not self.ers:
            return (self.d['eta_g'] * self.ratios[self.gear]
                    * self.engine_torque_Nm(self.rpm(axle_omega_radps)))
        rpm = self.rpm(axle_omega_radps)
        speed = axle_omega_radps * self.wheel_radius_m if speed_mps is None else speed_mps
        self._em_rpm = rpm
        self._em_crank_Nm = self.e_motor_torque_Nm(rpm, speed)
        return (self.d['eta_g'] * self.ratios[self.gear]
                * (self.engine_torque_Nm(rpm) + self._em_crank_Nm))

    @property
    def engine_inertia_at_wheels_kgm2(self):
        return self.engine_inertia_kgm2[self.gear]
