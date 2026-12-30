"""Translator g(knobs, car) -> OCD parameters, using standard ride and roll relations.

Per axle a (Milliken & Milliken, Race Car Vehicle Dynamics, ch. 16):
    wheel rate        K_w,a = m_a (2 pi f_a)^2           m_a = corner sprung mass
    bar roll rate     K_b,a = chi_a K_phi - 1/2 K_w,a t_a^2
    damping           C_a   = 2 zeta_a sqrt(K_w,a m_a)  (slow bump; rebound = ratio x bump)
OCD springs, dampers and anti-roll "virtual springs" already act at the wheel, so the motion
ratio is 1 in OCD. An OCD virtual bar spring c_ar gives a roll rate of 1/2 c_ar t^2, the same
as a spring pair, so c_ar,a = 2 K_b,a / t_a^2.

Stage 3 (needs patches/0001, OCD's optional suspension elements):
    four-way damper   bump slow = C_a, rebound slow = ratio x C_a, fast = fast/slow ratio x slow
    heave spring      K_h,a = 2 m_a (2 pi f_h,a)^2 on mean axle travel (half at each corner),
                      C_h,a = 2 zeta_h sqrt(K_h,a 2 m_a); four-way with the corner ratios
                      (patch 0002), bump slow = C_h,a
    packers           gap per axle, fixed stiffness PACKER_STIFFNESS_NPM
"""
import math
from dataclasses import dataclass
from .aero_map import aero_parameters, lift_warnings

P = 'vehicle_dynamics_double_track.'
SUSP = P + 'suspension.'
DAMPER_KNEE_MPS = 0.05          # PLACEHOLDER slow/fast damper transition speed
PACKER_STIFFNESS_NPM = 2e6      # PLACEHOLDER packer (bump-stop) rate


@dataclass(frozen=True)
class CarGeometry:
    """Car constants read from an OCD parameter dict (the shipped JSON config)."""
    mass_kg: float
    wheel_mass_front_kg: float
    wheel_mass_rear_kg: float
    wheelbase_m: float
    cog_to_front_axle_m: float
    cog_height_m: float
    track_front_m: float
    track_rear_m: float
    motion_ratio_front: float = 1.0  # OCD forces act at the wheel; kept for the AC translator
    motion_ratio_rear: float = 1.0

    @classmethod
    def from_params(cls, p):
        return cls(p[P + 'mass_vehicle_kg'], p[P + 'mass_wheel_kg.front'],
                   p[P + 'mass_wheel_kg.rear'], p[P + 'wheelbase_m'],
                   p[P + 'cog.distance_from_front_axle_m'], p[P + 'cog.height_m'],
                   p[P + 'track_width_m.front'], p[P + 'track_width_m.rear'])

    @property
    def sprung_mass_kg(self):
        return self.mass_kg - 2 * self.wheel_mass_front_kg - 2 * self.wheel_mass_rear_kg

    @property
    def corner_sprung_mass_kg(self):
        """(front, rear) sprung mass per corner, with OCD's sprung CoG definition."""
        l, ms = self.wheelbase_m, self.sprung_mass_kg
        l_r_sprung = (self.mass_kg * (l - self.cog_to_front_axle_m)
                      - 2 * self.wheel_mass_front_kg * l) / ms
        return ms * l_r_sprung / l / 2, ms * (l - l_r_sprung) / l / 2


def suspension_rates(setup, car):
    """Wheel rates, damping and bar rates per axle, before clamping. Returns dict of floats."""
    (m_f, m_r), t = car.corner_sprung_mass_kg, (car.track_front_m, car.track_rear_m)
    k_w = [m * (2 * math.pi * f) ** 2 for m, f in
           ((m_f, setup.ride_freq_front_hz), (m_r, setup.ride_freq_rear_hz))]
    c = [2 * z * math.sqrt(k * m) for z, k, m in
         zip((setup.damping_ratio_front, setup.damping_ratio_rear), k_w, (m_f, m_r))]
    chi = (setup.roll_stiffness_front_share, 1 - setup.roll_stiffness_front_share)
    k_b = [x * setup.roll_stiffness_Nm_per_rad - .5 * k * ti ** 2 for x, k, ti in zip(chi, k_w, t)]
    return dict(wheel_rate_Npm=k_w, damper_bump_Nspm=c, bar_roll_rate_Nmprad=k_b,
                corner_sprung_mass_kg=[m_f, m_r])


def translate(setup, base_params):
    """Return (OCD parameter overrides, warnings).

    Brake bias and final drive are not OCD parameters; OCDBackend applies them."""
    car = CarGeometry.from_params(base_params)
    r = suspension_rates(setup, car)
    warnings = []
    out = {}
    for i, axle in enumerate(('front', 'rear')):
        t = (car.track_front_m, car.track_rear_m)[i]
        k_b = r['bar_roll_rate_Nmprad'][i]
        if k_b < 0:
            warnings.append(f'{axle} bar roll rate {k_b:.0f} N m/rad < 0 (springs alone exceed '
                            f'the requested share); clamped to 0')
            k_b = 0.
        out[SUSP + f'vehicle_spring_stiffness_Npm.{axle}'] = r['wheel_rate_Npm'][i]
        out[SUSP + f'vehicle_damper_coefficient_Nspm.{axle}'] = r['damper_bump_Nspm'][i]
        out[SUSP + f'antirollbar_virtual_spring_stiffness_Npm.{axle}'] = 2 * k_b / t ** 2
    out.update(stage3_parameters(setup, car, r))
    for wheel in ('front_left', 'front_right', 'rear_left', 'rear_right'):
        axle = wheel.split('_')[0]
        out[SUSP + f'camber_out_rad.{wheel}'] = math.radians(getattr(setup, f'camber_{axle}_deg'))
        out[SUSP + f'toe_out_rad.{wheel}'] = math.radians(getattr(setup, f'toe_{axle}_deg'))
    out['drivetrain.LSD_preload'] = setup.lsd_preload_Nm
    out['drivetrain.LSD_lock_drive'] = setup.lsd_lock_drive
    out['drivetrain.LSD_lock_coast'] = setup.lsd_lock_coast
    out.update(aero_parameters(setup, car))  # wings (PLACEHOLDER map), ride height, CoG height
    return out, warnings + lift_warnings(setup)


def stage3_parameters(setup, car, rates):
    """Four-way dampers, heave springs/dampers and packers (OCD patch 0001)."""
    heave_on = float(max(setup.heave_freq_front_hz, setup.heave_freq_rear_hz) > 0)
    out = {SUSP + 'four_way_damper.enabled': 1.,
           SUSP + 'heave.enabled': heave_on,
           SUSP + 'heave.four_way_damper.enabled': heave_on,
           SUSP + 'packer.enabled': 1.}
    for i, axle in enumerate(('front', 'rear')):
        m = rates['corner_sprung_mass_kg'][i]
        bump = rates['damper_bump_Nspm'][i]
        rebound = setup.rebound_bump_ratio * bump
        damper = SUSP + 'four_way_damper.'
        out[damper + f'bump_slow_Nspm.{axle}'] = bump
        out[damper + f'rebound_slow_Nspm.{axle}'] = rebound
        out[damper + f'bump_fast_Nspm.{axle}'] = setup.fast_slow_ratio * bump
        out[damper + f'rebound_fast_Nspm.{axle}'] = setup.fast_slow_ratio * rebound
        out[damper + f'knee_speed_mps.{axle}'] = DAMPER_KNEE_MPS
        f_h = (setup.heave_freq_front_hz, setup.heave_freq_rear_hz)[i]
        k_h = 2 * m * (2 * math.pi * f_h) ** 2
        out[SUSP + f'heave.spring_stiffness_Npm.{axle}'] = k_h
        c_h = 2 * setup.heave_damping_ratio * math.sqrt(k_h * 2 * m)
        out[SUSP + f'heave.damper_coefficient_Nspm.{axle}'] = c_h
        # Four-way heave damper (patch 0002) with the corner dampers' ratios, as AC's heave
        # dampers use the same DAMP_* law as the corners
        heave = SUSP + 'heave.four_way_damper.'
        out[heave + f'bump_slow_Nspm.{axle}'] = c_h
        out[heave + f'rebound_slow_Nspm.{axle}'] = setup.rebound_bump_ratio * c_h
        out[heave + f'bump_fast_Nspm.{axle}'] = setup.fast_slow_ratio * c_h
        out[heave + f'rebound_fast_Nspm.{axle}'] = setup.fast_slow_ratio * setup.rebound_bump_ratio * c_h
        out[heave + f'knee_speed_mps.{axle}'] = DAMPER_KNEE_MPS
        out[SUSP + f'packer.gap_m.{axle}'] = (setup.packer_gap_front_m, setup.packer_gap_rear_m)[i]
        out[SUSP + f'packer.stiffness_Npm.{axle}'] = PACKER_STIFFNESS_NPM
    return out


def roll_stiffness(params):
    """Total (springs + bars) roll stiffness and front share implied by OCD parameters."""
    car = CarGeometry.from_params(params)
    k = [.5 * (params[SUSP + f'vehicle_spring_stiffness_Npm.{a}']
               + params[SUSP + f'antirollbar_virtual_spring_stiffness_Npm.{a}']) * t ** 2
         for a, t in (('front', car.track_front_m), ('rear', car.track_rear_m))]
    return sum(k), k[0] / sum(k)
