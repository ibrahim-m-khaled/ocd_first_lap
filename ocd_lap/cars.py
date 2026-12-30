"""Selectable cars: OCD parameters over the shipped JSON, plus the constants the scripted driver,
the track footprint check and the powertrain need.

    'av21'       OCD's shipped car (Dallara AV-21, Indy Autonomous Challenge). The default; adds
                 nothing to the shipped JSON, so every Stage 0-6 result is unchanged.
    'sf70h_tum'  "SF70H-like": the AV-21 model with the F1 car of TUM laptime-simulation
                 (F1_Shanghai.ini, commit afa0aa7) where that file has a value, and marked
                 PLACEHOLDERs where it has none. See docs/SF70H_TUM_CAR.md.
    'sf70h_f1'   sf70h_tum with the F1 values Ibrahim approved on 1 Nov 2026 (tyre slip stiffness
                 and shape from Perantoni & Limebeer 2014, steering lock, heave elements, brakes,
                 footprint); every value cites the RL repo's docs/research/f1_car_parameters.md
                 (`F1DOC §n`). Iz kept at 1159.6 kg m^2.
    'sf70h_f1_iz560'  the same with Iz = 560 kg m^2 (PL14 scaled), for the Iz sensitivity test.

Every TUM number below cites its key in
https://github.com/TUMFTM/laptime-simulation/blob/afa0aa710adb9fdd23fa3d6fbdd6a13664253616/laptimesim/input/vehicles/F1_Shanghai.ini
as `ini: <section>.<key>`.

Tyres. TUM's model is linear in load per tyre (car.py, tire_force_pots):
    mu(Fz) = mu_0 + dmu_dfz (Fz - fz_0)
MF5.2 peak friction is linear in load too (mf_52.cpp): mu(Fz) = (PD1 + PD2 dfz) LMU with
dfz = (Fz - FNOMIN LFZO) / (FNOMIN LFZO). With FNOMIN = fz_0 = 3000 N (both files), the two are
identical when PD1 = mu_0 / LMU and PD2 = dmu_dfz fz_0 / LMU. Only PDX1/PDX2/PDY1/PDY2 change;
LMUX/LMUY (0.97), the slip stiffnesses, shape factors and offsets stay the shipped AV-21 values
(PLACEHOLDERs, see `tyre_overrides`).
"""
from dataclasses import dataclass, field, replace
import math
from typing import ClassVar
import numpy as np
from .car_setup import KNOBS, Setup
from .translator import P, CarGeometry

WHEEL_KEYS = ('front_left', 'front_right', 'rear_left', 'rear_right')

# F1_Shanghai.ini values used here (all cited by key)
TUM_F1 = dict(
    m=733.0,               # ini: general.m (with driver, no fuel)
    lf=1.968, lr=1.632,    # ini: general.lf, general.lr  (CoG to front / rear axle)
    h_cog=0.335,           # ini: general.h_cog
    sf=1.6, sr=1.6,        # ini: general.sf, general.sr  (track widths)
    f_roll=0.03,           # ini: general.f_roll
    rho_air=1.18,          # ini: general.rho_air
    drs_factor=0.17,       # ini: general.drs_factor
    circ_ref=2.073,        # ini: tires.f.circ_ref = tires.r.circ_ref (loaded circumference)
    fz_0=3000.0,           # ini: tires.f.fz_0 = tires.r.fz_0
    tire_model_exp=2.0,    # ini: tires.tire_model_exp (friction-ellipse exponent of the QSS)
    tyres=dict(front=dict(mux=1.65, muy=1.85, dmux_dfz=-5.0e-5, dmuy_dfz=-5.0e-5),   # ini: tires.f.*
               rear=dict(mux=1.95, muy=2.15, dmux_dfz=-5.0e-5, dmuy_dfz=-5.0e-5)),   # ini: tires.r.*
)
# ERS, ini: engine.pow_e_motor, eta_e_motor, torque_e_motor_max, vel_min_e_motor; the 4 MJ per lap
# is `initial_energy` in main_laptimesim.py (F1 qualifying mode, strategy FCFB).
TUM_ERS = dict(pow_e_motor_W=120e3, eta_e_motor=0.9, torque_e_motor_max_Nm=200.,
               vel_min_e_motor_mps=27.777, energy_per_lap_J=4.0e6)
# DRS zones on Shanghai, metres along TUM's raceline (track_pars.ini: Shanghai.drs1_act/_deact,
# drs2_act/_deact); zone 2 wraps over the start line.
TUM_DRS_ZONES_SHANGHAI_M = ((3930.0, 4590.0), (5165.0, 450.0))

AV21_FOOTPRINT = ((2.224, 1.), (2.224, -1.), (-1.976, -1.), (-1.976, 1.))


@dataclass(frozen=True)
class CarSpec:
    """`ocd` is applied to the shipped JSON before the setup translation (not re-applied after,
    unlike OCDBackend's `overrides`). The other fields are what code outside OCD needs."""
    name: str
    ocd: dict = field(default_factory=dict)
    rear_axle_m: float = 1.476          # CoG to rear axle (pure-pursuit reference point)
    wheelbase_m: float = 3.2
    driver_mass_kg: float = 800.        # scripted driver: torque = mass x radius x accel
    driver_radius_m: float = .3
    footprint: tuple = AV21_FOOTPRINT   # box around the wheels (x forward, y left) [m]
    ers: dict = None                    # None: no electric motor
    drs_factor: float = None
    qss_dyn_model_exp: float = 1.0      # ax/ay interaction in the QSS lap (tph default 1)
    qss_speeds: tuple = (15., 30., 45., 60., 75.)   # where the QSS measures the g-g-v [m/s]
    description: str = ''
    # Added with 'sf70h_f1'. The defaults are the values every earlier car already used.
    steer_max_rad: float = .6           # road-wheel angle limit of OCD's PT1 actuator [rad]
    steer_rate_max_radps: float = 1.5   # its rate limit [rad/s]
    brake_torque_Nm: float = None       # total brake torque if the caller passes none
                                        # (None: OCDBackend 360 N m, qss_lap 12 kN m, as before)
    setup_cls: type = None              # the car's Setup class (own knob ranges / defaults);
                                        # None = car_setup.Setup (see `default_setup`)


def tyre_overrides(spec=TUM_F1):
    """MF5.2 PDX1/PDX2/PDY1/PDY2 per wheel so that peak mu(Fz) equals TUM's linear law exactly.
    LMUX/LMUY keep the shipped 0.97, so every other tyre term is unchanged."""
    lmu = .97                            # shipped LMUX = LMUY (OCD JSON; test_sf70h checks the law)
    out = {}
    for w in WHEEL_KEYS:
        t = spec['tyres'][w.split('_')[0]]
        k = P + f'z.tire_model.{w}.'
        out[k + 'FNOMIN'] = spec['fz_0']
        out[k + 'PDX1'] = t['mux'] / lmu
        out[k + 'PDX2'] = t['dmux_dfz'] * spec['fz_0'] / lmu
        out[k + 'PDY1'] = t['muy'] / lmu
        out[k + 'PDY2'] = t['dmuy_dfz'] * spec['fz_0'] / lmu
    return out


# AV-21 values the rescaling starts from (shipped OCD JSON)
_AV21 = dict(m=800., wheelbase=3.2, track_mean=(1.6 + 1.5) / 2, Ix=100., Iy=500., Iz=1000.)


def mass_overrides(spec=TUM_F1, *, with_geometry=False):
    """Mass, and the inertias rescaled with it. PLACEHOLDER inertias: I_y, I_z ~ m L^2 (L =
    wheelbase), I_x ~ m t^2 (t = mean track), scaled from the shipped AV-21 values. Without
    `with_geometry` only the mass ratio is applied (the 'mass' step of the build-up)."""
    r_m = spec['m'] / _AV21['m']
    r_l = (spec['lf'] + spec['lr']) / _AV21['wheelbase'] if with_geometry else 1.
    r_t = (spec['sf'] + spec['sr']) / 2 / _AV21['track_mean'] if with_geometry else 1.
    return {P + 'mass_vehicle_kg': spec['m'],
            P + 'moment_of_inertia_kgpm2.x': _AV21['Ix'] * r_m * r_t ** 2,
            P + 'moment_of_inertia_kgpm2.y': _AV21['Iy'] * r_m * r_l ** 2,
            P + 'moment_of_inertia_kgpm2.z': _AV21['Iz'] * r_m * r_l ** 2}


def geometry_overrides(spec=TUM_F1):
    """Wheelbase, CoG position and height, track widths, tyre radius, plus the two 'general'
    numbers of the ini (air density, rolling resistance)."""
    radius = spec['circ_ref'] / (2 * math.pi)   # TUM: r = circumference / 2 pi (car.py)
    return {P + 'wheelbase_m': spec['lf'] + spec['lr'],
            P + 'cog.distance_from_front_axle_m': spec['lf'],
            P + 'cog.height_m': spec['h_cog'],
            P + 'track_width_m.front': spec['sf'],
            P + 'track_width_m.rear': spec['sr'],
            P + 'tire.rolling_radius_m.front': radius,
            P + 'tire.rolling_radius_m.rear': radius,
            P + 'aerodynamics.air_density_kgpm3': spec['rho_air'],
            P + 'tire.rolling_resistance_coefficient': spec['f_roll'],
            **mass_overrides(spec, with_geometry=True)}


BUILD_STEPS = ('tyres', 'mass', 'geometry')


def sf70h_ocd(steps=BUILD_STEPS):
    """OCD overrides of the SF70H-like car, built up step by step (for the verification table)."""
    out = {}
    if 'tyres' in steps:
        out.update(tyre_overrides())
    if 'mass' in steps:
        out.update(mass_overrides())
    if 'geometry' in steps:
        out.update(geometry_overrides())
    return out


def _sf70h(steps=BUILD_STEPS):
    geo = 'geometry' in steps
    lf, lr = TUM_F1['lf'], TUM_F1['lr']
    return CarSpec(
        name='sf70h_tum', ocd=sf70h_ocd(steps),
        rear_axle_m=lr if geo else 1.476, wheelbase_m=lf + lr if geo else 3.2,
        driver_mass_kg=TUM_F1['m'] if 'mass' in steps else 800.,
        driver_radius_m=TUM_F1['circ_ref'] / (2 * math.pi) if geo else .3,
        # wheel centres + 0.5 m overhang, 2.0 m wide, like the AV-21 box (PLACEHOLDER)
        footprint=((lf + .5, 1.), (lf + .5, -1.), (-lr - .5, -1.), (-lr - .5, 1.)) if geo
        else AV21_FOOTPRINT,
        ers=dict(TUM_ERS), drs_factor=TUM_F1['drs_factor'],
        qss_dyn_model_exp=TUM_F1['tire_model_exp'],
        qss_speeds=(15., 30., 45., 60., 75., 90.),   # v_max is about 90 m/s
        description='AV-21 OCD model with TUM F1_Shanghai.ini tyres, mass, geometry, ERS')


# ---------------------------------------------------------------- 'sf70h_f1'
# Approved by Ibrahim on 1 Nov 2026 (new car; sf70h_tum and av21 unchanged). Every value cites
# F1DOC = RL-SetupOptimization-Agent/docs/research/f1_car_parameters.md (web-researcher,
# 2026-11-01), section §n, with the confidence given there. PL14 = Perantoni & Limebeer, "Optimal
# control for a Formula One car with variable parameters", VSD 52(5), 2014, Table 3 / Table 4.
# Not changed (no F1 source, F1DOC §9-10, PLACEHOLDERs as in sf70h_tum): Ix, Iy, wheel masses and
# spin inertias, tyre vertical stiffness, combined-slip R*, offsets PV*/PH*/RV*, relaxation
# lengths (hard-coded in OCD), roll/pitch centres, dampers, packers, steering rate and T_PT1.
# Ride heights / rake stay the knob defaults: F1DOC §5 gives a 2013-era static front height of
# 0.014 m, below the ride_height_front_m range (0.02-0.08 m); the SF70H rake (1.55 deg, ~0.097 m)
# fits rake_m (0-0.10 m), but the knobs are the PLACEHOLDER aero map's reference (35 / 85 mm), so
# moving them only cuts that map's downforce; a setup decision, not a car value.
PL14_TYRE = dict(fz1=2000., fz2=6000.,      # PL14 Table 3 reference loads [N]          (F1DOC §2)
                 kappa1=.11, kappa2=.10,    # "slip coefficient for the friction peak" at Fz1 / Fz2
                 q=1.9)                     # Qx = Qy: MF shape factor C with E = 0     (F1DOC §2)
F1 = dict(
    steer_max_rad=.30,          # F1DOC §3: "Normally an F1 car has a steering lock of 17 degrees"
                                # (Motorsport.com 2010) = 0.297 rad road-wheel angle; medium
    heave_rate_per_wheel_Npm=dict(front=1.0e6, rear=.25e6),
                                # F1DOC §5/§9: heave element ~1.0 MN/m per front wheel, ~0.25 MN/m
                                # rear (suspension only, derived from Masouleh & Limebeer 2016
                                # Table I); low-medium
    brake_bias_front=.58,       # F1DOC §6: ideal front share 0.58-0.60 for this car (derived);
                                # medium. Knob default; the range stays 0.45-0.70
    brake_torque_Nm=15000.,     # F1DOC §6/§9: >= 15 kN m so the tyres, not the brakes, limit at
                                # 90 m/s (derived; Brembo ">6G"); low-medium
    half_width_m=.8 + .47 / 2,  # F1DOC §1: outer rear tyre edge = TUM track/2 0.8 m + half the
                                # FIA 2017 Art. 12.4.1 max rear wheel width 0.470 m = 1.035 m; high
    front_overhang_m=5.0 - 3.594 - .71,
                                # F1DOC §1: SF70H length 5.000 m (Wikipedia, low) - wheelbase
                                # 3.594 m (F1.com 2017) - rear overhang below = 0.696 m
    rear_overhang_m=.71,        # F1DOC §1: FIA 2017 Art. 3.2.3 maximum behind the rear axle; high
    iz_pl14_kgm2=450. * (733. / 660.) * (3.6 / 3.4) ** 2,
                                # F1DOC §4: PL14 Table 4 Iz 450 kg m^2 (660 kg, 3.4 m) scaled
                                # I ~ m L^2 to 733 kg, 3.6 m = 560.3 kg m^2; medium-low
)
AV21_WHEEL_MASS_KG = 15.        # shipped JSON mass_wheel_kg.front / .rear (kept; F1DOC §4)


def pl14_stiffness_factor(q=PL14_TYRE['q']):
    """Q S with S = pi / (2 atan Q) (PL14 A.13). PL14's curve sin(Q atan(S slip / slip_max)) is MF's
    D sin(C atan(B slip)) with C = Q, E = 0, B = S / slip_max, so K / Fz = Q S mu / slip_max
    (F1DOC §2 READING 1; Q S = 2.747 for Q = 1.9)."""
    return q * math.pi / (2 * math.atan(q))


def pl14_kappa_max(fz, t=PL14_TYRE):
    """PL14 A.3-A.6: peak-slip coefficient, linear in the load fz [N]."""
    return t['kappa1'] + (fz - t['fz1']) * (t['kappa2'] - t['kappa1']) / (t['fz2'] - t['fz1'])


def f1_tyre_overrides(spec=TUM_F1, t=PL14_TYRE):
    """F1DOC §2 option B, approved: PL14's peak slip kept with TUM's per-axle mu.
        Kx/Fz(Fz) = Q S mu_x,TUM(Fz) / kappa_max,PL14(Fz)
    through MF's Kx/Fz = PKX1 + PKX2 dfz (PKX3 = 0, LKX 1, dfz = (Fz - 3000) / 3000), fitted
    exactly at 3 and 6 kN: front PKX1 42.17, PKX2 -0.96; rear 49.84, -0.38 (F1DOC rounds them
    to 42.2 / -1.0 and 49.8 / -0.35; at 2 kN the line is within 0.04 of the formula).
    PCX1 = PCY1 = Q = 1.9 and every PEX* / PEY* = 0 (PL14 has no curvature term). PKY* kept
    (AV-21 Ky is within 4 % of PL14's at 2-6 kN, F1DOC §2 READING 3), so with TUM's higher mu_y
    the lateral peak sits at 2.07 mu_y Fz / Ky (about 7 deg front, 8 deg rear at 3 kN).
    With C = 1.9, E = 0 the Fx peak is at kappa = tan(pi / (2 Q)) / S kappa_max = 0.751
    kappa_max (F1DOC §2 READING 4): about 0.08 at 3 kN."""
    qs, fz0 = pl14_stiffness_factor(t['q']), spec['fz_0']
    out = {}
    for w in WHEEL_KEYS:
        ty = spec['tyres'][w.split('_')[0]]
        kx = lambda fz: qs * (ty['mux'] + ty['dmux_dfz'] * (fz - fz0)) / pl14_kappa_max(fz, t)
        k = P + f'z.tire_model.{w}.'
        out[k + 'PKX1'] = kx(fz0)
        out[k + 'PKX2'] = (kx(2 * fz0) - kx(fz0)) / ((2 * fz0 - fz0) / fz0)
        out[k + 'PKX3'] = 0.
        out[k + 'PCX1'] = out[k + 'PCY1'] = t['q']
        for e in ('PEX1', 'PEX2', 'PEX3', 'PEX4', 'PEY1', 'PEY2', 'PEY3', 'PEY4', 'PEY5'):
            out[k + e] = 0.
    return out


def heave_freq_hz(rate_per_wheel_Npm, axle, spec=TUM_F1, wheel_mass_kg=AV21_WHEEL_MASS_KG):
    """Heave knob [Hz] that gives `rate_per_wheel_Npm` at each wheel of `axle` in pure heave:
    the translator's K_h = 2 m_a (2 pi f)^2 acts on mean axle travel, half at each corner, so
    the per-wheel rate is m_a (2 pi f)^2 (m_a = corner sprung mass)."""
    geo = CarGeometry(spec['m'], wheel_mass_kg, wheel_mass_kg, spec['lf'] + spec['lr'], spec['lf'],
                      spec['h_cog'], spec['sf'], spec['sr'])
    m_a = geo.corner_sprung_mass_kg[0 if axle == 'front' else 1]
    return math.sqrt(rate_per_wheel_Npm / m_a) / (2 * math.pi)


# The knobs of sf70h_f1: car_setup.KNOBS with these changes only (existing cars keep KNOBS).
F1_KNOB_CHANGES = {
    'heave_freq_front_hz': dict(
        high=16., default=heave_freq_hz(F1['heave_rate_per_wheel_Npm']['front'], 'front'),
        note='sf70h_f1: 12.95 Hz = 1.0 MN/m per wheel (F1DOC §5); range to 16 Hz (PLACEHOLDER bound)'),
    'heave_freq_rear_hz': dict(
        default=heave_freq_hz(F1['heave_rate_per_wheel_Npm']['rear'], 'rear'),
        note='sf70h_f1: 5.85 Hz = 0.25 MN/m per wheel (F1DOC §5)'),
    'brake_bias_front': dict(default=F1['brake_bias_front'], note='sf70h_f1: F1DOC §6 ideal 0.58'),
}
F1_KNOBS = tuple(replace(k, **F1_KNOB_CHANGES.get(k.name, {})) for k in KNOBS)
F1_KNOB = {k.name: k for k in F1_KNOBS}


@dataclass(frozen=True)
class SF70HF1Setup(Setup):
    """Setup of 'sf70h_f1' / 'sf70h_f1_iz560': the same 26 fields in the same order as
    car_setup.Setup (the translator treats it as a Setup), with this car's knob ranges and
    defaults (F1_KNOBS): heave on (12.95 / 5.85 Hz), front heave range 0-16 Hz, brake bias 0.58."""
    KNOBS: ClassVar[tuple] = F1_KNOBS
    heave_freq_front_hz: float = F1_KNOB['heave_freq_front_hz'].default
    heave_freq_rear_hz: float = F1_KNOB['heave_freq_rear_hz'].default
    brake_bias_front: float = F1_KNOB['brake_bias_front'].default

    def __post_init__(self):
        for k in self.KNOBS:
            value = getattr(self, k.name)
            if not np.isfinite(value) or not k.low <= value <= k.high:
                raise ValueError(f'{k.name}={value} outside [{k.low}, {k.high}]')

    def to_normalized(self):
        """Knob values mapped linearly to [-1, 1] with this car's ranges, in KNOBS order."""
        return np.array([2 * (getattr(self, k.name) - k.low) / (k.high - k.low) - 1
                         for k in self.KNOBS])

    @classmethod
    def from_normalized(cls, a):
        """Inverse of `to_normalized`; values outside [-1, 1] are clipped."""
        a = np.clip(np.asarray(a, dtype=float), -1., 1.)
        if a.shape != (len(cls.KNOBS),):
            raise ValueError(f'expected {len(cls.KNOBS)} values, got shape {a.shape}')
        return cls(**{k.name: k.low + (x + 1) * (k.high - k.low) / 2 for k, x in zip(cls.KNOBS, a)})


def _sf70h_f1(name='sf70h_f1', iz=None):
    """sf70h_tum + the approved F1 values; `iz` replaces the yaw inertia (None: keep 1159.6)."""
    base = _sf70h()
    lf, lr, w = TUM_F1['lf'], TUM_F1['lr'], F1['half_width_m']
    x_f, x_r = lf + F1['front_overhang_m'], -lr - F1['rear_overhang_m']
    ocd = {**base.ocd, **f1_tyre_overrides()}
    if iz is not None:
        ocd[P + 'moment_of_inertia_kgpm2.z'] = iz
    return replace(
        base, name=name, ocd=ocd,
        footprint=((x_f, w), (x_f, -w), (x_r, -w), (x_r, w)),   # 5.006 x 2.07 m (F1DOC §1)
        steer_max_rad=F1['steer_max_rad'], brake_torque_Nm=F1['brake_torque_Nm'],
        setup_cls=SF70HF1Setup,
        description='sf70h_tum + PL14 tyre slip/shape (option B), 0.30 rad lock, heave '
                    '1.0/0.25 MN/m, bias 0.58, 15 kN m, FIA footprint'
                    + ('' if iz is None else f', Iz {iz:.1f} kg m^2'))


CARS = {'av21': CarSpec(name='av21', description="OCD's shipped Dallara AV-21 (default)"),
        'sf70h_tum': _sf70h(),
        'sf70h_f1': _sf70h_f1(),
        'sf70h_f1_iz560': _sf70h_f1('sf70h_f1_iz560', iz=F1['iz_pl14_kgm2'])}


def get(car):
    """A CarSpec from its name (or the CarSpec itself)."""
    if isinstance(car, CarSpec):
        return car
    if car not in CARS:
        raise ValueError(f'unknown car {car!r}; choose from {sorted(CARS)}')
    return CARS[car]


def default_setup(car):
    """The car's default setup: `Setup()`, or its own Setup class for cars that have one."""
    return (get(car).setup_cls or Setup)()


def sf70h_partial(steps):
    """The SF70H-like car with only some build steps applied (verification only)."""
    return replace(_sf70h(tuple(steps)), name='sf70h_tum[' + '+'.join(steps) + ']')
