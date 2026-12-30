"""The 'sf70h_f1' cars: approved F1 values land in OCD, existing cars and Setup are unchanged."""
import importlib.util
import math
import unittest
from dataclasses import fields
from pathlib import Path
import numpy as np
from ocd_lap import cars, qss_lap
from ocd_lap.backend import OCDBackend, StartPose, Inputs
from ocd_lap.car_setup import Setup, KNOBS
from ocd_lap.track import Track
from ocd_lap.translator import P, translate, SUSP

_spec = importlib.util.spec_from_file_location(
    'sf70h_checks', Path(__file__).resolve().parents[1] / 'scripts' / 'sf70h_checks.py')
checks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checks)
F1_CARS = ('sf70h_f1', 'sf70h_f1_iz560')


def params(car, setup=None, **kw):
    b = OCDBackend(car=car, **kw)
    b.reset(setup, StartPose(speed=0.))
    return b


class ExistingCarsUnchanged(unittest.TestCase):
    def test_new_spec_fields_default_to_old_behaviour(self):
        for car in ('av21', 'sf70h_tum'):
            s = cars.get(car)
            self.assertEqual((s.steer_max_rad, s.steer_rate_max_radps, s.brake_torque_Nm, s.setup_cls),
                             (.6, 1.5, None, None))
            b = params(car)
            self.assertEqual(b.params['steering_actuator.angle_max_rad'], .6)
            self.assertEqual(b.params['steering_actuator.angle_rate_max_radps'], 1.5)
            self.assertEqual(b.max_brake_torque_Nm, 360.)
            self.assertIs(type(cars.default_setup(car)), Setup)

    def test_brake_scale_is_neutral_by_default(self):
        b = params('sf70h_tum', Setup(brake_bias_front=.6), max_brake_torque_Nm=12000.)
        self.assertEqual(b.wheel_brake_torques(.5), [1800., 1800., 1200., 1200.])
        b.brake_scale = [1., .5, 1., 0.]
        self.assertEqual(b.wheel_brake_torques(.5), [1800., 900., 1200., 0.])

    def test_setup_knobs_unchanged(self):
        self.assertEqual(Setup().heave_freq_front_hz, 0.)
        self.assertEqual(Setup().brake_bias_front, .5)
        with self.assertRaises(ValueError):
            Setup(heave_freq_front_hz=12.)

    def test_track_default_mode_unchanged(self):
        t = Track('Shanghai')
        self.assertFalse(t.tum_mode)
        self.assertGreater(len(t.path), 100)
        self.assertFalse(np.array_equal(t.path, t.reference))


class F1Parameters(unittest.TestCase):
    def test_only_the_approved_ocd_keys_differ_from_sf70h_tum(self):
        tum, f1 = cars.get('sf70h_tum').ocd, cars.get('sf70h_f1').ocd
        changed = {k.split('.')[-1] for k in f1 if tum.get(k) != f1[k]}
        allowed = {'PKX1', 'PKX2', 'PKX3', 'PCX1', 'PCY1', 'PEX1', 'PEX2', 'PEX3', 'PEX4',
                   'PEY1', 'PEY2', 'PEY3', 'PEY4', 'PEY5'}
        self.assertEqual(changed, allowed)
        iz = cars.get('sf70h_f1_iz560').ocd
        self.assertEqual({k for k in iz if iz[k] != f1.get(k)}, {P + 'moment_of_inertia_kgpm2.z'})
        self.assertAlmostEqual(iz[P + 'moment_of_inertia_kgpm2.z'], 560.3, places=1)
        self.assertAlmostEqual(f1[P + 'moment_of_inertia_kgpm2.z'], 1159.6, places=1)

    def test_tyre_option_b_coefficients(self):
        o = cars.get('sf70h_f1').ocd
        for axle, pkx1, pkx2 in (('front', 42.2, -1.0), ('rear', 49.8, -.35)):
            for side in ('left', 'right'):
                k = P + f'z.tire_model.{axle}_{side}.'
                self.assertAlmostEqual(o[k + 'PKX1'], pkx1, delta=.05)   # F1DOC's rounded values
                self.assertAlmostEqual(o[k + 'PKX2'], pkx2, delta=.05)
                self.assertEqual((o[k + 'PKX3'], o[k + 'PCX1'], o[k + 'PCY1']), (0., 1.9, 1.9))
        self.assertAlmostEqual(cars.pl14_stiffness_factor(), 2.747, places=3)

    def test_backend_limits_and_brakes(self):
        for car in F1_CARS:
            b = params(car, cars.default_setup(car))
            self.assertEqual(b.params['steering_actuator.angle_max_rad'], .30)
            self.assertEqual(b.params['steering_actuator.angle_rate_max_radps'], 1.5)
            self.assertEqual(b.max_brake_torque_Nm, 15000.)
            self.assertEqual(b.brake_bias_front, .58)
            self.assertEqual(params(car, max_brake_torque_Nm=12000.).max_brake_torque_Nm, 12000.)

    def test_steering_lock_holds(self):
        b = OCDBackend(car='sf70h_f1')
        b.reset(cars.default_setup('sf70h_f1'), StartPose(speed=10.))
        st = [b.step(Inputs(.6, .1, 0.), 10)['steer_actual'] for _ in range(50)]
        self.assertLess(max(st), .30 + .01)
        self.assertGreater(max(st), .29)

    def test_footprint(self):
        fp = np.array(cars.get('sf70h_f1').footprint)
        self.assertAlmostEqual(fp[:, 1].max(), 1.035)
        self.assertAlmostEqual(fp[:, 0].max(), 1.968 + .696, places=6)
        self.assertAlmostEqual(fp[:, 0].min(), -1.632 - .71, places=6)

    def test_ggv_uses_car_brake_torque(self):
        seen = []
        orig = qss_lap._longitudinal_limit
        try:
            qss_lap._longitudinal_limit = lambda *a, **kw: (seen.append(kw.get('brake_torque_Nm')), (1., 1.))[1]
            qss_lap.ramp_steer, rs = (lambda *a, **kw: dict(max_ay_mps2=1., understeer_gradient_deg_per_g=0.,
                                                              spun=False)), qss_lap.ramp_steer
            for car, want in (('sf70h_f1', 15000.), ('sf70h_tum', 12000.), ('av21', 12000.)):
                seen.clear()
                qss_lap.measure_ggv(Setup(), (30.,), car=car)
                self.assertEqual(seen[0], want)
        finally:
            qss_lap._longitudinal_limit, qss_lap.ramp_steer = orig, rs


class F1Tyre(unittest.TestCase):
    """MF5.2 pure-slip sweep with the shipped formulas (sf70h_checks): peak mu still TUM's law,
    Fx peak at 0.751 kappa_max of PL14 (F1DOC §2 READING 4), i.e. ~0.08 at 3 kN."""

    def test_peaks(self):
        p = params('sf70h_f1').params
        kappa = np.linspace(0., .4, 40001)
        alpha = np.linspace(0., .4, 40001)
        for axle in ('front', 'rear'):
            t = cars.TUM_F1['tyres'][axle]
            w = axle + '_left'
            for fz in (2000., 3000., 6000., 9000.):
                fx = checks.mf52_fx(p, w, fz, kappa)
                self.assertAlmostEqual(fx.max() / fz, t['mux'] + t['dmux_dfz'] * (fz - 3000.), places=3)
                k_peak = kappa[fx.argmax()]
                if fz <= 6000.:   # PL14's load range
                    self.assertAlmostEqual(k_peak, .751 * cars.pl14_kappa_max(fz), delta=.002)
                self.assertTrue(.06 < k_peak < .10, (axle, fz, k_peak))
                fy = -checks.mf52_fy(p, w, fz, -alpha)   # OCD argument = -slip angle
                a_peak = math.degrees(alpha[np.argmax(np.abs(fy))])
                self.assertTrue(5. < a_peak < 10.5, (axle, fz, a_peak))   # rear 9 kN: 9.6 deg

    def test_slip_stiffness_matches_pl14_formula(self):
        p = params('sf70h_f1').params
        for axle in ('front', 'rear'):
            t = cars.TUM_F1['tyres'][axle]
            for fz in (2000., 3000., 6000.):
                kx = checks.mf52_fx(p, axle + '_left', fz, 1e-6) / 1e-6 / fz
                want = cars.pl14_stiffness_factor() * (t['mux'] + t['dmux_dfz'] * (fz - 3000.)) \
                    / cars.pl14_kappa_max(fz)
                self.assertAlmostEqual(kx, want, delta=.05)


class F1Setup(unittest.TestCase):
    def test_same_fields_new_defaults_and_ranges(self):
        s = cars.default_setup('sf70h_f1')
        self.assertIsInstance(s, Setup)
        self.assertEqual([f.name for f in fields(s)], [k.name for k in KNOBS])
        self.assertAlmostEqual(s.heave_freq_front_hz, 12.946, places=3)
        self.assertAlmostEqual(s.heave_freq_rear_hz, 5.845, places=3)
        self.assertEqual(s.brake_bias_front, .58)
        for k in KNOBS:
            if k.name not in cars.F1_KNOB_CHANGES:
                self.assertEqual(getattr(s, k.name), k.default)
                self.assertEqual(cars.F1_KNOB[k.name], k)
        self.assertEqual(cars.F1_KNOB['heave_freq_front_hz'].high, 16.)
        self.assertEqual(type(s.replace(heave_freq_front_hz=15.)).__name__, 'SF70HF1Setup')
        with self.assertRaises(ValueError):
            s.replace(heave_freq_front_hz=16.5)
        with self.assertRaises(ValueError):
            s.replace(heave_freq_rear_hz=9.)

    def test_normalized_round_trip(self):
        rng = np.random.default_rng(0)
        cls = cars.SF70HF1Setup
        for _ in range(20):
            a = rng.uniform(-1, 1, len(KNOBS))
            np.testing.assert_allclose(cls.from_normalized(a).to_normalized(), a, atol=1e-12)
        self.assertEqual(cls.from_normalized(np.ones(len(KNOBS))).heave_freq_front_hz, 16.)

    def test_heave_rate_per_wheel(self):
        """Translator heave spring K_h acts on mean axle travel, half per corner: K_h / 2 per wheel."""
        b = params('sf70h_f1', cars.default_setup('sf70h_f1'))
        self.assertEqual(b.params[SUSP + 'heave.enabled'], 1.)
        self.assertAlmostEqual(b.params[SUSP + 'heave.spring_stiffness_Npm.front'] / 2, 1.0e6, delta=1.)
        self.assertAlmostEqual(b.params[SUSP + 'heave.spring_stiffness_Npm.rear'] / 2, .25e6, delta=1.)
        ocd, warn = translate(cars.default_setup('sf70h_f1'), OCDBackend(car='sf70h_f1').base_params)
        self.assertEqual(warn, [])

    def test_drives_straight_and_settles(self):
        b = OCDBackend(powertrain='engine', car='sf70h_f1', ers=False)
        st = b.reset(cars.default_setup('sf70h_f1'), StartPose(speed=40.))
        for _ in range(250):
            st = b.step(Inputs(0., .5, 0.), 10)
        self.assertTrue(all(map(math.isfinite, st.values())))
        self.assertGreater(st['vx'], 40.)
        tel = b.get_telemetry()
        self.assertGreater(min(tel[f'Fz_{w}_N'] for w in ('FL', 'FR', 'RL', 'RR')), 500.)


class TumModeTrack(unittest.TestCase):
    def test_tum_mode(self):
        t = Track('Shanghai', tum_mode=True)
        np.testing.assert_array_equal(t.path, t.reference)
        x, y = t.reference[0, 1:]
        self.assertTrue(t.contains_cog(x, y))
        self.assertFalse(t.off_track(x, y, 0.))
        self.assertTrue(t.off_track(x + 500., y + 500., 0.))


if __name__ == '__main__':
    unittest.main()
