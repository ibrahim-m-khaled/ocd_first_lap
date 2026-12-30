"""Stage 1 tests: setup schema, translator and backend telemetry."""
import json
import math
import unittest
import numpy as np
from ocd_lap.backend import OCDBackend, StartPose, Inputs, CONFIG
from ocd_lap.car_setup import Setup, KNOBS
from ocd_lap.translator import translate, roll_stiffness, SUSP


class SetupTests(unittest.TestCase):
    def test_normalized_round_trip_and_bounds(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            a = rng.uniform(-1, 1, len(KNOBS))
            np.testing.assert_allclose(Setup.from_normalized(a).to_normalized(), a, atol=1e-12)
        np.testing.assert_allclose(Setup.from_normalized(-np.ones(len(KNOBS))).to_normalized(), -1)
        self.assertTrue(np.all(np.abs(Setup().to_normalized()) <= 1))

    def test_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            Setup(brake_bias_front=0.9)
        with self.assertRaises(ValueError):
            Setup.from_normalized(np.zeros(3))


class TranslatorTests(unittest.TestCase):
    base = json.loads(CONFIG.read_text())

    def test_default_setup_reproduces_shipped_ocd_car(self):
        """Except the aero map and CoG height, which the shipped car does not have (Stage 2)."""
        params, warnings = translate(Setup(), self.base)
        self.assertEqual(warnings, [])
        for key, value in params.items():
            if '.aerodynamics.' in key or key.endswith('cog.height_m') or key not in self.base:
                continue  # aero/CoG (Stage 2) and the OCD-patch parameters (Stage 3)
            self.assertAlmostEqual(value, self.base[key], delta=1e-3 * max(1., abs(self.base[key])),
                                   msg=key)

    def test_roll_stiffness_and_share_are_honoured(self):
        setup = Setup(roll_stiffness_Nm_per_rad=4e5, roll_stiffness_front_share=.55)
        params, _ = translate(setup, self.base)
        k, chi = roll_stiffness({**self.base, **params})
        self.assertAlmostEqual(k, 4e5, delta=1e-6 * k)
        self.assertAlmostEqual(chi, .55, places=9)

    def test_negative_bar_rate_is_clamped_and_reported(self):
        setup = Setup(ride_freq_front_hz=8., roll_stiffness_Nm_per_rad=1.5e5)
        params, warnings = translate(setup, self.base)
        self.assertTrue(any('front' in w and 'clamped' in w for w in warnings))
        self.assertEqual(params[SUSP + 'antirollbar_virtual_spring_stiffness_Npm.front'], 0.)

    def test_camber_and_toe_units(self):
        params, _ = translate(Setup(camber_front_deg=-2., toe_rear_deg=.2), self.base)
        self.assertAlmostEqual(params[SUSP + 'camber_out_rad.front_right'], math.radians(-2.))
        self.assertAlmostEqual(params[SUSP + 'toe_out_rad.rear_left'], math.radians(.2))


class MetricTests(unittest.TestCase):
    def test_too_few_samples_give_no_metrics(self):
        from ocd_lap.evaluate import lap_metrics
        self.assertIsNone(lap_metrics([]))
        self.assertIsNone(lap_metrics([dict(time_s=.5)]))

    def test_nonfinite_telemetry_gives_invalid_metrics(self):
        from ocd_lap.evaluate import lap_metrics
        row = dict(time_s=2., roll_rad=0., pitch_rad=0., ay_mps2=0., ride_height_front_m=.03,
                   ride_height_rear_m=.08, **{f'Fz_{w}_N': 2000. for w in ('FL', 'FR', 'RL', 'RR')},
                   **{f'alpha_{w}_rad': 0. for w in ('FL', 'FR', 'RL', 'RR')})
        self.assertTrue(lap_metrics([row, dict(row, time_s=2.1)])['valid'])
        bad = lap_metrics([row, dict(row, time_s=2.1, roll_rad=float('nan'))])
        self.assertFalse(bad['valid'])
        self.assertIsNone(bad['tyre_load_variation'])

    def test_run_horizon_validated(self):
        from ocd_lap.simulation import validate_run_inputs
        self.assertEqual(validate_run_inputs(2, 10.), 2)
        for n_laps, max_time in ((0, 10.), (True, 10.), (1.5, 10.), (1, 0.), (1, float('inf')),
                                 (1, float('nan'))):
            with self.subTest(n_laps=n_laps, max_time=max_time), self.assertRaises(ValueError):
                validate_run_inputs(n_laps, max_time)


class BackendTests(unittest.TestCase):
    def test_static_telemetry_and_brake_split(self):
        backend = OCDBackend()
        backend.reset(Setup(brake_bias_front=.6), StartPose(speed=0.))
        self.assertEqual(backend.wheel_brake_torques(1.), [108., 108., 72., 72.])
        backend.step(Inputs(0., 0., 0.), steps=1000)
        t = backend.get_telemetry()
        total = sum(t[f'Fz_{w}_N'] for w in ('FL', 'FR', 'RL', 'RR'))
        self.assertAlmostEqual(total, 800 * 9.81, delta=1.)  # standstill: loads carry the car
        for w in ('FL', 'FR', 'RL', 'RR'):
            self.assertLess(abs(t[f'bump_{w}_m']), 1e-4)  # at rest on its static position

    def test_pedals_validated(self):
        backend = OCDBackend()
        backend.reset(None, StartPose())
        with self.assertRaises(ValueError):
            backend.step(Inputs(0., 1.5, 0.))
        for steps in (0, -1, 1.5, True, 10001):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                backend.step(Inputs(0., 0., 0.), steps)

    def test_engine_multi_step_matches_single_steps(self):
        # The powertrain (rpm, gear, torque) must update at every physics step either way.
        states = []
        for chunk in (1, 25):
            backend = OCDBackend(powertrain='engine')
            backend.reset(Setup(), StartPose(speed=20.))
            for _ in range(500 // chunk):
                state = backend.step(Inputs(0., 1., 0.), chunk)
            states.append((state, backend.powertrain.gear))
        self.assertEqual(states[0], states[1])


if __name__ == '__main__':
    unittest.main()
