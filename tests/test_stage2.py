"""Stage 2 tests: powertrain, placeholder aero map, ride height and CoG height."""
import json
import math
import unittest
from ocd_lap.aero_map import aero_parameters, aero_coefficients, AERO, P
from ocd_lap.backend import OCDBackend, StartPose, Inputs, CONFIG
from ocd_lap.car_setup import Setup
from ocd_lap.powertrain import Powertrain, MIN_SHIFT_INTERVAL_S
from ocd_lap.translator import CarGeometry

BASE = json.loads(CONFIG.read_text())
CAR = CarGeometry.from_params(BASE)


def powertrain(final_drive=1.):
    return Powertrain(final_drive=final_drive, vehicle_mass_kg=800., wheel_radius_m=.3,
                      wheel_inertia_kgm2=5.)


class PowertrainTests(unittest.TestCase):
    def test_tum_power_curve(self):
        pt = powertrain()
        power = lambda rpm: pt.engine_torque_Nm(rpm) * rpm * 2 * math.pi / 60
        self.assertAlmostEqual(power(11400.), 575e3, delta=1.)
        self.assertAlmostEqual(power(10500.), 534e3, delta=1.)
        self.assertAlmostEqual(power(12200.), 534e3, delta=1.)
        self.assertEqual(pt.engine_torque_Nm(100.), pt.engine_torque_Nm(.75 * 10500))  # clutch

    def test_shifts_respect_rpm_and_interval(self):
        pt = powertrain()
        omega = 10500. / pt.ratios[0] * 2 * math.pi / 60   # above the 10000 rpm 1st-gear shift
        self.assertEqual(pt.update_gear(omega, 1.), 1)
        self.assertEqual(pt.update_gear(omega * 2, MIN_SHIFT_INTERVAL_S / 2), 1)  # too soon
        self.assertEqual(pt.update_gear(omega * 2, MIN_SHIFT_INTERVAL_S), 2)
        self.assertEqual(pt.update_gear(1., 1.), 1)  # slow again: one downshift at a time

    def test_longer_final_drive_lowers_ratios(self):
        self.assertLess(powertrain(.8).ratios[-1], powertrain(1.).ratios[-1])

    def test_engine_inertia_at_wheels_is_nonnegative(self):
        self.assertTrue(all(i >= 0 for i in powertrain().engine_inertia_kgm2))


class AeroTests(unittest.TestCase):
    def test_default_ride_heights_keep_cog_height(self):
        p = aero_parameters(Setup(), CAR)
        self.assertAlmostEqual(p[P + 'cog.height_m'], CAR.cog_height_m)
        self.assertEqual(p[AERO + 'static_ride_height_front_m'], -Setup().ride_height_front_m)

    def test_raising_car_raises_cog(self):
        p = aero_parameters(Setup(ride_height_front_m=.045, rake_m=.05), CAR)
        self.assertAlmostEqual(p[P + 'cog.height_m'], CAR.cog_height_m + .01)

    def test_wing_map_level_and_share(self):
        lo, hi = aero_coefficients(Setup(aero_level=0.)), aero_coefficients(Setup(aero_level=1.))
        self.assertGreater(hi[0] + hi[1], lo[0] + lo[1])
        self.assertGreater(hi[2], lo[2])
        f, r, _ = aero_coefficients(Setup(aero_front_share=.5))
        self.assertAlmostEqual(f, r)

    def test_static_ride_height_signal_is_physical(self):
        backend = OCDBackend()
        backend.reset(Setup(ride_height_front_m=.03, rake_m=.04), StartPose(speed=0.))
        backend.step(Inputs(0., 0., 0.), steps=500)
        t = backend.get_telemetry()
        self.assertAlmostEqual(t['ride_height_front_m'], .03, delta=1e-4)
        self.assertAlmostEqual(t['ride_height_rear_m'], .07, delta=1e-4)


class EngineBackendTests(unittest.TestCase):
    def test_full_throttle_accelerates_and_shifts(self):
        backend = OCDBackend(powertrain='engine')
        backend.reset(Setup(), StartPose(speed=20.))
        for _ in range(2000):
            state = backend.step(Inputs(0., 1., 0.))
        self.assertGreater(state['vx'], 30.)
        self.assertGreater(backend.gear, 1)

    def test_rear_axle_getter_equals_logged_signal(self):
        backend = OCDBackend(powertrain='engine')
        backend.reset(Setup(), StartPose(speed=20.))
        name = ['drivetrain/x_vec/omega_rear_axle_radps']
        for k in range(300):
            backend.step(Inputs(.05, 1. if k < 150 else 0., 0. if k < 150 else .5))
            self.assertEqual(backend.car.rear_axle_omega(), backend.car.signals(name)[0])  # exact


if __name__ == '__main__':
    unittest.main()
