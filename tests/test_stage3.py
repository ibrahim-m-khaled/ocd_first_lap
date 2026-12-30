"""Stage 3 tests: OCD patch (four-way dampers, heave springs, packers)."""
import math
import unittest
import numpy as np
from ocd_lap.backend import OCDBackend, StartPose, Inputs
from ocd_lap.car_setup import Setup
from ocd_lap.translator import SUSP, PACKER_STIFFNESS_NPM


def run(setup, overrides=None, steer=.03, speed=25., n=1000):
    """Steering step at speed; returns yaw rates and the last telemetry."""
    backend = OCDBackend(powertrain='engine', overrides=overrides)
    backend.reset(setup, StartPose(speed=speed))
    yaw = []
    for k in range(n):
        state = backend.step(Inputs(steer if k > 100 else 0., .05, 0.))
        yaw.append(state['yaw_rate'])
    return np.array(yaw), backend.get_telemetry(), backend


class FourWayDamperTests(unittest.TestCase):
    def test_equal_coefficients_match_linear_damper(self):
        linear, _, backend = run(Setup(), {SUSP + 'four_way_damper.enabled': 0.})
        self.assertEqual(backend.params[SUSP + 'four_way_damper.enabled'], 0.)
        four_way, _, backend = run(Setup())
        self.assertEqual(backend.params[SUSP + 'four_way_damper.enabled'], 1.)
        np.testing.assert_allclose(four_way, linear, atol=1e-9)

    def test_rebound_ratio_changes_response(self):
        base, _, _ = run(Setup())
        stiff, _, _ = run(Setup(rebound_bump_ratio=3.))
        self.assertGreater(np.abs(stiff - base).max(), 1e-6)


class HeaveTests(unittest.TestCase):
    def test_heave_spring_adds_no_roll_stiffness(self):
        """Steady cornering without aero: the roll angle must not change."""
        _, without, _ = run(Setup(aero_level=0.), steer=.02, n=5000)
        _, with_heave, _ = run(Setup(aero_level=0., heave_freq_front_hz=6., heave_freq_rear_hz=6.),
                               steer=.02, n=5000)
        self.assertAlmostEqual(with_heave['roll_rad'], without['roll_rad'],
                               delta=.005 * abs(without['roll_rad']))

    def test_heave_spring_reduces_aero_squat(self):
        _, without, _ = run(Setup(aero_level=1.), steer=0., speed=60.)
        _, with_heave, _ = run(Setup(aero_level=1., heave_freq_front_hz=6., heave_freq_rear_hz=6.),
                               steer=0., speed=60.)
        self.assertLess(with_heave['bump_FL_m'], .8 * without['bump_FL_m'])


class PackerTests(unittest.TestCase):
    def test_packer_caps_travel_near_gap(self):
        """Same aero load: free travel x_free = F/k_s; with packers the spring and packer share
        F, so x = (k_s x_free + k_p gap) / (k_s + k_p), just above the gap. Riding higher on the
        packers costs ride-height-sensitive downforce, so this is an upper bound."""
        _, free, backend = run(Setup(aero_level=1.), steer=0., speed=60.)
        gap, k_s = .005, backend.params[SUSP + 'vehicle_spring_stiffness_Npm.front']
        self.assertGreater(free['bump_FL_m'], 2 * gap)  # the test needs travel beyond the gap
        _, packed, _ = run(Setup(aero_level=1., packer_gap_front_m=gap, packer_gap_rear_m=gap),
                           steer=0., speed=60.)
        predicted = (k_s * free['bump_FL_m'] + PACKER_STIFFNESS_NPM * gap) / (k_s + PACKER_STIFFNESS_NPM)
        self.assertGreater(packed['bump_FL_m'], gap)  # engaged
        self.assertLessEqual(packed['bump_FL_m'], predicted * 1.01)


if __name__ == '__main__':
    unittest.main()
