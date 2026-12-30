"""Stage 6 tests: road input and four-way heave dampers (OCD patch 0002), the post rig against the
independent vertical model, energy balance, steering against the single-track model, AC
conventions."""
import unittest
import numpy as np
from ocd_lap import rig, handling, ac_model
from ocd_lap.backend import OCDBackend, StartPose, Inputs
from ocd_lap.car_setup import Setup
from ocd_lap.translator import SUSP, P

ASYM = Setup(rebound_bump_ratio=2., fast_slow_ratio=.5)
HEAVE4 = ASYM.replace(heave_freq_front_hz=5., heave_freq_rear_hz=5., heave_damping_ratio=.4)


def yaw_trace(setup, overrides=None, road=None):
    backend = OCDBackend(overrides=overrides)
    backend.reset(setup, StartPose(speed=25.))
    if road is not None:
        backend.set_road(road)
    return np.array([backend.step(Inputs(.02 if k > 50 else 0., .05, 0.))['yaw_rate']
                     for k in range(600)])


class PatchNeutralTests(unittest.TestCase):
    def test_zero_road_is_bit_identical(self):
        np.testing.assert_array_equal(yaw_trace(Setup()), yaw_trace(Setup(), road=[0.] * 4))

    def test_four_way_heave_with_unit_ratios_matches_linear_heave(self):
        s = Setup(heave_freq_front_hz=5., heave_freq_rear_hz=5., heave_damping_ratio=.4)
        off = {SUSP + 'heave.four_way_damper.enabled': 0.}
        np.testing.assert_allclose(yaw_trace(s), yaw_trace(s, off), atol=1e-12)
        a, vm_a = rig.run(s, np.full((400, 4), .004))
        b, _ = rig.run(s, np.full((400, 4), .004), overrides=off)
        np.testing.assert_allclose(a, b, atol=1e-12)
        self.assertTrue(vm_a.heave_four_way)

    def test_road_lifts_the_car(self):
        x, _ = rig.run(Setup(), np.full((3000, 4), .01))
        self.assertAlmostEqual(x[-1, 0], .01, delta=1e-5)       # body
        np.testing.assert_allclose(x[-1, 3:7], .01, atol=1e-5)  # wheels


class RigTests(unittest.TestCase):
    def test_ocd_matches_independent_vertical_model(self):
        for setup in (Setup(), ASYM, HEAVE4):
            for pattern in ('heave', 'roll'):
                r = rig.step_test(setup, pattern, duration_s=1.)
                self.assertLess(r['max_state_error_vs_reference'], 1e-5, (setup, pattern))

    def test_energy_balance_closes(self):
        for setup in (ASYM, HEAVE4):
            r = rig.energy_check(setup, 8., duration_s=1., measure_s=.5)
            self.assertLess(abs(r['relative_residual']), 1e-6)
            self.assertGreater(r['damper_energy_per_cycle_J'], 0.)

    def test_sampled_bode_matches_sine_dwell(self):
        rows, _, sampled, _ = rig.bode(Setup(), [2., 12.], amplitude_m=.001,
                                       outputs_=('bump_FL_m', 'dFz_FL_N'))
        for i, row in enumerate(rows):
            for o in ('bump_FL_m', 'dFz_FL_N'):
                self.assertLess(abs(row[o] / sampled[o][i] - 1), .02)

    def test_rebound_heavier_dampers_jack_the_car_down(self):
        lin = rig.sine_dwell(Setup(), 12., amplitude_m=.003)['body_mean_offset_m']
        asym = rig.sine_dwell(Setup(rebound_bump_ratio=2.), 12., amplitude_m=.003)['body_mean_offset_m']
        self.assertLess(abs(lin), 5e-5)
        self.assertLess(asym, -3e-4)

    def test_free_decay_matches_heave_mode(self):
        d = rig.free_decay(Setup())
        self.assertAlmostEqual(d['measured_zeta'], d['analytic_zeta'], delta=.005)
        self.assertAlmostEqual(d['measured_damped_freq_hz'] / d['analytic_damped_freq_hz'], 1., delta=.01)


class SteeringTests(unittest.TestCase):
    def test_small_step_close_to_single_track_model(self):
        m = handling.step_steer(Setup(), duration_s=3.)
        self.assertLess(abs(m['yaw_gain'] / m['single_track']['yaw_gain'] - 1), .08)

    def test_ac_tyre_restores_arb_share_direction(self):
        """Shipped MF5.2: its mirrored zero-slip offsets make more front roll stiffness RAISE the
        small-steer yaw gain (less understeer). With AC-style tyres it lowers it, as expected."""
        backend = OCDBackend()
        backend.reset(Setup(), StartPose(speed=0.))
        ov = ac_model.ac_load_sensitivity(backend.params)
        gain = lambda chi, o: handling.step_steer(Setup(roll_stiffness_front_share=chi), duration_s=3.,
                                                  overrides=o)['yaw_gain']
        self.assertGreater(gain(.75, None), gain(.4, None))
        self.assertLess(gain(.75, ov), gain(.4, ov))


class ACConventionTests(unittest.TestCase):
    def setUp(self):
        backend = OCDBackend()
        backend.reset(Setup(), StartPose(speed=0.))
        self.params = backend.params

    def test_arb_factor_two(self):
        """AC: F = k (y_R - y_L) per hub -> 2k per wheel in pure roll. OCD wheel rate in pure
        roll = c_ar. So a wheel must see the same rate with c_ar = 2 k_AC."""
        k_ac = 30000.
        c_ar = ac_model.ocd_arb_from_ac(k_ac)
        y = .01                              # left down, right up by y (pure roll)
        f_ac = k_ac * (y - (-y))             # force on one hub
        f_ocd = .5 * c_ar * (2 * y)          # OCD: 0.5 c_ar (s_L - s_R)
        self.assertAlmostEqual(f_ac, f_ocd)
        self.assertEqual(ac_model.ac_arb_from_ocd(c_ar), k_ac)

    def test_load_sensitivity_exponents(self):
        p = dict(self.params)
        p.update(ac_model.ac_load_sensitivity(self.params, ls_expy=.8))
        self.assertAlmostEqual(ac_model.cornering_stiffness_exponent(p), .8, places=6)
        fz0 = p[P + 'z.tire_model.front_left.FNOMIN'] * p[P + 'z.tire_model.front_left.LFZO']
        for w in ('front_left', 'rear_right'):
            self.assertAlmostEqual(handling.cornering_stiffness(p, w, fz0),
                                   handling.cornering_stiffness(self.params, w, fz0), places=6)
        # value and slope of mu match AC's power law at FZ0
        h = 1.
        mu = lambda F: ac_model.mf52_mu(p, 'front_left', F)
        mu_ac = lambda F: ac_model.ac_mu(F, mu(fz0), fz0, .8)
        self.assertAlmostEqual((mu(fz0 + h) - mu(fz0 - h)), (mu_ac(fz0 + h) - mu_ac(fz0 - h)), places=7)

    def test_packer_gap_conversion(self):
        self.assertAlmostEqual(ac_model.ocd_packer_gap_from_ac(.03, 2000., 100000.), .01)


if __name__ == '__main__':
    unittest.main()
