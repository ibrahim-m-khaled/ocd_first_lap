"""The selectable 'sf70h_tum' car: the default car is untouched, the TUM values land in OCD, ERS
energy accounting, and the position-dependent QSS pass against TUM's calc_vel_profile."""
import json
import math
import unittest
import numpy as np
import trajectory_planning_helpers as tph
from ocd_lap import cars, qss_lap, ac_model
from ocd_lap.backend import OCDBackend, StartPose, Inputs, CONFIG
from ocd_lap.car_setup import Setup
from ocd_lap.driver import ScriptedDriver, REAR_AXLE_M, WHEELBASE_M
from ocd_lap.track import Track
from ocd_lap.translator import P


def params(car, setup=None):
    b = OCDBackend(car=car)
    b.reset(setup, StartPose(speed=0.))
    return b.params


class DefaultCarTests(unittest.TestCase):
    def test_default_is_the_shipped_car(self):
        b = OCDBackend()
        b.reset(Setup(), StartPose(speed=0.))
        self.assertEqual(b.params, params('av21', Setup()))
        self.assertEqual(b.spec.name, 'av21')
        shipped = json.loads(CONFIG.read_text())
        for k, v in shipped.items():
            if not k.startswith(('integration_step', 'steering_actuator.angle_')):
                self.assertEqual(b.base_params[k], v, k)
        self.assertIsNone(b.ers)
        self.assertEqual((REAR_AXLE_M, WHEELBASE_M), (1.476, 3.2))

    def test_av21_has_no_ers(self):
        with self.assertRaises(ValueError):
            OCDBackend(car='av21', ers=True)


class SF70HParameterTests(unittest.TestCase):
    def setUp(self):
        self.p = params('sf70h_tum', Setup())

    def test_tyre_peak_friction_is_tums_linear_law(self):
        for wheel in cars.WHEEL_KEYS:
            t = cars.TUM_F1['tyres'][wheel.split('_')[0]]
            for fz in (1000., 3000., 6000., 9000.):
                for axis, mu, dmu in (('x', t['mux'], t['dmux_dfz']), ('y', t['muy'], t['dmuy_dfz'])):
                    self.assertAlmostEqual(float(ac_model.mf52_mu(self.p, wheel, fz, axis)),
                                           mu + dmu * (fz - 3000.), places=12)

    def test_mass_geometry_inertia(self):
        g = lambda k: self.p[P + k]
        self.assertEqual(g('mass_vehicle_kg'), 733.)
        self.assertAlmostEqual(g('wheelbase_m'), 3.6)
        self.assertEqual(g('cog.distance_from_front_axle_m'), 1.968)
        self.assertEqual((g('track_width_m.front'), g('track_width_m.rear')), (1.6, 1.6))
        self.assertAlmostEqual(g('tire.rolling_radius_m.rear'), 2.073 / (2 * math.pi))
        self.assertAlmostEqual(g('moment_of_inertia_kgpm2.z'), 1000. * 733 / 800 * (3.6 / 3.2) ** 2)
        self.assertAlmostEqual(g('moment_of_inertia_kgpm2.x'), 100. * 733 / 800 * (1.6 / 1.55) ** 2)
        self.assertEqual(g('aerodynamics.air_density_kgpm3'), 1.18)

    def test_driver_and_footprint_follow_the_car(self):
        d = ScriptedDriver(None, car='sf70h_tum')
        self.assertAlmostEqual(d.spec.wheelbase_m, 3.6)
        self.assertEqual(d.spec.rear_axle_m, 1.632)
        xs = [c[0] for c in d.spec.footprint]
        self.assertAlmostEqual(max(xs) - min(xs), 3.6 + 1.)


class ERSTests(unittest.TestCase):
    def run_full_throttle(self, ers, steps=500, speed=50.):
        b = OCDBackend(powertrain='engine', car='sf70h_tum', ers=ers)
        b.reset(Setup(), StartPose(speed=speed))
        capacity = b.drive_torque_capacity()
        for _ in range(steps):
            b.step(Inputs(0., 1., 0.))
        return b, capacity

    def test_ers_adds_torque_and_draws_energy(self):
        on, cap_on = self.run_full_throttle(None)
        off, cap_off = self.run_full_throttle(False)
        self.assertGreater(cap_on, cap_off)
        self.assertIsNone(off.ers_energy_J)
        used = cars.TUM_ERS['energy_per_lap_J'] - on.ers_energy_J
        # 1 s at 120 kW (above ~5700 rpm the 200 N m cap does not bind) / eta 0.9
        self.assertAlmostEqual(used, 120e3 / .9, delta=.01 * 120e3 / .9)
        on.refill_ers()
        self.assertEqual(on.ers_energy_J, cars.TUM_ERS['energy_per_lap_J'])

    def test_no_ers_below_min_speed_or_when_empty(self):
        slow, _ = self.run_full_throttle(None, steps=50, speed=20.)
        self.assertEqual(slow.ers_energy_J, cars.TUM_ERS['energy_per_lap_J'])
        b, _ = self.run_full_throttle(None, steps=1)
        b.powertrain.ers_energy_J = 0.
        b.step(Inputs(0., 1., 0.))
        self.assertEqual(b.powertrain._em_crank_Nm, 0.)


class QSSSolverTests(unittest.TestCase):
    def test_own_pass_matches_tph(self):
        track = Track('Shanghai')
        kappa, el = track.curvature, np.diff(track.path[:, 0])
        ggv = np.array([[0., 12., 15.], [50., 25., 30.], [100., 40., 45.]])
        machines = np.array([[0., 10.], [50., 8.], [100., 3.]])
        drag, m = 1.2, 733.
        v_tph = tph.calc_vel_profile.calc_vel_profile(
            ax_max_machines=machines, kappa=kappa, el_lengths=el, closed=True, drag_coeff=drag,
            m_veh=m, ggv=ggv, v_max=100.)
        v_own = qss_lap._fb_closed(kappa, el, ggv, [machines] * len(kappa), np.full(len(kappa), drag),
                                   drag, m, 100.)
        t = lambda v: qss_lap._time(v, el)[-1]
        self.assertLess(abs(t(v_own) / t(v_tph) - 1), 5e-4)

    def test_drs_zones_on_shanghai(self):
        track = Track('Shanghai')
        mask = qss_lap.drs_mask(track.path, cars.TUM_DRS_ZONES_SHANGHAI_M, track.reference)
        frac = np.diff(track.path[:, 0])[mask].sum() / track.length
        self.assertTrue(.15 < frac < .35, frac)
        self.assertTrue(mask[0])   # zone 2 wraps over the start line


if __name__ == '__main__':
    unittest.main()
