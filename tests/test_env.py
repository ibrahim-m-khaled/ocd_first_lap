"""Stage 5 tests: the Gymnasium environment skeleton."""
import unittest
import warnings
from unittest.mock import patch
import numpy as np
from gymnasium.utils.env_checker import check_env
from ocd_lap.car_setup import Setup
from ocd_lap.env import OCDRacingEnv, ScriptedPolicy, RewardWeights


class EnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = OCDRacingEnv(setup=Setup())

    def test_check_env(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # only the unbounded Box warnings remain
            check_env(self.env, skip_render_check=True)

    def test_reset_takes_setup_and_is_deterministic(self):
        a, info = self.env.reset(seed=1, options={'setup': Setup(brake_bias_front=.6)})
        self.assertEqual(info['setup'].brake_bias_front, .6)
        b, _ = self.env.reset(seed=1, options={'setup': Setup(brake_bias_front=.6)})
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, self.env.observation_space.shape)

    def test_scripted_policy_makes_progress(self):
        policy = ScriptedPolicy(self.env)
        obs, _ = self.env.reset(seed=0)
        policy.reset()
        for _ in range(500):  # 10 s
            obs, reward, terminated, truncated, info = self.env.step(policy(obs))
            self.assertFalse(terminated or truncated)
        self.assertGreater(info['progress_m'], 40.)
        self.assertLess(abs(obs[4]), .5)  # lateral offset stays small

    def test_driving_off_track_terminates_with_penalty(self):
        self.env.reset(seed=0)
        for _ in range(1000):
            _, reward, terminated, _, info = self.env.step(np.array([1., 1., -1.], np.float32))
            if terminated:
                break
        self.assertTrue(info['off_track'])
        self.assertLess(reward, -50.)
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(3, np.float32))

    def test_reset_reports_setup_clamps(self):
        _, info = self.env.reset(options={'setup': Setup(ride_freq_front_hz=8.,
                                                          roll_stiffness_Nm_per_rad=1.5e5)})
        self.assertTrue(any('clamped' in w for w in info['setup_warnings']))

    def test_bad_actions_are_rejected_before_advancing(self):
        self.env.reset()
        for action in ([0., 0.], [0., 0., 0., 0.], [[0., 0., 0.]],
                       [float('nan'), 0., 0.], [0., float('inf'), 0.]):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.env.step(action)
        self.assertEqual(self.env.time_s, 0.)

    def test_invalid_episode_settings(self):
        for limit in (0., -1., float('nan'), float('inf')):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                OCDRacingEnv(max_time_s=limit)
        for weights in (RewardWeights(w=(1.,)), RewardWeights(c=-1.),
                        RewardWeights(a=float('nan'))):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                OCDRacingEnv(weights=weights)

    def test_partial_terminal_step_uses_actual_elapsed_time(self):
        self.env.reset()
        # Force a boundary exit on the first physics step, before the full control tick.
        with patch.object(self.env.track, 'contains_car', return_value=False):
            _, reward, terminated, truncated, info = self.env.step([0., -1., -1.])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(info['time_s'], .002)
        self.assertAlmostEqual(info['transition_dt_s'], .002)
        offset = self.env._line_errors()[0]
        self.assertAlmostEqual(reward, info['progress_m'] - .002 - .1 * offset ** 2 - 100.)

    def test_timeout_stops_at_physics_resolution(self):
        env = OCDRacingEnv(max_time_s=.005)
        env.reset()
        _, _, terminated, truncated, info = env.step([0., -1., -1.])
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertAlmostEqual(info['time_s'], .006)


if __name__ == '__main__':
    unittest.main()
