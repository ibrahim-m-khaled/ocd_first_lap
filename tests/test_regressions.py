"""Regression checks for audit findings; no alternate vehicle model is tested."""
import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from shapely.geometry import Point, Polygon
from ocd_native import Car
from ocd_lap import simulation
from ocd_lap import plotting
from ocd_lap.animation import animate
from ocd_lap.track import Track, cache_matches, file_hash


class CacheAndInputTests(unittest.TestCase):
    def test_cache_invalidates_on_source_settings_or_content_change(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'line.csv'
            metadata = cache.with_suffix('.json')
            cache.write_text('0,0\n1,1\n')
            inputs = {'source_sha256': 'original', 'width': 4.5}
            metadata.write_text(json.dumps({'inputs': inputs, 'line_sha256': file_hash(cache)}))
            self.assertTrue(cache_matches(cache, metadata, inputs))
            self.assertFalse(cache_matches(cache, metadata, dict(inputs, width=5.)))
            self.assertFalse(cache_matches(cache, metadata, dict(inputs, source_sha256='new')))
            cache.write_text('modified')
            self.assertFalse(cache_matches(cache, metadata, inputs))

    def test_invalid_speed_and_track_are_rejected(self):
        for speed in (0., -1., float('nan'), float('inf'), 21.):
            with self.assertRaises(ValueError):
                Track('Shanghai', speed)
        with self.assertRaises(ValueError):
            Track('../Shanghai')

    def test_native_rejects_invalid_commands(self):
        car = Car()
        for command in ((float('nan'), 0., 0.), (0., float('inf'), 0.), (0., 0., -1.)):
            with self.assertRaises(ValueError):
                car.step(*command)

    def test_invalid_replay_duration_is_rejected(self):
        with self.assertRaises(ValueError):
            animate('Shanghai', 0)

    def test_whole_footprint_can_fail_when_center_is_inside(self):
        track = Track('Shanghai')
        x, y, yaw = -371.160822935923, -85.1274909581866, 3.3650654861310803
        self.assertTrue(track.polygon.covers(Point(x, y)))
        self.assertFalse(track.contains_car(x, y, yaw))
        self.assertTrue(track.contains_car(*track.path[0, 1:], track.yaw0))


class FakeTrack:
    """Tiny geometry fixture to exercise failure logging, not vehicle physics."""
    path = np.array([[0., 0., 0.], [100., 100., 0.]])
    reference = path
    length = 100.
    yaw0 = 0.
    speed = np.array([5.])
    polygon = Polygon([[-.5, -1.], [.5, -1.], [.5, 1.], [-.5, 1.]])
    cache = None

    def match(self, xy, expected=None):
        return xy[0], abs(xy[0])

    def target_speed(self, s):
        return 5.

    def point(self, s):
        return np.array([s, 0.])

    def contains_car(self, x, y, yaw):
        return self.polygon.covers(Point(x, y))


class ReplayMetadataTests(unittest.TestCase):
    def test_plot_loading_uses_saved_speed_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'results/Fixture'
            folder.mkdir(parents=True)
            (folder / 'summary.json').write_text(json.dumps({'max_speed_target_mps': 8.}))
            (folder / 'lap.csv').write_text('x,y,time_s\n0,0,0\n1,0,.02\n')
            with patch.object(plotting, 'ROOT', root), patch.object(plotting, 'Track') as constructor:
                plotting.load('Fixture')
                constructor.assert_called_once_with('Fixture', vmax=8.)

    def test_changed_geometry_is_not_silently_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'results/Fixture'
            folder.mkdir(parents=True)
            (folder / 'summary.json').write_text(json.dumps({'safe_line_sha256': 'original'}))
            with patch.object(plotting, 'ROOT', root), patch.object(plotting, 'Track'), \
                 patch.object(plotting, 'file_hash', return_value='changed'):
                with self.assertRaisesRegex(ValueError, 'Safe line changed'):
                    plotting.load('Fixture')


class TerminalLogTests(unittest.TestCase):
    def run_case(self, x, max_time):
        state = dict(x=x, y=0., yaw=0., vx=5., vy=0., yaw_rate=0.,
                     steer_actual=0., slip_rl=0., slip_rr=0.)
        class FixtureBackend:
            def run_metadata(self):
                return {'parameters': {}, 'warnings': []}
            def control_limits(self):
                return {'drive_torque_Nm': 270., 'brake_torque_Nm': 360.}
            def reset(self, setup, pose):
                return dict(state, x=pose.x, y=pose.y, yaw=pose.yaw, vx=pose.speed)
            def step(self, *args):
                return state.copy()
            def drive_torque_capacity(self):
                return 270.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(simulation, 'ROOT', root), \
                 patch.object(simulation, 'Track', return_value=FakeTrack()), \
                 patch.object(simulation, 'make_backend', return_value=FixtureBackend()), \
                 patch.object(simulation, 'file_hash', return_value='test-fixture'), \
                 patch.object(simulation.tph.path_matching_global, 'path_matching_global',
                              return_value=(0., 3.)), redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as exit_status:
                    simulation.run('Fixture', 12., max_time=max_time)
                self.assertEqual(exit_status.exception.code, 1)
            summary = json.loads((root / 'results/Fixture/summary.json').read_text())
            with (root / 'results/Fixture/lap.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            return summary, rows

    def test_edge_exit_has_current_position_and_deviation(self):
        summary, rows = self.run_case(1., 1.)
        self.assertEqual(summary['status'], 'left_track')
        self.assertEqual(summary['max_deviation_m'], 1.)
        self.assertEqual(summary['exit_position'], [1., 0.])
        self.assertEqual(float(rows[-1]['distance_m']), 1.)
        self.assertEqual(float(rows[-1]['deviation_m']), 1.)
        self.assertEqual(float(rows[-1]['time_s']), .002)

    def test_timeout_keeps_final_sample(self):
        summary, rows = self.run_case(.01, .02)
        self.assertEqual(summary['status'], 'timeout')
        self.assertEqual(float(rows[-1]['time_s']), summary['lap_time_s'])
        self.assertAlmostEqual(float(rows[-1]['distance_m']), .01)

    def test_nonfinite_state_does_not_claim_geometry(self):
        summary, rows = self.run_case(float('nan'), 1.)
        self.assertEqual(summary['status'], 'nonfinite')
        self.assertIsNone(summary['exit_position'])
        self.assertEqual(rows[-1]['deviation_m'], '')


if __name__ == '__main__':
    unittest.main()
