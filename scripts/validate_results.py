#!/usr/bin/env python3
"""Recheck saved logs and compare successful laps with the pre-review baseline."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ocd_lap.track import Track


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def validate(name):
    folder = ROOT / 'results' / name
    summary = json.loads((folder / 'summary.json').read_text())
    baseline = json.loads((ROOT / 'validation/baseline' / f'{name}.json').read_text())
    data = np.genfromtxt(folder / 'lap.csv', delimiter=',', names=True)
    track = Track(name, summary['max_speed_target_mps'])
    require(summary['status'] == 'completed', f'{name}: incomplete lap')
    require(summary['distance_m'] >= track.length, f'{name}: insufficient progress')
    require(all(np.isfinite(data[k]).all() for k in data.dtype.names), f'{name}: nonfinite sample')
    require(np.allclose(np.diff(data['time_s']), .02, atol=1e-8), f'{name}: wrong sample timing')
    require(np.isclose(data['time_s'][-1], summary['lap_time_s']), f'{name}: missing final sample')
    require(np.isclose(max(data['deviation_m']), summary['max_deviation_m']), f'{name}: inconsistent deviation')
    require(all(track.contains_car(row['x'], row['y'], row['yaw']) for row in data), f'{name}: footprint outside')
    require(not track.contains_car(1e6, 1e6, 0.), f'{name}: boundary rejection failed')
    require(abs(summary['lap_time_s'] - baseline['lap_time_s']) < .05, f'{name}: changed baseline lap time')
    require(abs(summary['max_deviation_m'] - baseline['max_deviation_m']) < .01, f'{name}: changed baseline tracking error')
    return {'track': name, 'status': 'passed', 'samples': len(data),
            'lap_time_s': summary['lap_time_s'], 'max_deviation_m': summary['max_deviation_m'],
            'baseline_time_difference_s': summary['lap_time_s'] - baseline['lap_time_s'],
            'checks': ['finite samples', '50 Hz timing', 'final sample', 'full lap progress',
                       'deviation summary', 'logged footprint containment', 'baseline comparison']}


if __name__ == '__main__':
    results = [validate(name) for name in ('Shanghai', 'Monza', 'Spa')]
    target = ROOT / 'validation/review/lap_validation.json'
    target.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
