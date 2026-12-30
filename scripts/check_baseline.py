#!/usr/bin/env python3
"""Compare results/<track>/summary.json with validation/baseline/<track>.json."""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOL = {'lap_time_s': 0.05, 'max_deviation_m': 0.01}

def main(track='Shanghai'):
    got = json.loads((ROOT / 'results' / track / 'summary.json').read_text())
    ref = json.loads((ROOT / 'validation/baseline' / f'{track}.json').read_text())
    ok = got.get('status') == 'completed' == ref.get('status')
    print(f"  status: got={got.get('status')} expected=completed {'ok' if ok else 'MISMATCH'}")
    for key, tol in TOL.items():
        diff = abs(got[key] - ref[key])
        print(f"  {key}: got={got[key]:.6f} expected={ref[key]:.6f} |diff|={diff:.3g} tol={tol} "
              f"{'ok' if diff <= tol else 'MISMATCH'}")
        ok &= diff <= tol
    return 0 if ok else 1

if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:2]))
