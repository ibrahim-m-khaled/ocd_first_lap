#!/usr/bin/env python3
"""Run TUM laptime-simulation's F1 car on Shanghai with ERS/DRS switched like ours.

TUM's code is not vendored (LGPL-3.0); clone it next to this repo first:
    git clone https://github.com/TUMFTM/laptime-simulation.git /path/to/laptime-simulation
    git -C /path/to/laptime-simulation checkout afa0aa710adb9fdd23fa3d6fbdd6a13664253616
    # Python <= 3.12 (NumPy 1.26), in a venv outside this repo:
    python3.12 -m venv /path/to/tumenv
    /path/to/tumenv/bin/pip install "numpy==1.26.4" "scipy<1.14" "matplotlib<3.9" quadprog
    /path/to/tumenv/bin/pip install --no-deps "trajectory-planning-helpers==0.66"
    /path/to/tumenv/bin/python scripts/run_tum_laptimesim.py /path/to/laptime-simulation

It builds TUM's Track / CarHybrid / Driver / Lap exactly as main_laptimesim.py does (same track,
solver and driver options, F1 qualifying mode), skipping only main's pinned-requirements check,
and changes nothing but the ERS/DRS switches:
    tum_default      DRS on, FCFB, 4 MJ, recuperation on (main_laptimesim.py as shipped)
    ers_drs          DRS on, FCFB, 4 MJ, no recuperation        (= our ers=True, drs=True)
    ers              DRS off, FCFB, 4 MJ, no recuperation       (= our ers=True)
    drs              DRS on, no ERS                             (= our drs=True)
    none             DRS off, no ERS                            (= our default QSS)
Writes docs/sf70h/tum_laptimesim.json.
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

TRACK = {"trackname": "Shanghai", "flip_track": False, "mu_weather": 1.0, "interp_stepsize_des": 5.0,
         "curv_filt_width": 10.0, "use_drs1": True, "use_drs2": True, "use_pit": False}
SOLVER = {"vehicle": "F1_Shanghai.ini", "series": "F1", "limit_braking_weak_side": 'FA',
          "v_start": 100.0 / 3.6, "find_v_start": True, "max_no_em_iters": 5, "es_diff_max": 1.0}
DRIVER = {"vel_subtr_corner": 0.5, "vel_lim_glob": None, "yellow_s1": False, "yellow_s2": False,
          "yellow_s3": False, "yellow_throttle": 0.3, "initial_energy": 4.0e6, "em_strategy": "FCFB",
          "use_recuperation": True, "use_lift_coast": False, "lift_coast_dist": 10.0}
DEBUG = {"use_plot": False, "use_debug_plots": False, "use_plot_comparison_tph": False,
         "use_print": False, "use_print_result": False}
CASES = {
    'tum_default': (True, dict()),
    'ers_drs': (True, dict(use_recuperation=False)),
    'ers': (False, dict(use_recuperation=False)),
    'drs': (True, dict(em_strategy='NONE', initial_energy=0., use_recuperation=False)),
    'none': (False, dict(em_strategy='NONE', initial_energy=0., use_recuperation=False)),
}


def run(repo, drs, driver_changes):
    import laptimesim
    track_opts = dict(TRACK, use_drs1=drs, use_drs2=drs)
    track = laptimesim.src.track.Track(
        pars_track=track_opts, parfilepath=str(repo / 'laptimesim/input/tracks/track_pars.ini'),
        trackfilepath=str(repo / 'laptimesim/input/tracks/racelines/Shanghai.csv'),
        vel_lim_glob=np.inf)
    car = laptimesim.src.car_hybrid.CarHybrid(parfilepath=str(repo / 'laptimesim/input/vehicles/F1_Shanghai.ini'))
    driver = laptimesim.src.driver.Driver(carobj=car, pars_driver=dict(DRIVER, **driver_changes),
                                          trackobj=track, stepsize=track.stepsize)
    lap = laptimesim.src.lap.Lap(driverobj=driver, trackobj=track, pars_solver=dict(SOLVER),
                                 debug_opts=DEBUG)
    lap.simulate_lap()
    v = lap.vel_cl[:-1]
    ay = v ** 2 * track.kappa
    ax = np.diff(lap.vel_cl ** 2) / (2 * track.stepsize)
    return dict(lap_time_s=float(lap.t_cl[-1]), v_max_kmh=float(3.6 * v.max()),
                v_min_kmh=float(3.6 * v.min()), ay_max_g=float(np.abs(ay).max() / 9.81),
                ax_min_g=float(ax.min() / 9.81), e_motor_energy_used_J=float(lap.e_cons_cl[-1]),
                es_final_J=float(lap.es_cl[-1]), raceline_length_m=float(track.dists_cl[-1]),
                stepsize_m=float(track.stepsize))


def main():
    # TUM pins numpy 1.18 / tph 0.66 (requirements.txt). Run this with NumPy 1.x (car_hybrid.py
    # calls float() on 1-element arrays, an error in NumPy 2) and restore the aliases tph 0.66
    # uses, which NumPy 1.24 removed.
    for alias, typ in (('int', int), ('float', float), ('bool', bool)):
        if alias not in np.__dict__:
            setattr(np, alias, typ)
    repo = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(repo))
    out = {'repository': 'https://github.com/TUMFTM/laptime-simulation',
           'commit': 'afa0aa710adb9fdd23fa3d6fbdd6a13664253616'}
    for name, (drs, changes) in CASES.items():
        out[name] = run(repo, drs, changes)
        print(f'{name:12s} {out[name]["lap_time_s"]:8.3f} s  v_max {out[name]["v_max_kmh"]:6.1f} km/h  '
              f'ERS used {out[name]["e_motor_energy_used_J"] / 1e6:.2f} MJ', flush=True)
    (ROOT / 'docs/sf70h').mkdir(parents=True, exist_ok=True)
    (ROOT / 'docs/sf70h/tum_laptimesim.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
