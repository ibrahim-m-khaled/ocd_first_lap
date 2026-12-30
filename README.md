# ocd_first_lap, branch sf70h-v3: the SF70H vehicle model

The simulator used in *Cross-Driver Transfer in Reinforcement Learning for Race Car Setup Optimization* (Khaled, Al Lakkis,
Daher). It wraps TUM's [Open Car Dynamics](https://github.com/TUMFTM/Open-Car-Dynamics) (OCD) double-track model in Python
and adds a gymnasium driving environment, setup translation and lap evaluation. The setup agent and the paper's records are in
[RL-SetupOptimization-Agent](https://github.com/ibrahim-m-khaled/RL-SetupOptimization-Agent). This branch is `main` plus
`dcsrl/car_v3/`, the revised SF70H model of the paper (Sec. V-A).

## The SF70H model (`dcsrl/car_v3/`)

The revised car keeps OCD's chassis and adds what Assetto Corsa's SF70H does differently, stepped at OCD's 500 Hz:

| File | Use |
|---|---|
| `backend.py` | The car: OCD plus the parts below; reads the car config and the road profile |
| `ac_powertrain.py` | Engine, turbo and its controller, throttle map, engine braking, ERS with battery, gearbox and clutch |
| `ac_aero.py` | Wing and body aerodynamics as the game computes them |
| `ac_tyre.py`, `ac_tyre_force.py`, `ac_sctm.py`, `mf52.py`, `tyre_fast.py` | Tyre torque arm and rolling resistance; OCD's MF5.2 tyre driven to the game's own tyre model (a port of rustyAC's SCTM) |
| `road.py` | Grade and banking of the track (Monza) |

It runs from the RL repository, which holds its configs (`cross_driver/configs/car_v3.json`, the tyre fit and the road
profiles) and builds the car parameters from your own copy of the game's car data.

## Build and run

macOS with Homebrew, Python 3.12:

```bash
./setup.sh            # dependencies, OCD at its pinned commit + our patches, native build, smoke test, one lap, plot, replay
```

Or step by step:

```bash
./scripts/bootstrap.sh                  # Homebrew packages, .venv, vendor/ checkouts (OCD pin + patches/, racetrack database)
./scripts/build.sh                      # builds ocd_native (the C++ model) next to ocd_lap/
.venv/bin/python first_lap.py --smoke   # quick check
.venv/bin/python first_lap.py --track Shanghai
```

On macOS 27 with Command Line Tools, build with `SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk`.

## Where things are

| Path | Use |
|---|---|
| `first_lap.py` | Drive one lap on a track and save the result in `results/` |
| `evaluate_setup.py` | Lap time and handling numbers of a car setup |
| `plot_lap.py`, `animate_lap.py` | Plot a saved lap; replay it as a video |
| `ocd_lap/env.py` | Gymnasium driving environment on the OCD model |
| `ocd_lap/simulation.py`, `backend.py` | Stepping the native model; pure-pursuit baseline driver |
| `ocd_lap/cars.py`, `car_setup.py`, `translator.py` | Car definitions; setup settings and their translation into model parameters |
| `ocd_lap/powertrain.py`, `aero_map.py`, `vertical_model.py` | Engine and ERS, ride-height aero map, suspension extras |
| `ocd_lap/ac_model.py` | Assetto Corsa conventions for springs, dampers, anti-roll bars and aero |
| `ocd_lap/track.py`, `qss_lap.py` | Tracks from the TUM racetrack database; quasi-steady-state lap time |
| `ac_sf70h_car/accar/` | Converter from Assetto Corsa car data files to OCD parameters (bring your own game data) |
| `patches/` | Our changes to OCD's C++ model (four-way dampers, heave springs, road height), applied by `bootstrap.sh` |
| `src/`, `CMakeLists.txt` | The Python binding of the C++ model |
| `scripts/` | Build scripts and the check scripts behind `tests/` |
| `tests/` | `pip install pytest`, then `.venv/bin/python -m pytest tests` |

## Credits and licences

The tyre model in `ac_sctm.py` is ported from rustyAC. Open Car Dynamics (TUM FTM) is Apache-2.0; the files our patches change carry a change notice. The TUM racetrack database and
trajectory planning helpers are LGPL-3.0. Their licences are in `LICENSES/`, and `THIRD_PARTY.md` lists every source. No
Assetto Corsa file is included.

## Licence

The [Research-Only License](LICENSE) covers the authors’ own code and data. Commercial use requires prior written permission.
It incorporates the [No Claude exclusion from Section 2 of MITNC-1.0](https://github.com/the-shop/mitnc/blob/v1.0/LICENSE) verbatim.
Third-party components retain their own licences.

The SCTM tyre model in `ac_sctm.py` is a Python port of [rustyAC physics](https://github.com/thesupersupersigma/rustyAC/blob/e29dd8a/crates/rustyac-physics/src/tyre/sctm.rs)
(copyright 2026 thesupersupersigma). Its [GPL-3.0-or-later terms](https://github.com/thesupersupersigma/rustyAC/blob/e29dd8a/LICENSING.md) take precedence for covered material.
