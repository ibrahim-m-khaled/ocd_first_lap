"""The road shape (Monza: configs/road_monza_v3.npz) for car v3 (scripts/build_road_v3.py -> configs/road_monza_v3.npz, from the game's packets).

OCD drives on a flat plane. The road's grade, bank and vertical curvature act on the car as forces at its CG, in OCD's frame (x forward,
y left, z up = the road plane's axes):
  Fx = -m g sin(atan(grade))                                     gravity along the grade (uphill: grade > 0)
  Fy = +m g sin(bank)                                            gravity down the bank (bank > 0: the road's left side is lower)
  Fz = m g (1 - cos(bank) cos(atan(grade))) - m (a_h sin(bank) + v^2 z'')
       a banked turn needs the extra normal load m a_h sin(bank) (a_h = v_x yaw rate, + to the left), a dip (z'' > 0) m v^2 z''; the first
       term is gravity's normal component against the flat road OCD already loads
The station is the nearest point of the course centre line (1 m spacing) to the car; the car is taken to drive along increasing station
(the grade's sign) and its heading along the line (the grade is not projected on the heading).
One file per track; `pick_for_track` chooses the file whose centre line is the track's (the backend is given the track file); without one,
`pick` chooses, at a start, the file whose centre line passes within MATCH_M of the start position with a heading within
MATCH_RAD of the start heading (the backend does not know the track by name), and refuses if none does.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

G = 9.81
MATCH_M, MATCH_RAD = 15.0, 0.5
MATCH_TRACK_M = 2.0


class RoadProfile:
    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.grade = np.asarray(d['grade'], float)
        self.bank = np.asarray(d['bank_rad'], float)
        self.zpp = np.asarray(d['zpp_1pm'], float)
        self.tree = cKDTree(np.asarray(d['centre_xy'], float))
        self.provenance = str(d['provenance'])
        self.path = str(path)
        xy = np.asarray(d['centre_xy'], float)
        dxy = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
        self.heading = np.arctan2(dxy[:, 1], dxy[:, 0])
        self.out = {}

    def matches(self, x, y, yaw):
        dist, i = self.tree.query((x, y))
        dh = (yaw - self.heading[i] + math.pi) % (2.0 * math.pi) - math.pi
        return dist <= MATCH_M and abs(dh) <= MATCH_RAD

    def at(self, x, y):
        _, i = self.tree.query((x, y))
        return float(self.grade[i]), float(self.bank[i]), float(self.zpp[i]), int(i)

    def force(self, m, x, y, vx, yaw_rate):
        grade, bank, zpp, i = self.at(x, y)
        a_h = vx * yaw_rate
        g_ang = math.atan(grade)
        fx = -m * G * math.sin(g_ang)
        fy = m * G * math.sin(bank)
        fz = m * G * (1.0 - math.cos(bank) * math.cos(g_ang)) - m * (a_h * math.sin(bank) + vx * vx * zpp)
        self.out = {'station_m': i, 'grade': grade, 'bank_rad': bank, 'zpp_1pm': zpp, 'Fx_N': fx, 'Fy_N': fy, 'Fz_N': fz}
        return fx, fy, fz


def pick_for_track(roads, track_csv):
    """The road of `roads` whose centre line is this track's (median distance of the track's centre points to it under MATCH_TRACK_M);
    None if none is (the start-pose `pick` then decides, and refuses an unknown track)."""
    import csv
    with open(track_csv) as f:
        pts = np.array([(float(r['x_center']), float(r['y_center'])) for r in csv.DictReader(f)])
    best = None
    for r in roads:
        d = float(np.median(r.tree.query(pts[::5])[0]))
        if d <= MATCH_TRACK_M and (best is None or d < best[0]):
            best = (d, r)
    return None if best is None else best[1]


def pick(roads, x, y, yaw):
    """The one road of `roads` that the start (x, y, yaw) lies on (module docstring); RuntimeError if none or several do."""
    hit = [r for r in roads if r.matches(x, y, yaw)]
    if len(hit) != 1:
        raise RuntimeError(f'car v3 road: {len(hit)} of the road files {[r.path for r in roads]} match the start ({x:.1f}, {y:.1f}, yaw {yaw:.2f}); '
                           'add this track\'s road file to the config\'s "road" list, or set "road": null for a flat road')
    return hit[0]
