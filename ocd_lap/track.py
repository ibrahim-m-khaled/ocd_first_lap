"""Track-file glue around TUM's geometry, matching and speed-profile helpers."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import numpy as np
import trajectory_planning_helpers as tph
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

ROOT = Path(__file__).resolve().parents[1]
PLANNING = {'kappa_bound': .2, 'width_allowance_m': 4.5, 'spacing_m': 2.}

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def cache_matches(cache, metadata, inputs):
    """Reject stale settings/source data and edited or truncated cache files."""
    try:
        saved = json.loads(metadata.read_text())
        return saved['inputs'] == inputs and saved['line_sha256'] == file_hash(cache)
    except (OSError, ValueError, KeyError):
        return False

def closed_path(xy):
    if np.linalg.norm(xy[-1] - xy[0]) < 1e-6:
        xy = xy[:-1]
    xy = np.vstack((xy, xy[0]))
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return np.column_stack((s, xy))

class Track:
    def __init__(self, name, vmax=12., *, results_root=None, tum_mode=False):
        """tum_mode (from branch tum-debug; used by the RL repo's closed-loop TUM lap): path =
        TUM's raceline (Track.reference), and `off_track` checks the CoG point against the track
        edges (TUM's point mass has no body); the footprint check `contains_car` is unchanged.
        Default False: the track is exactly as before."""
        self.tum_mode = bool(tum_mode)
        db = ROOT / 'vendor/racetrack-database'
        if not np.isfinite(vmax) or not 0 < vmax <= 20:
            raise ValueError('Maximum speed must be finite and in (0, 20] m/s for this demo')
        available = {p.stem for p in (db / 'tracks').glob('*.csv')}
        if name not in available:
            raise ValueError(f'Unknown track {name!r}; choose from {sorted(available)}')
        self.name = name
        self.vmax = vmax
        center = np.loadtxt(db / 'tracks' / f'{name}.csv', delimiter=',')
        race = np.loadtxt(db / 'racelines' / f'{name}.csv', delimiter=',')
        # TUM racelines: x,y; tracks: x,y,width_right,width_left.
        self.reference = closed_path(race[:, :2])
        self.path = self.reference
        self.length = self.path[-1, 0]
        self.center = closed_path(center[:, :2])
        psi, _ = tph.calc_head_curv_num.calc_head_curv_num(
            center[:, :2], np.diff(self.center[:, 0]), True)
        # TUM psi=0 points north, so (cos psi,sin psi) is the right normal.
        right_normal = np.column_stack((np.cos(psi), np.sin(psi)))
        self.right = center[:, :2] + right_normal * center[:, 2:3]
        self.left = center[:, :2] - right_normal * center[:, 3:4]
        outer, inner = sorted((self.right, self.left), key=lambda p: Polygon(p).area, reverse=True)
        self.polygon = Polygon(outer, [inner])
        if not self.polygon.is_valid:
            raise ValueError(f'{name}: invalid track boundary polygon')
        self.safe = prep(self.polygon)
        # Reuse TUM's optimizer to reserve room for the whole car: the supplied
        # point racing line can approach an edge to within only 0.54 m.
        results_root = Path(results_root) if results_root is not None else ROOT / 'results'
        cache = self.cache = results_root / name / 'safe_line.csv'
        metadata = cache.with_suffix('.meta.json')
        inputs = {
            'schema': 1, 'track_sha256': file_hash(db / 'tracks' / f'{name}.csv'),
            'raceline_sha256': file_hash(db / 'racelines' / f'{name}.csv'),
            'helpers_version': importlib.metadata.version('trajectory-planning-helpers'),
            'planning': PLANNING,
        }
        if cache_matches(cache, metadata, inputs):
            safe_line = np.loadtxt(cache, delimiter=',')
        else:
            _, _, A, normals = tph.calc_splines.calc_splines(self.center[:, 1:])
            alpha, _ = tph.opt_min_curv.opt_min_curv(
                center, normals, A, kappa_bound=PLANNING['kappa_bound'],
                w_veh=PLANNING['width_allowance_m'])
            safe_line = tph.create_raceline.create_raceline(
                center[:, :2], normals, alpha, stepsize_interp=PLANNING['spacing_m'])[0]
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(cache, safe_line, delimiter=',', header='x_m,y_m')
            metadata.write_text(json.dumps({'inputs': inputs, 'line_sha256': file_hash(cache)}, indent=2))
        if safe_line.ndim != 2 or safe_line.shape[1] != 2 or len(safe_line) < 3 or not np.isfinite(safe_line).all():
            raise ValueError('Invalid safe-line geometry')
        self.path = self.reference if self.tum_mode else closed_path(safe_line)
        self.length = self.path[-1, 0]
        psi, curvature = tph.calc_head_curv_num.calc_head_curv_num(
            self.path[:-1, 1:], np.diff(self.path[:, 0]), True)
        self.yaw0 = float(psi[0] + np.pi / 2)
        self.curvature = curvature
        self.speed = tph.calc_vel_profile.calc_vel_profile(
            ax_max_machines=np.array([[0., .8], [50., .8]]),
            kappa=curvature, el_lengths=np.diff(self.path[:, 0]), closed=True,
            drag_coeff=0., m_veh=800., ggv=np.array([[0., 1., 2.], [50., 1., 2.]]),
            v_max=vmax)

    def match(self, xy, expected=None):
        return tph.path_matching_global.path_matching_global(
            self.path, np.asarray(xy), s_expected=expected,
            s_range=15., no_interp_values=101)

    def point(self, s):
        return np.array([np.interp(s % self.length, self.path[:, 0], self.path[:, i])
                         for i in (1, 2)])

    def target_speed(self, s):
        return float(np.interp(s % self.length, self.path[:, 0], np.r_[self.speed, self.speed[0]]))

    def contains_car(self, x, y, yaw, footprint=None):
        # Conservative 4.2 x 2.0 m footprint enclosing the axle/wheel centers of the shipped
        # car (or `footprint`, a CarSpec.footprint). OCD has no collision mesh. Front/rear
        # overhang here is 0.5 m.
        corners = np.array(footprint or [[2.224, 1.], [2.224, -1.], [-1.976, -1.], [-1.976, 1.]])
        c, s = np.cos(yaw), np.sin(yaw)
        return self.safe.covers(Polygon(corners @ np.array([[c, s], [-s, c]]) + [x, y]))

    def contains_cog(self, x, y):
        """CoG point inside the track (edges inclusive)."""
        return self.safe.covers(Point(x, y))

    def off_track(self, x, y, yaw, footprint=None):
        """tum_mode: CoG point outside the track; otherwise the footprint check."""
        if self.tum_mode:
            return not self.contains_cog(x, y)
        return not self.contains_car(x, y, yaw, footprint)
