"""Minimal Gymnasium environment on a `VehicleBackend` (Stage 5: skeleton only, no training).

action       [steering, throttle, brake] in [-1, 1]^3
             steering * 0.6 rad; throttle and brake mapped from [-1, 1] to pedal [0, 1]
observation  speed, v_x, v_y, yaw rate, signed lateral offset e and heading error to the
             racing line, the next N_PREVIEW racing-line points in the car frame (x, y), last
             action  -> 6 + 2 N_PREVIEW + 3 floats
reward       r = a ds - b dt (1 + du^T W du) - c e^2, du = (u_t - u_{t-1}) / dt
             (progress, time and control smoothness, distance to the line). PLACEHOLDER weights.
termination  off track (footprint leaves the track, extra -OFF_TRACK_PENALTY), lap complete
truncation   max_time_s
car          cars.CARS name ('av21' default, 'sf70h_tum'); `ers` (None = the car's default,
             True/False) goes to OCDBackend. Both are ignored when backend_factory is given.
reset        options={'setup': Setup} chooses the car setup for that episode (default: the
             constructor setup); info['setup_warnings'] lists translator clamps. The env is
             deterministic, so the seed has no effect.
The "racing line" is the track's safe line (Track.path), which the scripted driver also follows.
Action 0 means half throttle and half brake, as the [-1, 1]^3 action spec implies.
"""
import math
from dataclasses import dataclass
import gymnasium as gym
import numpy as np
from .backend import OCDBackend, StartPose, Inputs, DT
from .driver import ScriptedDriver
from .simulation import CONTROL_STEPS
from .track import Track

N_PREVIEW = 10
PREVIEW_SPACING_M = 10.
MAX_STEER_RAD = .6


@dataclass(frozen=True)
class RewardWeights:
    """PLACEHOLDER constants for r = a ds - b dt (1 + du^T W du) - c e^2."""
    a: float = 1.0                      # per metre of progress
    b: float = 1.0                      # per second
    w: tuple = (.01, .001, .001)        # diag(W) for steering, throttle, brake rates [s^2]
    c: float = .1                       # per m^2 of lateral offset
    off_track_penalty: float = 100.


class OCDRacingEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, track='Shanghai', setup=None, *, vmax=12., max_time_s=600.,
                 weights=RewardWeights(), backend_factory=None, car='av21', ers=None):
        if not math.isfinite(max_time_s) or max_time_s <= 0:
            raise ValueError('max_time_s must be finite and positive')
        coefficients = np.asarray([weights.a, weights.b, weights.c, weights.off_track_penalty,
                                   *weights.w], dtype=float)
        if len(weights.w) != 3 or not np.isfinite(coefficients).all() or (coefficients < 0).any():
            raise ValueError('reward weights must be finite, nonnegative, with three rate weights')
        self.track = Track(track, vmax)
        self.setup = setup
        self.max_time_s = max_time_s
        self.weights = weights
        self.backend = (backend_factory
                        or (lambda: OCDBackend(powertrain='engine', car=car, ers=ers)))()
        spec = getattr(self.backend, 'spec', None)
        self.footprint = None if spec is None or spec.name == 'av21' else spec.footprint
        self.action_space = gym.spaces.Box(-1., 1., (3,), np.float32)
        n = 6 + 2 * N_PREVIEW + 3
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.done = True
        self.physics_steps = 0

    # --- helpers ------------------------------------------------------------------------
    def _frame(self, s):
        """Racing-line point and unit tangent at arc length s."""
        p, ahead, behind = self.track.point(s), self.track.point(s + .5), self.track.point(s - .5)
        t = ahead - behind
        return p, t / np.linalg.norm(t)

    def _line_errors(self):
        x, y, yaw = self.state['x'], self.state['y'], self.state['yaw']
        p, t = self._frame(self.s)
        offset = float(t[0] * (y - p[1]) - t[1] * (x - p[0]))  # positive = left of the line
        heading = (yaw - math.atan2(t[1], t[0]) + math.pi) % (2 * math.pi) - math.pi
        return offset, heading

    def _observation(self):
        st = self.state
        offset, heading = self._line_errors()
        c, s = math.cos(st['yaw']), math.sin(st['yaw'])
        preview = []
        for k in range(1, N_PREVIEW + 1):
            dx, dy = self.track.point(self.s + k * PREVIEW_SPACING_M) - [st['x'], st['y']]
            preview += [c * dx + s * dy, -s * dx + c * dy]
        obs = [math.hypot(st['vx'], st['vy']), st['vx'], st['vy'], st['yaw_rate'], offset,
               heading, *preview, *self.last_action]
        return np.asarray(obs, dtype=np.float32)

    @staticmethod
    def _validate_action(action):
        a = np.asarray(action, dtype=float)
        if a.shape != (3,) or not np.isfinite(a).all():
            raise ValueError('action must contain exactly three finite values')
        return np.clip(a, -1., 1.).astype(np.float32)

    @staticmethod
    def to_inputs(action):
        a = OCDRacingEnv._validate_action(action).astype(float)
        return Inputs(float(a[0]) * MAX_STEER_RAD, (a[1] + 1) / 2, (a[2] + 1) / 2)

    # --- Gymnasium API --------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        setup = (options or {}).get('setup', self.setup)
        track = self.track
        speed = min(5., track.speed[0])
        self.state = self.backend.reset(setup, StartPose(*track.path[0, 1:], track.yaw0, speed))
        self.s, self.progress, self.steps, self.done = 0., 0., 0, False
        self.physics_steps = 0
        self.last_action = np.array([0., -1., -1.], dtype=np.float32)  # no steer, pedals released
        return self._observation(), {'setup': setup,
                                    'setup_warnings': self.backend.run_metadata().get('warnings', [])}

    @property
    def time_s(self):
        return self.physics_steps * DT

    def step(self, action):
        if self.done:
            raise RuntimeError('episode has ended; call reset()')
        action = self._validate_action(action)
        inputs = self.to_inputs(action)
        off_track = nonfinite = False
        before = self.physics_steps
        for _ in range(CONTROL_STEPS):
            self.state = self.backend.step(inputs)
            self.physics_steps += 1
            if not all(map(math.isfinite, self.state.values())):
                nonfinite = True
                break
            if not self.track.contains_car(self.state['x'], self.state['y'], self.state['yaw'],
                                           self.footprint):
                off_track = True
                break
            if self.time_s >= self.max_time_s:
                break
        self.steps += 1
        transition_dt = (self.physics_steps - before) * DT
        ds = 0.
        if not nonfinite:
            s, _ = self.track.match([self.state['x'], self.state['y']], self.s)
            ds = float((s - self.s + self.track.length / 2) % self.track.length
                       - self.track.length / 2)
            self.s, self.progress = float(s), self.progress + ds
        w = self.weights
        du = (action - self.last_action) / transition_dt
        offset = self._line_errors()[0] if not nonfinite else 0.
        reward = (w.a * ds - w.b * transition_dt * (1 + float(np.sum(np.asarray(w.w) * du ** 2)))
                  - w.c * offset ** 2)
        self.last_action = action
        lap_complete = bool(self.progress >= self.track.length)
        terminated = off_track or nonfinite or lap_complete
        if off_track or nonfinite:
            reward -= w.off_track_penalty
        truncated = not terminated and self.time_s >= self.max_time_s
        self.done = terminated or truncated
        obs = self._observation() if not nonfinite else np.zeros(self.observation_space.shape,
                                                                  np.float32)
        info = dict(progress_m=self.progress, time_s=self.time_s, off_track=off_track,
                    lap_complete=lap_complete, nonfinite=nonfinite, transition_dt_s=transition_dt)
        return obs, float(reward), terminated, truncated, info


class ScriptedPolicy:
    """The Stage 0 scripted driver as a policy for `OCDRacingEnv` (it reads the env's state
    and racing-line position, which a learned policy would not need)."""

    def __init__(self, env):
        self.env = env.unwrapped
        self.driver = ScriptedDriver(self.env.track,
                                     car=getattr(self.env.backend, 'spec', None) or 'av21')

    def reset(self):
        self.driver.reset()

    def __call__(self, observation):
        env = self.env
        inputs, *_ = self.driver.act(env.state, env.s, env.backend.drive_torque_capacity())
        return np.array([inputs.steering_rad / MAX_STEER_RAD, 2 * inputs.throttle - 1,
                         2 * inputs.brake - 1], dtype=np.float32)
