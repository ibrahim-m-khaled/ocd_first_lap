"""Scripted driver: pure pursuit, PI speed control and gentle traction control.

The control law is unchanged from the Stage 0 lap. It outputs pedals through `Inputs`, so it
works with any `VehicleBackend`.
"""
import math
import numpy as np
from .backend import Inputs
from . import cars

CONTROL_DT = .02
REAR_AXLE_M = cars.CARS['av21'].rear_axle_m   # CoG to rear axle of the shipped OCD car
WHEELBASE_M = cars.CARS['av21'].wheelbase_m


class ScriptedDriver:
    def __init__(self, track, *, max_drive_torque_Nm=270., max_brake_torque_Nm=360., car='av21'):
        """`car` (name or CarSpec) sets the pure-pursuit geometry and the torque feed-forward
        (mass x wheel radius); the defaults are the shipped car's."""
        self.track = track
        self.spec = cars.get(car)
        self.max_drive_torque_Nm = max_drive_torque_Nm
        self.max_brake_torque_Nm = max_brake_torque_Nm
        self.integral = 0.

    def reset(self):
        self.integral = 0.

    def act(self, state, s, drive_capacity_Nm=None):
        """Return (Inputs, target speed, drive torque [Nm], brake torque per wheel [Nm]).

        `drive_capacity_Nm` is the backend's current full-throttle axle torque; the requested
        torque is divided by it to get the throttle (defaults to `max_drive_torque_Nm`)."""
        track = self.track
        target = track.target_speed(s + 2.)  # small preview in addition to TUM's braking profile
        # Pure pursuit geometry adapted from PythonRobotics (MIT): use rear axle.
        spec = self.spec
        rear = np.array([state['x'], state['y']]) - spec.rear_axle_m * np.array(
            [math.cos(state['yaw']), math.sin(state['yaw'])])
        lookahead = 3. + .35 * max(state['vx'], 0.)
        goal = track.point(s - spec.rear_axle_m + lookahead)
        delta = goal - rear
        alpha = math.atan2(delta[1], delta[0]) - state['yaw']
        steer = float(np.clip(math.atan2(2. * spec.wheelbase_m * math.sin(alpha),
                                         np.linalg.norm(delta)), -.6, .6))
        error = target - state['vx']
        self.integral = float(np.clip(self.integral + error * CONTROL_DT, -1., 2.))
        accel = float(np.clip(.8 * error + .15 * self.integral, -1.5, 1.))
        m_r = spec.driver_mass_kg * spec.driver_radius_m
        torque = max(0., m_r * accel + 30.)
        brake = max(0., -m_r * accel / 4.) if accel < -.1 else 0.
        if brake > 0.:
            torque = 0.
        # Gentle traction control, using the backend's rear tire slip feedback.
        slip = max(abs(state['slip_rl']), abs(state['slip_rr']))
        if slip > .08:
            torque *= max(0., 1. - (slip - .08) / .12)
        capacity = drive_capacity_Nm or self.max_drive_torque_Nm
        inputs = Inputs(steer, min(1., torque / capacity),
                        min(1., 4. * brake / self.max_brake_torque_Nm))
        return inputs, target, torque, brake
