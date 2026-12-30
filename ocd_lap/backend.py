"""Vehicle backends. The driver and everything above it only use `VehicleBackend`."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import math
from pathlib import Path
import operator
from ocd_native import Car
from . import cars
from .powertrain import Powertrain
from .translator import translate, P

CONFIG = (Path(__file__).resolve().parent.parent / 'vendor/Open-Car-Dynamics/python3/'
          'ocd_vehicle_models_py/config/OCD_Vehicle_RWD_LSD__PT1__DOUBLE_TRACK__MF52__RIDE_HEIGHT.json')
DT = .002
WHEELS = ('FL', 'FR', 'RL', 'RR')
_LONG = dict(FL='front_left', FR='front_right', RL='rear_left', RR='rear_right')


@dataclass(frozen=True)
class StartPose:
    x: float = 0.
    y: float = 0.
    yaw: float = 0.
    speed: float = 5.


@dataclass(frozen=True)
class Inputs:
    """Driver commands, as pedals: steering [rad], throttle and brake in [0, 1]."""
    steering_rad: float
    throttle: float
    brake: float


class VehicleBackend(ABC):
    @abstractmethod
    def reset(self, setup, start_pose):
        """Apply a `Setup` (None = the backend's unmodified car) and return the first state."""

    @abstractmethod
    def step(self, inputs, steps=1):
        """Hold `inputs` for `steps` physics steps; return the state dict
        (x, y, yaw, vx, vy, yaw_rate, steer_actual, slip_rl, slip_rr)."""

    @abstractmethod
    def drive_torque_capacity(self):
        """Rear-axle drive torque [N m] that full throttle gives right now (for feed-forward)."""

    @abstractmethod
    def control_limits(self):
        """Return pedal calibration as drive_torque_Nm and total brake_torque_Nm.

        The drive value is the controller's nominal torque limit; instantaneous engine
        capacity is returned separately by drive_torque_capacity().
        """

    def run_metadata(self):
        """Optional serializable backend configuration and setup warnings for result logs."""
        return {'parameters': {}, 'warnings': []}

    def set_road(self, road_m, force_N=(0., 0., 0.), torque_Nm=(0., 0., 0.)):
        """Optional post-rig input: road height under each wheel [FL, FR, RL, RR] (z up) and a
        force and torque on the body, held until changed. Backends without it raise."""
        raise NotImplementedError(f'{type(self).__name__} has no road input')

    @abstractmethod
    def get_telemetry(self):
        """Current chassis measurements: wheel loads, suspension travel, ride heights, roll,
        pitch and slip angles (dict of floats, SI units)."""


# OCD debug-log signals behind get_telemetry(), and the names they are reported under.
_SIGNALS = {
    **{f'Fz_{w}_N': f'vehicle_dynamics/imr/vertical_tire_force_N/{_LONG[w]}' for w in WHEELS},
    **{f'alpha_{w}_rad': f'vehicle_dynamics/x_vec/alpha_tire_{w}' for w in WHEELS},
    **{f'kappa_{w}': f'vehicle_dynamics/x_vec/kappa_tire_{w}' for w in WHEELS},
    **{f'spring_ext_{w}_m': f'vehicle_dynamics/imr/suspension_spring_compression_m/{_LONG[w]}'
       for w in WHEELS},
    'roll_rad': 'vehicle_dynamics/x_vec/phi_rad',
    'pitch_rad': 'vehicle_dynamics/x_vec/theta_rad',
    'heave_m': 'vehicle_dynamics/x_vec/z_m',
    'ride_height_front_m': 'vehicle_dynamics/imr/aerodynamics/ride_height_front_m',
    'ride_height_rear_m': 'vehicle_dynamics/imr/aerodynamics/ride_height_rear_m',
    'aero_Fz_N': 'vehicle_dynamics/imr/aero_force_N/z',
    'aero_Fx_N': 'vehicle_dynamics/imr/aero_force_N/x',
    'omega_rear_axle_radps': 'drivetrain/x_vec/omega_rear_axle_radps',
}


class OCDBackend(VehicleBackend):
    """Open Car Dynamics through the `ocd_native` binding.

    powertrain='direct' (Stage 0/1 driving): throttle scales a rear-axle torque up to
    `max_drive_torque_Nm`. powertrain='engine' (Stage 2): throttle scales the full-load torque
    of the F1_Shanghai engine through an automatic gearbox and the setup's final drive, and the
    engine inertia is passed to OCD. Brake scales a total brake torque up to
    `max_brake_torque_Nm`, split by the setup's front brake bias.

    car: a name in `cars.CARS` ('av21' = the shipped car, default; 'sf70h_tum', 'sf70h_f1', ...)
    or a CarSpec. Its OCD parameters go under the setup translation; `overrides` still go on top
    of it. The steering limits are the car's (`CarSpec.steer_max_rad`, 0.6 rad except sf70h_f1's
    0.30 rad), and `max_brake_torque_Nm=None` takes the car's `brake_torque_Nm` (360 N m when it
    has none, the earlier default).
    ers: the car's electric motor (powertrain='engine' only). None = the car's default (on for
    the sf70h cars); False switches it off.
    brake_scale: per-wheel factor (FL, FR, RL, RR) on the brake torques, all 1 (no effect) unless
    a test driver sets it, e.g. for an ABS (the RL repo's closed-loop TUM lap).
    """

    def __init__(self, *, powertrain='direct', max_drive_torque_Nm=270.,
                 max_brake_torque_Nm=None, overrides=None, car='av21', ers=None):
        if powertrain not in ('direct', 'engine'):
            raise ValueError(f'unknown powertrain {powertrain!r}')
        self.spec = cars.get(car)
        if ers and self.spec.ers is None:
            raise ValueError(f'car {self.spec.name!r} has no ERS')
        self.ers = self.spec.ers if (ers is None or ers) else None
        self.powertrain_mode = powertrain
        self.powertrain = None
        self.base_params = json.loads(CONFIG.read_text())
        self.base_params.update({'integration_step_size_s': DT,
                                 **self.spec.ocd,
                                 'steering_actuator.angle_max_rad': self.spec.steer_max_rad,
                                 'steering_actuator.angle_rate_max_radps':
                                     self.spec.steer_rate_max_radps,
                                 **(overrides or {})})
        self.overrides = dict(overrides or {})  # also re-applied after the setup translation
        self.max_drive_torque_Nm = max_drive_torque_Nm
        if max_brake_torque_Nm is None:
            max_brake_torque_Nm = self.spec.brake_torque_Nm or 360.
        self.max_brake_torque_Nm = max_brake_torque_Nm
        self.brake_scale = [1., 1., 1., 1.]
        self.car = None
        self.params = None
        self.warnings = []
        self.brake_bias_front = .5
        self._names = list(_SIGNALS.values()) + [
            f'vehicle_dynamics/imr/suspension_spring_initial_compression_m/{_LONG[w]}'
            for w in WHEELS]

    def reset(self, setup, start_pose):
        params = dict(self.base_params)
        self.warnings = []
        self.brake_bias_front = .5
        if setup is not None:
            ocd, self.warnings = translate(setup, params)
            params.update(ocd)
            params.update(self.overrides)
            self.brake_bias_front = setup.brake_bias_front
        params.update({'initial_state.vehicle_dynamics.x_m': float(start_pose.x),
                       'initial_state.vehicle_dynamics.y_m': float(start_pose.y),
                       'initial_state.vehicle_dynamics.psi_rad': float(start_pose.yaw),
                       'initial_state.vehicle_dynamics.v_x_mps': float(start_pose.speed)})
        radius = {'FL': params[P + 'tire.rolling_radius_m.front'],
                  'FR': params[P + 'tire.rolling_radius_m.front'],
                  'rear_axle': params[P + 'tire.rolling_radius_m.rear']}
        for wheel in ('FL', 'FR', 'rear_axle'):
            params[f'initial_state.drivetrain.omega_{wheel}_radps'] = float(start_pose.speed
                                                                            / radius[wheel])
        self.car = Car()
        self.car.set_parameters(params)
        self.car.reset()
        self.params = params
        self._omega = float(start_pose.speed / radius['rear_axle'])
        self._vx = float(start_pose.speed)
        self._unsynced_s = 0.
        if self.powertrain_mode == 'engine':
            self.powertrain = Powertrain(
                final_drive=setup.final_drive_ratio if setup is not None else 1.,
                vehicle_mass_kg=params[P + 'mass_vehicle_kg'],
                wheel_radius_m=params[P + 'tire.rolling_radius_m.rear'],
                wheel_inertia_kgm2=2 * (params['drivetrain.I_wheel_front_kgm2']
                                        + params['drivetrain.I_wheel_rear_kgm2']),
                ers=self.ers)
            self.powertrain.update_gear(self._omega)
        # OCD fills its outputs only on the first step, so report the start pose itself.
        return dict(x=float(start_pose.x), y=float(start_pose.y), yaw=float(start_pose.yaw),
                    vx=float(start_pose.speed), vy=0., yaw_rate=0., steer_actual=0.,
                    slip_rl=0., slip_rr=0.)

    def set_road(self, road_m, force_N=(0., 0., 0.), torque_Nm=(0., 0., 0.)):
        # OCD's ExternalInfluences; the double-track model reads the road height via patch 0002
        self.car.set_external([float(x) for x in road_m], [float(x) for x in force_N],
                              [float(x) for x in torque_Nm])

    def wheel_brake_torques(self, brake):
        """Total brake torque split front/rear by the bias, then equally left/right."""
        total = self.max_brake_torque_Nm * brake
        front, rear = self.brake_bias_front * total / 2, (1 - self.brake_bias_front) * total / 2
        return [t * k for t, k in zip((front, front, rear, rear), self.brake_scale)]

    def control_limits(self):
        return {'drive_torque_Nm': self.max_drive_torque_Nm,
                'brake_torque_Nm': self.max_brake_torque_Nm}

    def run_metadata(self):
        return {'parameters': dict(self.params or {}), 'warnings': list(self.warnings)}

    def step(self, inputs, steps=1):
        if isinstance(steps, bool):
            raise ValueError('steps must be an integer in [1, 10000]')
        try:
            steps = operator.index(steps)
        except TypeError as error:
            raise ValueError('steps must be an integer in [1, 10000]') from error
        if not 1 <= steps <= 10000:
            raise ValueError('steps must be an integer in [1, 10000]')
        if not (0. <= inputs.throttle <= 1. and 0. <= inputs.brake <= 1.):
            raise ValueError(f'pedals must be in [0, 1]: {inputs}')
        if self.powertrain is not None and steps > 1:
            # Holding pedals does not hold engine rpm, gear or torque constant. Preserve the
            # exact same 500 Hz powertrain updates as repeated single-step calls.
            for _ in range(steps):
                state = self.step(inputs)
            return state
        torque = self.drive_torque_capacity() * inputs.throttle  # syncs the gearbox first
        inertia = 0. if self.powertrain is None else self.powertrain.engine_inertia_at_wheels_kgm2
        state = self.car.step_wheels(inputs.steering_rad, torque,
                                     self.wheel_brake_torques(inputs.brake), inertia, steps)
        self._unsynced_s += steps * DT
        if self.powertrain is not None and self.ers is not None:
            self.powertrain.draw_ers(inputs.throttle, steps * DT)
            self._vx = state['vx']
        return state

    @property
    def ers_energy_J(self):
        """ERS energy left this lap (None without ERS or with powertrain='direct')."""
        return None if self.powertrain is None or self.ers is None else self.powertrain.ers_energy_J

    def refill_ers(self):
        """Restore the per-lap ERS budget (call at each lap start in multi-lap runs)."""
        if self.powertrain is not None:
            self.powertrain.refill_ers()

    def _sync_powertrain(self):
        """Read the axle speed and let the gearbox act on the time stepped since the last sync,
        so a capacity query and the step that follows it use the same gear. Runs every 2 ms
        step, so it uses the direct getter (same value as the logged signal, without
        rebuilding OCD's whole signal map)."""
        self._omega = self.car.rear_axle_omega()
        self.powertrain.update_gear(self._omega, self._unsynced_s)
        self._unsynced_s = 0.

    def drive_torque_capacity(self):
        if self.powertrain is None:
            return self.max_drive_torque_Nm
        self._sync_powertrain()
        if self.ers is None:
            return self.powertrain.axle_torque_capacity_Nm(self._omega)
        return self.powertrain.axle_torque_capacity_Nm(self._omega, self._vx)

    @property
    def gear(self):
        return None if self.powertrain is None else self.powertrain.gear + 1

    def get_telemetry(self):
        values = self.car.signals(self._names)
        t = dict(zip(_SIGNALS, values))
        # OCD's "spring compression" grows on extension and starts at minus the standstill
        # compression; report bump travel from the static position instead (positive = bump).
        for w, s0 in zip(WHEELS, values[len(_SIGNALS):]):
            t[f'bump_{w}_m'] = -(t.pop(f'spring_ext_{w}_m') + s0)
        return t
