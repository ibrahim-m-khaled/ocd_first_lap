"""The car setup as data: physical knobs with bounds, defaults and a [-1, 1] mapping.

Left and right are always equal. The defaults reproduce the shipped OCD car where OCD has an
equivalent parameter (see `translator.py`), so `Setup()` drives like the Stage 0 baseline.
"""
from dataclasses import dataclass, fields, replace, asdict
import numpy as np


@dataclass(frozen=True)
class Knob:
    name: str
    low: float
    high: float
    default: float
    unit: str
    group: str
    note: str = ''


# Defaults marked "OCD" are the shipped OCD car converted to knob units (rounded).
KNOBS = (
    Knob('ride_freq_front_hz', 2.5, 8.0, 4.2347, 'Hz', 'springs', 'OCD 120 kN/m wheel rate'),
    Knob('ride_freq_rear_hz', 2.5, 8.0, 3.3720, 'Hz', 'springs', 'OCD 90 kN/m wheel rate'),
    Knob('damping_ratio_front', 0.1, 1.0, 0.14412, '-', 'dampers', 'slow bump; OCD 1300 N s/m'),
    Knob('damping_ratio_rear', 0.1, 1.0, 0.10593, '-', 'dampers', 'slow bump; OCD 900 N s/m'),
    Knob('rebound_bump_ratio', 1.0, 3.0, 1.0, '-', 'dampers', 'four-way damper (OCD patch)'),
    Knob('fast_slow_ratio', 0.2, 1.0, 1.0, '-', 'dampers', 'four-way damper (OCD patch)'),
    Knob('heave_freq_front_hz', 0.0, 8.0, 0.0, 'Hz', 'heave', 'Stage 3; 0 = no heave spring'),
    Knob('heave_freq_rear_hz', 0.0, 8.0, 0.0, 'Hz', 'heave', 'Stage 3; 0 = no heave spring'),
    Knob('heave_damping_ratio', 0.0, 1.0, 0.0, '-', 'heave', 'Stage 3; 0 = no heave damper'),
    Knob('roll_stiffness_Nm_per_rad', 1.5e5, 1.5e6, 275835., 'N m/rad', 'arb', 'springs + bars'),
    Knob('roll_stiffness_front_share', 0.35, 0.8, 0.61254, '-', 'arb', 'chi'),
    Knob('ride_height_front_m', 0.02, 0.08, 0.035, 'm', 'ride height', 'aero map reference'),
    Knob('rake_m', 0.0, 0.10, 0.05, 'm', 'ride height', 'rear minus front'),
    Knob('aero_level', 0.0, 1.0, 0.5, '-', 'aero', 'PLACEHOLDER wing map'),
    Knob('aero_front_share', 0.35, 0.60, 0.45, '-', 'aero', 'PLACEHOLDER wing map'),
    Knob('brake_bias_front', 0.45, 0.70, 0.5, '-', 'brakes', 'OCD baseline brakes all wheels equally'),
    Knob('final_drive_ratio', 0.8, 1.2, 1.0, '-', 'powertrain', 'x TUM overall ratios; <1 = longer'),
    Knob('camber_front_deg', -4.0, 0.0, 0.0, 'deg', 'alignment', 'negative = top inward'),
    Knob('camber_rear_deg', -3.0, 0.0, 0.0, 'deg', 'alignment', 'negative = top inward'),
    Knob('toe_front_deg', -0.5, 0.5, 0.0, 'deg', 'alignment', 'positive = toe-out'),
    Knob('toe_rear_deg', -0.5, 0.5, 0.0, 'deg', 'alignment', 'positive = toe-out'),
    Knob('lsd_preload_Nm', 0.0, 300.0, 0.0, 'N m', 'differential', 'OCD LSD_preload'),
    Knob('lsd_lock_drive', 0.0, 1.0, 0.0, '-', 'differential', 'OCD LSD_lock_drive'),
    Knob('lsd_lock_coast', 0.0, 1.0, 0.0, '-', 'differential', 'OCD LSD_lock_coast'),
    Knob('packer_gap_front_m', 0.005, 0.10, 0.10, 'm', 'packers', 'Stage 3'),
    Knob('packer_gap_rear_m', 0.005, 0.10, 0.10, 'm', 'packers', 'Stage 3'),
)
KNOB = {k.name: k for k in KNOBS}


@dataclass(frozen=True)
class FixedConditions:
    """Run conditions that are not setup knobs."""
    fuel_kg: float = 0.0          # OCD car mass already includes everything
    tyre_compound: str = 'OCD MF5.2 default'
    engine_mode: str = 'TUM F1_Shanghai full load'


@dataclass(frozen=True)
class Setup:
    ride_freq_front_hz: float = KNOB['ride_freq_front_hz'].default
    ride_freq_rear_hz: float = KNOB['ride_freq_rear_hz'].default
    damping_ratio_front: float = KNOB['damping_ratio_front'].default
    damping_ratio_rear: float = KNOB['damping_ratio_rear'].default
    rebound_bump_ratio: float = KNOB['rebound_bump_ratio'].default
    fast_slow_ratio: float = KNOB['fast_slow_ratio'].default
    heave_freq_front_hz: float = KNOB['heave_freq_front_hz'].default
    heave_freq_rear_hz: float = KNOB['heave_freq_rear_hz'].default
    heave_damping_ratio: float = KNOB['heave_damping_ratio'].default
    roll_stiffness_Nm_per_rad: float = KNOB['roll_stiffness_Nm_per_rad'].default
    roll_stiffness_front_share: float = KNOB['roll_stiffness_front_share'].default
    ride_height_front_m: float = KNOB['ride_height_front_m'].default
    rake_m: float = KNOB['rake_m'].default
    aero_level: float = KNOB['aero_level'].default
    aero_front_share: float = KNOB['aero_front_share'].default
    brake_bias_front: float = KNOB['brake_bias_front'].default
    final_drive_ratio: float = KNOB['final_drive_ratio'].default
    camber_front_deg: float = KNOB['camber_front_deg'].default
    camber_rear_deg: float = KNOB['camber_rear_deg'].default
    toe_front_deg: float = KNOB['toe_front_deg'].default
    toe_rear_deg: float = KNOB['toe_rear_deg'].default
    lsd_preload_Nm: float = KNOB['lsd_preload_Nm'].default
    lsd_lock_drive: float = KNOB['lsd_lock_drive'].default
    lsd_lock_coast: float = KNOB['lsd_lock_coast'].default
    packer_gap_front_m: float = KNOB['packer_gap_front_m'].default
    packer_gap_rear_m: float = KNOB['packer_gap_rear_m'].default

    def __post_init__(self):
        for k in KNOBS:
            value = getattr(self, k.name)
            if not np.isfinite(value) or not k.low <= value <= k.high:
                raise ValueError(f'{k.name}={value} outside [{k.low}, {k.high}]')

    def to_normalized(self):
        """Knob values mapped linearly to [-1, 1], in `KNOBS` order."""
        return np.array([2 * (getattr(self, k.name) - k.low) / (k.high - k.low) - 1 for k in KNOBS])

    @classmethod
    def from_normalized(cls, a):
        """Inverse of `to_normalized`; values outside [-1, 1] are clipped."""
        a = np.clip(np.asarray(a, dtype=float), -1., 1.)
        if a.shape != (len(KNOBS),):
            raise ValueError(f'expected {len(KNOBS)} values, got shape {a.shape}')
        return cls(**{k.name: k.low + (x + 1) * (k.high - k.low) / 2 for k, x in zip(KNOBS, a)})

    def replace(self, **changes):
        return replace(self, **changes)

    def to_dict(self):
        return asdict(self)


assert [f.name for f in fields(Setup)] == [k.name for k in KNOBS]
