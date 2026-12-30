"""The SF70H powertrain of Assetto Corsa, one physics step at a time, for OCD (car v3).

Sources: the car's data files (external/RL-SetupOptimization-Agent/data/F1MODELL: engine.ini, power.lut, throttle.lut, ctrl_turbo0.ini,
drivetrain.ini, ers.ini, ctrl_ers_N.ini and their LUTs) and the game's step logic as ported in rustyAC (github.com/thesupersupersigma/rustyAC,
commit e29dd8a, crates/rustyac-physics/src/car: engine.rs Engine::step / Turbo::step, drivetrain.rs step2WD / gearUp / gearDown /
reallignSpeeds / reset, shift_assists.rs Autoclutch / AutoBlip / GearChanger, ers.rs Ers::step, dynamic_controller.rs, chassis.rs Car::step
and Car::forcePosition). Every number comes from a file or from that code; nothing here is fitted to game traces.

AC's order inside one physics step (Car::step), kept: autoclutch -> ERS (battery, deployment) -> auto-blip -> gear changer (paddles) ->
drivetrain (pending shift, speed realignment, up-shift cut, engine with turbo and ERS torque, clutch).
Left to OCD: wheels, tyres, brakes and the differential itself; its lock values (AC's ctrl_single_lock.ini controller) come from here
(`Drivetrain.diff_power / diff_coast / diff_preload`, AC's units; see dcsrl.car_v3.backend for the conversion to OCD's LSD).

Coupling to OCD (one 2 ms step): `Drivetrain.step` returns the torque on the rear axle and the inertia that turns with the wheels beyond OCD's
two rear-wheel inertias (AC getInertiaFromWheels): clutch held, engine torque x ratio and ratio^2 (engine + gearbox input) + drive; clutch
slipping, the clutch torque x ratio and ratio^2 x gearbox input + drive, the engine running on its own; neutral, nothing but the drive inertia.
After OCD's step `Drivetrain.after_wheels` puts the gearbox input (and a held engine) on the new wheel speed.
A gear going in moves the wheels at once in AC (reallignSpeeds: engine side and wheels to an inertia-weighted common speed). OCD has no state
setter (ocd_first_lap is not edited), so the jump is returned as axle angular momentum (`kick_Nms`) for the caller to deliver as axle torque
over the next steps (see dcsrl.car_v3.backend: KICK_AXLE_TORQUE_CAP).

Time step: AC steps at 3 ms, OCD at 2 ms. Constants AC applies per step with a literal 0.003 (turbo lag, controller filters) or counts in steps
(rev-limiter cut) are converted to act over the same time: k(dt) = 1 - (1 - k_3ms) ** (dt / 0.003).

Gear numbering is AC's: 0 = reverse, 1 = neutral, 2 = first ... (the same as the AC Gym packet's actualGear).
Units: rad/s, N m, kg m^2, s; rpm where named; the auto-blip profile is in ms, as in the game.
"""
import math
from pathlib import Path
import re

import numpy as np

AC_DT = 0.003
RPM_PER_RADPS = 60.0 / (2.0 * math.pi)


def per_time(k3, dt):
    """A per-AC-step blend factor k3 (0..1) as the factor that acts over the same time in a step of dt."""
    k3 = min(max(float(k3), 0.0), 1.0)
    if k3 >= 1.0:
        return 1.0
    return 1.0 - (1.0 - k3) ** (dt / AC_DT)


def sat(x):
    """AC's saturate: above 1 gives 1, anything not at least 0 (a NaN too) gives 0."""
    return 1.0 if x > 1.0 else (x if x >= 0.0 else 0.0)


# --- data files ---------------------------------------------------------------------------------------------------------------------
def read_ini(path):
    """{section: {key: raw value}} of an AC ini file (';' starts a comment)."""
    out, sec = {}, None
    for raw in Path(path).read_text(errors='replace').replace('\r', '').split('\n'):
        line = raw.split(';', 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r'\[(.+)\]', line)
        if m:
            sec = m.group(1).strip()
            out.setdefault(sec, {})
            continue
        if '=' in line and sec is not None:
            k, v = line.split('=', 1)
            out[sec][k.strip()] = v.strip()
    return out


class Curve:
    """AC's Curve::getValue: linear between the points, the end values outside (np.interp does the same)."""

    def __init__(self, pairs):
        pairs = [(float(a), float(b)) for a, b in pairs]
        self.x = np.array([p[0] for p in pairs], float)
        self.y = np.array([p[1] for p in pairs], float)

    def __call__(self, r):
        if not len(self.x):
            return 0.0
        return float(np.interp(r, self.x, self.y))

    def __len__(self):
        return len(self.x)

    @classmethod
    def from_file(cls, path):
        pairs = []
        for raw in Path(path).read_text(errors='replace').replace('\r', '').split('\n'):
            line = raw.split(';', 1)[0].strip()
            if '|' in line:
                a, b = line.split('|', 1)
                pairs.append((a, b))
        return cls(pairs)

    @classmethod
    def from_inline(cls, text):
        """'(|0=0.0|4000=0.0|...|)' or '(0=0.205|1=0.20|...)'."""
        body = text.strip().strip('()')
        return cls([kv.split('=', 1) for kv in body.split('|') if '=' in kv])

    @classmethod
    def from_value(cls, value, folder):
        value = value.strip()
        return cls.from_inline(value) if value.startswith('(') else cls.from_file(Path(folder) / value)


# --- AC's DynamicController ---------------------------------------------------------------------------------------------------------
class Controller:
    """ctrl_*.ini: stages of 'signal -> LUT -> filter -> add or multiply -> clamp'. The stage values are state: they start at 0 when the
    car is created (the game is launched) and no car reset clears them (as in AC)."""
    INPUTS = ('GAS', 'BRAKE', 'SPEED_KMH', 'GEAR', 'RPMS')

    def __init__(self, path):
        ini = read_ini(path)
        self.path = str(path)
        self.stages = []
        i = 0
        while f'CONTROLLER_{i}' in ini:
            s = ini[f'CONTROLLER_{i}']
            inp = s.get('INPUT', '')
            if inp not in self.INPUTS and inp != 'CONST':
                raise ValueError(f'{path}: input {inp!r} is not wired in car v3')
            st = {'input': inp, 'comb': s.get('COMBINATOR', ''),
                  'const': float(s['CONST_VALUE']) if inp == 'CONST' else None,
                  'lut': None if inp == 'CONST' else Curve.from_value(s['LUT'], Path(path).parent),
                  # lagToLerpDeltaK(FILTER, 0.004, 0.003) x the literal 0.003 of eval: the blend per AC step
                  'k3': (0.004 / AC_DT) * (1.0 - float(s['FILTER'])),
                  'up': float(s.get('UP_LIMIT', 0)), 'down': float(s.get('DOWN_LIMIT', 0)), 'value': 0.0}
            self.stages.append(st)
            i += 1

    def eval(self, sig, dt):
        out = 0.0
        for st in self.stages:
            v = st['const'] if st['input'] == 'CONST' else st['lut'](sig[st['input']])
            prev = st['value']
            if abs(v - prev) >= 0.001:                      # smoothed only when the step is not below 0.001
                v = (v - prev) * per_time(st['k3'], dt) + prev
            st['value'] = v
            if st['comb'] == 'ADD':
                out += v
            elif st['comb'] == 'MULT':
                out *= v
            else:
                out = 0.0
            up, down = st['up'], st['down']
            if down != 0.0 or up != 0.0:                    # no clamp when both limits are exactly 0
                if out > up:
                    out = up
                elif not (out >= down):
                    out = down
        return out

    def state(self):
        return [st['value'] for st in self.stages]

    def set_state(self, values):
        for st, v in zip(self.stages, values):
            st['value'] = float(v)


# --- engine and turbo ----------------------------------------------------------------------------------------------------------------
class Engine:
    """AC's Engine::step for this car (no TC, no pit limiter, no damage, full fuel pressure, no overlap wave, stall off)."""

    def __init__(self, folder, ambient_c):
        f = Path(folder)
        ini = read_ini(f / 'engine.ini')
        self.curve = Curve.from_file(f / ini['HEADER']['POWER_CURVE'])
        ed = ini['ENGINE_DATA']
        self.minimum = int(float(ed['MINIMUM'])) or 1000
        self.inertia = float(ed['INERTIA'])
        self.limiter = int(float(ed['LIMITER']))
        hz = int(float(ed['LIMITER_HZ']))
        self.limiter_cut_s = ((1000 // hz) // 3 if hz else 50) * AC_DT          # limiterCycles AC steps
        self.coast1, self.coast2 = 0.0, 1.0e-6                                  # acEngineData defaults
        if ini['HEADER'].get('COAST_CURVE') == 'FROM_COAST_REF':
            c = ini['COAST_REF']
            rpm, tq, nl = float(c['RPM']), float(c['TORQUE']), float(c['NON_LINEARITY'])
            lin, quad = (1.0 - nl) * rpm - self.minimum, nl * rpm
            self.coast1 = -(tq / lin) if lin != 0.0 else 0.0
            self.coast2 = tq / (quad * quad) if quad != 0.0 else 0.0
        self.gas_coast_offset, self.coast_entry_rpm = 0.0, 0.0
        if 'COAST_SETTINGS' in ini:
            cs = ini['COAST_SETTINGS']
            lut = Curve.from_inline(cs['LUT'])
            idx = int(float(cs['DEFAULT']))
            if 0 <= idx <= len(lut):
                self.gas_coast_offset = lut(idx)
            self.coast_entry_rpm = float(int(float(cs['ACTIVATION_RPM'])) + self.minimum)
        self.turbos = []
        i = 0
        while f'TURBO_{i}' in ini:
            t = ini[f'TURBO_{i}']
            self.turbos.append({'lag_up': (1.0 - float(t['LAG_UP'])) * (0.004 / AC_DT) / AC_DT,
                                'lag_dn': (1.0 - float(t['LAG_DN'])) * (0.004 / AC_DT) / AC_DT,
                                'max_boost': float(t['MAX_BOOST']), 'rpm_ref': float(t['REFERENCE_RPM']), 'gamma': float(t['GAMMA']),
                                'wastegate': float(t['WASTEGATE']), 'rotation': 0.0})
            i += 1
        self.throttle = Curve.from_file(f / 'throttle.lut') if (f / 'throttle.lut').exists() else None
        self.turbo_ctrl = []
        for n in range(len(self.turbos)):
            for name, is_wg in (('ctrl_turbo', False), ('ctrl_wastegate', True)):
                p = f / f'{name}{n}.ini'
                if p.exists():
                    self.turbo_ctrl.append((n, Controller(p), is_wg))
        self.air = (1.2922 - ambient_c * 0.0041) * 0.82630974                 # 1.0 at 20 C
        self.limiter_left = 0.0
        self.out_torque = 0.0
        self.external_coast = 0.0
        self.boost = 0.0
        self.gas_used = 0.0

    def reset(self):
        """Engine::reset (Car::forcePosition): the turbos stop; the controllers keep their values."""
        for t in self.turbos:
            t['rotation'] = 0.0

    def max_turbo_boost(self):
        return sum(t['max_boost'] for t in self.turbos)

    def throttle_gas(self, gas):
        if self.throttle is None or not len(self.throttle):
            return gas
        v = self.throttle(gas * 100.0) * 0.01
        return 1.0 if v > 1.0 else (0.0 if (v < 0.0 or v != v) else v)

    def full_torque(self, rpm, boost):
        """Full-pedal torque at the crank for a boost (no coast, no ERS): checks and capacity estimates."""
        return self.curve(rpm) * (1.0 + boost) * self.air

    def step(self, gas_in, rpm, dt, sig, torque_gen=None, coast_gen=None):
        gas = self.throttle_gas(gas_in)
        if self.gas_coast_offset > 0.0:                                         # the engine-brake setting: a little throttle on the overrun
            k = sat((rpm - self.minimum) / self.coast_entry_rpm)
            off = self.gas_coast_offset * k
            gas = sat((1.0 - off) * gas + off)
        if self.limiter != 0 and not (float(self.limiter) >= rpm):
            self.limiter_left = self.limiter_cut_s
        if self.limiter_left > 1e-12:
            self.limiter_left -= dt
            gas = 0.0
        self.gas_used = gas
        torque = self.curve(rpm)
        coast = (rpm - self.minimum) * self.coast1 if self.coast1 != 0.0 else 0.0
        # turbos: controllers first (they set maxBoost / wastegate), then the spin
        for n, ctrl, is_wg in self.turbo_ctrl:
            v = ctrl.eval(sig, dt)
            self.turbos[n]['wastegate' if is_wg else 'max_boost'] = v
        rpm_t = rpm if rpm > 0.0 else 0.0
        boost = 0.0
        for t in self.turbos:
            target = 0.0
            if rpm_t > 0.0 and gas > 0.0:
                x = min(max(gas * rpm_t / t['rpm_ref'], 0.0), 1.0)
                target = x ** t['gamma']
            lag = t['lag_up'] if target > t['rotation'] else t['lag_dn']
            t['rotation'] += (target - t['rotation']) * per_time(AC_DT * lag, dt)
            if t['wastegate'] != 0.0 and t['max_boost'] * t['rotation'] > t['wastegate']:
                t['rotation'] = t['wastegate'] / t['max_boost']
            boost += t['max_boost'] * t['rotation']
        self.boost = boost
        if boost != 0.0:
            torque *= boost + 1.0
        if self.coast2 != 0.0:
            above = rpm - self.minimum
            sign = 1.0 if rpm > 0.0 else (0.0 if rpm >= 0.0 else -1.0)
            coast -= above * above * self.coast2 * sign
        if coast_gen is not None:                                               # the ERS harvesting on the overrun
            self.external_coast = float(coast_gen)
            coast += self.external_coast
        if not (rpm > self.minimum):
            coast = 0.0
            self.external_coast = 0.0
        blended = ((torque - coast) * gas + coast) * self.air
        out = blended
        if not (rpm >= self.minimum):
            out = blended if blended >= 15.0 else 15.0                          # below idle: never less than 15 N m
        if torque_gen is not None:
            out += float(torque_gen)                                            # the ERS motor, after everything else
        self.out_torque = out
        return out


# --- ERS ---------------------------------------------------------------------------------------------------------------------------
class Ers:
    """AC's Ers (ers.ini, ctrl_ers_N.ini): MGU-K on the crank with a battery; heat recovery from the turbo charges it."""

    def __init__(self, folder):
        f = Path(folder)
        ini = read_ini(f / 'ers.ini')
        k = ini['KINETIC']
        self.charge_k = float(k['CHARGE_K']) * 0.001
        self.discharge_k = 1000.0 / float(k['DISCHARGE_TIME'])
        self.torque_lut = Curve.from_value(k['TORQUE_CURVE'], f)
        self.coast_lut = Curve.from_value(k['COAST_CURVE'], f)
        self.max_j = float(k['MAX_KJ_PER_LAP']) * 1000.0
        self.heat_charge_k = float(ini['HEAT']['CHARGE_K'])
        self.heat_torque = float(ini['HEAT']['TORQUE_PERC']) * 0.01
        self.kinetic_recovery = 0.5                                             # Ers::load; the cockpit recovery level 5 of the PC
        self.controllers = []
        n = 0
        while (f / f'ctrl_ers_{n}.ini').exists():
            self.controllers.append(Controller(f / f'ctrl_ers_{n}.ini'))
            n += 1
        self.mode = int(float(k['DEFAULT_CONTROLLER']))
        self.controller = self.controllers[self.mode]
        self.charge, self.current_j, self.input = 1.0, 0.0, 0.0
        self.status_kinetic = 0.0

    def reset(self):
        """Ers::reset (Car::forcePosition): full battery, nothing used this lap."""
        self.current_j, self.charge = 0.0, 1.0

    def lap_completed(self):
        self.current_j = 0.0

    def step(self, dt, *, engine, ratio, brake_rl_Nm, brake_fr_Nm, root_w, engine_w, current_gear, sig):
        coast = -(engine.out_torque - engine.external_coast)                    # last step's engine
        if not (coast >= 0.0):
            coast = 0.0
        if ratio != 0.0:
            brake = (abs(brake_rl_Nm) + abs(brake_fr_Nm)) / ratio               # Ers::step reads tyres[2] and tyres[1]
        else:
            brake, coast = 0.0, 0.0
        torque = brake + coast
        mb = engine.max_turbo_boost()
        boost = engine.boost / mb if mb > 0.0 else 0.0
        if not (self.charge >= 1.0):
            kinetic = torque * self.charge_k * root_w * self.kinetic_recovery
            heat = boost * self.heat_charge_k
            rate = kinetic + heat
            if not (rate >= 0.0):
                rate = 0.0
            self.charge = min(max(rate * dt + self.charge, 0.0), 1.0)
            self.status_kinetic = kinetic
        else:
            self.status_kinetic = 0.0
        self.input = sat(self.controller.eval(sig, dt))
        if 0.0 >= self.charge or not (self.max_j >= self.current_j):
            self.input = 0.0
        if engine_w * RPM_PER_RADPS >= engine.limiter or current_gear <= 1:
            self.input = 0.0
        if self.input >= 0.0:
            need = self.input * self.discharge_k * dt
            if self.charge >= need:
                self.charge = min(max(self.charge - need, 0.0), 1.0)
            else:
                k = self.charge / need
                self.charge = 0.0
                self.input *= k
        self.input = sat(self.input)
        if self.input > 0.0:
            self.current_j += self.torque_lut(engine_w * RPM_PER_RADPS) * self.input * engine_w * dt

    def output_torque(self, engine_w):
        return self.torque_lut(engine_w * RPM_PER_RADPS) * self.input

    def coast_torque(self, engine_w, ratio, clutch):
        if not (1.0 > self.charge) or ratio == 0.0:
            return 0.0
        return -(self.coast_lut(engine_w * RPM_PER_RADPS) * clutch * self.kinetic_recovery)


# --- shift helpers -------------------------------------------------------------------------------------------------------------------
class Autoclutch:
    """AC's Autoclutch with the 'automatic clutch' aid on (the PC's setting): its value is state, which a car reset does not clear."""

    def __init__(self, ini):
        a = ini['AUTOCLUTCH']
        self.rpm_min, self.rpm_max = float(a['MIN_RPM']), float(a['MAX_RPM'])
        if self.rpm_min == 0.0 or self.rpm_max == 0.0:
            self.rpm_min, self.rpm_max = 1500.0, 2500.0
        self.clutch_speed = 1.0
        self.use_on_start = True
        self.use_on_change = int(float(a.get('USE_ON_CHANGES', 1))) != 0
        self.forced = int(float(a.get('FORCED_ON', 0))) != 0
        self.profiles = {}
        for kind, key in (('up', 'UPSHIFT_PROFILE'), ('down', 'DOWNSHIFT_PROFILE')):
            name = a.get(key, 'NONE')
            if name != 'NONE':
                p = ini[name]
                self.profiles[kind] = Curve([(0.0, 1.0), (float(p['POINT_0']) * 0.001, 0.0), (float(p['POINT_1']) * 0.001, 0.0),
                                             (float(p['POINT_2']) * 0.001, 1.0)])
        self.value = 0.0
        self.seq, self.seq_t = None, 0.0

    def step(self, speed, engine_w, current_gear, dt, gas):
        if self.seq is not None:
            if speed * 3.6 > 5.0:
                v = self.seq(self.seq_t)
                self.seq_t += dt
                self.value = v
                if not (self.seq.x[-1] >= self.seq_t):
                    self.seq = None
                return sat(self.value)
            self.seq = None
        target, to_zero = 1.0, False
        rpm = engine_w * RPM_PER_RADPS
        if current_gear in (0, 2):
            if rpm >= self.rpm_min and not (rpm > self.rpm_max):
                target = (rpm - self.rpm_min) / (self.rpm_max - self.rpm_min)
                self.value = target
            if rpm > self.rpm_max:
                target = 1.0
            to_zero = not (rpm >= self.rpm_min)
        elif current_gear == 1:
            if not (speed * 3.6 >= 5.0):
                if 0.2 >= gas:
                    to_zero = True
                else:
                    self.value = 1.0
        else:
            to_zero = not (rpm >= self.rpm_min)
        if to_zero:
            target, self.value = 0.0, 0.0
        step = dt * self.clutch_speed
        if abs(target - self.value) >= step:
            self.value += step if target > self.value else -step
        else:
            self.value = target
        return sat(self.value)

    def on_gear_request(self, kind):
        if self.use_on_change and self.value > 0.01 and kind in self.profiles:
            self.seq, self.seq_t = self.profiles[kind], 0.0


class AutoBlip:
    def __init__(self, ini):
        b = ini['AUTOBLIP']
        level = float(b['LEVEL'])
        self.profile = Curve([(0.0, 0.0), (float(b['POINT_0']), level), (float(b['POINT_1']), level), (float(b['POINT_2']), 0.0)])
        self.perform_ms = float(b['POINT_2'])
        self.electronic = float(b['ELECTRONIC']) != 0.0
        self.start_ms = -1e18

    def on_gear_request(self, kind, clutch, t_ms):
        if kind == 'down' and not (0.1 >= clutch):
            self.start_ms = t_ms

    def step(self, gas, speed, t_ms):
        if not (speed * 3.6 >= 5.0):
            return gas
        since = t_ms - self.start_ms
        if not (since >= 0.0) or since >= self.perform_ms:
            return gas
        g = max(gas, self.profile(since))
        return 1.0 if g > 1.0 else (0.0 if (g < 0.0 or g != g) else g)


# --- drivetrain ------------------------------------------------------------------------------------------------------------------------
class Drivetrain:
    """AC's rear-wheel-drive Drivetrain (step2WD without the differential) with its engine, ERS and shift helpers.

    wheel_inertia_kgm2: the two driven wheels together (AC outShaftL + outShaftR = 2 x tyres.ini ANGULAR_INERTIA rear); used by the speed
    realignment, as in AC."""

    def __init__(self, folder, *, wheel_inertia_kgm2, ambient_c=12.0):
        f = Path(folder)
        ini = read_ini(f / 'drivetrain.ini')
        g = ini['GEARS']
        n = int(float(g['COUNT']))
        self.gears = [float(g['GEAR_R']), 0.0] + [float(g[f'GEAR_{i}']) for i in range(1, n + 1)]
        self.final = float(g['FINAL'])
        gb = ini['GEARBOX']
        self.up_time = float(gb['CHANGE_UP_TIME']) * 0.001
        self.dn_time = float(gb['CHANGE_DN_TIME']) * 0.001
        self.cut_time = float(gb.get('AUTO_CUTOFF_TIME', 0)) * 0.001
        inertia = float(gb.get('INERTIA', 0))
        self.clutch_inertia = inertia if inertia != 0.0 else 1.0
        self.drive_inertia = inertia if inertia != 0.0 else 0.0
        self.clutch_max = float(ini['CLUTCH']['MAX_TORQUE']) or 450.0
        dp = ini.get('DOWNSHIFT_PROTECTION', {})
        self.dsp_active = int(float(dp.get('ACTIVE', 0))) != 0
        self.dsp_overrev = int(float(dp.get('OVERREV', 0)))
        self.dsp_lock_n = int(float(dp.get('LOCK_N', 0))) != 0
        # ctrl_single_lock.ini (rear-wheel drive): when present AC sets the power and coast ramps to 0 every step and the preload to the
        # controller's value (Drivetrain::stepControllers), so the [DIFFERENTIAL] POWER / COAST / PRELOAD of drivetrain.ini are not used
        self.diff_ctrl = Controller(f / 'ctrl_single_lock.ini') if (f / 'ctrl_single_lock.ini').exists() else None
        d = ini.get('DIFFERENTIAL', {})
        self.diff_power, self.diff_coast = float(d.get('POWER', 0)), float(d.get('COAST', 0))
        self.diff_preload = float(d.get('PRELOAD', 0))
        self.wheel_inertia = float(wheel_inertia_kgm2) + self.drive_inertia   # outShaftL + drive + outShaftR
        self.engine = Engine(f, ambient_c)
        self.ers = Ers(f)
        self.autoclutch = Autoclutch(ini)
        self.blip = AutoBlip(ini)
        self.t_ms = 0.0
        self.gas_ctrl = 0.0
        self.engine_w = self.root_w = 0.0
        self.current_gear = 1
        self.request = None
        self.req_timeout = self.req_acc = 0.0
        self.req_gear = 1
        self.cut_off = 0.0
        self.ratio = self.last_ratio = 0.0
        self.clutch_open = True
        self.clutch = 0.0
        self.loc_clutch = 0.0
        self.last_up = self.last_dn = False
        self.axle_w_old = 0.0
        self.shifts = 0
        self.refused = 0

    # AC's Car::forcePosition for the powertrain
    def reset(self):
        self.clutch_open = True
        self.root_w = self.engine_w = 0.0
        self.request = None
        self.engine.reset()
        self.ers.reset()
        self.current_gear = 1                          # setCurrentGear(1, force)
        self.cut_off = 0.0
        self.last_up = self.last_dn = False

    def engine_rpm(self):
        return self.engine_w * RPM_PER_RADPS

    def state(self):
        """What carries over a car reset in AC (and so from start to start): autoclutch value and all controller values."""
        return {'autoclutch': self.autoclutch.value, 'turbo_ctrl': [c.state() for _, c, _ in self.engine.turbo_ctrl],
                'ers_ctrl': self.ers.controller.state(), 'diff_ctrl': self.diff_ctrl.state() if self.diff_ctrl else []}

    def set_state(self, st):
        self.autoclutch.value = float(st['autoclutch'])
        for (_, c, _), v in zip(self.engine.turbo_ctrl, st['turbo_ctrl']):
            c.set_state(v)
        self.ers.controller.set_state(st['ers_ctrl'])
        if self.diff_ctrl:
            self.diff_ctrl.set_state(st['diff_ctrl'])

    def _gear_up(self):
        if self.current_gear < 0 or self.current_gear >= len(self.gears) - 1 or self.request is not None:
            self.refused += 1
            return False
        self.request, self.req_timeout, self.req_acc, self.req_gear = 'up', self.up_time, 0.0, self.current_gear + 1
        self.autoclutch.on_gear_request('up')
        self.blip.on_gear_request('up', self.clutch, self.t_ms)
        if self.cut_time != 0.0:
            self.cut_off = self.cut_time
        self.current_gear = 1
        self.shifts += 1
        return True

    def _gear_down(self, axle_w, speed, dt):
        if self.dsp_active and self.current_gear > 0:
            target = self.gears[self.current_gear - 1]
            if target != 0.0 and self.gears[self.current_gear] != 0.0:
                acc = min((axle_w - self.axle_w_old) / dt, 0.0)                 # AC: (v - old) / 0.003 at its 3 ms step
                wheels = self.dn_time * acc + axle_w
                rpm = target * wheels * self.final * RPM_PER_RADPS
                if rpm > self.engine.limiter + self.dsp_overrev:
                    self.refused += 1
                    return False
            elif self.dsp_lock_n and target == 0.0 and speed * 3.6 > 2.0:
                self.refused += 1
                return False
        if self.current_gear <= 0 or self.request is not None:
            self.refused += 1
            return False
        self.request, self.req_timeout, self.req_acc, self.req_gear = 'down', self.dn_time, 0.0, self.current_gear - 1
        self.autoclutch.on_gear_request('down')
        self.blip.on_gear_request('down', self.clutch, self.t_ms)
        self.current_gear = 1
        self.shifts += 1
        return True

    def _reallign(self, r, axle_w):
        """reallignSpeeds: a gear has just gone in. Returns the jump of the wheel speed [rad/s]."""
        if r == 0.0:
            return 0.0
        if not (0.9 >= self.loc_clutch):
            i_fe = self.wheel_inertia / (r * r) + self.clutch_inertia + self.engine.inertia
            k = 1.0 - self.engine.inertia / i_fe
            self.root_w = self.root_w - k * (self.root_w / r - axle_w) * abs(r)
        else:
            self.root_w = axle_w * r
        dw = self.root_w / r - axle_w
        if not self.clutch_open:
            self.engine_w = self.root_w
        return dw

    def step(self, dt, *, gas, brake, paddle_up, paddle_dn, axle_w, speed, brake_rl_Nm, brake_fr_Nm):
        """One physics step before OCD's. axle_w: rear-axle wheel speed now [rad/s]; speed: car speed [m/s]; brake_*: brake torques of
        those wheels [N m]. Returns (axle torque [N m], inertia at the wheels besides OCD's two rear wheels [kg m^2], jump of the wheel
        speed from a gear going in [rad/s]: the caller delivers it as axle torque)."""
        self.t_ms += dt * 1000.0
        self.clutch = self.autoclutch.step(speed, self.engine_w, self.current_gear, dt, gas)
        sig = {'GAS': gas, 'BRAKE': brake, 'SPEED_KMH': speed * 3.6, 'GEAR': float(self.current_gear - 1), 'RPMS': self.engine_rpm()}
        self.ers.step(dt, engine=self.engine, ratio=self.ratio, brake_rl_Nm=brake_rl_Nm, brake_fr_Nm=brake_fr_Nm, root_w=self.root_w,
                      engine_w=self.engine_w, current_gear=self.current_gear, sig=sig)
        g = self.blip.step(gas, speed, self.t_ms)
        self.gas_ctrl = g                              # car.controls.gas after the auto-blip: what AC's controllers read as GAS
        if paddle_up and not self.last_up:
            self._gear_up()
        if paddle_dn and not self.last_dn:
            self._gear_down(axle_w, speed, dt)
        self.last_up, self.last_dn = bool(paddle_up), bool(paddle_dn)
        self.axle_w_old = axle_w                       # AC's oldVelocity: the wheel speed at the start of this step
        # Drivetrain::step: the clutch, the controllers (the diff lock sees the blipped throttle and the gear before a pending shift
        # completes), then step2WD
        self.loc_clutch = self.clutch ** 1.5
        if self.diff_ctrl is not None:
            self.diff_power = self.diff_coast = 0.0
            self.diff_preload = self.diff_ctrl.eval(dict(sig, GAS=g, GEAR=float(self.current_gear - 1)), dt)
        if self.request is not None and not (self.req_timeout >= self.req_acc):
            self.request = None
            self.current_gear = self.req_gear
        if self.request is not None:
            self.req_acc += dt
        r = self.final * self.gears[self.current_gear]
        self.ratio = r
        dw = 0.0
        if self.last_ratio != r:
            dw = self._reallign(r, axle_w)
            self.last_ratio = r
        if self.cut_off > 0.0:
            gas_in = 0.0
            self.cut_off -= dt
        else:
            gas_in = g
        rpm = self.engine_rpm()
        sig_e = dict(sig, GEAR=float(self.current_gear - 1), RPMS=rpm)
        t_eng = self.engine.step(gas_in, rpm, dt, sig_e, torque_gen=self.ers.output_torque(self.engine_w),
                                 coast_gen=self.ers.coast_torque(self.engine_w, r, self.clutch))
        lc = self.loc_clutch
        if not (lc >= 1.0):
            self.clutch_open = True
        elif self.engine_w != 0.0:
            self.clutch_open = abs(self.root_w / self.engine_w - 1.0) >= 0.1
        else:
            self.clutch_open = self.root_w != 0.0
        i_e, i_c = self.engine.inertia, self.clutch_inertia
        in_gear = r != 0.0
        axle_t, extra_i = 0.0, self.drive_inertia
        if self.clutch_open:
            slip = self.engine_w - self.root_w
            tc = -(slip / (abs(slip) + 4.0)) * lc * self.clutch_max
            if in_gear:
                self.engine_w += (tc + t_eng) / i_e * dt
                axle_t, extra_i = -tc * r, r * r * i_c + self.drive_inertia
            else:
                self.engine_w += t_eng / i_e * dt
                self.root_w = self.engine_w
        elif in_gear:
            axle_t, extra_i = t_eng * r, r * r * (i_e + i_c) + self.drive_inertia
        else:
            self.root_w += t_eng / i_e * dt                                  # neutral, clutch held: getInertiaFromEngine = the engine
        self._in_gear = in_gear
        return axle_t, extra_i, dw

    def after_wheels(self, axle_w):
        """After OCD's step: the gearbox input turns with the wheels (in gear), a held clutch puts the engine on it (AC's write-back)."""
        if self._in_gear:
            self.root_w = axle_w * self.ratio
        if not self.clutch_open:
            self.engine_w = self.root_w
