"""Assetto Corsa's aerodynamics (aero.ini, drs.ini of F1MODELL) as the game steps them, for car v3.

The step logic is rustyAC's port of acs.exe (github.com/thesupersupersigma/rustyAC, commit e29dd8a, crates/rustyac-physics/src/car/aero.rs:
VanillaAero::step, Wing::step / addDrag / addLift, DynamicWingController, Car::updateAirPressure, PhysicsEngine::getAirDensity). Nothing
is fitted. Every wing and fin of aero.ini:
  angle   setup angle (WING_1 = WING_2 front, WING_3 rear) or the file's ANGLE, then each [DYNAMIC_CONTROLLER_n] of that wing in file order
          (ADD / MULT of its smoothed LUT value, clamped to [DOWN_LIMIT, UP_LIMIT] after each); a smoothed value is state that starts at 0
          when the model is created (a game launch) and is not cleared by a car reset
  air     the velocity of the wing's point (body velocity + rotation x position), in body axes; aoa = atan(up / forward), yaw =
          atan(side / forward) in degrees
  drag    0.5 rho |v|^2 AREA CD_AOA(angle x angleMult + aoa) CD_GAIN [x CD_GH(ground height)], along -v, at the wing's point
  lift    0.5 rho (v_up^2 + v_fwd^2) AREA CL_AOA(...) CL_GAIN [x yaw factor] [x CL_GH(ground height)], perpendicular to v in the car's
          vertical plane (fins: horizontal plane, with yaw and the side speed), 0 while the air comes from behind
  rho     1.2922 - 0.0041 x ambient C (one car: no slipstream)
The forces are summed into one force and one torque about the centre of gravity in OCD's vehicle frame (x forward, y left, z up) and
handed to OCD as its external force / torque (ocd_native Car.set_external); OCD's own aero is set to zero by the backend.

Mapping from OCD's state (what OCD does not have, and what is assumed):
  * AC body axes x left, y up, z forward from the CG = OCD body axes y, z, x. The CG is OCD's (CG_LOCATION, BASEY: the same numbers).
  * Body attitude: OCD's pitch (nose down +) and roll (left side up +) plus the static rake atan((h_r - h_f) / wheelbase) of the setup's
    ride heights (the floor at the axles), as accar.aero (Jad's AcAero) and the v2 fit assume. Wing height above the (flat) road =
    cog.height_m of the setup + OCD heave + the rotated position's height (AC: mean of the two contact-point planes; flat road here).
  * STEER (the front diffuser's controller) = |road-wheel angle| / STEER_FULL_LOCK_RAD (the PC's calibration: vJoy 0.5 and 1.0 both give
    0.2994 rad); AC's steering rod geometry is not modelled. GAS = the throttle after the auto-blip (as the diff controller), BRAKE = pedal,
    SPEED_KMH = |body velocity| x 3.6.
  * DRS closed (the harness never opens it). Damage off (the PC's setting). No wind.
  * OCD scales the x and y parts of an external force to 0 below 2 m/s (full from 7 m/s); aero is negligible there.
"""
import math
from bisect import bisect_right
from pathlib import Path

from .ac_powertrain import AC_DT, per_time, read_ini

STEER_FULL_LOCK_RAD = 0.2994
SETUP_WINGS = {'front': ('WING_1', 'WING_2'), 'rear': ('WING_3',)}
RAD = 57.29578


class Lut:
    """AC's Curve::getValue on a .lut file (linear, ends held); scalar and fast."""

    def __init__(self, path):
        xs, ys = [], []
        for raw in Path(path).read_text(errors='replace').replace('\r', '').split('\n'):
            line = raw.split(';', 1)[0].strip()
            if '|' in line:
                a, b = line.split('|', 1)
                xs.append(float(a))
                ys.append(float(b))
        self.x, self.y = xs, ys

    def __call__(self, v):
        x, y = self.x, self.y
        if v <= x[0]:
            return y[0]
        if v >= x[-1]:
            return y[-1]
        i = bisect_right(x, v)
        x0, x1 = x[i - 1], x[i]
        return y[i - 1] + (y[i] - y[i - 1]) * (v - x0) / (x1 - x0)


def _lut(folder, value):
    value = (value or '').strip()
    if not value:
        return None
    p = Path(folder) / value.split()[0]
    return Lut(p) if p.exists() else None


class WingController:
    """DynamicWingController: LUT of one input, smoothed (FILTER -> a rate per second, k = rate x 0.003 per AC step), then ADD or MULT."""

    def __init__(self, sec, folder):
        self.input = sec.get('INPUT', '').split()[0].upper() if sec.get('INPUT') else ''
        self.comb = sec.get('COMBINATOR', '').split()[0].upper() if sec.get('COMBINATOR') else ''
        self.lut = _lut(folder, sec['LUT'])
        rate = ((1.0 - float(sec['FILTER'])) * 1.3333334) * 333.33334
        k3 = rate * 0.003
        self.k3 = 1.0 if k3 > 1.0 else (k3 if k3 >= 0.0 else 0.0)
        self.up = float(sec['UP_LIMIT'])
        self.down = float(sec['DOWN_LIMIT'])
        self.out = 0.0

    def step(self, sig, dt):
        value = self.lut(sig.get(self.input, 0.0)) if self.input in sig else 0.0
        prev = self.out
        if abs(value - prev) >= 0.001:
            value = (value - prev) * per_time(self.k3, dt) + prev
        self.out = value


class Wing:
    def __init__(self, key, sec, folder, vertical):
        self.key = key
        self.vertical = vertical
        self.area = float(sec['CHORD']) * float(sec['SPAN'])
        x, y, z = (float(v) for v in sec['POSITION'].split(','))
        self.pos_ocd = (z, x, y)                                   # AC (x left, y up, z forward) -> OCD (x forward, y left, z up)
        self.cl = _lut(folder, sec['LUT_AOA_CL'])
        self.cd = _lut(folder, sec['LUT_AOA_CD'])
        self.gh_cl = _lut(folder, sec.get('LUT_GH_CL'))
        self.gh_cd = _lut(folder, sec.get('LUT_GH_CD'))
        self.cl_gain = float(sec['CL_GAIN'])
        self.cd_gain = float(sec['CD_GAIN'])
        self.yaw_gain = float(sec.get('YAW_CL_GAIN', 0.0))
        self.file_angle = float(sec['ANGLE'])
        self.input_angle = self.angle = self.file_angle
        self.angle_mult = 1.0
        self.controllers = []
        self.status = {}


class AcAero:
    """AC's wing model of a car folder. `set_setup_angles` per start; `step` per physics step -> (force, torque) in OCD's vehicle frame."""

    def __init__(self, folder, *, ambient_c=12.0):
        folder = Path(folder)
        ini = read_ini(folder / 'aero.ini')
        self.wings = []
        for prefix, vertical in (('WING', False), ('FIN', True)):
            n = 0
            while f'{prefix}_{n}' in ini:
                self.wings.append(Wing(f'{prefix}_{n}', ini[f'{prefix}_{n}'], folder, vertical))
                n += 1
        n = 0
        while f'DYNAMIC_CONTROLLER_{n}' in ini:
            sec = ini[f'DYNAMIC_CONTROLLER_{n}']
            n += 1
            w = int(float(sec['WING']))
            if 0 <= w < len(self.wings):
                self.wings[w].controllers.append(WingController(sec, folder))
        self.by_key = {w.key: w for w in self.wings}
        self.drs = {}
        if (folder / 'drs.ini').exists():
            for k, sec in read_ini(folder / 'drs.ini').items():
                if k.startswith('WING_'):
                    self.drs[int(k.split('_')[1])] = sec
        self.air_density = 1.2922 - float(ambient_c) * 0.0041
        self.out = {'Fx': 0.0, 'Fy': 0.0, 'Fz': 0.0, 'Mx': 0.0, 'My': 0.0, 'Mz': 0.0, 'front_N': 0.0, 'rear_N': 0.0}

    # --- per start ---------------------------------------------------------------------------------------------------------------
    def set_setup_angles(self, front_deg, rear_deg):
        """The setup's wing angles (absolute degrees, AC's WING_n) replace the file's ANGLE of those wings."""
        for side, deg in (('front', front_deg), ('rear', rear_deg)):
            for k in SETUP_WINGS[side]:
                w = self.by_key[k]
                w.input_angle = w.angle = float(deg)

    def state(self):
        return [c.out for w in self.wings for c in w.controllers]

    def set_state(self, s):
        it = iter(s)
        for w in self.wings:
            for c in w.controllers:
                c.out = next(it)

    # --- per step ----------------------------------------------------------------------------------------------------------------
    def step(self, dt, *, vx, vy, vz, roll, pitch, droll, dpitch, dyaw, heave, cog_h, rake, gas, brake, steer_rad):
        """OCD's state before the step (vehicle frame; pitch nose down +, roll left side up +, heave up +), the setup's CoG height and
        static rake angle [rad], the controls. Returns (force [N], torque [N m]) about the CG in OCD's vehicle frame."""
        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        sig = {'GAS': gas, 'BRAKE': brake, 'STEER': min(abs(steer_rad) / STEER_FULL_LOCK_RAD, 1.0), 'SPEED_KMH': speed * 3.6}
        th = pitch + rake
        ct, st, cp, sp = math.cos(th), math.sin(th), math.cos(roll), math.sin(roll)
        # R = Ry(th) Rx(roll): body -> vehicle frame
        r00, r01, r02 = ct, st * sp, st * cp
        r10, r11, r12 = 0.0, cp, -sp
        r20, r21, r22 = -st, ct * sp, ct * cp
        rho = self.air_density
        Fx = Fy = Fz = Mx = My = Mz = 0.0
        lift_front = lift_rear = 0.0
        for w in self.wings:
            if w.controllers:                                      # Wing::stepDynamicControllers
                a = w.input_angle
                for c in w.controllers:
                    c.step(sig, dt)
                    if c.comb == 'ADD':
                        a += c.out
                    elif c.comb == 'MULT':
                        a *= c.out
                    if a > c.up:
                        a = c.up
                    elif not (a >= c.down):
                        a = c.down
                w.angle = a
            bx, by, bz = w.pos_ocd
            px = r00 * bx + r01 * by + r02 * bz                    # position in the vehicle frame
            py = r10 * bx + r11 * by + r12 * bz
            pz = r20 * bx + r21 * by + r22 * bz
            ux = vx + dpitch * pz - dyaw * py                      # point velocity: v + omega x r
            uy = vy + dyaw * px - droll * pz
            uz = vz + droll * py - dpitch * px
            bvx = r00 * ux + r10 * uy + r20 * uz                   # to body axes (R^T)
            bvy = r01 * ux + r11 * uy + r21 * uz
            bvz = r02 * ux + r12 * uy + r22 * uz
            ax, ay, az = bvy, bvz, bvx                             # AC body axes: x left, y up, z forward
            h = cog_h + heave + pz                                 # the point's height above the flat road
            if not (az < 0.0 or az > 0.0):
                w.status = {'aoa': 0.0, 'cd': 0.0, 'cl': 0.0, 'yaw': 0.0, 'h': h, 'angle': w.angle}
                continue
            aoa = math.atan(ay / az) * RAD
            yaw = math.atan(ax / az) * RAD
            idx = w.angle_mult * w.angle
            # Wing::addDrag
            flow = yaw if w.vertical else aoa
            sq = ax * ax + ay * ay + az * az
            ln = math.sqrt(sq)
            nx, ny, nz = ax / ln, ay / ln, az / ln
            cd = w.cd(idx + flow) * w.cd_gain
            if w.gh_cd is not None:
                cd *= w.gh_cd(h)
            fd = sq * cd * rho * w.area * 0.5
            fax, fay, faz = -fd * nx, -fd * ny, -fd * nz
            # Wing::addLift
            across = ax if w.vertical else ay
            sql = across * across + az * az
            cl = w.cl(idx + flow) * w.cl_gain
            if 0.0 > az:
                cl = 0.0
            if w.yaw_gain != 0.0 and not w.vertical:
                f = math.sin(abs(yaw) * 0.017453) * w.yaw_gain + 1.0
                cl *= 1.0 if f > 1.0 else (f if f >= 0.0 else 0.0)
            if w.gh_cl is not None:
                cl *= w.gh_cl(h)
            fl = sql * cl * rho * w.area * 0.5
            if w.vertical:
                lx, ly, lz = fl * nz, 0.0, -fl * nx
            else:
                lx, ly, lz = 0.0, -fl * nz, fl * ny
            fax += lx
            fay += ly
            faz += lz
            fbx, fby, fbz = faz, fax, fay                          # AC -> OCD body axes
            fx = r00 * fbx + r01 * fby + r02 * fbz                 # to the vehicle frame
            fy = r10 * fbx + r11 * fby + r12 * fbz
            fz = r20 * fbx + r21 * fby + r22 * fbz
            Fx += fx
            Fy += fy
            Fz += fz
            Mx += py * fz - pz * fy                                # r x f about the CG
            My += pz * fx - px * fz
            Mz += px * fy - py * fx
            w.status = {'aoa': aoa, 'cd': cd, 'cl': cl, 'yaw': yaw, 'h': h, 'angle': w.angle, 'drag_N': fd, 'lift_N': fl}
        self.out = {'Fx': Fx, 'Fy': Fy, 'Fz': Fz, 'Mx': Mx, 'My': My, 'Mz': Mz}
        return (Fx, Fy, Fz), (Mx, My, Mz)
