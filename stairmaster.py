from pybricks.hubs import InventorHub
from pybricks.pupdevices import Motor
from pybricks.parameters import Button, Direction, Port
from pybricks.tools import wait, multitask, run_task, StopWatch
from pybricks.iodevices import XboxController
import umath
from umath import pi


# ══════════════════════════════════════════════════════════════════════════════
#  Hardware
# ══════════════════════════════════════════════════════════════════════════════

hub = InventorHub()

left_drive  = Motor(Port.D, Direction.COUNTERCLOCKWISE)
right_drive = Motor(Port.C, Direction.CLOCKWISE)
front_tilt  = Motor(Port.F)
back_tilt   = Motor(Port.A)
base_tilt   = Motor(Port.B, Direction.COUNTERCLOCKWISE)


# ══════════════════════════════════════════════════════════════════════════════
#  Constants
# ══════════════════════════════════════════════════════════════════════════════

# Kinematics
DRIVE_RATIO_FLOOR  = 360 / (36.5 * pi) * (20/12) * (28/12)  # deg / mm (floor)
DRIVE_RATIO_STAIRS = 360 / (32.5 * pi) * (20/12) * (28/12)  # deg / mm (stairs)
WHEEL_TILT_RATIO   = (20/1) * (28/8)                          # deg motor / deg tilt
BASE_TILT_RATIO    = (12/20) * (27/5) * 360                   # deg motor / stud

ACTUATOR_LL         = 12.4
ACTUATOR_RL         = 17.0
BASE_ACTUATOR_START = 12.65676

# Speeds (deg/s)
DEFAULT_TILT_SPEED  = 500
DEFAULT_BASE_SPEED  = 500
DEFAULT_DRIVE_SPEED = 300


# ══════════════════════════════════════════════════════════════════════════════
#  PID Controller
# ══════════════════════════════════════════════════════════════════════════════

class PIDController:
    """Discrete PID with integral and derivative terms optional."""

    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0, dt_ms: int = 10):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.dt = dt_ms
        self.reset()

    def reset(self):
        self._integral   = 0.0
        self._prev_error = 0.0
        self._first_step = True

    def update(self, error: float) -> float:
        if self._first_step:
            self._first_step = False
            derivative = 0.0
        else:
            self._integral  += error * self.dt / 1000.0
            derivative       = (error - self._prev_error) / self.dt * 1000.0

        self._prev_error = error
        return self.kp * error + self.ki * self._integral + self.kd * derivative


# ══════════════════════════════════════════════════════════════════════════════
#  Stairbot
# ══════════════════════════════════════════════════════════════════════════════

class Stairbot:

    def __init__(self):
        self.upright_angle      = 0.0
        self.start_actuator_len = BASE_ACTUATOR_START
        self.climbing           = False
        self.balancing          = False
        self.adapting_back_tilt = False

        # PID controllers — one per controlled axis
        self._base_pid      = PIDController(kp=40, dt_ms=10)   # base levelling
        self._back_tilt_pid = PIDController(kp=30, dt_ms=10)   # back-track tilt

        # Remote Controller
        self.controller = XboxController()

    # ── IMU ──────────────────────────────────────────────────────────────────

    def calibrate_upright_angle(self):
        """Block until IMU is stationary, then record the upright reference tilt."""
        while not hub.imu.stationary():
            print("IMU not ready")
            wait(100)

        n = 10
        self.upright_angle = sum(hub.imu.tilt()[1] for _ in range(n)) / n
        self.climbing = abs(self.upright_angle) >= 5
        return self.upright_angle

    def get_robot_tilt(self) -> float:
        """Tilt relative to calibrated upright (deg). Positive = nose dipping forward."""
        return hub.imu.tilt()[1] - self.upright_angle

    # ── Wheel-tilt kinematics ─────────────────────────────────────────────────

    def get_tilt(self, motor: Motor) -> float:
        """Forward kinematics: motor angle → tilt angle (deg). Positive = up."""
        return motor.angle() / WHEEL_TILT_RATIO

    def tilt_to(self, motor: Motor, target_deg: float, speed: int = None):
        motor.run_target(
            speed or DEFAULT_TILT_SPEED,
            target_deg * WHEEL_TILT_RATIO,
            wait=False,
        )

    def tilt_by(self, motor: Motor, delta_deg: float, speed: int = None):
        motor.run_angle(
            speed or DEFAULT_TILT_SPEED,
            delta_deg * WHEEL_TILT_RATIO,
            wait=False,
        )
    
    async def reset_position(self):
        self.tilt_to(back_tilt, 0)
        self.tilt_to(front_tilt, 0)
        self.base_to(0)
        await self.await_for_motors(back_tilt, front_tilt, base_tilt)

    # ── Drive ────────────────────────────────────────────────────────────────

    def drive_by(self, amount_mm: float, speed: int = None):
        ratio        = DRIVE_RATIO_STAIRS if self.climbing else DRIVE_RATIO_FLOOR
        actual_speed = speed or DEFAULT_DRIVE_SPEED
        deg          = amount_mm * ratio
        left_drive.run_angle(actual_speed, deg, wait=False)
        right_drive.run_angle(actual_speed, deg, wait=False)

    def start_driving(self, forward: bool = True, speed: int = None):
        actual_speed = speed or DEFAULT_DRIVE_SPEED
        if not forward:
            actual_speed = -actual_speed
        left_drive.run(actual_speed)
        right_drive.run(actual_speed)

    def stop_driving(self):
        left_drive.hold()
        right_drive.hold()
    


    # ── Base-tilt kinematics ──────────────────────────────────────────────────

    def _base_ik(self, base_angle_deg: float):
        """Inverse kinematics: desired base angle → motor angle. Returns None if unreachable."""
        total_len = umath.sqrt(
            276.2 - 158.49 * umath.sin(umath.radians(47.05 - base_angle_deg))
        )
        if ACTUATOR_LL < total_len < ACTUATOR_RL:
            print(f"Can't reach {base_angle_deg}°: actuator {total_len:.2f} out of range")
            return None
        return (total_len - self.start_actuator_len) * BASE_TILT_RATIO

    def _base_dk(self, motor_angle: float) -> float:
        """Forward kinematics: motor angle → base angle (deg)."""
        total_len = motor_angle / BASE_TILT_RATIO + self.start_actuator_len
        return 47.05 - umath.degrees(umath.asin((276.2 - total_len ** 2) / 158.49))

    def get_base_angle(self) -> float:
        return self._base_dk(base_tilt.angle())

    def base_to(self, target_deg: float, speed: int = None) -> bool:
        motor_target = self._base_ik(target_deg)
        if motor_target is None:
            return False
        base_tilt.run_target(speed or DEFAULT_BASE_SPEED, motor_target, wait=False)
        return True

    # ── Motor helpers ─────────────────────────────────────────────────────────

    async def await_for_motors(self, *motors: Motor):
        while not all(m.done() for m in motors):
            await wait(10)

    # ── Continuous control loops ──────────────────────────────────────────────

    async def balance_base(self):
        """
        PID loop: keeps the robot body level by driving the base tilt motor.
        Terminates when self.balancing is set False externally, or BLUETOOTH pressed.
        """
        self.balancing = True
        self._base_pid.reset()

        while self.balancing:
            error      = -self.get_robot_tilt() - self.get_base_angle()
            power      = self._base_pid.update(error)
            base_angle = self.get_base_angle()

            if base_angle < -2 and power < 0:  # cable-protection lower limit
                power = 0
            if base_angle > 45 and power > 0:  # upper soft limit
                power = 0

            base_tilt.dc(power)
            await wait(self._base_pid.dt)

            if Button.BLUETOOTH in hub.buttons.pressed():
                self.balancing = False

        print("Stopped balancing base")

    async def stop_balancing_base(self):
        self.balancing = False
        base_tilt.hold()
        self.base_to(-self.get_robot_tilt())
        await self.await_for_motors(base_tilt)

    async def adapt_back_tilt(self):
        """
        P loop: keeps back tracks parallel to the surface by tracking robot tilt.
        Terminates when self.adapting_back_tilt is set False externally, or BLUETOOTH pressed.
        """
        self.adapting_back_tilt = True
        self._back_tilt_pid.reset()

        while self.adapting_back_tilt:
            error      = -self.get_robot_tilt() - self.get_tilt(back_tilt)
            power      = self._back_tilt_pid.update(error)
            back_angle = self.get_tilt(back_tilt)

            if back_angle > 45 and power > 0:    # upper soft limit
                power = 0
            if back_angle < -65 and power < 0:   # lower soft limit
                power = 0

            back_tilt.dc(power)
            await wait(self._back_tilt_pid.dt)

            if Button.BLUETOOTH in hub.buttons.pressed():
                self.adapting_back_tilt = False

        print("Stopped adapting back tilt")

    def stop_adapting_back_tilt(self):
        self.adapting_back_tilt = False
        back_tilt.hold()

    # ── Stair-climbing sequence ───────────────────────────────────────────────

    async def approach_stairs(self):
        away_mm = 500
        self.drive_by(-away_mm, speed=600)
        await self.await_for_motors(left_drive, right_drive)
        await wait(5000)
        self.drive_by(away_mm - 10, speed=600)
        await self.await_for_motors(left_drive, right_drive)
        self.tilt_to(front_tilt, 30, speed=700)
        await self.await_for_motors(front_tilt)

    async def mount_stairs(self):
        """Drive forward until the robot tilts enough to be on the stairs."""
        front_tilted = False
        self.start_driving()

        while self.get_robot_tilt() > -15:
            if self.get_robot_tilt() < -5 and not front_tilted:
                self.tilt_to(front_tilt, -5, speed=700)
                front_tilted = True
            await wait(10)

        await self.await_for_motors(front_tilt)
        self.stop_driving()

    async def climb_stairs(self):
        """Drive up the staircase and over the top edge."""
        self.drive_by(570, speed=300)
        self.tilt_to(back_tilt, -5)
        await self.await_for_motors(left_drive, right_drive, back_tilt)

        self.start_driving(speed=200)
        self.tilt_to(back_tilt, -60, speed=700)
        self.tilt_by(front_tilt, -10, speed=300)

        while abs(self.get_robot_tilt()) > 1:
            await wait(10)

        self.stop_driving()
        await self.await_for_motors(front_tilt, back_tilt)

    async def exit_out_stairs(self):
        """
        Drive off the top of the stairs.
        Uses P control on robot tilt to pace the back-tilt retraction so the
        robot stays level while the back tracks un-hook from the stair edge.
        """
        front_leveled = False
        self._back_tilt_pid.reset()
        self.start_driving()

        while self.get_tilt(back_tilt) < -10:
            if not front_leveled and self.get_tilt(back_tilt) < -40:
                self.tilt_to(front_tilt, 0, speed=400)
                front_leveled = True

            power = self._back_tilt_pid.update(self.get_robot_tilt())
            back_tilt.dc(power)
            await wait(self._back_tilt_pid.dt)

        back_tilt.hold()
        await self.await_for_motors(front_tilt, back_tilt)

        self.climbing = False
        self.drive_by(550, speed=500)
        self.tilt_to(back_tilt, 0)
        self.tilt_to(front_tilt, 0)
        await self.await_for_motors(left_drive, right_drive, front_tilt, back_tilt)

    # ── Remote control ────────────────────────────────────────────────────────

    async def remote_control(self):
        """
        Manual control via Xbox controller.

        LT / RT        — lower / raise back  tilt  (limits −60° / +45°)
        LB / RB        — lower / raise front tilt  (limits −60° / +45°)
        Left stick Y   — forward / backward drive
        Left stick X   — left / right turn  (mixed into tank drive)
        Long-press Y   — reset both tilts to 0°
        Long-press B   — toggle base-levelling PID on / off
        """
        

        # ── Tuning ────────────────────────────────────────────────────────
        RC_DT              = 20    # ms — main loop period
        LONG_PRESS_MS      = 800   # ms — hold time to fire a long-press action
        TILT_POWER_SCALE   = 0.6   # trigger 0–100 → DC power 0–60 %
        TILT_POWER         = 100    # fixed DC power for digital LB / RB buttons
        JOYSTICK_DEADZONE  = 10    # % — joystick inputs below this are zeroed

        BACK_TILT_MIN  = -60
        BACK_TILT_MAX  =  45
        FRONT_TILT_MIN = -60
        FRONT_TILT_MAX =  45

        # Update PID sample time to match this loop
        self._base_pid.dt = RC_DT
        self._base_pid.reset()

        # Long-press state (one StopWatch + two flags per button)
        y_watch  = StopWatch();  y_held = False;  y_fired = False
        b_watch  = StopWatch();  b_held = False;  b_fired = False

        # Y-reset guard: while True, skip the idle hold so run_target can finish
        y_resetting = False

        # exit command toggle
        exit_command=False

        # start with balancing on
        self.balancing=True

        while not exit_command:
            buttons   = self.controller.buttons.pressed()
            lt, rt    = self.controller.triggers()
            lx, ly    = self.controller.joystick_left()
            # ── Exit Command Button ──────────────────────────────────────
            if Button.MENU in buttons:
                print('exiting remote control')
                exit_command=True
            # ── Back tilt: LT lowers, LB raises ──────────────────────────
            back_angle = self.get_tilt(back_tilt)
            if Button.LB in buttons and back_angle < BACK_TILT_MAX:
                back_tilt.dc( TILT_POWER)
            elif lt > 5 and back_angle > BACK_TILT_MIN:
                back_tilt.dc(-TILT_POWER)
            elif not y_resetting:
                back_tilt.hold()

            # ── Front tilt: RT lowers, RB raises ─────────────────────────
            front_angle = self.get_tilt(front_tilt)
            if Button.RB in buttons and front_angle < FRONT_TILT_MAX:
                front_tilt.dc( TILT_POWER)
            elif rt > 5 and front_angle > FRONT_TILT_MIN:
                front_tilt.dc(-TILT_POWER)
            elif not y_resetting:
                front_tilt.hold()

            # ── Drive: left joystick, tank-drive mixing ───────────────────
            fwd  = ly if abs(ly) > JOYSTICK_DEADZONE else 0
            turn = lx if abs(lx) > JOYSTICK_DEADZONE else 0
            left_drive.dc( max(-100, min(100, fwd + turn)))
            right_drive.dc(max(-100, min(100, fwd - turn)))

            # ── Long-press Y: reset both tilts to 0° ─────────────────────
            if Button.Y in buttons:
                if not y_held:
                    y_held  = True
                    y_fired = False
                    y_watch.reset()
                elif y_watch.time() > LONG_PRESS_MS and not y_fired:
                    self.tilt_to(front_tilt, 0)
                    self.tilt_to(back_tilt,  0)
                    y_resetting = True
                    y_fired = True
            else:
                y_held = False

            # Clear Y-reset guard once both motors have reached their targets
            if y_resetting and front_tilt.done() and back_tilt.done():
                y_resetting = False

            # ── Long-press B: toggle base-levelling ───────────────────────
            if Button.B in buttons:
                if not b_held:
                    b_held  = True
                    b_fired = False
                    b_watch.reset()
                elif b_watch.time() > LONG_PRESS_MS and not b_fired:
                    if self.balancing:
                        await self.stop_balancing_base()  # holds & corrects base
                    else:
                        self._base_pid.reset()
                        self.balancing = True
                    b_fired = True
            else:
                b_held = False

            # ── Inline base-levelling step ────────────────────────────────
            if self.balancing:
                error      = -self.get_robot_tilt() - self.get_base_angle()
                power      = self._base_pid.update(error)
                base_angle = self.get_base_angle()
                if base_angle < -2 and power < 0:   # cable-protection lower limit
                    power = 0
                if base_angle > 45 and power > 0:   # upper soft limit
                    power = 0
                base_tilt.dc(power)

            await wait(RC_DT)
        
        # reset all motors to 0 after run
        await self.reset_position()

    # ── Top-level run ─────────────────────────────────────────────────────────

    async def run(self):
        await self.approach_stairs()

        await multitask(self.mount_stairs(), self.adapt_back_tilt(), self.balance_base(), race=True)
        print("Stage: mounted")
        self.stop_adapting_back_tilt()

        await multitask(self.climb_stairs(), self.balance_base(), race=True)
        print("Stage: climbed")

        await multitask(self.exit_out_stairs(), self.balance_base(), race=True)
        print("Stage: exited")

        await self.stop_balancing_base()
        await wait(10000)

        await self.reset_position()



# ══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════════════════

async def main():
    stairbot.calibrate_upright_angle()

    # Mode selection: LEFT button = remote control, RIGHT button = autonomous
    hub.display.text("L RC  R Auto")
    while True:
        pressed = hub.buttons.pressed()
        if Button.LEFT in pressed:
            hub.display.off()
            await stairbot.remote_control()
            break
        if Button.RIGHT in pressed:
            hub.display.off()
            await stairbot.run()
            break
        await wait(50)


stairbot = Stairbot()
run_task(main())
