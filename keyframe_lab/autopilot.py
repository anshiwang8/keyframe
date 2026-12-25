"""Carry a guide's commands to a drone, and read back where it is.

    with Mavlink("udp:127.0.0.1:14550") as drone:      # ArduPilot. Or Anafi("192.168.42.1")
        pose = drone.pose(taken)                       # when a picture was taken
        drone.send(command)                            # guide.Command

The same safety rules for every drone, kept by `Link`:

- **The pilot is in charge.** Nothing here arms, takes off, lands or changes a flight mode. The
  pilot takes off and hands over by switching to guided mode. Commands go out only in that mode,
  so switching to any other one takes the drone back at once; the last message then stops the
  gimbal. A program that never calls `send` steers nothing, it only asks for telemetry.
- **Commands go stale.** A command is repeated for at most `stale` seconds. If the program hangs,
  a thread of its own keeps telling the drone to hover; the same if the drone has not reported its
  position for that long. When the program ends, also because of an error, its last word is to
  hover. If it is killed, or all of Python hangs, ArduPilot stops by itself 3 seconds after the
  last command (GUID_TIMEOUT).
- **Fence.** The drone slows down in time to stay within `fence` meters of the place where it was
  handed over.
"""

from __future__ import annotations

import math
import os
import threading
import time
from bisect import bisect_left
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

from .guide import STOP, Command, Pose, turn


def fenced(command, north, east, radius, brake=1.5) -> Command:
    """The command, but outwards no faster than a drone can still stop inside a circle around the
    start, with a meter to spare for its reaction. north, east: position relative to the start.
    brake: deceleration, m/s2."""
    out = math.hypot(north, east)
    if out == 0:
        return command
    un, ue = north / out, east / out
    over = (
        command.north * un + command.east * ue - math.sqrt(2 * brake * max(radius - 1 - out, 0.0))
    )
    if over <= 0:
        return command
    return replace(command, north=command.north - over * un, east=command.east - over * ue)


class Link:
    """Safety rules and the pose history. A subclass provides `ready` and `transmit`, and feeds
    `sample` from its telemetry."""

    def __init__(self, fence=60.0, stale=0.5, rate=20.0, clock=time.perf_counter):
        self.fence, self.stale, self.clock = fence, stale, clock
        self.latest, self.given = Command(STOP), -math.inf
        self.home = None  # where the pilot handed over, while this steers
        self.samples = deque(maxlen=400)  # (time, Pose)
        self.lock = threading.Lock()
        self.sent, self.trouble = 0, None  # commands sent, and what went wrong with the last one
        self._halt = threading.Event()
        self._thread = threading.Thread(target=self._repeat, args=(1 / rate,), daemon=True)

    # -------------------------------------------------- for the program that steers
    def send(self, command: Command):
        """Steer like this from now on, until the next call or for `stale` seconds."""
        if self.trouble is not None:
            raise RuntimeError("the link to the drone failed") from self.trouble
        with self.lock:
            self.latest, self.given = command, self.clock()

    def pose(self, t=None) -> Pose:
        """Where the drone was at time t (of `clock`), interpolated. None: the newest known."""
        with self.lock:
            samples = list(self.samples)
        if not samples:
            raise RuntimeError("no telemetry yet")
        times = [s[0] for s in samples]
        i = len(times) if t is None else bisect_left(times, t)
        if i == 0:
            return samples[0][1]
        if i == len(times):
            return samples[-1][1]
        (t0, a), (t1, b) = samples[i - 1], samples[i]
        k = (t - t0) / (t1 - t0) if t1 > t0 else 1.0

        def mix(x, y):
            return None if x is None or y is None else x + k * (y - x)

        return Pose(
            turn(a.pan + k * turn(b.pan - a.pan)),
            mix(a.tilt, b.tilt),
            mix(a.north, b.north),
            mix(a.east, b.east),
            mix(a.height, b.height),
        )

    # -------------------------------------------------- for subclasses
    def ready(self) -> bool:
        """Has the pilot handed over, and is the drone flying?"""
        raise NotImplementedError

    def transmit(self, command: Command):
        raise NotImplementedError

    def let_go(self):
        """The pilot has just taken over: end what would otherwise go on, like a turning gimbal."""

    def sample(self, pose: Pose, t=None):
        with self.lock:
            self.samples.append((self.clock() if t is None else t, pose))

    # -------------------------------------------------- the safety rules
    def tick(self):
        """Called `rate` times per second. Returns what was sent, or None."""
        if not self.ready():
            if self.home is not None:
                self.home = None  # the next handover starts a new fence
                self.let_go()
            return None
        if self.given == -math.inf:
            return None  # nobody wants to steer
        with self.lock:
            command, given = self.latest, self.given
            heard, where = self.samples[-1]
        if self.home is None:
            self.home = where.north, where.east
        if self.clock() - min(given, heard) > self.stale:
            command = Command(STOP)
        command = fenced(command, where.north - self.home[0], where.east - self.home[1], self.fence)
        self.transmit(command)
        self.sent += 1
        return command

    def _repeat(self, period):
        while not self._halt.wait(period):
            try:
                self.tick()
                self.trouble = None
            except Exception as e:  # keep trying: this thread is what makes the drone hover
                self.trouble = e

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._halt.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        try:
            if self.home is not None and self.ready():
                self.transmit(Command(STOP))
        finally:
            self.close()

    def close(self):
        pass


class Mavlink(Link):
    """ArduPilot (Copter 4.3 or newer) over MAVLink. Needs `pip install pymavlink`.

    The drone turns its body to pan and its gimbal to tilt. Height is taken above the place of
    take-off, so the ground is assumed to be level. Flown in ArduPilot's simulator only."""

    VELOCITY_AND_YAW_RATE = 0b010111000111  # fields to ignore: position, acceleration, yaw

    def __init__(self, url, gimbal=True, **options):
        os.environ["MAVLINK20"] = "1"  # version 1 has no gimbal messages
        from pymavlink import mavutil

        mavutil.set_dialect("ardupilotmega")
        super().__init__(**options)
        self.mav = mavutil.mavlink
        self.wire = mavutil.mavlink_connection(url, autoreconnect=True)
        self.gimbal = gimbal
        self.mode = None
        self.flying = False
        self.yaw = self.tilt = None
        self._reader = threading.Thread(target=self._read, daemon=True)

    def __enter__(self):
        if self.wire.wait_heartbeat(timeout=30) is None:
            raise RuntimeError("no heartbeat from the drone")
        for message, hertz in (
            (self.mav.MAVLINK_MSG_ID_ATTITUDE, 50),
            (self.mav.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 25),
            (self.mav.MAVLINK_MSG_ID_GIMBAL_DEVICE_ATTITUDE_STATUS, 25),
            (self.mav.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 5),
        ):
            self._command(self.mav.MAV_CMD_SET_MESSAGE_INTERVAL, message, 1e6 / hertz)
        self._reader.start()
        return super().__enter__()

    def _command(self, what, *numbers):
        numbers = [*numbers, *[0.0] * (7 - len(numbers))]
        self.wire.mav.command_long_send(
            self.wire.target_system, self.wire.target_component, what, 0, *numbers
        )

    def _read(self):
        while not self._halt.is_set():
            m = self.wire.recv_match(blocking=True, timeout=0.2)
            if m is not None and m.get_srcSystem() == self.wire.target_system:  # not another drone
                self.hear(m)

    def hear(self, m):
        """One telemetry message."""
        kind = m.get_type()
        if kind == "HEARTBEAT" and m.autopilot != self.mav.MAV_AUTOPILOT_INVALID:
            armed = m.base_mode & self.mav.MAV_MODE_FLAG_SAFETY_ARMED
            guided = m.custom_mode == self.mav.COPTER_MODE_GUIDED
            self.mode = "guided" if armed and guided else "other"
        elif kind == "EXTENDED_SYS_STATE":
            self.flying = m.landed_state == self.mav.MAV_LANDED_STATE_IN_AIR
        elif kind == "GIMBAL_DEVICE_ATTITUDE_STATUS":
            w, x, y, z = m.q
            self.tilt = math.asin(min(max(2 * (w * y - z * x), -1.0), 1.0))
        elif kind == "ATTITUDE":
            self.yaw = m.yaw
        elif kind == "LOCAL_POSITION_NED" and self.yaw is not None:
            tilt = self.tilt if self.tilt is not None else 0.0
            self.sample(Pose(self.yaw, tilt, m.x, m.y, -m.z))

    def ready(self):
        return self.mode == "guided" and self.flying and bool(self.samples)

    def transmit(self, c):
        wire = self.wire
        wire.mav.set_position_target_local_ned_send(
            0,
            wire.target_system,
            wire.target_component,
            self.mav.MAV_FRAME_LOCAL_NED,
            self.VELOCITY_AND_YAW_RATE,
            *(0, 0, 0),
            *(c.north, c.east, -c.up),
            *(0, 0, 0),
            0,
            c.pan_rate,
        )
        self._tilt(c.tilt_rate)

    def _tilt(self, rate):
        if self.gimbal:
            nan = float("nan")
            self._command(
                self.mav.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW, nan, nan, math.degrees(rate), 0.0
            )

    def let_go(self):
        self._tilt(0.0)

    def close(self):
        if self._reader.is_alive():
            self._reader.join(timeout=2)
        self.wire.close()


class Anafi(Link):
    """Parrot ANAFI through Olympe (Linux only), connected to the drone's own Wi-Fi.

    There is no guided mode: `engage()` hands over, `release()` takes back. It is steered by tilt
    angles instead of velocities, so the velocity is regulated here from the speed it reports.
    Its messages are checked against Olympe 8.5, but it has never been flown."""

    PUSH = 1.0  # 1/s: acceleration per missing speed
    DRAG = 0.4  # 1/s: deceleration of a drone that stops pushing, per speed

    def __init__(self, ip="192.168.42.1", drone=None, **options):
        super().__init__(**options)
        if drone is None:
            import olympe

            drone = olympe.Drone(ip)
        self.drone, self.engaged = drone, False
        self.speed, self.spot, self.spoke = (0.0, 0.0), [0.0, 0.0], None
        self.heard = None  # the last telemetry

    def __enter__(self):
        from olympe.messages.ardrone3 import (
            PilotingSettingsState,
            PilotingState,
            SpeedSettingsState,
        )
        from olympe.messages.gimbal import attitude, max_speed, set_target

        self.msg = SimpleNamespace(
            speed=PilotingState.SpeedChanged,
            attitude=PilotingState.AttitudeChanged,
            height=PilotingState.AltitudeChanged,
            flying=PilotingState.FlyingStateChanged,
            max_tilt=PilotingSettingsState.MaxTiltChanged,
            max_turn=SpeedSettingsState.MaxRotationSpeedChanged,
            gimbal=attitude,
            max_gimbal=max_speed,
            point=set_target,
        )
        if not self.drone.connect(retry=3):
            raise RuntimeError("no connection to the drone")
        return super().__enter__()

    def engage(self):
        """The pilot hands over."""
        self.engaged = bool(self.drone.start_piloting())

    def release(self):
        """The pilot takes back: the drone hovers, the gimbal stops turning."""
        if self.engaged:
            self._tilt(0.0)
        self.engaged = False
        self.drone.stop_piloting()

    def ready(self):
        """Also reads the telemetry. Olympe repeats the last values when the drone falls silent. In
        the air at least the attitude always changes a little, so equal values are old values."""
        ask, msg, now = self.drone.get_state, self.msg, self.clock()
        v, turn = ask(msg.speed), ask(msg.attitude)
        tilt, height = ask(msg.gimbal)[0]["pitch_absolute"], ask(msg.height)["altitude"]
        heard = v["speedX"], v["speedY"], turn["roll"], turn["pitch"], turn["yaw"], tilt, height
        if heard != self.heard:
            self.heard = heard
            if self.spoke is not None:  # position over the ground, from the speed
                self.spot[0] += v["speedX"] * (now - self.spoke)
                self.spot[1] += v["speedY"] * (now - self.spoke)
            self.speed, self.spoke = (v["speedX"], v["speedY"]), now
            self.sample(Pose(turn["yaw"], math.radians(tilt), *self.spot, height), now)
        return self.engaged and ask(msg.flying)["state"].name in ("hovering", "flying")

    def transmit(self, c):
        ask, msg, yaw = self.drone.get_state, self.msg, self.pose().pan
        north, east = (
            self.PUSH * (want - is_) + self.DRAG * want
            for want, is_ in zip((c.north, c.east), self.speed)
        )
        ahead = north * math.cos(yaw) + east * math.sin(yaw)
        right = east * math.cos(yaw) - north * math.sin(yaw)

        def percent(value, limit):
            return int(round(min(max(100 * value / limit, -100.0), 100.0)))

        steepest = ask(msg.max_tilt)["current"]
        self.drone.piloting(
            percent(math.degrees(math.atan(right / 9.81)), steepest),
            percent(math.degrees(math.atan(ahead / 9.81)), steepest),
            percent(math.degrees(c.pan_rate), ask(msg.max_turn)["current"]),
            0,
            0.2,  # s: hovers by itself after that
        )
        self._tilt(c.tilt_rate)

    def _tilt(self, rate):
        tilt = math.degrees(rate) / self.drone.get_state(self.msg.max_gimbal)[0]["current_pitch"]
        self.drone(
            self.msg.point(
                gimbal_id=0,
                control_mode="velocity",
                yaw_frame_of_reference="none",
                yaw=0.0,
                pitch_frame_of_reference="absolute",
                pitch=min(max(tilt, -1.0), 1.0),
                roll_frame_of_reference="none",
                roll=0.0,
            )
        )

    def close(self):
        self.release()
        self.drone.disconnect()
