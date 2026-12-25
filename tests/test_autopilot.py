"""The safety rules of autopilot.Link, and what the adapters put on the wire. No drone needed."""

import math
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from keyframe_lab.autopilot import Anafi, Link, Mavlink, fenced
from keyframe_lab.guide import FOLLOW, RAD, STOP, Command, Pose


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


class Recorder(Link):
    """A drone that only remembers what it was told."""

    def __init__(self, **options):
        super().__init__(**options)
        self.handed_over, self.told = True, []

    def ready(self):
        return self.handed_over

    def transmit(self, command):
        self.told.append(command)


GO = Command(FOLLOW, 0.3, -0.1, 2.0, 1.0)


def soon(condition, seconds=5):
    """Wait for something that another thread does."""
    until = time.perf_counter() + seconds
    while not condition():
        assert time.perf_counter() < until, "it never happened"
        time.sleep(0.002)


def test_commands_go_out_only_while_the_pilot_allows_it():
    clock = Clock()
    d = Recorder(clock=clock)
    d.sample(Pose())
    d.send(GO)
    assert d.tick() == GO
    d.handed_over = False
    assert d.tick() is None and len(d.told) == 1


def test_an_old_command_becomes_a_hover():
    clock = Clock()
    d = Recorder(clock=clock, stale=0.5)
    d.sample(Pose())
    d.send(GO)
    clock.t += 0.4
    assert d.tick() == GO
    clock.t += 0.2
    assert d.tick() == Command(STOP)


def test_a_program_that_only_watches_sends_nothing():
    with Recorder(rate=200) as d:
        for _ in range(20):
            d.sample(Pose())
            time.sleep(0.002)
    assert d.told == []


def test_the_gimbal_is_let_go_once_when_the_pilot_takes_over():
    d = Recorder(clock=Clock())
    let_go = []
    d.let_go = lambda: let_go.append(1)
    d.sample(Pose())
    d.send(GO)
    d.tick()
    d.handed_over = False
    d.tick()
    d.tick()
    assert len(d.told) == len(let_go) == 1


def test_a_silent_drone_is_told_to_hover():
    clock = Clock()
    d = Recorder(clock=clock, stale=0.5)
    d.sample(Pose())
    clock.t += 0.6  # nothing heard since, but the program goes on
    d.send(GO)
    assert d.tick() == Command(STOP)
    d.sample(Pose())
    assert d.tick() == GO


@pytest.mark.parametrize("error", [None, ValueError("bug")])
def test_the_last_word_is_to_hover(error):
    d = Recorder(rate=200)
    d.sample(Pose())
    d.send(GO)
    try:
        with d:
            soon(lambda: GO in d.told)
            if error:
                raise error
    except ValueError:
        pass
    assert d.told[-1] == Command(STOP)
    with Recorder(rate=200) as quiet:  # not if the pilot is flying
        quiet.handed_over = False
    assert quiet.told == []


def test_a_broken_link_is_reported_and_tried_again():
    d = Recorder(rate=200)
    works, transmit = [False], d.transmit

    def flaky(command):
        if not works[0]:
            raise OSError("cable")
        transmit(command)

    d.transmit = flaky
    with d:
        d.sample(Pose())
        d.send(GO)
        soon(lambda: d.trouble is not None)
        with pytest.raises(RuntimeError, match="link to the drone failed"):
            d.send(GO)
        works[0] = True
        soon(lambda: d.told)
        d.send(GO)


def test_the_drone_is_told_to_hover_while_the_program_hangs():
    with Recorder(stale=0.1, rate=100) as d:
        d.sample(Pose())
        d.send(GO)
        soon(lambda: GO in d.told)
        for _ in range(30):  # it still reports its position, but nobody calls send()
            time.sleep(0.01)
            d.sample(Pose())
        assert d.told[-1] == Command(STOP)
    n = len(d.told)
    time.sleep(0.05)
    assert len(d.told) == n


def test_the_fence_only_takes_away_what_leads_out():
    assert fenced(GO, 10, 0, 60) == GO
    out = fenced(GO, 61, 0, 60)  # north of the start
    assert (out.north, out.east) == (0, 1) and out.pan_rate == GO.pan_rate
    assert fenced(GO, -61, 0, 60) == GO  # back towards the start
    out = fenced(GO, 45, 45, 60)
    assert out.north * 45 + out.east * 45 == pytest.approx(0)


def test_the_drone_stops_inside_the_fence():
    """It reacts late and brakes with 2.5 m/s2, like the simulated ones."""
    place, speed = 0.0, 0.0
    for _ in range(40 * 30):
        want = fenced(Command(FOLLOW, north=5.0), place, 0.0, 60).north
        speed += min(max((want - speed) / 0.4, -2.5), 2.5) / 30
        place += speed / 30
    assert 58 < place < 60


def test_the_fence_is_centered_where_the_pilot_handed_over():
    d = Recorder(clock=Clock(), fence=20)
    d.sample(Pose(north=100.0))
    d.send(GO)
    assert d.tick() == GO
    d.sample(Pose(north=121.0))
    assert d.tick().north == pytest.approx(0)
    d.handed_over = False
    d.tick()
    d.handed_over = True  # flown elsewhere by hand, handed over again
    assert d.tick() == GO


def test_poses_are_interpolated_across_north():
    d = Recorder(clock=Clock())
    d.sample(Pose(math.pi - 0.1, -0.2, 0, 0, 10), 1.0)
    d.sample(Pose(-math.pi + 0.1, -0.4, 4, 2, 12), 2.0)
    p = d.pose(1.25)
    assert p.pan == pytest.approx(math.pi - 0.05) and p.tilt == pytest.approx(-0.25)
    assert (p.north, p.east, p.height) == (1, 0.5, 10.5)
    assert d.pose(0.0).pan == pytest.approx(math.pi - 0.1) and d.pose().north == 4
    with pytest.raises(RuntimeError):
        Recorder().pose()


# ------------------------------------------------------------------ MAVLink
class Wire:
    """Encodes and decodes every message like a real connection."""

    target_system, target_component = 1, 1

    def __init__(self, dialect):
        self.out = []
        self.mav = dialect.MAVLink(SimpleNamespace(write=self._write), srcSystem=255)
        self.parser = dialect.MAVLink(None)

    def _write(self, data):
        self.out += self.parser.parse_buffer(data)


def mavlink(monkeypatch):
    monkeypatch.setenv("MAVLINK20", "1")
    mavutil = pytest.importorskip("pymavlink.mavutil")
    monkeypatch.setattr(mavutil, "mavlink_connection", lambda *a, **k: Wire(mavutil.mavlink))
    return Mavlink("nowhere", clock=Clock()), mavutil.mavlink


def test_mavlink_sends_velocity_turn_rate_and_gimbal_rate(monkeypatch):
    d, m = mavlink(monkeypatch)
    d.transmit(Command(FOLLOW, 0.3, -10 * RAD, 2.0, 1.0, 0.5))
    move, tilt = d.wire.out
    assert move.get_type() == "SET_POSITION_TARGET_LOCAL_NED"
    assert (move.vx, move.vy, move.vz) == (2.0, 1.0, -0.5)
    assert move.yaw_rate == pytest.approx(0.3) and move.type_mask == 1479  # ArduPilot's table
    assert move.coordinate_frame == m.MAV_FRAME_LOCAL_NED
    assert tilt.command == 1000 and tilt.param3 == pytest.approx(-10)
    assert math.isnan(tilt.param1) and math.isnan(tilt.param2) and tilt.param4 == 0


def test_mavlink_steers_only_when_armed_flying_and_in_guided_mode(monkeypatch):
    d, m = mavlink(monkeypatch)
    beat = lambda mode, armed=True: d.hear(  # noqa: E731
        m.MAVLink_heartbeat_message(
            m.MAV_TYPE_QUADROTOR,
            m.MAV_AUTOPILOT_ARDUPILOTMEGA,
            m.MAV_MODE_FLAG_SAFETY_ARMED * armed,
            mode,
            m.MAV_STATE_ACTIVE,
            3,
        )
    )
    air = lambda state: d.hear(m.MAVLink_extended_sys_state_message(0, state))  # noqa: E731
    d.hear(m.MAVLink_attitude_message(0, 0, 0, 1.5, 0, 0, 0))
    tilt = -30 * RAD
    q = [math.cos(tilt / 2), 0, math.sin(tilt / 2), 0]
    d.hear(m.MAVLink_gimbal_device_attitude_status_message(0, 0, 0, 0, q, 0, 0, 0, 0))
    d.hear(m.MAVLink_local_position_ned_message(0, 3, 4, -12, 0, 0, 0))
    p = d.pose()
    assert (p.pan, p.north, p.east, p.height) == (1.5, 3, 4, 12)
    assert p.tilt == pytest.approx(tilt)
    beat(m.COPTER_MODE_GUIDED)
    air(m.MAV_LANDED_STATE_IN_AIR)
    assert d.tick() is None and not d.wire.out  # the program has not asked for anything
    d.send(GO)
    air(m.MAV_LANDED_STATE_ON_GROUND)
    assert d.tick() is None and not d.wire.out
    air(m.MAV_LANDED_STATE_IN_AIR)
    assert d.tick() == GO
    beat(m.COPTER_MODE_LOITER)
    d.wire.out.clear()
    assert d.tick() is None
    (gimbal,) = d.wire.out  # stops turning, and that is all
    assert gimbal.command == 1000 and gimbal.param3 == 0
    beat(m.COPTER_MODE_GUIDED, armed=False)
    assert d.tick() is None
    ground = m.MAVLink_heartbeat_message(
        m.MAV_TYPE_GCS, m.MAV_AUTOPILOT_INVALID, 0, m.COPTER_MODE_GUIDED, 0, 3
    )
    beat(m.COPTER_MODE_GUIDED)
    d.hear(ground)  # a ground station's heartbeat says nothing about the drone
    assert d.tick() == GO


# ------------------------------------------------------------------ ANAFI
def olympe(monkeypatch):
    """The names of Olympe that the adapter uses; each message is its own class."""
    pilot = SimpleNamespace(
        **{
            k: k
            for k in ("SpeedChanged", "AttitudeChanged", "AltitudeChanged", "FlyingStateChanged")
        }
    )
    gimbal = ModuleType("olympe.messages.gimbal")
    gimbal.set_target, gimbal.attitude, gimbal.max_speed = dict, "attitude", "max_speed"
    ardrone3 = ModuleType("olympe.messages.ardrone3")
    ardrone3.PilotingState = pilot
    ardrone3.PilotingSettingsState = SimpleNamespace(MaxTiltChanged="tilt")
    ardrone3.SpeedSettingsState = SimpleNamespace(MaxRotationSpeedChanged="turn")
    for name in ("olympe", "olympe.messages"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "olympe.messages.gimbal", gimbal)
    monkeypatch.setitem(sys.modules, "olympe.messages.ardrone3", ardrone3)


class FakeAnafi:
    def __init__(self):
        self.piloted, self.targets, self.on = [], [], False
        self.state = dict(
            SpeedChanged=dict(speedX=0.0, speedY=0.0, speedZ=0.0),
            AttitudeChanged=dict(roll=0.0, pitch=0.0, yaw=math.pi / 2),
            AltitudeChanged=dict(altitude=9.0),
            FlyingStateChanged=dict(state=SimpleNamespace(name="hovering")),
            attitude={0: dict(pitch_absolute=-40.0)},
            max_speed={0: dict(current_pitch=90.0)},
            tilt=dict(current=10.0),
            turn=dict(current=60.0),
        )

    def connect(self, retry):
        return True

    def disconnect(self):
        pass

    def start_piloting(self):
        self.on = True
        return True

    def stop_piloting(self):
        self.on = False

    def get_state(self, message):
        return self.state[message]

    def piloting(self, *v):
        self.piloted.append(v)

    def __call__(self, message):
        self.targets.append(message)


def test_anafi_follows_only_after_the_pilot_engages_it(monkeypatch):
    olympe(monkeypatch)
    fake, clock = FakeAnafi(), Clock()
    d = Anafi(drone=fake, clock=clock, rate=0.001)  # ticked by hand
    with d:
        d.send(Command(FOLLOW, 30 * RAD, -45 * RAD, 0.0, 2.0))  # east, where it is looking
        assert d.tick() is None and not fake.piloted
        d.engage()
        assert d.tick() == Command(FOLLOW, 30 * RAD, -45 * RAD, 0.0, 2.0)
        roll, pitch, yaw, gaz, seconds = fake.piloted[-1]
        assert roll == 0 and 100 >= pitch > 50 and yaw == 50 and gaz == 0 and seconds <= 0.5
        assert fake.targets[-1]["pitch"] == pytest.approx(-0.5)
        assert d.pose().tilt == pytest.approx(-40 * RAD) and d.pose().height == 9
        fake.state["SpeedChanged"] = dict(speedX=0.0, speedY=3.0, speedZ=0.0)
        clock.t += 1  # the command is old by now: hover, which takes a push backwards
        assert d.tick() == Command(STOP) and fake.piloted[-1][1] < 0
        assert d.pose().east == pytest.approx(3.0)
        for _ in range(10):  # Olympe repeats old values when the drone falls silent
            clock.t += 0.1
            d.send(GO)
            told = d.tick()
        assert told == Command(STOP) and d.pose().east == pytest.approx(3.0)
        assert fake.targets[-1]["pitch"] == 0  # hovering, the gimbal rests
        clock.t += 0.1
        fake.state["AttitudeChanged"]["yaw"] += 0.01
        d.send(Command(FOLLOW, 0.0, -45 * RAD))
        d.tick()
        assert fake.targets[-1]["pitch"] == pytest.approx(-0.5)
        d.release()
        assert d.tick() is None and not fake.on
        assert fake.targets[-1]["pitch"] == 0  # and does not go on turning
