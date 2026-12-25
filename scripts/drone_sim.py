"""Fly the whole system in real time against ArduPilot's own simulator.

The real autopilot software flies a simulated quadcopter in wind. This script renders what its camera
would see (keyframe_lab/stage.py). The tool finds the person in those pictures, with the real detector
on the real NPU, and steers the drone over MAVLink. A second connection plays the pilot, who takes
off, hands over, and writes down what the drone really does.

    wsl bash scripts/sitl.sh 4 0.3          # in a terminal of its own; wind 4 m/s with gusts

    $env:PYTHONPATH='.'
    .venv-npu\\Scripts\\python.exe scripts/drone_sim.py people     # once: cut people out of footage
    .venv-npu\\Scripts\\python.exe scripts/drone_sim.py fly      # all flights, or name some
    .venv-npu\\Scripts\\python.exe scripts/drone_sim.py report

The flights:
  walk      46 s on foot and jogging, with corners, past two other people and behind a hedge
  vanish    the person is gone from one picture to the next, and is back 9 s later
  halt      the person runs away at 4 m/s and stops dead
  back      ... and turns round and walks towards the drone
  hang      the program's loop freezes for 6 s while the drone is moving; the thread that keeps the
            safety rules goes on
  kill      the program is killed while the drone is moving. ArduPilot gives up on it after 3 s,
            its default; in kill1 after 1 s (GUID_TIMEOUT)
  takeover  the pilot takes the drone back, and hands it over again
"""

import argparse
import json
import math
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from keyframe_lab import stage
from keyframe_lab.autopilot import Mavlink
from keyframe_lab.drone import Chase, connect
from keyframe_lab.follow import FollowConfig, LiveFollower
from keyframe_lab.guide import RAD, GuideConfig, Pose, turn

OUT = Path("runs/drone/sim")
PEOPLE = Path("runs/drone/cutouts")
WEIGHTS = "weights/yolo11m-seg_288x512_int8_npu_lean.onnx"
TOOL, PILOT = "tcp:127.0.0.1:5760", "tcp:127.0.0.1:5762"
VIEW, HFOV, HEIGHT, DISTANCE = (1280, 720), 70 * RAD, 8.0, 8.0
DELAY = 0.08  # s from taking a picture until the program gets it
clock = time.perf_counter  # the same in all processes of a computer
FLIGHTS = "walk", "vanish", "halt", "back", "hang", "kill", "kill1", "takeover"

# Who is cut out of which tuning video: (video, person, middle frame)
SOURCES = {"target": ("2.1.3", 7, 2194), "cap": ("1.2.7", 56, 1504), "grey": ("2.1.6", 8, 1629)}
PATHS = {
    "target": stage.Walker(
        *(8, 0),
        [(3, 22, 0, 1.4), (0, 22, 14, 3.0), (0, 34, 14, 1.4), (2, 34, 0, 1.4), (0, 20, -10, 2.5)],
    ),
    "straight": stage.Walker(8, 0, [(3, 58, 0, 3.0)]),
    "halt": stage.Walker(8, 0, [(3, 48, 0, 4.0)]),
    "back": stage.Walker(8, 0, [(3, 48, 0, 4.0), (0, 8, 0, 1.4)]),
    "cap": stage.Walker(26, 1.3, [(0, 0, 1.3, 1.3)]),
    "grey": stage.Walker(31.5, -6, [(24, 31.5, 18, 1.3)]),
}
HEDGE = (26.5, 13.2, 3.0, 2.5)  # north, east, width, height
EVENT = 13.0  # s: when something goes wrong


def path(flight):
    """The way of the person to follow."""
    return PATHS["target" if flight == "walk" else flight if flight in PATHS else "straight"]


# ---------------------------------------------------------------------- the simulated camera
class Scene:
    def __init__(self, flight):
        self.stage = stage.Stage(stage.meadow(), 140, HFOV, VIEW)
        self.flight = flight
        self.people = {k: list(np.load(PEOPLE / f"{k}.npz")["pictures"]) for k in SOURCES}
        self.hedge = [stage.hedge(*HEDGE[2:])]

    def target(self, t):
        return path(self.flight).at(t)

    def there(self, t):
        """Is the person to follow in the world at all?"""
        return not (self.flight == "vanish" and EVENT <= t < 22)

    def things(self, t):
        def walker(name, path):
            n, e, walked = path
            return stage.Thing(n, e, self.people[name], beat=walked / 1.4 * 30)

        out = [walker("target", self.target(t))] if self.there(t) else []
        if self.flight == "walk":
            out += [walker("cap", PATHS["cap"].at(t)), walker("grey", PATHS["grey"].at(t))]
            out.append(stage.Thing(*HEDGE[:2], self.hedge, HEDGE[3]))
        return out

    def look(self, pose, t):
        return self.stage.look(pose, self.things(t))


class SimCamera:
    """30 pictures per second, each delivered `DELAY` after it was taken; only the newest is kept."""

    def __init__(self, scene, drone, start, seconds):
        self.scene, self.drone, self.start, self.stop = scene, drone, start, start + seconds
        self.ready, self.last = threading.Condition(), None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for k in range(10**9):
            taken = self.start + k / 30
            if taken > self.stop:
                break
            wait = taken + 0.045 - clock()  # by then the telemetry of that moment has arrived
            if wait < -0.02:
                continue
            time.sleep(max(wait, 0))
            pose = self.drone.pose(taken)
            picture = self.scene.look(pose, taken - self.start)
            time.sleep(max(taken + DELAY - clock(), 0))
            with self.ready:
                self.last = picture, taken, pose
                self.ready.notify()
        with self.ready:
            self.last = None, None, None
            self.ready.notify()

    def __iter__(self):
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.last is not None)
                item, self.last = self.last, None
            if item[0] is None:
                return
            yield item


def steer(a):
    """The program under test. Runs in a process of its own."""
    import cv2

    from keyframe_lab.ort_seg import OrtSegmenter

    cv2.setNumThreads(2)
    scene = Scene(a.flight)
    seg = OrtSegmenter(WEIGHTS, "npu", threads=1)
    seg.warmup(np.zeros((VIEW[1], VIEW[0], 3), np.uint8))
    follower = LiveFollower(seg, FollowConfig(every=3))
    guide = {k: json.loads(v) for k, v in (e.split("=") for e in a.guide)}
    cfg = GuideConfig(hfov=HFOV, distance=DISTANCE, **guide)
    with connect(TOOL) as drone, open(a.log, "w") as log:
        while not drone.samples:
            time.sleep(0.05)
        print("ready", flush=True)
        start = float(sys.stdin.readline())
        chase = Chase(follower, VIEW, cfg, drone, steer=True)
        first = True
        for picture, taken, pose in SimCamera(scene, drone, start, a.seconds):
            t, begun = taken - start, clock()
            if first:
                n, e, _ = scene.target(t)
                x, feet, _ = scene.stage.project(pose, n, e)
                head = scene.stage.project(pose, n, e, stage.TALL)[1]
                half = (feet - head) / 5
                out, command = chase.start(picture, (x - half, head, x + half, feet), taken)
                first = False
            else:
                out, command = chase.step(picture, taken, clock())
            if a.flight == "hang" and EVENT <= t < EVENT + 0.05:
                time.sleep(6)
            c = command
            row = dict(
                t=t,
                pose=[pose.pan, pose.tilt, pose.north, pose.east, pose.height],
                state=c.state,
                follow=out.state,
                box=out.box,
                called=out.called,
                command=[c.pan_rate, c.tilt_rate, c.north, c.east],
                distance=chase.guide.seen.distance,
                ms=(clock() - begun) * 1e3,
                sent=drone.sent,
            )
            log.write(json.dumps(row, default=float) + "\n")
            log.flush()
    follower.close()


# ---------------------------------------------------------------------- the pilot
class Pilot(Mavlink):
    """Uses the second connection by hand: arms, takes off, switches modes, and takes notes."""

    def __init__(self):
        super().__init__(PILOT)
        self.notes, self.acks, self.said = [], {}, []
        self.start = math.inf

    def ready(self):  # the pilot gives no steering commands
        # Sticks in the middle: hold height and place. Throttle down on the ground, or it won't arm.
        throttle = 1500 if self.flying else 1000
        self.wire.mav.rc_channels_override_send(1, 1, 1500, 1500, throttle, 1500, 0, 0, 0, 0)
        return False

    def hear(self, m):
        super().hear(m)
        kind = m.get_type()
        if kind == "COMMAND_ACK":
            self.acks[m.command] = m.result
        elif kind == "STATUSTEXT":
            self.said.append(m.text)
        elif kind == "LOCAL_POSITION_NED" and self.yaw is not None:
            t = clock() - self.start
            if t > -2:
                self.notes.append([t, m.x, m.y, -m.z, m.vx, m.vy, self.yaw, self.tilt, self.mode])

    def order(self, what, *numbers):
        self.acks.pop(what, None)
        self._command(what, *numbers)
        until = clock() + 1
        while clock() < until and what not in self.acks:
            time.sleep(0.02)
        return self.acks.get(what) == 0

    def set(self, name, value):
        w = self.wire
        w.mav.param_set_send(1, 1, name.encode(), value, self.mav.MAV_PARAM_TYPE_REAL32)

    def switch(self, mode):
        custom = self.mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        number = getattr(self.mav, f"COPTER_MODE_{mode}")
        return self.order(self.mav.MAV_CMD_DO_SET_MODE, custom, number)

    def take_off(self):
        m, until = self.mav, clock() + 120
        while not self.flying or self.pose().height < 1:
            assert clock() < until, f"it does not take off: {self.said[-6:]}"
            if self.switch("GUIDED") and self.order(m.MAV_CMD_COMPONENT_ARM_DISARM, 1):
                time.sleep(0.5)
                if self.order(m.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, HEIGHT):
                    time.sleep(3)
            time.sleep(0.5)
        while self.pose().height < HEIGHT - 0.15:
            time.sleep(0.1)

    def go_home(self):
        """Back to the start, facing north with the camera on the person's first place."""
        m = self.mav
        assert self.switch("GUIDED")
        until, tilt = clock() + 60, -math.atan2(HEIGHT - 0.85, 8.0)
        while clock() < until:
            self.wire.mav.set_position_target_local_ned_send(
                *(0, 1, 1, m.MAV_FRAME_LOCAL_NED, 0b100111111000),
                *(0, 0, -HEIGHT, 0, 0, 0, 0, 0, 0, 0.0, 0),
            )
            nan = float("nan")
            self._command(m.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW, tilt / RAD, 0, nan, nan)
            time.sleep(0.25)
            p = self.pose()
            near = math.hypot(p.north, p.east) < 0.3 and abs(turn(p.pan)) < 0.03
            if near and abs(p.tilt - tilt) < 0.02 and abs(p.height - HEIGHT) < 0.3:
                break
        assert self.switch("LOITER")
        time.sleep(1)


def fly(a):
    OUT.mkdir(parents=True, exist_ok=True)
    seconds = dict(walk=48, vanish=32, takeover=30)
    with Pilot() as pilot:
        while not pilot.samples:
            time.sleep(0.1)
        if not pilot.flying:
            pilot.take_off()
        for flight in a.flights:
            pilot.set("GUID_TIMEOUT", 1 if flight == "kill1" else 3)
            pilot.go_home()
            log, long = OUT / f"{flight}{a.tag}.jsonl", seconds.get(flight, 26)
            program = subprocess.Popen(
                [sys.executable, __file__, "steer", flight, str(log), str(long), *a.guide],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE if a.quiet else None,
                text=True,
            )
            while (line := program.stdout.readline()) and "ready" not in line:
                pass
            pilot.notes, pilot.start = [], clock() + 1.0
            program.stdin.write(f"{pilot.start}\n")
            program.stdin.flush()
            _until(pilot.start + 1)
            assert pilot.switch("GUIDED")  # the handover
            if flight.startswith("kill"):
                _until(pilot.start + EVENT)
                program.kill()
            elif flight == "takeover":
                _until(pilot.start + EVENT)
                assert pilot.switch("LOITER")
                _until(pilot.start + 19)
                assert pilot.switch("GUIDED")
            _until(pilot.start + long)
            program.communicate()
            (OUT / f"{flight}{a.tag}_drone.json").write_text(json.dumps(pilot.notes))
            print(f"{flight}: {summary(flight, a.tag)}", flush=True)
        pilot.switch("LAND" if a.land else "LOITER")


def _until(t):
    time.sleep(max(t - clock(), 0))


# ---------------------------------------------------------------------- what happened
def track(flight, tag=""):
    """Per picture: time, state, distance over the ground, angle between camera and person."""
    rows = [json.loads(v) for v in (OUT / f"{flight}{tag}.jsonl").open()]
    lens = stage.Stage(np.zeros((2, 2, 3), np.uint8), 1, HFOV, VIEW)
    for r in rows:
        pose = Pose(*r["pose"])
        n, e, _ = path(flight).at(r["t"])
        x, y, z = lens.project(pose, n, e, 0.85)
        r["true_distance"] = math.hypot(n - pose.north, e - pose.east)
        r["off"] = math.hypot(x - VIEW[0] / 2, y - VIEW[1] / 2) if z > 0 else math.inf
        r["seen"] = (
            z > 0 and abs(x - VIEW[0] / 2) < VIEW[0] / 2 and abs(y - VIEW[1] / 2) < VIEW[1] / 2
        )
        x0, y0, x1, y1 = r["box"]
        r["right"] = x0 - 5 <= x <= x1 + 5 and y0 - 5 <= y <= y1 + 5
    return rows


def summary(flight, tag=""):
    rows = track(flight, tag)
    notes = json.loads((OUT / f"{flight}{tag}_drone.json").read_text())
    t = np.array([v[0] for v in notes])
    speed = np.hypot([v[4] for v in notes], [v[5] for v in notes])
    out = dict(pictures=len(rows))
    late = [r for r in rows if r["t"] > 6]
    if flight == "walk":
        out |= dict(
            in_view=np.mean([r["seen"] for r in late]),
            off_px=np.median([r["off"] for r in late]),
            distance=[
                float(v) for v in np.percentile([r["true_distance"] for r in late], [5, 50, 95])
            ],
            right=np.mean([r["right"] for r in late if r["follow"] != "lost"]),
            step_ms=[float(v) for v in np.percentile([r["ms"] for r in late], [50, 95])],
            calls=np.mean([r["called"] for r in late]),
            states={
                s: sum(r["state"] == s for r in rows) for s in ("follow", "hold", "search", "stop")
            },
        )
    elif flight in ("halt", "back"):
        far = {k: [r["true_distance"] for r in rows if (r["t"] > EVENT) == k] for k in (0, 1)}
        out |= dict(
            speed_before=speed[(t > EVENT - 1) & (t < EVENT)].mean(),
            behind=np.median(far[0][-30:]),
            nearest=min(far[1]),
            right=np.mean([r["right"] for r in late if r["follow"] != "lost"]),
        )
    else:
        hover = 0.3  # m/s: slower counts as stopped, the wind never leaves it quite still
        place = np.array([v[1:3] for v in notes])
        first = np.searchsorted(t, EVENT)
        assert (speed[first:] < hover).any(), f"{flight}: the drone never stopped"
        stop = first + int(np.argmax(speed[first:] < hover))
        out |= dict(
            speed_before=speed[(t > EVENT - 1) & (t < EVENT)].mean(),
            stopped_after_s=t[stop] - EVENT,
            metres=np.hypot(*(place[stop] - place[first])),
        )
        if flight in ("vanish", "takeover", "hang"):
            end = [r for r in rows if r["t"] > rows[-1]["t"] - 3]
            out["follows_again"] = np.mean([r["right"] and r["state"] == "follow" for r in end])
            out["distance_at_end"] = np.median([r["true_distance"] for r in end])
        if flight == "takeover":
            a, b = (next(r["sent"] for r in rows if r["t"] > s) for s in (13.5, 18.5))
            out["commands_while_the_pilot_flew"] = b - a

    def short(v):
        if isinstance(v, list):
            return [short(x) for x in v]
        return v if isinstance(v, dict) else round(float(v), 3)

    return {k: short(v) for k, v in out.items()}


WORDS = {
    "vanish": "The person vanishes",
    "hang": "The program's loop freezes",
    "kill": "The program is killed",
    "kill1": "The program is killed, `GUID_TIMEOUT` 1 s",
    "takeover": "The pilot takes over",
}


def report(a):
    """Print the summaries. --out also archives them, with five positions per second."""
    out = {}
    for f, tag in ((f, tag) for tag in a.tag for f in FLIGHTS):
        if not (OUT / f"{f}{tag}_drone.json").exists():
            continue
        name = f + tag
        out[name] = dict(words=WORDS[f]) if f in WORDS else {}
        out[name] |= summary(f, tag)
        print(name, json.dumps(out[name]))
        out[name]["columns"] = [
            "s",
            "drone north",
            "drone east",
            "person north",
            "person east",
            "state",
        ]
        out[name]["track"] = [
            [round(v, 2) for v in (r["t"], *r["pose"][2:4], *path(f).at(r["t"])[:2])] + [r["state"]]
            for r in track(f, tag)[::6]
        ]
    if a.out:
        rows = json.dumps(out, indent=1)
        a.out.write_text(re.sub(r"\n\s{4,}", " ", rows) + "\n")  # one line per position


# ---------------------------------------------------------------------- people for the scene
def people(a):
    """Cut walking people out of Okutama-Action's tuning videos (CC BY-NC-SA 3.0; not published)."""
    from keyframe_lab import okutama
    from keyframe_lab.ort_seg import OrtSegmenter

    seg = OrtSegmenter(WEIGHTS, "npu", threads=2)
    PEOPLE.mkdir(parents=True, exist_ok=True)
    for name, (video, who, middle) in SOURCES.items():
        boxes = okutama.tracks("train", video, okutama.length("train", video))[who]
        cuts = []
        for i, f in okutama.frames("train", video, middle - 24, middle + 25):
            x0, y0, x1, y1 = boxes[i]
            cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, y1 - y0
            top, low = int(max(cy - h, 0)), int(min(cy + h, f.shape[0]))
            half = int((low - top) * 8 / 9)
            region = int(max(cx - half, 0)), top, int(min(cx + half, f.shape[1])), low
            near = [
                d
                for d in seg.instances(f, region, 0.4)
                if abs((d.box[0] + d.box[2]) / 2 - cx) < 0.4 * h
                and abs((d.box[1] + d.box[3]) / 2 - cy) < 0.4 * h
            ]
            if near:
                cuts.append(stage.cut_out(f, max(near, key=lambda d: d.score)))
        h, w = max(c.shape[0] for c in cuts), max(c.shape[1] for c in cuts)
        canvas = np.zeros((len(cuts), h, w, 4), np.uint8)  # all with their feet in the same place
        for c, z in zip(cuts, canvas):
            x = (w - c.shape[1]) // 2
            z[h - c.shape[0] :, x : x + c.shape[1]] = c
        np.savez_compressed(PEOPLE / f"{name}.npz", pictures=canvas)
        print(name, canvas.shape)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("people")
    q = sub.add_parser("fly")
    q.add_argument("flights", nargs="*", default=list(FLIGHTS), help=" ".join(FLIGHTS))
    q.add_argument("--tag", default="", help="appended to the names of the logs")
    q.add_argument("--guide", nargs="*", default=[], help="settings of the guide, distance=10")
    q.add_argument("--land", action="store_true", help="at the end")
    q.add_argument("--quiet", action="store_true")
    q = sub.add_parser("steer", help="used by fly")
    q.add_argument("flight")
    q.add_argument("log")
    q.add_argument("seconds", type=float)
    q.add_argument("guide", nargs="*")
    q = sub.add_parser("report")
    q.add_argument("--tag", nargs="*", default=[""])
    q.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.action == "fly" and (unknown := set(a.flights) - set(FLIGHTS)):
        p.error(f"no such flight: {' '.join(sorted(unknown))}")
    {"people": people, "fly": fly, "steer": steer, "report": report}[a.action](a)


if __name__ == "__main__":
    main()
