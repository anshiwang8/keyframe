"""Follow one person with the camera of a drone. The command-line tool.

    python -m keyframe_lab.drone clip.mp4 --box 600 300 660 460 --out followed.mp4
    python -m keyframe_lab.drone 0                                        # webcam: click on a person
    python -m keyframe_lab.drone rtsp://192.168.42.1/live --link anafi:192.168.42.1
    python -m keyframe_lab.drone udp://:5600 --link udp:0.0.0.0:14550 --steer

It shows whom it follows and what it would tell the drone. Without --steer it only asks a linked
drone for its telemetry. With it, the pilot still takes off and hands over: see autopilot.py for
the rules.

Keys: click on a person to follow them, space to choose again, q to quit. For an ANAFI, which has no
guided mode: with --steer, g hands over and takes back.
"""

from __future__ import annotations

import argparse
import csv
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .follow import LOST, FollowConfig, Follower, LiveFollower
from .guide import FOLLOW, RAD, Guide, GuideConfig, Pose, turned

WEIGHTS = "weights/yolo11m-seg_288x512_int8_npu_lean.onnx"
COLORS = {
    "follow": (90, 220, 90),
    "hold": (0, 200, 255),
    "search": (0, 120, 255),
    "stop": (60, 60, 230),
}


class Chase:
    """Follower, guide and drone, one camera picture at a time."""

    def __init__(self, follower, size, cfg: GuideConfig | None = None, drone=None, steer=False):
        """size: (width, height) of the pictures. drone: an autopilot.Link; without one the
        camera is taken to stand still. steer: send commands, instead of only returning them."""
        self.follower, self.size = follower, size
        self.cfg = cfg or GuideConfig()
        self.drone, self.steer = drone, steer
        self.guide = self.pose = self.taken = None

    def _pose(self, t=None):
        return Pose() if self.drone is None else self.drone.pose(t)

    def start(self, frame, box, taken):
        """Follow the person in `box` from now on. taken: when the picture was taken (s)."""
        cfg = self.cfg if self.drone is not None else replace(self.cfg, distance=None)
        self.guide = Guide(self.size, cfg)
        self.pose, self.taken = self._pose(taken), taken
        out = self.follower.start(frame, box)
        return out, self._decide(out, taken, taken)

    def step(self, frame, taken, now=None):
        """The next picture. now: when it is processed, by the same clock as `taken`.
        Returns (follow.Follow, guide.Command)."""
        pose = self._pose(taken)
        hint = turned(self.pose, pose, self.guide.f, self.size) if self.drone else None
        out = self.follower.step(frame, hint=hint, dt=taken - self.taken)
        self.pose, self.taken = pose, taken
        return out, self._decide(out, taken, taken if now is None else now)

    def _decide(self, out, taken, now):
        command = self.guide.update(out, taken, self.pose, now, self._pose())
        if self.steer and self.drone is not None:
            self.drone.send(command)
        return command


class Newest:
    """A live camera, read on a thread that keeps only the newest picture. Working through old
    ones would add their age to every reaction."""

    def __init__(self, source, delay=0.0):
        """delay: seconds from the moment a picture is taken until it arrives here."""
        self.capture, self.delay = cv2.VideoCapture(source), delay
        if not self.capture.isOpened():
            raise RuntimeError(f"cannot open {source}")
        self.ready, self.last, self.done = threading.Condition(), None, False
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while not self.done:
            ok, frame = self.capture.read()
            with self.ready:
                self.done |= not ok
                if ok:
                    self.last = frame, time.perf_counter() - self.delay
                self.ready.notify()

    def __iter__(self):
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.last is not None or self.done, timeout=5)
                if self.last is None:
                    return
                item, self.last = self.last, None
            yield item

    def close(self):
        self.done = True
        self.thread.join(timeout=2)
        self.capture.release()


class Recording:
    """A video file, picture by picture, on its own clock."""

    def __init__(self, path):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"cannot open {path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0

    def __iter__(self):
        k = 0
        while True:
            ok, frame = self.capture.read()
            if not ok:
                return
            yield frame, k / self.fps
            k += 1

    def close(self):
        self.capture.release()


def draw(frame, out, command, guide):
    """The picture with the followed person, the state, and the commands as arrows."""
    view, color = frame.copy(), COLORS[command.state]
    s = max(frame.shape[1] / 1280, 0.5)
    if out.patch is not None:
        m = out.mask()
        view[m] = (0.55 * view[m] + 0.45 * np.array(color)).astype(np.uint8)
    if out.state != LOST:
        x0, y0, x1, y1 = (int(v) for v in out.box)
        cv2.rectangle(view, (x0, y0), (x1, y1), color, max(int(2 * s), 1), cv2.LINE_AA)
    h, w = view.shape[:2]
    middle = w // 2, h // 2
    cv2.drawMarker(view, middle, (255, 255, 255), cv2.MARKER_CROSS, int(22 * s), 1, cv2.LINE_AA)
    tip = (
        int(w / 2 + command.pan_rate / RAD * 6 * s),
        int(h / 2 - command.tilt_rate / RAD * 6 * s),
    )
    cv2.arrowedLine(view, middle, tip, color, max(int(3 * s), 1), cv2.LINE_AA, tipLength=0.2)
    lines = [
        f"{command.state}   {100 * out.confidence:.0f}%",
        f"turn {command.pan_rate / RAD:+5.1f} deg/s   tilt {command.tilt_rate / RAD:+5.1f} deg/s",
    ]
    if guide.cfg.distance is not None and guide.seen.distance is not None:
        speed = float(np.hypot(command.north, command.east))
        lines.append(f"distance {guide.seen.distance:4.1f} m   speed {speed:3.1f} m/s")
    high = int((14 + 26 * len(lines)) * s)
    view[:high, : int(410 * s)] = (0.4 * view[:high, : int(410 * s)]).astype(np.uint8)
    for k, text in enumerate(lines):
        at = int(14 * s), int((28 + 26 * k) * s)
        cv2.putText(view, text, at, 0, 0.65 * s, (255, 255, 255), 1, cv2.LINE_AA)
    return view


class Window:
    """Shows the pictures and lets somebody click on a person."""

    NAME = "Keyframe"

    def __init__(self):
        self.click = None
        cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.NAME, self._mouse)

    def _mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click = x, y

    def show(self, view):
        """Returns the key that was pressed, or ''."""
        cv2.imshow(self.NAME, view)
        key = cv2.waitKey(1)
        return chr(key & 255) if key >= 0 else ""

    def taken(self):
        click, self.click = self.click, None
        return click


def connect(link, **options):
    from .autopilot import Anafi, Mavlink

    kind, _, address = link.partition(":")
    return Anafi(address, **options) if kind == "anafi" else Mavlink(link, **options)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("source", help="video file, webcam number, or address of a live stream")
    p.add_argument("--box", type=float, nargs=4, help="person to follow in the first picture")
    p.add_argument("--start", type=float, default=0, help="s into a recording")
    p.add_argument("--weights", default=WEIGHTS)
    p.add_argument("--device", default="npu", choices=("npu", "dml", "cpu"))
    p.add_argument("--every", type=int, default=3, help="pictures between two detections")
    p.add_argument("--wait", action="store_true", help="wait for the detector in every step")
    p.add_argument("--hfov", type=float, default=70, help="horizontal field of view, degrees")
    p.add_argument("--delay", type=float, default=0.0, help="age of a live picture on arrival, s")
    p.add_argument("--distance", type=float, default=8, help="m to keep over the ground, 0: hover")
    p.add_argument("--max-speed", type=float, default=5, help="m/s")
    p.add_argument("--fence", type=float, default=60, help="m around the place of the handover")
    p.add_argument("--link", help="drone: MAVLink address like udp:0.0.0.0:14550, or anafi:IP")
    p.add_argument("--steer", action="store_true", help="send commands to the drone")
    p.add_argument("--out", type=Path, help="write the annotated video")
    p.add_argument("--log", type=Path, help="write positions and commands as CSV")
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args(argv)
    if a.steer and not a.link:
        p.error("--steer needs a --link")
    if a.link and Path(a.source).is_file():
        p.error("a drone cannot be steered by a recording")
    if a.no_window and not a.box:
        p.error("--no-window needs a --box")

    from .ort_seg import OrtSegmenter

    recorded = Path(a.source).is_file()
    source = int(a.source) if a.source.isdigit() else a.source
    camera = Recording(source) if recorded else Newest(source, a.delay)
    seg = OrtSegmenter(a.weights, a.device, threads=2)
    follower = (Follower if a.wait or recorded else LiveFollower)(seg, FollowConfig(every=a.every))
    cfg = GuideConfig(hfov=a.hfov * RAD, distance=a.distance or None, max_speed=a.max_speed)
    drone = connect(a.link, fence=a.fence) if a.link else None
    try:
        if drone is not None:
            drone.__enter__()
            wait_for(drone)
        loop(a, camera, follower, cfg, drone, seg)
    finally:
        if drone is not None:
            drone.__exit__()
        camera.close()
        if hasattr(follower, "close"):
            follower.close()


def wait_for(drone, seconds=15):
    """Until the drone has told where it is."""
    until = time.perf_counter() + seconds
    while not drone.samples:
        if time.perf_counter() > until:
            raise RuntimeError("the drone does not report its position")
        time.sleep(0.05)


def loop(a, camera, follower, cfg, drone, seg):
    look = getattr(follower, "rest", lambda: None)  # before using its detector for something else
    window = None if a.no_window else Window()
    chase = video = log = None
    box, recorded = a.box, isinstance(camera, Recording)
    for frame, taken in camera:
        if recorded and taken < a.start:
            continue
        h, w = frame.shape[:2]
        if box is None:  # nobody chosen yet
            view, found = frame.copy(), seg.instances(frame, None, 0.4)
            for i in found:
                x0, y0, x1, y1 = (int(v) for v in i.box)
                cv2.rectangle(view, (x0, y0), (x1, y1), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(view, "click on the person to follow", (16, 32), 0, 0.8, (255, 255, 255), 2)
            click = window.taken()
            if window.show(view) == "q":
                break
            if click:
                box = nearest(found, click)
            continue
        if chase is None:
            chase = Chase(follower, (w, h), cfg, drone, a.steer)
            out, command = chase.start(frame, box, taken)
        else:
            out, command = chase.step(frame, taken, None if recorded else time.perf_counter())
        if a.log:
            if log is None:
                file = a.log.open("w", newline="")
                log = csv.writer(file)
                log.writerow("t state confidence turn tilt north east x0 y0 x1 y1 detector".split())
            c = command
            rates = [round(v / RAD, 2) for v in (c.pan_rate, c.tilt_rate)]
            speeds = [round(v, 2) for v in (c.north, c.east)]
            where = [round(v, 1) for v in out.box]
            log.writerow(
                [round(taken, 3), c.state, round(out.confidence, 2), *rates, *speeds, *where]
                + [int(out.called)]
            )
        if not (a.out or window):
            continue
        view = draw(frame, out, command, chase.guide)
        if a.out:
            if video is None:
                rate = camera.fps if recorded else 30
                a.out.parent.mkdir(parents=True, exist_ok=True)
                video = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), rate, (w, h))
            video.write(view)
        if window:
            key = window.show(view)
            click = window.taken()
            if key == "q":
                break
            if key == "g" and a.steer and hasattr(drone, "engage"):
                drone.release() if drone.engaged else drone.engage()
            if key == " " or click:
                look()
                box = nearest(seg.instances(frame, None, 0.4), click) if click else None
                chase = None
    if video is not None:
        video.release()
    if log is not None:
        file.close()
    if chase is not None and drone is not None and command.state == FOLLOW and a.steer:
        print("stopped: the drone hovers in place")


def nearest(found, click):
    """Box of the detection that was clicked on, or None."""
    x, y = click
    inside = [i.box for i in found if i.box[0] <= x <= i.box[2] and i.box[1] <= y <= i.box[3]]
    return min(inside, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)


if __name__ == "__main__":
    main()
