"""The whole chain on a drawn world: camera, detector, follower, guide, drone. And the tool."""

import csv
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from keyframe_lab import drone as tool
from keyframe_lab import okutama, stage
from keyframe_lab.autopilot import Link
from keyframe_lab.follow import LOCKED, FollowConfig, LiveFollower
from keyframe_lab.guide import FOLLOW, RAD, SEARCH, Guide, GuideConfig, Pose, Rates, Turning, turned
from keyframe_lab.ort_seg import Instance

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import drone_loop  # noqa: E402
import drone_sim  # noqa: E402

VIEW, HFOV = (640, 360), 70 * RAD


@pytest.fixture(scope="module")
def world():
    return stage.Stage(stage.meadow(60, 20), 60, HFOV, VIEW)


def person(color=(40, 40, 215), seed=1):
    """BGRA picture of a patterned, person-sized shape."""
    rng = np.random.default_rng(seed)
    cloth = cv2.GaussianBlur(rng.normal(0, 70, (120, 40, 3)).astype(np.float32), (0, 0), 2)
    out = np.clip(cloth + np.array(color, np.float32), 0, 255).astype(np.uint8)
    shape = np.zeros((120, 40), np.uint8)
    cv2.ellipse(shape, (20, 60), (19, 59), 0, 0, 360, 255, -1)
    return np.dstack([out, shape])


class RedDetector:
    """Finds red things in the part of the picture it is shown."""

    in_hw = (288, 512)

    def __init__(self, *_, **__):
        self.calls = 0

    def instances(self, frame, region=None, conf=None):
        self.calls += 1
        x0, y0, x1, y1 = region or (0, 0, frame.shape[1], frame.shape[0])
        b, g, r = (c.astype(np.int16) for c in cv2.split(frame[y0:y1, x0:x1]))
        red = (r > g + 35) & (r > b + 35)
        red = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(red)
        out = []
        for x, y, w, h, area in stats[1:n]:
            if area > 40:
                box = tuple(float(v) for v in (x + x0, y + y0, x + x0 + w, y + y0 + h))
                mask = red[y : y + h, x : x + w].astype(bool)
                out.append(Instance(box, 0.9, mask, (int(x + x0), int(y + y0))))
        return out


# ------------------------------------------------------------------ the drawn world
def test_things_are_drawn_where_the_geometry_says(world):
    pose = Pose(0.4, -40 * RAD, 1.0, -2.0, 8.0)
    n, e = 1 + 8 * math.cos(0.5), -2 + 8 * math.sin(0.5)
    picture = world.look(pose, [stage.Thing(n, e, [person()])])
    (found,) = RedDetector().instances(picture)
    x, feet, _ = world.project(pose, n, e)
    head = world.project(pose, n, e, stage.TALL)[1]
    assert found.box[3] == pytest.approx(feet, abs=2) and found.box[1] == pytest.approx(head, abs=2)
    assert (found.box[0] + found.box[2]) / 2 == pytest.approx(x, abs=2)
    pan, tilt = Guide(VIEW, GuideConfig(hfov=HFOV)).direction(x, feet, pose)
    assert pan == pytest.approx(0.5) and tilt == pytest.approx(-math.atan2(8, 8))
    behind = stage.Thing(-10, -2, [person()])
    assert not RedDetector().instances(world.look(pose, [behind]))


def test_a_turn_of_the_camera_moves_the_picture_as_predicted(world):
    a, b = Pose(0.0, -0.7, 0, 0, 8.0), Pose(0.06, -0.66, 0, 0, 8.0)
    before, after = world.look(a), world.look(b)
    H = turned(a, b, world.f, VIEW)
    warped = cv2.warpPerspective(before, H, VIEW)
    inner = (slice(60, -60), slice(80, -80))
    apart = lambda p, q: np.abs(p[inner].astype(float) - q[inner]).mean()  # noqa: E731
    assert apart(warped, after) < 0.35 * apart(before, after)


def test_a_walker_waits_walks_and_arrives():
    w = stage.Walker(0, 0, [(2, 4, 0, 2.0), (1, 4, 3, 1.0)])
    assert w.at(1) == (0, 0, 0) and w.at(3) == (2, 0, 2) and w.at(4.5) == (4, 0, 4)
    assert w.at(99) == (4, 3, 7) and w.ends == 8


def test_the_runner_of_the_simulated_flights_stops_dead_or_turns_round():
    for flight in drone_sim.FLIGHTS:
        assert drone_sim.path(flight).at(0)[:2] == (8, 0)  # where the pilot points the camera
    halt, back, straight = (drone_sim.path(f) for f in ("halt", "back", "vanish"))
    run = [halt.at(t)[0] for t in (12, 13, 14, 20)]
    assert run == pytest.approx([44, 48, 48, 48]) and drone_sim.EVENT == 13
    assert [back.at(t)[0] for t in (13, 14, 20)] == pytest.approx([48, 46.6, 38.2])
    assert straight.at(13)[0] == 38


# ------------------------------------------------------------------ the whole loop
class ToyDrone(Link):
    """A point that turns and flies as told, a little late. Advanced by hand, 30 times a second."""

    def __init__(self):
        self.now = 0.0
        super().__init__(clock=lambda: self.now)
        self.pan = Turning(Rates(0.3, 90 * RAD, 360 * RAD))
        self.tilt = Turning(Rates(0.15, 60 * RAD, 600 * RAD), -45 * RAD)
        self.place, self.speed = np.zeros(2), np.zeros(2)
        self.flying, self.command = True, None
        self.sample(self.here())

    def here(self):
        return Pose(self.pan.angle, self.tilt.angle, *self.place, 8.0)

    def ready(self):
        return self.flying

    def transmit(self, command):
        self.command = command

    def advance(self, dt=1 / 30):
        self.tick()
        c = self.command
        self.pan.advance(c.pan_rate, dt)
        self.tilt.advance(c.tilt_rate, dt)
        self.speed += (np.array([c.north, c.east]) - self.speed) * dt / 0.4
        self.place = self.place + self.speed * dt
        self.now += dt
        self.sample(self.here())


class Later:
    """A detector on a slow computer: its results are handed out four pictures later."""

    def __init__(self):
        self.job = None

    def submit(self, f, *args):
        self.job = [4, f(*args)]

    def poll(self):
        if self.job is None:
            return None
        self.job[0] -= 1
        if self.job[0] > 0:
            return None
        (_, found), self.job = self.job, None
        return found

    def drop(self):
        self.job = None

    def close(self):
        pass


def test_the_drone_follows_a_walker_and_hovers_when_they_are_gone(world):
    path = stage.Walker(8, 0, [(1, 16, 0, 1.6), (0, 16, 8, 1.6)])
    drone, log = ToyDrone(), []
    follower = LiveFollower(RedDetector(), FollowConfig(every=3), worker=Later())
    chase = tool.Chase(follower, VIEW, GuideConfig(hfov=HFOV), drone, steer=True)
    for k in range(18 * 30):
        t = drone.now
        n, e, walked = path.at(t)
        there = t < 12
        people = [stage.Thing(n, e, [person()])] if there else []
        picture = world.look(drone.pose(), people)
        if k == 0:
            x, feet, _ = world.project(drone.pose(), n, e)
            head = world.project(drone.pose(), n, e, stage.TALL)[1]
            out, command = chase.start(picture, (x - 12, head, x + 12, feet), t)
        else:
            out, command = chase.step(picture, t)
        drone.advance()
        far = math.hypot(n - drone.place[0], e - drone.place[1])
        log.append((t, out.state, command.state, far, float(np.hypot(*drone.speed)), out, there))
    seen = [r for r in log if 3 < r[0] < 12]
    assert all(r[1] == LOCKED and r[2] == FOLLOW for r in seen)
    assert all(abs(r[3] - 8) < 1.2 for r in seen) and max(r[4] for r in seen) > 1.3
    assert log[-1][2] == SEARCH and all(r[4] < 0.1 for r in log if r[0] > 15)


# ------------------------------------------------------------------ the tool
@pytest.fixture
def clip(tmp_path, world):
    """Somebody walks by. -> (video, box in the first picture, boxes in all of them)"""
    path = tmp_path / "clip.avi"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, VIEW)
    pose, boxes = Pose(0, -45 * RAD, 0, 0, 8.0), []
    for k in range(60):
        f = world.look(pose, [stage.Thing(8.5, -2 + 0.06 * k, [person()])])
        boxes.append(RedDetector().instances(f)[0].box)
        video.write(f)
    video.release()
    return path, boxes


@pytest.fixture
def detector(monkeypatch):
    from keyframe_lab import ort_seg

    monkeypatch.setattr(ort_seg, "OrtSegmenter", RedDetector)


def test_the_tool_annotates_a_recording(clip, detector, tmp_path):
    path, boxes = clip
    out, log = tmp_path / "out" / "seen.mp4", tmp_path / "log.csv"
    box = [str(v) for v in boxes[0]]
    tool.main([str(path), "--box", *box, "--out", str(out), "--log", str(log), "--no-window"])
    rows = list(csv.DictReader(log.open()))
    assert len(rows) == 60 and {r["state"] for r in rows} == {"follow"}
    for r, b in list(zip(rows, boxes))[::6]:
        assert float(r["x0"]) == pytest.approx(b[0], abs=6)
        assert float(r["y1"]) == pytest.approx(b[3], abs=6)
    assert float(rows[30]["turn"]) > 0 and float(rows[30]["north"]) == 0  # nothing to fly
    assert sum(int(r["detector"]) for r in rows) <= 25
    seen = cv2.VideoCapture(str(out))
    assert int(seen.get(cv2.CAP_PROP_FRAME_COUNT)) == 60
    ok, first = seen.read()
    assert ok and first.shape == (VIEW[1], VIEW[0], 3)


@pytest.mark.parametrize("steer", [False, True])
def test_the_tool_sends_nothing_unless_told_to(clip, detector, monkeypatch, steer):
    path, boxes = clip
    drone = ToyDrone()
    sent = []
    drone.send = sent.append
    monkeypatch.setattr(tool, "connect", lambda link, **_: drone)
    monkeypatch.setattr(ToyDrone, "ready", lambda self: False)
    box = [str(v) for v in boxes[0]]
    extra = ["--steer"] if steer else []
    # The recording plays a live camera.
    monkeypatch.setattr(tool, "Newest", lambda source, delay: tool.Recording(source[5:]))
    tool.main([f"file:{path}", "--box", *box, "--no-window", "--link", "toy", *extra])
    assert len(sent) == (60 if steer else 0)


def test_the_tool_refuses_what_makes_no_sense(clip, capsys):
    path, _ = clip
    for bad in (["--steer"], ["--no-window"], ["--link", "udp:x"], ["--link", "udp:x", "--steer"]):
        with pytest.raises(SystemExit):
            tool.main([str(path), *bad])
    with pytest.raises(RuntimeError, match="cannot open"):
        tool.Newest("nothing-here.mp4")


def test_a_live_camera_skips_to_the_newest_picture(monkeypatch):
    import threading

    gate = threading.Semaphore(0)

    class Capture:
        k = 0

        def __init__(self, _):
            pass

        def isOpened(self):
            return True

        def read(self):
            gate.acquire(timeout=5)
            self.k += 1
            return self.k < 8, np.full((2, 2), self.k)

        def release(self):
            pass

    monkeypatch.setattr(tool.cv2, "VideoCapture", Capture)
    camera = tool.Newest(0, delay=0.1)
    pictures = iter(camera)
    gate.release()
    assert next(pictures)[0][0, 0] == 1
    gate.release(5)  # five more while nobody looks
    while camera.last is None or camera.last[0][0, 0] < 6:
        pass
    frame, taken = next(pictures)
    assert frame[0, 0] == 6 and 0.1 <= tool.time.perf_counter() - taken < 1
    gate.release(9)
    assert [f[0, 0] for f, _ in pictures] in ([], [7])
    camera.close()


def test_clicking_picks_the_smallest_box_under_the_mouse():
    m = np.ones((1, 1), bool)
    big, small = (
        Instance((0, 0, 100, 100), 0.9, m, (0, 0)),
        Instance((40, 40, 60, 80), 0.9, m, (0, 0)),
    )
    assert tool.nearest([big, small], (50, 50)) == small.box
    assert tool.nearest([big, small], (5, 5)) == big.box and tool.nearest([big], (200, 5)) is None


# ------------------------------------------------------------------ the 4K recordings
def test_okutama_labels_are_shifted_and_cut_into_episodes(tmp_path, monkeypatch):
    folder = tmp_path / "train" / "labels"
    folder.mkdir(parents=True)
    lines = []
    for t in range(700):
        x = 500 + 2 * t
        gone = int(300 <= t < 320)
        lines.append(f'4 {x} 600 {x + 60} 720 {t} {gone} 0 0 "Person" "Walking"')
        lines.append(
            f'5 3000 600 3060 700 {t} 0 0 0 "Person" "{"Sitting" if t > 400 else "Standing"}"'
        )
        if t < 100:
            lines.append(f'6 {x + 30} 600 {x + 90} 720 {t} 0 0 1 "Person" "Walking"')  # touches 4
    (folder / "1.1.1.txt").write_text("\n".join(lines))
    monkeypatch.setitem(okutama.SHIFT, "1.1.1", 22)
    boxes = okutama.tracks("train", "1.1.1", 678, tmp_path)
    assert boxes[4][0].tolist() == [544, 600, 604, 720]  # label 22 belongs to picture 0
    assert np.isnan(boxes[4][280]).all() and not np.isnan(boxes[4][300]).any()
    all_of_them = okutama.episodes(boxes, 678, shortest=5, longest=9)
    four = [(s, e) for who, s, e in all_of_them if who == 4]
    assert four[0] == (78, 278)  # from when nobody touches them until they are out of sight
    assert four[1][0] == 298 and all(e - s <= 270 for s, e in four)
    assert okutama.episodes(boxes, 678, most=2) == okutama.episodes(boxes, 678, most=2)
    assert okutama.on_feet("train", "1.1.1", 5, 0, 370, tmp_path)
    assert not okutama.on_feet("train", "1.1.1", 5, 300, 420, tmp_path)


def test_no_scene_is_dropped_when_the_video_ends_early(tmp_path, monkeypatch):
    """The file promises 60 pictures and holds 50. Two scenes run to its end, one ends before."""
    rng = np.random.default_rng(0)
    ground = cv2.GaussianBlur(rng.integers(0, 255, (800, 1500, 3)).astype(np.uint8), (0, 0), 3)
    cut = person()[..., :3], person()[..., 3] > 0

    def picture(i):
        f = ground.copy()
        f[300:420, 600 + 3 * i : 640 + 3 * i][cut[1]] = cut[0][cut[1]]
        return f

    x = 600 + 3 * np.arange(60)
    box = np.stack([x, np.full(60, 300), x + 40, np.full(60, 420)], 1).astype(float)
    monkeypatch.setattr(okutama, "length", lambda *_: 60)
    monkeypatch.setattr(okutama, "tracks", lambda *_: {7: box})
    monkeypatch.setattr(okutama, "on_feet", lambda *_: True)
    scenes = [(7, 0, 30), (7, 10, 60), (7, 20, 60)]
    monkeypatch.setattr(okutama, "episodes", lambda *_, **__: scenes)
    monkeypatch.setattr(
        okutama, "frames", lambda p, v, a, b: ((i, picture(i)) for i in range(a, min(b, 50)))
    )
    monkeypatch.setattr(drone_loop, "detectors", lambda names: {drone_loop.M: RedDetector()})
    costs = tmp_path / "cost.json"
    costs.write_text('{"wait": [2, 20], "live": [3, 20, 0.3]}')
    monkeypatch.setattr(drone_loop, "COSTS", costs)
    names = ["wait", "live", "labels"]
    a = SimpleNamespace(part="test", pipelines=names, slow=[1.0, 4.0], most=8)
    drone_loop.fly(SimpleNamespace(**vars(a), guide=[], speed=1, link=0.0, out=tmp_path), "9.9.9")
    rows = [r for r in drone_loop.load(tmp_path) if r["video"] == "9.9.9"]
    assert {(r["start"], r["stop"]) for r in rows} == {(0, 30), (10, 60), (20, 60)}
    assert len(rows) == 3 * 3 * 2 and all(r["view"] == 1 and r["right"] == 1 for r in rows)
    assert {r["calls"] for r in rows if r["pipeline"] == "labels"} == {0}
    assert {r["seconds"] for r in rows if r["start"] == 20} == {round(29 / okutama.FPS, 2)}


def test_the_score_of_an_episode():
    second = int(okutama.FPS) + 1
    middle, edge, out = (10.0, 5.0, "r"), (500.0, 100.0, "w"), (900.0, 0.0, "-")
    log = [middle] * second * 6 + [edge] * second * 2 + [out] * second * 2
    log += [(math.nan, math.nan, "r")] * 50  # the person is not in the recording: does not count
    s = drone_loop.summary(log)
    assert (s["view"], s["framed"], s["right"], s["wrong"], s["lost"]) == (0.8, 0.6, 0.6, 0.2, 0.2)
    assert s["away"] == pytest.approx(2, abs=0.05) and s["end"] == 0
    assert s["off"] == pytest.approx(math.hypot(10, 5), abs=1e-3)
