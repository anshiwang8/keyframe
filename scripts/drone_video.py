"""Videos of the drone experiments.

    $env:PYTHONPATH='.'
    $py = '.venv-npu\\Scripts\\python.exe'
    & $py scripts/drone_video.py sim docs/video/drone-sim.mp4 --gif docs/video/drone-sim.gif
    & $py scripts/drone_video.py loop docs/video/drone-loop.mp4 --gif docs/video/drone-loop.gif

`sim` replays the log of a flight of drone_sim.py: pictures are rendered again for the logged poses,
everything drawn on them comes from the log. `loop` flies scenes of drone_loop.py again and shows
what each tracker sees: the scene with the largest gain of live over the zoomed YOLO11n on an 8 times
slower computer, one in the middle, and the one with the largest loss. Needs FFmpeg on the path.
"""

import argparse
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK, FAINT, PAPER, LINE = (28, 30, 33), (105, 110, 118), (250, 250, 248), (214, 216, 218)
STATE = {
    "follow": (38, 150, 88),
    "hold": (222, 160, 20),
    "search": (226, 108, 24),
    "stop": (200, 48, 48),
}
WORDS = {
    "follow": "following",
    "hold": "not seen: hovers",
    "search": "lost: hovers and looks around",
    "stop": "gave up: waits for the pilot",
}
BLUE = (40, 98, 208)
PANELS = {
    "n-zoom": ("YOLO11n, zoomed, every picture", (112, 88, 180)),
    "wait": ("Keyframe, waits for the detector", (226, 108, 24)),
    "live": ("Keyframe live", (38, 150, 88)),
}


def font(size, bold=False):
    for name in (
        ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Page:
    """A PIL canvas that takes OpenCV pictures."""

    def __init__(self, size):
        self.image = Image.new("RGB", size, PAPER)
        self.draw = ImageDraw.Draw(self.image)

    def picture(self, bgr, x, y):
        self.image.paste(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), (x, y))

    def text(self, x, y, words, size=17, color=INK, bold=False, anchor="la"):
        self.draw.text((x, y), words, color, font(size, bold), anchor)

    def tag(self, x, y, words, color, size=16):
        """White words on a colored label. Returns where it ends."""
        w = self.draw.textlength(words, font(size, True))
        self.draw.rounded_rectangle((x, y, x + w + 18, y + size + 11), 5, color)
        self.text(x + 9, y + 3, words, size, (255, 255, 255), True)
        return x + w + 18

    def array(self):
        return np.asarray(self.image)


class Movie:
    """An x264 file, and optionally a GIF of a part of it."""

    def __init__(self, path, size, fps):
        self.path, self.fps = Path(path), fps
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pipe = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
            + ["-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264"]
            + ["-crf", "25", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
            + [str(self.path)],
            stdin=subprocess.PIPE,
        )

    def add(self, rgb):
        self.pipe.stdin.write(rgb.tobytes())

    def close(self, gif=None, start=0, seconds=12, width=800, fps=6, colors=80):
        self.pipe.stdin.close()
        self.pipe.wait()
        if not gif:
            return
        # A soft picture compresses better: the grain of grass is most of a GIF's size.
        cut = ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", str(seconds)]
        cut += ["-i", str(self.path)]
        look = f"fps={fps},gblur=sigma=1.2,scale={width}:-1:flags=lanczos"
        palette = Path(gif).with_suffix(".palette.png")
        subprocess.run(
            [
                *cut,
                "-vf",
                f"{look},select='not(mod(n,9))',tile=3x3",
                "-frames:v",
                "1",
                str(palette),
            ],
            check=True,
        )
        # The lines are thin and the grass is wide: give their colors a place of their own.
        page = Image.open(palette).convert("RGB")
        fixed = [INK, FAINT, PAPER, LINE, BLUE, (255, 255, 255), *STATE.values()]
        fixed += [c for _, c in PANELS.values()]
        kept = page.quantize(colors - len(fixed)).getpalette()[: 3 * (colors - len(fixed))]
        table = Image.new("P", (16, 16))
        everything = [v for c in fixed for v in c] + kept
        table.putpalette(everything + everything[-3:] * (256 - len(everything) // 3))
        table.putdata(range(256))
        table.convert("RGB").save(palette)
        graph = f"[0]{look}[v];[v][1]paletteuse=dither=none:diff_mode=rectangle"
        subprocess.run([*cut, "-i", str(palette), "-lavfi", graph, str(gif)], check=True)
        palette.unlink()


# ---------------------------------------------------------------------- the simulated flight
def sim(a):
    import drone_sim as S
    from keyframe_lab.guide import RAD, Pose

    rows = S.track(a.flight)
    scene = S.Scene(a.flight)
    W, H = 1280, 720
    cam, plan = (16, 62, 880, 495), (912, 62, 352, 495)
    low, high = (-10.0, -14.0), (42.0, 23.0)  # north, east of the map's corners
    k = plan[3] / (high[0] - low[0])
    at = lambda n, e: (plan[0] + (e - low[1]) * k, plan[1] + (high[0] - n) * k)  # noqa: E731
    T = np.linalg.inv(scene.stage.texture)
    sx, sy = T[0, 1] / k, T[1, 0] / k
    M = np.float32([[sx, 0, T[0, 1] * low[1] + T[0, 2]], [0, -sy, T[1, 0] * high[0] + T[1, 2]]])
    ground = cv2.warpAffine(
        scene.stage.ground, M, plan[2:], flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP
    )
    ground = (0.55 * ground + 0.45 * 255).astype(np.uint8)
    chart = (64, 604, W - 80, 86)
    t1, most = rows[-1]["t"], 14.0
    X = lambda t: chart[0] + chart[2] * t / t1  # noqa: E731
    Y = lambda d: chart[1] + chart[3] * (1 - min(d, most) / most)  # noqa: E731
    movie = Movie(a.out, (W, H), 30)
    people = [(*scene.target(r["t"])[:2],) for r in rows]
    drone = [tuple(r["pose"][2:4]) for r in rows]
    for i, r in enumerate(rows):
        t, pose, page = r["t"], Pose(*r["pose"]), Page((W, H))
        page.text(
            16,
            12,
            "ArduPilot, in its simulator, follows a person that Keyframe finds",
            25,
            bold=True,
        )
        page.text(17, 42, "What the camera sees (rendered)", 14, FAINT)
        page.text(plan[0], 42, "From above", 14, FAINT)
        view = scene.look(pose, t)
        x0, y0, x1, y1 = (int(v) for v in r["box"])
        color = STATE[r["state"]]
        if r["follow"] != "lost":
            cv2.rectangle(view, (x0, y0), (x1, y1), color[::-1], 3, cv2.LINE_AA)
        cv2.drawMarker(view, (640, 360), (255, 255, 255), cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
        page.picture(cv2.resize(view, cam[2:], interpolation=cv2.INTER_AREA), *cam[:2])
        page.tag(cam[0] + 10, cam[1] + 10, WORDS[r["state"]], color)
        # map
        page.picture(ground, *plan[:2])
        d = page.draw
        if a.flight == "walk":
            n, e, w, _ = S.HEDGE
            d.line([at(n - w / 2, e), at(n + w / 2, e)], (36, 92, 44), 6)
            for name in ("cap", "grey"):
                n, e, _ = S.PATHS[name].at(t)
                x, y = at(n, e)
                d.ellipse((x - 5, y - 5, x + 5, y + 5), (140, 140, 140), (255, 255, 255))
        for trail, c in ((people[: i + 1], STATE["follow"]), (drone[: i + 1], BLUE)):
            if len(trail) > 1:
                d.line([at(*p) for p in trail[::3]] + [at(*trail[-1])], c, 4, "curve")
        x, y = at(pose.north, pose.east)
        wedge = [(x, y)]
        for turn in (-35, 35):
            v = pose.pan + turn * RAD
            wedge.append(at(pose.north + 6 * math.cos(v), pose.east + 6 * math.sin(v)))
        d.line([*wedge, wedge[0]], BLUE, 3)
        d.ellipse((x - 7, y - 7, x + 7, y + 7), BLUE, (255, 255, 255), 2)
        x, y = at(*people[i])
        if scene.there(t):
            d.ellipse((x - 6, y - 6, x + 6, y + 6), STATE["follow"], (255, 255, 255), 2)
        page.text(plan[0] + 10, plan[1] + 8, "drone", 14, BLUE, True)
        page.text(plan[0] + 58, plan[1] + 8, "person", 14, STATE["follow"], True)
        # distance over time
        page.text(16, 574, "Distance over the ground", 15, bold=True)
        page.text(196, 575, f"{r['true_distance']:.1f} m, wanted 8", 15, BLUE)
        for m in (0, 8):
            d.line((chart[0], Y(m), chart[0] + chart[2], Y(m)), LINE if m == 0 else FAINT, 1)
            page.text(chart[0] - 8, Y(m), f"{m} m", 13, FAINT, anchor="rm")
        done = rows[: i + 1]
        for q0, q1 in zip(done[::4], done[4::4]):
            band = STATE[q1["state"]]
            d.rectangle((X(q0["t"]), Y(0) + 3, X(q1["t"]), Y(0) + 9), band)
        if i > 4:
            d.line([(X(q["t"]), Y(q["true_distance"])) for q in done[::3]], BLUE, 4, "curve")
        note = "ArduPilot in its own simulator, gusty wind of 4 m/s. YOLO11m on the NPU, real time."
        page.text(16, 700, note, 13, FAINT)
        page.text(W - 16, 700, "People: Okutama-Action, CC BY-NC-SA 3.0", 13, FAINT, anchor="ra")
        movie.add(page.array())
        if a.still is not None and abs(t - a.still) < 1 / 60:
            page.image.save(Path(a.out).with_suffix(".png"))
    movie.close(a.gif, a.gif_start, a.gif_seconds)
    print(a.out, f"{Path(a.out).stat().st_size / 1e6:.1f} MB")


# ---------------------------------------------------------------------- three steered cameras
def typical(folder, slow, one="live", other="n-zoom"):
    """Scenes for the video by a rule: the largest gain of one tracker over another in keeping the
    person in the picture, one in the middle, and the largest loss."""
    import drone_loop as L

    view = {}
    for r in L.load(folder):
        if r["feet"] and r["slow"] == slow:
            scene = view.setdefault((r["video"], r["person"], r["start"]), {})
            scene[r["pipeline"]] = r["view"]
    order = sorted(view, key=lambda k: (view[k][other] - view[k][one], k))
    why = (
        "Scene 1 of 3: the largest gain of Keyframe live over YOLO11n",
        "Scene 2 of 3: one in the middle",
        "Scene 3 of 3: the largest loss of Keyframe live against YOLO11n",
    )
    places = 0, len(order) // 2, -1
    return {"test/{}/{}/{}".format(*order[i]): words for i, words in zip(places, why)}


def loop(a):
    import drone_loop as L
    from keyframe_lab import okutama
    from keyframe_lab.follow import LOST, Follower, LiveFollower
    from keyframe_lab.guide import GuideConfig
    from keyframe_lab.onboard import Cost, Onboard
    from keyframe_lab.virtual_camera import Flight

    W, H, (vw, vh) = 1280, 720, L.VIEW
    costs = json.loads(L.COSTS.read_text())
    segs = L.detectors(PANELS)
    movie = Movie(a.out, (W, H), 30)
    chosen = dict.fromkeys(a.episode, "") if a.episode else typical(a.run, a.slow)
    for item, why in chosen.items():
        part, video, who, start = item.split("/")
        who, start = int(who), int(start)
        count = okutama.length(part, video)
        boxes = okutama.tracks(part, video, count)
        stop = next(e[2] for e in okutama.episodes(boxes, count) if e[:2] == (who, start))
        flights, last, off = {}, {}, {k: [] for k in PANELS}
        chart = (720, 96, 544, 300)
        seconds = (stop - start) / okutama.FPS
        X = lambda t: chart[0] + chart[2] * t / seconds  # noqa: E731
        Y = lambda d: chart[1] + chart[3] * (1 - min(d, 800) / 800)  # noqa: E731
        for i, f in okutama.frames(part, video, start, stop):
            t, box = (i - start) / okutama.FPS, boxes[who][i]
            page = Page((W, H))
            for k in PANELS:
                if i == start:
                    weights, live, cfg = L.parse(k)
                    follower = (LiveFollower if live else Follower)(segs[weights], cfg)
                    computer = Onboard(follower, Cost(*costs[k]), a.slow)
                    flights[k] = Flight.begin(computer, f, box, L.VIEW, GuideConfig(distance=None))
                    last[k] = None
                else:
                    seen = flights[k].see(f, t)
                    if seen:  # where it believes the person is, in the recording
                        x, y = flights[k].corner
                        b = seen[0].box
                        last[k] = seen[0].state, (b[0] + x, b[1] + y, b[2] + x, b[3] + y)
                x, y = flights[k].camera.corner
                off[k].append(
                    math.hypot((box[0] + box[2] - vw) / 2 - x, (box[1] + box[3] - vh) / 2 - y)
                )
            page.text(
                16, 12, "One person, three trackers, each steering its own camera", 25, bold=True
            )
            page.text(17, 46, "The 4K recording. Each tracker sees only its own frame.", 14, FAINT)
            small, scale = cv2.resize(f, (688, 387), interpolation=cv2.INTER_AREA), 688 / f.shape[1]
            if not np.isnan(box[0]):
                c = tuple(int((box[j] + box[j + 2]) / 2 * scale) for j in (0, 1))
                cv2.circle(small, c, 13, (255, 255, 255), 2, cv2.LINE_AA)
            for k, (_, color) in PANELS.items():
                x, y = flights[k].camera.corner
                p0 = int(x * scale), int(y * scale)
                p1 = int((x + vw) * scale), int((y + vh) * scale)
                cv2.rectangle(small, p0, p1, color[::-1], 3, cv2.LINE_AA)
            page.picture(small, 16, 68)
            d = page.draw
            page.text(
                chart[0], 46, "Distance of the person from the middle of the picture", 14, FAINT
            )
            for m, words in ((0, "0"), (360, "360 px: can be out of the picture"), (800, "800 px")):
                d.line((chart[0], Y(m), chart[0] + chart[2], Y(m)), LINE, 1)
                page.text(chart[0] + 4, Y(m) - 17, words, 12, FAINT)
            for k, (_, color) in PANELS.items():
                pts = [(X(j / okutama.FPS), Y(v)) for j, v in enumerate(off[k]) if v == v]
                if len(pts) > 1:
                    d.line(pts, color, 4, "curve")
            page.text(
                chart[0],
                412,
                f"Onboard computer: {a.slow:g} times slower than the laptop",
                16,
                bold=True,
            )
            page.text(chart[0], 434, "(simulated time, real detections)", 14, FAINT)
            for j, (k, (name, color)) in enumerate(PANELS.items()):
                x0, y0, wide, high = 16 + 446 * j, 494, 356, 200
                x, y = flights[k].camera.corner
                view = f[y : y + vh, x : x + vw].copy()
                if last[k] and last[k][0] != LOST:
                    b = [int(v) for v in np.subtract(last[k][1], (x, y, x, y))]
                    cv2.rectangle(view, tuple(b[:2]), tuple(b[2:]), color[::-1], 5, cv2.LINE_AA)
                small = cv2.resize(view, (wide, high), interpolation=cv2.INTER_AREA)
                page.picture(small, x0, y0)
                d.rectangle((x0, y0 - 28, x0 + wide - 1, y0 - 1), color)
                page.text(x0 + 9, y0 - 26, name, 16, (255, 255, 255), True)
                here = not np.isnan(box[0]) and x < (box[0] + box[2]) / 2 < x + vw
                here = here and y < (box[1] + box[3]) / 2 < y + vh
                gone = last[k] and last[k][0] == LOST
                if gone or not here:
                    words = "lost, searching" if gone else "person out of the picture"
                    page.tag(x0 + 8, y0 + 8, words, STATE["stop"], 15)
            note = (
                f"Okutama-Action {video}, person {who} (Barekatain et al., 2017), CC BY-NC-SA 3.0"
            )
            page.text(W - 16, 700, note, 13, FAINT, anchor="ra")
            page.text(16, 698, why, 15, INK, True)
            movie.add(page.array())
            if a.still is not None and abs(t - a.still) < 0.5 / okutama.FPS:
                page.image.save(Path(a.out).with_suffix(".png"))
    movie.close(a.gif, a.gif_start, a.gif_seconds)
    print(a.out, f"{Path(a.out).stat().st_size / 1e6:.1f} MB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("sim")
    q.add_argument("out")
    q.add_argument("--flight", default="walk")
    q = sub.add_parser("loop")
    q.add_argument("out")
    q.add_argument("--episode", nargs="+", help="part/video/person/first frame; default: `typical`")
    q.add_argument(
        "--run", type=Path, default=Path("runs/drone/test"), help="results to choose from"
    )
    q.add_argument("--slow", type=float, default=8)
    for q in sub.choices.values():
        q.add_argument("--still", type=float, help="also save the picture at this time as PNG")
        q.add_argument("--gif")
        q.add_argument("--gif-start", type=float, default=0)
        q.add_argument("--gif-seconds", type=float, default=12)
    a = p.parse_args()
    {"sim": sim, "loop": loop}[a.action](a)


if __name__ == "__main__":
    main()
