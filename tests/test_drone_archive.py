"""Every table of docs/drone/README.md, recomputed from the archived results."""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import drone_loop  # noqa: E402
import follow_slow  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/drone"
README = (DOCS / "README.md").read_text(encoding="utf-8")
WORDS = " ".join(README.split())
FRONT = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
NAMES = {
    "YOLO11n, whole picture": "n",
    "YOLO11n, zoomed": "n-zoom",
    "YOLO11m, zoomed": "m-zoom",
    "Keyframe, waits for the detector": "wait",
    "Keyframe live": "live",
}
FULL = {
    "YOLO11n, whole picture, every picture": "full1@n",
    "YOLO11n, zoomed, every picture": "zoom1@n",
    "YOLO11m, whole picture, every picture": "full1",
    "YOLO11m, zoomed, every picture": "zoom1",
    "YOLO11m, whole picture, every third": "full3",
    "Keyframe with YOLO11m, zoomed, every third": "zoom3",
    "Keyframe with YOLO11m, zoomed, every sixth": "zoom6",
    "Keyframe with YOLO11n, zoomed, every third": "zoom3@n",
}
SPEEDS = (1, 2, 4, 8)


def table(header):
    """{first cell: other cells} of the table whose header row starts with `header`."""
    lines = README.splitlines()
    (start,) = [i for i, x in enumerate(lines) if x.startswith(f"| {header} |")]
    rows = {}
    for x in lines[start + 2 :]:
        if not x.startswith("|"):
            break
        first, *rest = (c.strip().replace("**", "") for c in x.strip().strip("|").split("|"))
        rows[first] = rest
    return rows


def says(cell, *values):
    """The numbers written in a cell are `values`, rounded to the digits given there."""
    written = re.findall(r"[+\-−]?\d+(?:\.\d+)?", cell.replace(",", ""))
    assert len(written) == len(values), (cell, values)
    for text, v in zip(written, values):
        digits = len(text.partition(".")[2])
        got = float(text.replace("−", "-"))
        assert got == pytest.approx(v, abs=0.5 * 10**-digits + 1e-6), (cell, values)


def quoted(pattern, text=WORDS):
    """The numbers of the only place in the text that matches."""
    (found,) = re.findall(pattern, text)
    return found if isinstance(found, str) else " ".join(found)


def loop(name, everybody=False):
    rows = drone_loop.load(DOCS / name)
    return [r for r in rows if r["feet"] or everybody]


def mean(rows, pipeline, slow, key):
    some = [r[key] for r in rows if r["pipeline"] == pipeline and r["slow"] == slow]
    assert some
    return 100 * np.mean(some)


SLOW = follow_slow.load(DOCS / "slow.jsonl")
with (DOCS / "per_clip.csv").open() as _f:
    CLIPS = [r for r in csv.DictReader(_f) if r["part"] == "held-out"]
TIMES = {r["config"]: r for r in map(json.loads, (DOCS / "timing.jsonl").open())}


def on_target(config):
    return {r["clip"]: 100 * float(r["on_target"]) for r in CLIPS if r["setting"] == config}


def over_flights(a, b):
    """Mean difference between two settings, with a 95% range from resampling flights."""
    flight = {r["clip"]: r["flight"] for r in CLIPS}
    names = sorted(set(flight.values()))
    d = {g: [a[c] - b[c] for c in a if flight[c] == g] for g in names}
    total, size = (np.array([f(d[g]) for g in names]) for f in (sum, len))
    pick = np.random.default_rng(0).integers(0, len(names), (20000, len(names)))
    lo, hi = np.percentile(total[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])
    return total.sum() / size.sum(), lo, hi


def test_recorded_flights_on_slower_computers():
    assert len({r["clip"] for r in SLOW}) == 31
    shown = table("Newest estimate on the person")
    assert set(shown) == set(NAMES)
    for name, cells in shown.items():
        for slow, cell in zip(SPEEDS, cells):
            says(cell, mean(SLOW, NAMES[name], slow, "now"))
    span = r"([\d.]+) points \(([−\d.]+) to ([\d.]+)\)"
    for other, where in (
        ("wait", f"waiting follower, live gained {span} at 4× and {span} at 8×"),
        ("n-zoom", f"zoomed YOLO11n it gained {span} and {span}"),
    ):
        values = [follow_slow.difference(SLOW, s, "live", other)[:3] for s in (4, 8)]
        says(quoted(where), *(100 * v for three in values for v in three))
    now = {(r["clip"], r["slow"]): 100 * r["now"] for r in SLOW if r["pipeline"] == "live"}
    says(
        quoted(r"right person only (\d+)% and (\d+)% of the time"),
        now["group1_3", 4],
        now["group2_2", 8],
    )
    others = {(r["pipeline"], r["clip"], r["slow"]): 100 * r["now"] for r in SLOW}
    says(
        quoted(r"YOLO11n reached (\d+)% in the first, the waiting follower (\d+)% in the second"),
        others["n-zoom", "group1_3", 4],
        others["wait", "group2_2", 8],
    )
    everybody = [r["now"] for r in SLOW if r["clip"] == "person21"]
    assert max(everybody) < 0.5  # "every tracker fails"


@pytest.mark.parametrize(
    "header, key", [("In the picture", "view"), ("Tracker on the person", "right")]
)
def test_steered_cameras(header, key):
    rows = loop("loop.jsonl")
    scenes = {(r["video"], r["person"], r["start"]) for r in rows}
    says(quoted(r"(\d+) held-out scenes of 6 to 20 seconds"), len(scenes))
    shown = table(header)
    assert set(shown) == set(NAMES)
    for name, cells in shown.items():
        for slow, cell in zip(SPEEDS, cells):
            says(cell, mean(rows, NAMES[name], slow, key))


def test_live_against_the_others():
    rows = loop("loop.jsonl")
    for name, cells in table("Live against").items():
        for slow, cell in zip(SPEEDS, cells):
            text = drone_loop.difference(rows, slow, "live", NAMES[name], keys=("view",))
            says(cell, *(float(v) for v in re.findall(r"[+-][\d.]+", text)))
    says(
        quoted(r"than live, ([\d.]+)% against ([\d.]+)%"),
        mean(rows, "n-zoom", 4, "view"),
        mean(rows, "live", 4, "view"),
    )

    says(
        quoted(r"on the right person more often, ([\d.]+)% against ([\d.]+)%"),
        mean(rows, "n-zoom", 4, "right"),
        mean(rows, "live", 4, "right"),
    )
    all_scenes = loop("loop.jsonl", everybody=True)
    says(
        quoted(r"live keeps (\d+)% in the picture at 8×, the zoomed YOLO11n (\d+)%"),
        *(mean(all_scenes, p, 8, "view") for p in ("live", "n-zoom")),
    )
    says(
        quoted(r"At 4× the zoomed YOLO11n stays ahead, (\d+)% against (\d+)%"),
        *(mean(all_scenes, p, 4, "view") for p in ("n-zoom", "live")),
    )

    def gone(pipeline, slow):
        return sum(r["gone"] for r in rows if (r["pipeline"], r["slow"]) == (pipeline, slow))

    where = (
        r"in (\d+) of the \d+ scenes at full speed, (\d+) at 4× and (\d+) at 8×, "
        r"the zoomed YOLO11n in (\d+), (\d+) and (\d+)"
    )
    says(quoted(where), *(gone(p, s) for p in ("live", "n-zoom") for s in (1, 4, 8)))
    # "The range excludes zero", "level", "ahead"
    side = {}
    for slow in SPEEDS:
        text = drone_loop.difference(rows, slow, "live", "n-zoom", keys=("view",))
        _, low, high = (float(v) for v in re.findall(r"[+-][\d.]+", text))
        side[slow] = "ahead" if low > 0 else "behind" if high < 0 else "level"
    assert side == {1: "level", 2: "ahead", 4: "behind", 8: "ahead"}
    says(
        quoted(r"somebody else (\d+)% of the time at full speed and (\d+)% at 8×"),
        *(mean(rows, "live", s, "wrong") for s in (1, 8)),
    )
    beside = [r["view"] for r in rows if r["pipeline"] == "live" and r["wrong"] > 0.05]
    says(quoted(r"still in the picture (\d+)% of the time"), 100 * np.mean(beside))


def test_steered_cameras_over_a_video_link():
    rows = loop("loop_link.jsonl")
    shown = table("Video link with 0.3 s of delay")
    assert set(shown) == set(NAMES)
    for name, cells in shown.items():
        for key, cell in zip(("view", "framed", "right"), cells):
            says(cell, mean(rows, NAMES[name], 1, key))
    says(
        quoted(
            r"labels in place of a tracker and 0\.3 s of delay, people stayed in the picture ([\d.]+)%"
        ),
        mean(rows, "labels", 1, "view"),
    )


def test_every_picture_of_the_recorded_flights():
    shown = table("31 held-out clips, 30,691 pictures")
    assert set(shown) == set(FULL)
    for name, cells in shown.items():
        some = [r for r in CLIPS if r["setting"] == FULL[name]]
        assert len(some) == 31 and sum(int(r["frames"]) for r in some) == 30691
        m = {
            k: np.mean([float(r[k]) for r in some])
            for k in ("on_target", "lost", "calls_per_frame")
        }
        says(cells[0], 100 * m["on_target"])
        says(cells[1], 100 * m["lost"])
        says(cells[2], m["calls_per_frame"])
        t = TIMES.get(FULL[name])
        if t:
            says(cells[3], t["cpu_ms"])
            says(cells[4], t["wall_ms"])
    span = r"([\d.]+) points \(([−\d.]+) to ([\d.]+)\)"
    ours, small, large = (on_target(c) for c in ("zoom3", "zoom1@n", "zoom1"))
    lead = over_flights(ours, small)
    says(quoted(f"it is {span} ahead of the zoomed YOLO11n"), *lead)
    assert abs(lead[1]) < 0.1  # "The range touches zero"
    says(quoted(f"It is {span} behind YOLO11m"), *over_flights(large, ours))
    saved = lambda other, key: 100 * (1 - TIMES["zoom3"][key] / TIMES[other][key])  # noqa: E731
    says(
        quoted(r"with (\d+)% less CPU time and (\d+)% less processing time"),
        saved("zoom1@n", "cpu_ms"),
        saved("zoom1@n", "wall_ms"),
    )
    says(quoted(r"for (\d+)% less processing time"), saved("zoom1", "wall_ms"))


def test_simulated_flights():
    flights = json.loads((DOCS / "sim.json").read_text())
    for name, (seconds, metres) in table("What happens at 3 m/s").items():
        (f,) = [f for f in flights.values() if f.get("words") == name]
        says(seconds, f["stopped_after_s"])
        says(metres, f["metres"])
    walk = flights["walk"]
    low, middle, high = walk["distance"]
    kept = r"kept ([\d.]+) m of distance \(90% of the time ([\d.]+) to ([\d.]+) m\)"
    found = re.findall(kept, WORDS)
    assert len(found) == 2
    for numbers in found:
        says(" ".join(numbers), middle, low, high)
    says(quoted(r"in the picture ([\d.]+)% of the time\. A step"), 100 * walk["in_view"])
    assert walk["right"] > 0.99 and flights["takeover"]["commands_while_the_pilot_flew"] == 0
    for name in ("vanish", "hang", "takeover"):
        assert flights[name]["follows_again"] > 0.99
    # the runner who stops dead, or turns round
    shown = table("Somebody runs away at 4 m/s and")
    for (_, cells), name in zip(shown.items(), ("halt", "back"), strict=True):
        says(cells[0], flights[name]["nearest"])
        says(cells[1], flights[f"{name}_norule"]["nearest"])
        assert flights[name]["speed_before"] == pytest.approx(4, abs=0.3)
        assert flights[name]["right"] > 0.99
    behind, nearest = flights["halt"]["behind"], flights["halt"]["nearest"]
    says(quoted(r"running at 4 m/s it stayed ([\d.]+) m back instead of 8"), behind)
    closest = r"stopped dead, it came no closer than ([\d.]+) m; when they turned round and walked "
    for page in (WORDS, FRONT):
        numbers = quoted(closest + r"towards it, ([\d.]+) m", page)
        says(numbers, nearest, flights["back"]["nearest"])


def test_the_front_page_repeats_the_same_numbers():
    rows = loop("loop.jsonl")
    says(
        quoted(r"was on the person ([\d.]+)% of the time at ([\d.]+) ms per picture", FRONT),
        np.mean(list(on_target("zoom3").values())),
        TIMES["zoom3"]["wall_ms"],
    )
    says(
        quoted(r"same zoom on every picture reached ([\d.]+)% at ([\d.]+) ms", FRONT),
        np.mean(list(on_target("zoom1@n").values())),
        TIMES["zoom1@n"]["wall_ms"],
    )
    says(
        quoted(
            r"knew where the person was (\d+)% of the time\. Waiting for each detection gave (\d+)%, "
            r"the zoomed YOLO11n (\d+)%",
            FRONT,
        ),
        *(mean(SLOW, p, 4, "now") for p in ("live", "wait", "n-zoom")),
    )
    says(
        quoted(r"kept people in the picture (\d+)% of the time, the zoomed YOLO11n (\d+)%", FRONT),
        *(mean(rows, p, 8, "view") for p in ("live", "n-zoom")),
    )
    says(
        quoted(r"that YOLO11n was better, (\d+)% against (\d+)%", FRONT),
        *(mean(rows, p, 4, "view") for p in ("n-zoom", "live")),
    )
    flights = json.loads((DOCS / "sim.json").read_text())
    says(
        quoted(r"was killed, it took ([\d.]+) seconds and (\d+) m", FRONT),
        flights["kill"]["stopped_after_s"],
        flights["kill"]["metres"],
    )
    for name in ("vanish", "hang", "takeover"):  # "within about two seconds"
        assert flights[name]["stopped_after_s"] < 2.25
