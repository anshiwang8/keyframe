"""Every table of docs/unseen/README.md, recomputed from the archived results."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from keyframe_lab import mots, ytvos
from scripts.energy_ac import summary
from scripts.timing_limit import MOTS as MOTS_TUNING
from scripts.timing_limit import limits
from scripts.unseen_study import RHYTHMS, difference, matched, pooled, score

DOCS = Path(__file__).resolve().parents[1] / "docs/unseen"
README = (DOCS / "README.md").read_text(encoding="utf-8")
WORDS = " ".join(README.split())
ENERGY = [DOCS / f"energy{i}.jsonl" for i in (1, 2, 3)]  # the third ran with the final code
# name in the tables: (method of unseen_study.py, configuration of deadline_bench.py)
NAMES = {
    "YOLO11n every frame": ("YOLO11n every frame", "n_lean"),
    "YOLO11m every frame": ("YOLO11m every frame", "m_lean"),
    "Keyframe balanced": ("Balanced", "kf_balanced"),
    "Keyframe fast": ("Fast", "kf_fast"),
    "Keyframe 2": ("Keyframe 2", "kf2"),
    "Keyframe 2 fast": ("Keyframe 2 fast", "kf2_fast"),
    "Keyframe 2 live": ("Keyframe 2 live", "kf2_live"),
}
SHORT = {
    "YOLO11n": "YOLO11n every frame",
    "YOLO11m": "YOLO11m every frame",
    "balanced": "Balanced",
    "Keyframe 2": "Keyframe 2",
    "fast": "Keyframe 2 fast",
    "live": "Keyframe 2 live",
}


def table(header, text=README):
    """{first cell: other cells} of the table whose header row starts with `header`."""
    lines = text.splitlines()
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
    written = re.findall(r"[+−-]?(?:\d+\.\d+|\.\d+|\d+)", cell.replace(",", ""))
    assert len(written) == len(values), (cell, values)
    for text, v in zip(written, values):
        digits = len(text.partition(".")[2])
        assert float(text.replace("−", "-")) == pytest.approx(v, abs=0.5 * 10**-digits + 1e-6), (
            cell,
            values,
        )


def quoted(pattern):
    """The numbers of the only place in the text that matches."""
    (found,) = re.findall(pattern, WORDS)
    return found


def rows(name):
    return [json.loads(x) for x in (DOCS / f"{name}.jsonl").read_text().splitlines()]


def mean_iou(part, name):
    p = pooled(part, name)
    return p[:, 0].sum() / p[:, 1].sum()


def calls(part, name):
    p = pooled(part, name)
    return p[:, 2].sum() / p[:, 3].sum()


@pytest.fixture(scope="module")
def test():
    return rows("test")


@pytest.fixture(scope="module")
def crowds():
    """The two sequences that were not used for tuning."""
    every = rows("mots")
    assert [r["clip"] for r in every] == ["MOTS20-02", "MOTS20-05", "MOTS20-09", "MOTS20-11"]
    return [r for r in every if r["clip"] not in MOTS_TUNING]


def test_the_test_clips_are_the_reserved_ones(test):
    names = [r["clip"] for r in test]
    kept = json.loads((DOCS / "kept.json").read_text())
    assert len(names) == len(set(names)) == 81 and sum(r["frames"] for r in test) == 11944
    assert sorted(names) == sorted(v for v in kept if ytvos.part_of(v) == "test")
    assert all(kept[v] <= ytvos.MAX_UNLABELED for v in names)
    for r in test:  # every method is scored on the same labelled frames
        frames = {tuple(m["iou"]) for m in r["methods"].values()}
        assert len(frames) == 1 and len(next(iter(frames))) > 0


def test_accuracy_table(test, crowds):
    val = rows("val")
    assert len(val) == 8 and sum(r["frames"] for r in val) == 476
    t = table("Configuration")
    assert list(t) == list(NAMES)
    for name, cells in t.items():
        k = NAMES[name][0]
        says(cells[0], mean_iou(test, k))
        says(cells[1], mean_iou(val, k))
        says(cells[2], mean_iou(crowds, k))
        says(cells[3], calls(test, k))


def test_differences_and_ranges(test):
    t = table("Difference on the 81 new clips")
    for name, cells in t.items():
        a, b = (SHORT[x] for x in name.split(" − "))
        d, lo, hi, better, worse = difference(test, a, b)
        says(cells[0], d)
        says(cells[1], lo, hi)
        says(cells[2], better, worse)
    assert len(t) >= 6


def test_what_each_part_contributes(test, crowds):
    parts = {
        "Edge network": "Keyframe 2 without edge network",
        "Memory": "Keyframe 2 without memory",
        "Zoom": "Keyframe 2 without zoom",
    }
    t = table("Part")
    assert list(t) == list(parts)
    for name, k in parts.items():
        d, lo, hi, *_ = difference(test, k, "Keyframe 2")
        says(t[name][1], d, lo, hi)
        says(t[name][2], mean_iou(crowds, k) - mean_iou(crowds, "Keyframe 2"))


def test_references_with_the_same_help(test, crowds):
    val = rows("val")
    t = table("Memory and zoom, detector on every frame")
    assert list(t) == ["YOLO11n", "YOLO11m"]
    for name, cells in t.items():
        k = f"{name} every frame, with memory and zoom"
        for cell, part in zip(cells, (test, val, crowds), strict=True):
            says(cell, mean_iou(part, k))


def test_live_waits_for_the_detector_only_when_it_must(test):
    for r in test:
        live = r["methods"]["Keyframe 2 live"]
        assert set(live["waits"]) <= set(live["calls"]) and live["waits"][0] == 0
    p = pooled(test, "Keyframe 2 live")
    assert p[:, 4].sum() / p[:, 3].sum() < 0.01


def test_costs():
    s = summary(ENERGY)
    assert (s["blocks"], s["clips"], s["frames"], s["cpu_blocks"]) == (324, 36, 21690, 324)
    t = table("30 fps, plugged in")
    assert list(t) == list(NAMES)
    for name, cells in t.items():
        c = s["configs"][NAMES[name][1]]
        for cell, key in zip(
            cells, ("step_ms", "cpu_ms", "added_w", "p95_ms", "late"), strict=True
        ):
            says(cell, c[key])
    key = {v[0]: v[1] for v in NAMES.values()}
    for name, cells in table("Paired difference over 36 clips").items():
        a, b = (key[SHORT[x]] for x in name.split(" − "))
        for cell, what in zip(cells, ("added_w", "cpu_ms"), strict=True):
            d, lo, hi, _ = s[what][f"{a} - {b}"]
            says(cell, d, lo, hi)
    c = s["configs"]
    both = r"(\d+)% less time, (\d+)% less CPU time and (\d+)% less added power"
    against_n, against_m = re.findall(both, WORDS)
    fast = quoted(r"\*\*Fast\*\* saves (\d+)%, (\d+)% and (\d+)% against YOLO11n")
    for texts, a, b in (
        (against_n, "kf2", "n_lean"),
        (against_m, "kf2", "m_lean"),
        (fast, "kf2_fast", "n_lean"),
    ):
        for text, k in zip(texts, ("step_ms", "cpu_ms", "added_w"), strict=True):
            says(text, 100 * (1 - c[a][k] / c[b][k]))
    less = quoted(r"more accurate everywhere, with (\d+)% less CPU time")
    says(less, 100 * (1 - c["kf2"]["cpu_ms"] / c["kf_balanced"]["cpu_ms"]))
    says(
        quoted(r"it takes (\d+)% less time and a little"),
        100 * (1 - c["kf2_live"]["step_ms"] / c["n_lean"]["step_ms"]),
    )
    live_w, live_cpu = (s[k]["kf2_live - n_lean"] for k in ("added_w", "cpu_ms"))
    assert live_w[2] < 0 < live_cpu[2]  # power is certainly lower, CPU time is not
    live, small = quoted(r"arrive within (\d+) ms, against (\d+) ms")
    says(live, c["kf2_live"]["p95_ms"])
    says(small, c["n_lean"]["p95_ms"])
    t = table("Session")
    assert list(t) == ["1", "2", "3"]
    for path, (busy, *cells) in zip(ENERGY, t.values(), strict=True):
        one = summary([path])
        says(busy, one["background"])
        for cell, k in zip(cells, ("n_lean", "kf2"), strict=True):
            says(cell, *(one["configs"][k][x] for x in ("step_ms", "cpu_ms", "added_w")))


def test_power_with_and_without_the_adjustment():
    s = summary(ENERGY)
    keys = {"Keyframe 2": "kf2", "fast": "kf2_fast", "live": "kf2_live"}
    t = table("Added chip power against YOLO11n")
    assert list(t) == list(keys)
    for name, cells in t.items():
        for cell, x in zip(cells, ("added_w", "raw_w"), strict=True):
            says(cell, *s[x][f"{keys[name]} - n_lean"][:3])
    raw = {k: s["raw_w"][f"{v} - n_lean"] for k, v in keys.items()}
    assert [k for k, v in raw.items() if v[2] < 0] == ["Keyframe 2"]  # as both pages say
    assert all(s["raw_w"][f"{v} - m_lean"][2] < 0 for v in keys.values())
    saved = quoted(r"as measured, they are (\S+) W, (\S+) W and (\S+) W")
    for text, v in zip(saved, keys.values(), strict=True):
        says(text, -s["raw_w"][f"{v} - m_lean"][0])
    busy, slope = quoted(r"kept (\S+) cores busy .*? the turns, (\S+) W per busy core")
    says(busy, s["background"])
    says(slope, s["slope"])


def test_the_final_code_was_timed_and_scored_with_the_same_masks():
    scored = {r["clip"]: r["methods"] for r in rows("val")}
    seen = 0
    for r in rows("energy3"):
        for method, k in NAMES.values() if r["val"] else ():
            want = scored[r["clip"]][method]
            assert r["runs"][k]["iou"] == pytest.approx(list(want["iou"].values()), abs=1.1e-5)
            assert r["runs"][k]["calls"] == len(want["calls"])
            seen += 1
    assert seen == 3 * 8 * len(NAMES)


def test_accuracy_quoted_in_the_text(test, crowds):
    val = rows("val")

    def behind(part, k):
        return mean_iou(part, "Keyframe 2") - mean_iou(part, k)

    davis, crowd = quoted(r"It loses (\S+) on the DAVIS clips, .*? and (\S+) in crowds\.")
    says(davis, behind(val, "Keyframe 2 fast"))
    says(crowd, behind(crowds, "Keyframe 2 fast"))
    most = max(behind(p, "Keyframe 2 live") for p in (test, val, crowds))
    says(quoted(r"It costs up to (\S+) of accuracy"), most)
    says(quoted(r"Live is (\S+) behind Keyframe 2 on the DAVIS"), behind(val, "Keyframe 2 live"))
    k = "Keyframe 2 without edge network"
    own, lo, hi = quoted(r"Keyframe 2 scores (\S+) on them, which is level .*?\((\S+) to (\S+)\)")
    says(own, mean_iou(test, k))
    says(f"{lo} {hi}", *difference(test, k, "YOLO11m every frame")[1:3])
    big = "YOLO11m every frame, with memory and zoom"
    davis, crowd = quoted(r"On DAVIS and in crowds it stays (\S+) and (\S+) behind")
    says(davis, -behind(val, big))
    says(crowd.rstrip("."), -behind(crowds, big))
    looks = sum(len(r["methods"]["Keyframe 2"]["calls"]) for r in test)
    says(quoted(r"in Keyframe 2's (\S+) calls on the new clips"), looks)
    marked = quoted(r"Keyframe 2 marks (\S+)% of the picture and YOLO11m (\S+)%")
    for text, k in zip(marked, ("Keyframe 2", "YOLO11m every frame"), strict=True):
        says(text, 100 * np.mean([v for r in test for v in r["methods"][k]["stray"].values()]))


def test_nobody_stays_on_screen_after_a_cut():
    a = json.loads((DOCS / "cuts.json").read_text())
    t = table("After a cut to a scene without people")
    assert list(t) == list(a["shown"]) and len(t) == 4
    for name, cells in t.items():
        says(cells[0], np.mean(a["shown"][name]))
        says(cells[1], max(a["shown"][name]))
    (cuts,) = {len(v) for v in a["shown"].values()}
    says(quoted(r"at every phase of the rhythm, (\d+) cuts in all"), cuts)
    main = (DOCS.parents[1] / "README.md").read_text(encoding="utf-8")
    assert f"[{cuts} artificial cuts](docs/unseen/README.md#cuts)" in main
    r = a["rule"]
    share, flagged, ordinary = quoted(r"noticed (\S+)% of 20,000 .*? took (\S+) of (\S+) ordinary")
    assert r["cuts"] == 20_000
    says(share, 100 * r["noticed"] / r["cuts"])
    says(flagged, sum(map(len, r["flagged"].values())))
    says(ordinary, r["ordinary"])


def test_the_tables_of_the_main_readme(test, crowds):
    text = (DOCS.parents[1] / "README.md").read_text(encoding="utf-8")
    cost = summary(ENERGY)["configs"]
    t = table("81 new clips for accuracy, 36 clips for cost", text)
    assert len(t) == 5
    for name, cells in t.items():
        method, k = NAMES[re.sub(r" \((small|larger)\)", "", name)]
        says(cells[0], mean_iou(test, method))
        for cell, x in zip(cells[1:], ("step_ms", "cpu_ms", "added_w", "p95_ms"), strict=True):
            says(cell, cost[k][x])
    ((sync, fast),) = re.findall(r"deliver (\S+) and (\S+) of their", " ".join(text.split()))
    says(sync, cost["kf2"]["late"])
    says(fast, cost["kf2_fast"]["late"])
    t = table("Mask IoU | 81 new clips", text)
    assert len(t) == 5
    for name, cells in t.items():
        k = name if name.endswith("with memory and zoom") else NAMES[name][0]
        for cell, part in zip(cells, (test, rows("val"), crowds)):
            says(cell, mean_iou(part, k))
        says(cells[3], calls(test, k))


def test_the_videos_show_the_archived_runs():
    scored = {r["clip"]: r["methods"] for r in rows("val")}
    shown = {}
    for name in ("keyframe2", "keyframe2-more"):
        path = DOCS.parent / "video" / f"{name}.json"
        shown |= {c["seq"]: c for c in json.loads(path.read_text())["clips"]}
    assert shown.keys() == scored.keys()
    for clip, methods in scored.items():
        for k in ("YOLO11n every frame", "YOLO11m every frame", "Keyframe 2"):
            trace, want = shown[clip][k]["trace"], methods[k]
            got = {str(t): v for t, v in enumerate(trace["iou"]) if v is not None}
            assert got == pytest.approx(want["iou"], abs=1.1e-5)
            assert trace["keyframes"] == want["calls"]


def test_the_earlier_versions(test):
    """Per clip: sum of IoU, labelled frames, calls, frames."""
    earlier = json.loads((DOCS / "earlier_versions.json").read_text())

    def total(version, part, method):
        assert len(earlier[version][part]) == dict(test=81, val=8, mots=4)[part]
        return np.sum([c[method] for c in earlier[version][part].values()], 0)

    t = table("Mask IoU")
    final = t.pop("Keyframe 2, final")
    for part, cells in ((test, final[:2]), (rows("mots"), final[2:])):
        says(cells[0], mean_iou(part, "Keyframe 2"))
        says(cells[1], calls(part, "Keyframe 2"))
    names = {
        "YOLO11n every frame": "YOLO11n every frame",
        "YOLO11m every frame": "YOLO11m every frame",
        "Keyframe balanced": "Balanced",
        "First version": "Adaptive",
        "First version without the edge network": "Adaptive without edge network",
    }
    assert list(t) == list(names)
    for name, cells in t.items():
        for part, cell in (("test", cells[:2]), ("mots", cells[2:])):
            x = total("first", part, names[name])
            says(cell[0], x[0] / x[1])
            says(cell[1], x[2] / x[3])
    before, after = quoted(r"moved Keyframe 2 on the 81 clips from (\S+) to (\.\d+)")
    x = total("second", "test", "Keyframe 2")
    says(before, x[0] / x[1])
    says(after, mean_iou(test, "Keyframe 2"))


def test_timed_calls_are_no_better(test):
    t = table("Calls timed by the change of the picture")
    parts = {
        "81 new clips": test,
        "8 DAVIS clips": rows("val"),
        "4 crowd videos": rows("mots"),
    }
    assert list(t) == list(parts)
    for name, part in parts.items():
        says(t[name][0], calls(part, "Timed calls"))
        says(t[name][1], *matched(part, "Timed calls", RHYTHMS))
    by_age, _, gains = limits(json.loads((DOCS / "timing.json").read_text()))
    best, honest = zip(*gains.values())
    most, low, high = quoted(
        r"gains at most (\S+) over .*? the other half, it gains (\S+) to (\S+)\. "
    )
    says(most, max(best))
    says(f"{low} {high}", min(honest), max(honest))


def test_scoring_counts_every_labelled_frame_once():
    y = np.zeros((4, 6), bool)
    y[1:3, 1:4] = True
    half = y.copy()
    half[1] = False
    out = [(half, True, True), (y, False, False), (y, True, False)]
    got = score(out, {0: y, 2: np.zeros_like(y)})
    assert got["iou"] == {0: 0.5} and got["stray"] == {2: 6 / 24}
    assert got["calls"] == [0, 2] and got["waits"] == [0]
    ignore = {0: np.zeros_like(y), 2: y}
    ignore[0][1] = True  # the row the first mask misses
    got = score(out, {0: y, 2: np.zeros_like(y)}, ignore)
    assert got["iou"] == {0: 1.0} and got["stray"] == {2: 0.0}


def encode_rle(mask):
    """COCO's compressed run lengths, written from their definition."""
    flat = np.concatenate([[False], mask.T.ravel()])
    edges = np.flatnonzero(flat[1:] != flat[:-1]).tolist() + [mask.size]
    runs = np.diff([0, *edges]).tolist()
    text = []
    for i, run in enumerate(runs):
        x = run - (runs[i - 2] if i > 2 else 0)
        while True:
            c, x = x & 31, x >> 5
            more = x != (-1 if c & 16 else 0)
            text.append(chr(c + 32 * more + 48))
            if not more:
                break
    return "".join(text)


def test_mots_masks_are_decoded():
    rng = np.random.default_rng(0)
    for shape, p in (((7, 5), 0.5), ((60, 90), 0.02), ((480, 640), 0.3)):
        coarse = rng.random((shape[0] // 3 + 1, shape[1] // 3 + 1)) < p
        mask = np.kron(coarse, np.ones((3, 3), bool))[: shape[0], : shape[1]]
        np.testing.assert_array_equal(mots.decode_rle(encode_rle(mask), *shape), mask)
    with pytest.raises(ValueError):
        mots.decode_rle(encode_rle(mask), 480, 641)


def test_the_split_is_fixed():
    ids = ["0070461469", "00fef116ee", "f39dc2240d", "fbdf2180ee", "abc"]
    assert [ytvos.part_of(v) for v in ids] == ["dev", "dev", "dev", "test", "test"]
    mask = {0: np.array([[1, 1, 0, 0]], bool), 5: np.array([[0, 1, 1, 1]], bool)}
    label = {0: np.array([[1, 1, 0, 0]], bool), 5: np.array([[0, 1, 0, 0]], bool)}
    assert ytvos.unlabeled(mask, label) == pytest.approx(2 / 5)
    with pytest.raises(ValueError):
        ytvos.unlabeled(mask, {0: label[0]})
