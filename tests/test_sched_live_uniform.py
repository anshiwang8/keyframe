"""Fractional controls must use counts alone and preserve cadence after a retry."""

import numpy as np

from keyframe_lab.eff import EffChained, EffPipeline
from keyframe_lab.models import SegResult
from keyframe_lab.schedule import Table, replay
from scripts.sched_live_uniform import choose_gaps, live_cadence


def table(frames=13):
    shape = (frames, 8)
    return Table(
        seq="synthetic",
        scored=np.ones(frames, bool),
        key_iou=np.zeros(frames),
        key_nonempty=np.ones(frames, bool),
        iou=np.zeros(shape),
        agree=np.ones(shape),
        nonempty=np.ones(shape, bool),
        feats=np.zeros((*shape, 1)),
    )


def test_gap_selected_by_count_only():
    tab = table()
    grid = range(3000, 3301, 50)
    picked = list(choose_gaps([tab], {"low": 4}, grid))
    tab.iou[:] = tab.key_iou[:] = np.nan
    tab.agree[:] = 0
    assert list(choose_gaps([tab], {"low": 4}, grid)) == picked
    assert picked[0]["offline_calls"] == 4
    assert picked[0]["gap"] == 3.2  # 3.15, 3.20, 3.25 and 3.30 all yield four calls


def test_half_frame_ties_can_achieve_a_count_the_grid_misses():
    # The 6th interval ends at 15.5 (rounds up), the 18th at 46.5 (rounds down).
    tables = [table(16), table(47)]
    near = [sum(replay(t, g).calls for t in tables) for g in (2.583, 2.584)]
    assert near == [26, 24]
    (choice,) = choose_gaps(tables, {"high": 25}, grid=[2583, 2584])
    assert choice["gap"] == 31 / 12


def test_fractional_cadence_with_lost_mask():
    tab = table()
    tab.key_nonempty[2] = False
    frames = np.zeros((tab.T, 64, 80, 3), dtype=np.uint8)
    frames[2] = 255

    def detect(frame):
        return SegResult(frame[:, :, 0] == 0, 0)

    pipe = EffPipeline(detect, EffChained(n=3, retry_empty=True))
    masks, keys, retries = live_cadence(pipe, frames, 2.5)
    expected = replay(tab, 2.5)
    assert len(masks) == tab.T
    assert keys == expected.keys == [0, 2, 3, 5, 8, 10, 12]
    assert retries == expected.retries == [3]
