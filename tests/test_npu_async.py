import time

import numpy as np

from keyframe_lab.lean import LeanPipeline
from keyframe_lab.npu_async import AsyncKeyframePipeline


class FakeHeavy:
    """Moving square; sleeps like an accelerator call (releases the GIL)."""

    def __init__(self, delay=0.01):
        self.delay, self.calls = delay, 0

    def __call__(self, frame):
        self.calls += 1
        time.sleep(self.delay)
        m = frame[..., 0] > 128

        class R:
            mask = m

        return R()


def clip(t=20, h=64, w=96):
    fr = np.full((t, h, w, 3), 40, np.uint8)
    for i in range(t):
        fr[i, 20:40, 10 + 2 * i : 30 + 2 * i] = 220
    return fr


def test_lookahead_matches_serial():
    fr = clip()
    ser = LeanPipeline(FakeHeavy(0), n=3, preset="ultrafast", scale=1, roi=True)
    want = [ser.step(f)[0] for f in fr]
    heavy = FakeHeavy()
    pipe = AsyncKeyframePipeline(heavy, n=3)
    got = [m for m, _ in pipe.run(iter(fr))]
    pipe.close()
    assert len(got) == len(fr)
    assert heavy.calls == 7  # frames 0, 3, ..., 18
    assert all((a == b).all() for a, b in zip(got, want))


def test_causal_runs_every_frame():
    fr = clip()
    heavy = FakeHeavy(0.005)
    pipe = AsyncKeyframePipeline(heavy, n=3, causal=True)
    out = list(pipe.run(iter(fr)))
    pipe.close()
    assert len(out) == len(fr)
    assert all(m.shape == fr.shape[1:3] for m, _ in out)
    assert heavy.calls >= 2


def test_lookahead_reader_error_raises_instead_of_hanging():
    import threading

    import pytest

    fr = clip()

    def broken():
        yield from fr[:5]
        raise OSError("decode failed")

    pipe = AsyncKeyframePipeline(FakeHeavy(0.001), n=3)
    result = {}

    def consume():
        try:
            list(pipe.run(broken()))
        except Exception as e:  # noqa: BLE001
            result["exc"] = e

    th = threading.Thread(target=consume, daemon=True)
    th.start()
    th.join(timeout=10)
    pipe.close()
    assert not th.is_alive(), "pipeline hung on a reader exception"
    assert isinstance(result.get("exc"), RuntimeError)
    assert isinstance(result["exc"].__cause__, OSError)
    with pytest.raises(RuntimeError):  # and the same through the plain API
        list(AsyncKeyframePipeline(FakeHeavy(0.001), n=3).run(broken()))
