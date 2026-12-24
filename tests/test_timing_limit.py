"""The bound on what better timed detector calls could gain."""

import numpy as np
import pytest

from scripts import timing_limit as tl


def test_losses_are_sorted_by_age_and_half():
    labels = {t: np.ones((4, 25), bool) for t in range(0, 40, 5)}

    def run(frames, every):
        """A mask that loses one of 100 pixels with every frame it is carried."""
        for t in range(len(frames)):
            m = np.ones(100, bool)
            m[: t % every] = False
            yield m.reshape(4, 25), t % every == 0, True

    table = tl.losses(lambda f, n: list(run(f, n)), list(range(40)), labels, None)
    assert table.shape == (2, 7, 2)
    # Phase 0 calls on frames 0, 8, .., phase 2 on 2, 10, ..: ages are (t - phase) % 8.
    want = np.zeros((2, 7))
    for start in tl.PHASES:
        for t in labels:
            if t >= start and (t - start) % 8:
                want[int(t >= 17.5), (t - start) % 8 - 1] += 1
    np.testing.assert_array_equal(table[..., 1], want)
    np.testing.assert_allclose(table[..., 0], want * np.arange(1, 8) / 100, atol=1e-4)


def curve(rate, n=10):
    return [[[rate * age * n, n] for age in range(1, 8)]] * 2


def test_the_loss_of_a_rhythm_is_the_mean_over_its_ages():
    np.testing.assert_allclose(
        tl.rhythm_loss(np.array(curve(0.01)[0])), 0.01 * np.arange(8) / 2, atol=1e-9
    )


def test_timing_gains_only_where_clips_differ():
    same = {f"{k}:{i}": curve(0.02) for k in ("dev", "train", "mots") for i in range(3)}
    _, fixed, gains = tl.limits(same)
    assert fixed[2] == pytest.approx(0.02)
    assert all(abs(v) < 1e-6 for g in gains.values() for v in g)
    mixed = {
        f"{k}:{i}": curve((0, 0.04)[i % 2]) for k in ("dev", "train", "mots") for i in range(4)
    }
    _, fixed, gains = tl.limits(mixed)
    assert fixed[2] == pytest.approx(0.02)
    # Half of the clips lose nothing: they need a call on every 8th frame only, which leaves
    # 1/2 - 1/8 calls per frame for the others at an average of 1/4, better than every 3rd.
    best, honest = gains[1 / 4]
    assert best == pytest.approx(honest) and 0.005 < best < 0.02
