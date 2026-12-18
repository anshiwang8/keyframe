"""The delayed DP target: the oracle must be optimal and the price search must terminate."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("sklearn")

from scripts.deadline_train import GAP, fit_oracle_price, oracle_calls  # noqa: E402


def table(seed, frames):
    rng = np.random.default_rng(seed)
    iou = 0.9 - np.cumsum(rng.uniform(0, 0.08, (frames, GAP + 1)), axis=1)
    for k in range(frames):  # ages past the end of the clip do not exist
        iou[k, frames - k :] = np.nan
    return SimpleNamespace(T=frames, iou=iou)


def objective(tab, keys, price):
    """Every later frame shows the chain started before it; a call helps the next frame."""
    total, last = 0.0, 0
    for t in range(1, tab.T):
        total += tab.iou[last, t - last]
        if t in keys:
            total -= price
            last = t
    return total


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("price", (0.02, 0.1, 0.3))
def test_oracle_matches_brute_force(seed, price):
    tab = table(seed, 10)
    best = max(
        objective(tab, {t for t, b in enumerate(bits, 1) if b}, price)
        for bits in product((0, 1), repeat=tab.T - 1)
    )
    assert objective(tab, set(oracle_calls(tab, price)), price) == pytest.approx(best)


def test_forced_gap_and_price_fit():
    tabs = [table(s, 60) for s in range(5)]
    forced = oracle_calls(tabs[0], 1e9)
    assert forced == list(range(0, 60, GAP))
    rates = [sum(len(oracle_calls(t, p)) for t in tabs) for p in (0.0, 0.05, 0.2, 1.0)]
    assert rates == sorted(rates, reverse=True)
    price, rate = fit_oracle_price(tabs)
    assert rate == pytest.approx(0.25, abs=0.02)
    assert rate == sum(len(oracle_calls(t, price)) for t in tabs) / 300
