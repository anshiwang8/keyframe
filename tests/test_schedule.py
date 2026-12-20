"""Unit tests for keyframe_lab.schedule: DP oracles vs brute force, replay, targets."""

from __future__ import annotations

import math

import numpy as np
import pytest

from keyframe_lab.eff import EffChained
from keyframe_lab.masks import iou
from keyframe_lab.schedule import (
    NF,
    Table,
    build_table,
    dp_advantage,
    dp_budget,
    dp_lagrange,
    gain_targets,
    replay,
    score_keys,
)
from keyframe_lab.strategies import Oracle


def _clip(T=8, h=64, w=96):
    """Synthetic moving-box clip, same idea as tests/test_eff.py::_clip()."""
    rng = np.random.default_rng(0)
    frames = np.zeros((T, h, w, 3), np.uint8)
    masks = np.zeros((T, h, w), bool)
    for t in range(T):
        frames[t] = rng.integers(0, 30, (h, w, 3))
        frames[t, 20:44, 20 + 2 * t : 50 + 2 * t] = 200
        masks[t, 20:44, 20 + 2 * t : 50 + 2 * t] = True
    return frames, masks


def _random_table(T, G, seed, p_scored=0.8):
    """Table with random IoUs in [0, 1]. NaN where k + d >= T or frame k + d is unscored
    (build_table's conventions; key_iou NaN on unscored frames), nonempty all True."""
    rng = np.random.default_rng(seed)
    scored = rng.random(T) < p_scored
    scored[0] = True
    key_iou = np.where(scored, rng.random(T), np.nan)
    iou_tab = np.full((T, G + 1), np.nan)
    agree = np.full((T, G + 1), np.nan)
    for k in range(T):
        for d in range(1, G + 1):
            t = k + d
            if t < T and scored[t]:
                iou_tab[k, d] = rng.random()
                agree[k, d] = rng.random()
    return Table(
        seq=f"rand{T}_{seed}",
        scored=scored,
        key_iou=key_iou,
        key_nonempty=np.ones(T, bool),
        iou=iou_tab,
        agree=agree,
        nonempty=np.ones((T, G + 1), bool),
        feats=np.zeros((T, G + 1, NF), np.float32),
    )


def _total(tab, keys):
    """Reward of a keyframe set, matching schedule._rewards: key_iou at a keyframe and
    iou[k, d] for the chain from k, both 0 on unscored frames and where the table is NaN.
    Chain frames beyond the table's reach G contribute 0."""
    ks = set(keys)
    tot, k = 0.0, 0
    for t in range(tab.T):
        if t in ks:
            k = t
        if not tab.scored[t]:
            continue
        if k == t:
            tot += np.nan_to_num(tab.key_iou[t])
        elif t - k <= tab.G:
            tot += np.nan_to_num(tab.iou[k, t - k])
    return float(tot)


def _feasible_keys(tab, gmax):
    """Every keyframe set containing 0 with keyframe spacing <= gmax, as `replay` with
    n = gmax produces: a call is forced gmax frames after the last one, so the clip's
    tail after the last keyframe is at most gmax - 1 frames."""
    out = []

    def rec(prefix):
        k = prefix[-1]
        if tab.T - 1 - k <= gmax - 1:
            out.append(tuple(prefix))
        for nxt in range(k + 1, min(k + gmax, tab.T - 1) + 1):
            rec([*prefix, nxt])

    rec([0])
    return out


def _best_over(sets, f):
    """Max of f over a family, -inf when the family is empty."""
    return max((f(ks) for ks in sets), default=-math.inf)


@pytest.mark.parametrize("kind", ["lagrange", "budget"])
@pytest.mark.parametrize("gmax", [4, 3, 2])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("lam", [0.0, 0.3, 1.5])
def test_dp_optima_attain_true_brute_force(seed, lam, gmax, kind):
    """With keyframe spacing <= gmax (tail <= gmax - 1), the DPs return the brute-force
    maximum of total reward minus lam * calls (budget: best over every exact B), and the
    returned keys are legal. gmax = G + 1 = 4 uses the whole table."""
    T, G = 10, 3
    tab = _random_table(T, G, seed)

    def obj(ks):
        return _total(tab, ks) - lam * len(ks)

    feas = _feasible_keys(tab, gmax)
    if kind == "budget":  # exact budgets: lam plays no part, check every B on its own
        for B in range(1, T + 1):
            fb = [ks for ks in feas if len(ks) == B]
            keys, total = dp_budget(tab, B, gmax=gmax)
            if not fb:
                assert keys is None and total == -math.inf
                continue
            assert len(keys) == B and keys[0] == 0
            assert all(b - a <= gmax for a, b in zip(keys, keys[1:]))
            assert T - 1 - keys[-1] <= gmax - 1
            assert total == pytest.approx(_best_over(fb, lambda ks: _total(tab, ks)), abs=1e-9)
            assert _total(tab, keys) == pytest.approx(total, abs=1e-9)
        return
    keys, total = dp_lagrange(tab, lam, gmax=gmax)
    brute = _best_over(feas, obj)
    assert keys is not None
    assert keys[0] == 0 and len(set(keys)) == len(keys)
    assert all(keys[i + 1] - keys[i] <= gmax for i in range(len(keys) - 1))
    assert T - 1 - keys[-1] <= gmax - 1
    assert total == pytest.approx(brute, abs=1e-9)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dp_lagrange_internal_consistency(seed):
    """The keys start at 0, are strictly increasing and distinct, and re-scoring them
    reproduces the returned total to 1e-9."""
    T, G, gmax = 10, 3, 3
    tab = _random_table(T, G, seed)
    for lam in (0.0, 0.3, 1.5):
        keys, total = dp_lagrange(tab, lam, gmax=gmax)
        assert keys[0] == 0 and len(set(keys)) == len(keys)
        assert keys == sorted(keys)
        assert keys[-1] <= T - 1
        obj = _total(tab, keys) - lam * len(keys)
        assert obj == pytest.approx(total, abs=1e-9)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dp_budget_internal_consistency(seed):
    """dp_budget: keys are B distinct ordered frames starting at 0, the reported total
    re-scores exactly to them, and a schedule exists exactly when B calls spaced <= gmax
    can cover the clip (B * gmax >= T)."""
    T, G, gmax = 10, 3, 3
    tab = _random_table(T, G, seed)
    for B in range(1, T + 1):
        keys, total = dp_budget(tab, B, gmax=gmax)
        assert (keys is not None) == (B * gmax >= T), f"B={B}"
        if keys is None:
            assert total == -math.inf
            continue
        assert len(keys) == B and len(set(keys)) == B and keys == sorted(keys)
        assert keys[0] == 0 and keys[-1] <= T - 1
        assert _total(tab, keys) == pytest.approx(total, abs=1e-9)


def test_infeasible_budgets_return_none():
    """Too few calls to cover the clip return (None, -inf): with T=10 and spacing <= 3,
    at least 4 calls are needed (0, 3, 6, 9)."""
    tab = _random_table(10, 3, 0)
    for B in (1, 2, 3):
        keys, total = dp_budget(tab, B, gmax=3)
        assert keys is None and total == -math.inf
    keys, _ = dp_budget(tab, 4, gmax=3)  # e.g. [0, 3, 6, 9] or [0, 2, 5, 8]
    assert len(keys) == 4 and keys[0] == 0 and max(np.diff(keys)) <= 3 and keys[-1] >= 7


def test_replay_integer_n_matches_score_keys():
    tab = _random_table(10, 3, 5)
    for n in (2, 3, 4):
        keys = list(range(0, 10, n))
        r = replay(tab, n=n, retry_empty=False)
        assert r.keys == keys and r.retries == []
        np.testing.assert_allclose(r.ious, score_keys(tab, keys).ious, rtol=0, atol=0)


def test_replay_fractional_n():
    tab = _random_table(12, 3, 6)
    r = replay(tab, n=2.5, retry_empty=False)
    assert r.keys == [round(i * 2.5) for i in range(5)]  # [0, 2, 5, 8, 10], banker's round
    assert r.retries == []
    assert r.calls / tab.T == pytest.approx(1 / 2.5, abs=0.15)


@pytest.mark.parametrize(
    "n,enabled,empty,expected_calls,retries",
    [
        (3, True, [3], [0, 3, 4, 6, 9], [4]),
        (3, True, [3, 6], [0, 3, 4, 6, 7, 9], [4, 7]),
        (3, True, [0], [0, 3, 6, 9], []),
        (3, False, [3], [0, 3, 6, 9], []),
    ],
)
def test_replay_retry_semantics_match_test_eff(n, enabled, empty, expected_calls, retries):
    """Mirror of tests/test_eff.py::test_retry_schedule_and_cached_live_parity on a table:
    'empty detection at frame e' = key_nonempty[e] False and every chain from e empty."""
    tab = _random_table(10, 3, 7)
    tab.key_nonempty[empty] = False
    tab.nonempty[empty, :] = False
    r = replay(tab, n=n, retry_empty=enabled)
    assert r.keys == expected_calls
    assert r.retries == retries


def test_replay_trigger_and_min_gap():
    tab = _random_table(12, 3, 8)
    r = replay(tab, n=5, retry_empty=False, trigger=lambda k, d: d == 2)
    assert r.keys == list(range(0, 12, 2))
    r = replay(tab, n=5, retry_empty=False, min_gap=3, trigger=lambda k, d: True)
    assert r.keys == list(range(0, 12, 3))


def test_gain_targets_one_step():
    tab = _random_table(10, 3, 9)
    g = gain_targets(tab, h=1)
    assert np.all(np.isnan(g[:, 0]))  # d == 0 is undefined
    assert np.all(np.isnan(g[np.arange(10)[:, None] + np.arange(4)[None, :] >= 10]))
    for k in range(10):
        for d in range(1, 4):
            t = k + d
            if t >= 10:
                continue
            if tab.scored[t]:
                exp = np.nan_to_num(tab.key_iou[t]) - np.nan_to_num(tab.iou[k, d])
                assert g[k, d] == pytest.approx(exp, abs=1e-12)
            else:
                assert g[k, d] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("gmax", [4, 3, 2])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("lam", [0.0, 0.3, 1.5])
def test_dp_advantage_policy_matches_dp_lagrange(seed, lam, gmax):
    """'fire iff adv[k, d] > 0' run through replay(n=gmax, retries off) achieves total
    reward - lam * calls equal to dp_lagrange(lam, gmax)'s total (compare totals only:
    ties can put the calls elsewhere). Same gmax on both sides: one definition."""
    T, G = 10, 3
    tab = _random_table(T, G, seed)
    adv = dp_advantage(tab, lam, gmax=gmax)
    # NaN at d = 0 (the keyframe itself) and at d >= gmax (the call is forced)
    assert np.all(np.isnan(adv[:, 0])) and np.all(np.isnan(adv[:, gmax:]))
    r = replay(tab, n=gmax, retry_empty=False, trigger=lambda k, d: adv[k, d] > 0)
    keys, total = dp_lagrange(tab, lam, gmax=gmax)
    assert _total(tab, r.keys) - lam * r.calls == pytest.approx(total, abs=1e-9)
    assert keys[0] == 0  # sanity: the DP's own set starts at frame 0


def test_build_table_matches_live_run():
    """build_table's entries reproduce a live EffChained run frame-by-frame on the same
    clip (masks as both 'heavy' detections and GT), and its feature tensor is sane."""
    frames, masks = _clip(T=8)
    cfg = dict(snap=1e-3, snap_r=4, snap_key=True)
    tab = build_table("syn", frames, masks, masks, EffChained(3, **cfg), None, G=4)
    assert tab.T == 8 and tab.G == 4
    assert tab.feats.shape == (8, 5, NF)
    assert np.isfinite(tab.feats).all()
    # feats[k, d, 0] is since_key: it stores d for every warp the table ran (frame k + d
    # inside the clip) and 0 in the unused past-the-end entries
    ii = np.arange(8)[:, None] + np.arange(5)[None, :]
    inside = ii < 8
    assert (
        tab.feats[..., 0][inside] == np.broadcast_to(np.arange(5)[None, :], (8, 5))[inside]
    ).all()
    assert (tab.feats[..., 0][~inside] == 0).all()
    assert np.array_equal(tab.scored, np.ones(8, bool))  # the GT box is everywhere
    for n in (2, 3):
        live = list(EffChained(n, retry_empty=True, **cfg).run(Oracle(masks, frames=frames)))
        live_keys = [t for t, (_, info) in enumerate(live) if info["keyframe"]]
        live_iou = np.array([iou(m, masks[t]) for t, (m, _) in enumerate(live) if tab.scored[t]])
        r = replay(tab, n=n)
        assert r.keys == live_keys
        np.testing.assert_allclose(r.ious, live_iou, rtol=0, atol=1e-12)
