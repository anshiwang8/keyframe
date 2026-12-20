"""Motion must be measured on the frame pair that each flow step actually crossed."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from scripts.motion_diagnosis import add_motion, load_pairs, measure  # noqa: E402


def square(x, size=20):
    m = np.zeros((120, 400), bool)
    m[40 : 40 + size, x : x + size] = True
    return m


def csv(path, strides=((1, 0), (2, 1)), seq="a", edit=None):
    rows = [
        dict(seq=seq, stride=s, off=o, method=m, t=t, key=t % 3 == 0, iou=0.5 + 0.1 * (m != "plain"))
        for s, o in strides
        for m in ("plain", "compact", "compact_w21")
        for t in range(6)
    ]  # fmt: skip
    d = pd.DataFrame(rows)
    (d if edit is None else edit(d)).to_csv(path, index=False)
    return path


def test_measure():
    shift, change, outside = measure(square(50), square(60))
    assert shift == pytest.approx(10)
    assert change == pytest.approx(1 - 200 / 600)
    assert outside == 0  # the box has a margin of at least 16 px
    assert measure(square(50), square(200))[2] == 1
    assert np.isnan(measure(square(50), np.zeros((120, 400), bool))).all()


def test_motion_uses_the_pair_the_step_crossed(tmp_path):
    xs = np.cumsum([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])  # step into frame t moves t px
    gt = {"a": np.stack([square(x) for x in xs])}
    d = add_motion(load_pairs(csv(tmp_path / "f.csv"), ["a"]), gt)
    assert sorted(d[d.stride == 1].t) == [1, 2, 4, 5]  # one- and two-step frames, no keys
    for r in d.itertuples():
        assert (r.start, r.end) == (r.off + (r.t - 1) * r.stride, r.off + r.t * r.stride)
        assert r.shift == pytest.approx(xs[r.end] - xs[r.start])
    by = d.set_index(["stride", "t"])
    assert by.loc[(1, 2), "shift"] == pytest.approx(2)  # frames 1 -> 2
    assert by.loc[(2, 4), "shift"] == pytest.approx(8 + 9)  # frames 7 -> 9
    assert by.loc[(1, 1), "group"] == "slow" and by.loc[(2, 4), "group"] == "fast"
    assert np.allclose(d.gain, 0.1)


def test_bad_inputs_are_rejected(tmp_path):
    path = tmp_path / "f.csv"
    with pytest.raises(FileNotFoundError):
        load_pairs(path, ["a"])
    with pytest.raises(ValueError, match="clips differ"):
        load_pairs(csv(path), ["b"])
    with pytest.raises(ValueError, match="repeated rows"):
        load_pairs(csv(path, edit=lambda d: pd.concat([d, d.iloc[1:2]])), ["a"])
    with pytest.raises(ValueError, match="lack one"):
        load_pairs(csv(path, edit=lambda d: d.drop(index=1)), ["a"])
