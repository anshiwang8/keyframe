"""keyframe_lab.uav123 on a tiny fake copy of the dataset layout."""

import cv2
import numpy as np
import pytest

from keyframe_lab.uav123 import clips, split

ROW = (
    "struct('name','{n}','path','d:\\data_seq\\UAV123\\{s}\\','startFrame',{a},"
    "'endFrame',{b},'nz',6,'ext','jpg','init_rect', [0,0,0,0]),...\n"
)


@pytest.fixture
def root(tmp_path):
    rows = [("person1", "person1", 1, 3), ("person2", "person2", 1, 6)]
    rows += [("person2_1", "person2", 1, 3), ("person2_2", "person2", 4, 6)]
    rows += [("person3_s", "person3_s", 1, 3), ("car1", "car1", 1, 3), ("group1", "group1", 1, 3)]
    (tmp_path / "anno").mkdir()
    text = "".join(ROW.format(n=n, s=s, a=a, b=b) for n, s, a, b in rows)
    (tmp_path / "anno/UAV123__configSeqs.m").write_text(text)
    for n, s, a, b in rows:
        lines = ["11,21,30,40"] * (b - a) + ["NaN,NaN,NaN,NaN"]
        (tmp_path / f"anno/anno__UAV123__{n}.txt").write_text("\n".join(lines) + "\n")
        (tmp_path / f"anno/anno__UAV123__att__{n}.txt").write_text("0,1\n")
        (tmp_path / "seq" / s).mkdir(parents=True, exist_ok=True)
        for i in range(a, b + 1):
            img = np.full((8, 8, 3), i * 20, np.uint8)
            cv2.imwrite(str(tmp_path / "seq" / s / f"{i:06d}.jpg"), img)
    return tmp_path


def test_real_people_clips_only_and_parts_replace_the_whole_flight(root):
    found = {c.name: c for c in clips(root)}
    assert set(found) == {"person1", "person2_1", "person2_2", "group1"}
    c = found["person2_2"]
    assert (c.scene, c.first, c.last, len(c)) == ("person2", 4, 6, 3)
    b = c.boxes()
    assert b[0].tolist() == [10, 20, 40, 60] and np.isnan(b[2]).all()
    assert [int(f.mean().round()) for f in c.frames()] == [80, 100, 120]
    assert len(list(c.frames(2))) == 2


def test_split_keeps_every_flight_on_one_side(root):
    dev, test = split(clips(root))
    assert {c.scene for c in dev}.isdisjoint({c.scene for c in test})
    assert len(dev) + len(test) == 4
