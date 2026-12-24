"""What runs when nobody asks for anything else."""

import json
from pathlib import Path

import pytest


def test_the_default_is_keyframe_2():
    pytest.importorskip("psutil")  # the runner measures CPU time and memory
    from scripts.run_npu_async import SETTINGS, keyframe2

    specs = json.loads(Path("docs/unseen/specs.json").read_text())
    assert [keyframe2(s) for s in SETTINGS] == specs and keyframe2() == specs[0]
    assert [s["label"] for s in specs] == ["Keyframe 2", "Keyframe 2 fast", "Keyframe 2 live"]
    assert [s["settings"]["every"] for s in specs] == [3, 4, 3]
    assert [bool(s["settings"].get("background")) for s in specs] == [False, False, True]
