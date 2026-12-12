import json
from types import SimpleNamespace

import pytest

from scripts import energy_table
from scripts.bench_pipeline import PowerSampler, write_energy


def test_battery_energy_uses_only_clip_windows(tmp_path, monkeypatch, capsys):
    # Two one-second clips separated by a decode gap. 15 W idle, 20 W in clips.
    samples = [(i / 4, 15 if i < 8 else 20) for i in range(21)]
    samples[14] = (3.5, 100)
    sampler = PowerSampler.__new__(PowerSampler)
    sampler.kind = "wmi"
    sampler.samples = samples
    sampler._stop_wmi = lambda: None
    result = dict(
        label="test",
        round=1,
        windows=[[2, 3], [4, 5]],
        frames=100,
        plugged=False,
        plugged_end=False,
        battery_pct_start=80,
        battery_pct_end=78,
        iou_davis=0.8,
        cpu_cores_busy=1,
        pace_fps=30,
        latency_ms_p50=17,
        latency_ms_p95=42,
        frac_over_frame_interval=0.2,
    )
    args = SimpleNamespace(
        out=str(tmp_path / "energy.json"),
        power="wmi",
        idle=1,
        repeats=1,
        cooldown=0,
        clip="data/DAVIS",
        threads=4,
    )
    write_energy(args, [result], sampler, [(0, 1)])
    with open(args.out) as f:
        row = json.load(f)["results"][0]
    assert row["mj_per_frame_gross"] == pytest.approx(400)
    assert row["mj_per_frame"] == pytest.approx(100)
    monkeypatch.setattr("sys.argv", ["energy_table.py", args.out])
    energy_table.main()
    assert (
        "| test | 1 | 0.8000 | 400 | 100 | 1.00 | 17.0 / 42.0 | 20.0% |" in capsys.readouterr().out
    )
    with open(args.out) as f:
        log = json.load(f)
    log["results"] = [
        dict(row, plugged_end=True),
        dict(row, battery_pct_end=30),
        dict(row, max_sample_gap_s=1.5),
        dict(row, power_w=0),
    ]
    with open(args.out, "w") as f:
        json.dump(log, f)
    energy_table.main()
    assert capsys.readouterr().out.count("Dropped test") == 4


def test_wmi_ignores_invalid_readings():
    sampler = PowerSampler.__new__(PowerSampler)
    sampler.samples = []
    sampler._wmi = SimpleNamespace(stdout=["0", "4294967295", "unknown", "", "19000\n"])
    sampler._wmi_loop()
    assert [w for t, w in sampler.samples] == [19.0]
