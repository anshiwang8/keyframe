# Energy per frame on battery (Stage 6)

Measured with HWiNFO64 logging its sensors every ~108 ms, on battery, Balanced power plan,
screen on, lid open. Same 36 clips. First a 2-minute idle baseline, then each config 3 times,
with the order rotated each round and 20 s of rest between runs, one at a time. Power is
averaged only over the time the pipeline spends inside the clips, so JPEG decoding and model
loading between clips don't count. Net mJ/frame = (mean power - idle power) x time in the clips
/ frames. "Package" is HWiNFO's CPU Package Power (CPU cores, iGPU, NPU and SoC on one chip).
"System" is the battery's discharge rate (HWiNFO "Charge Rate"), which covers the whole laptop,
screen included. The live rows are paced at 30 fps (about 80 s of camera time); the recorded
rows run flat out.

Idle baseline: package 15.3 W, whole system 23.3 W.

| Config (on battery) | runs | ms/frame | IoU | system mJ/frame (net) | package mJ/frame (net) | system W | package W | NPU W | CPU cores |
|---|---|---|---|---|---|---|---|---|---|
| Small (YOLO11n-seg) every frame, CPU, live 30 fps | 3 | 63.6 | 0.756 | 1009 ± 70 | 760 ± 103 | 39.2 | 27.3 | 0.00 | 8.2 |
| **NPU m INT8 288x512 every frame, live 30 fps** | 2 | 33.4 | 0.771 | **326 ± 15** | **215 ± 3** | 33.1 | 21.7 | 1.10 | 1.5 |
| NPU m INT8 288x512, every 2nd frame + warp, live 30 fps | 3 | 33.1 | 0.761 | 249 ± 6 | 133 ± 18 | 30.8 | 19.3 | 0.74 | 1.3 |
| **NPU m INT8 384x640, N=3, recorded (async look-ahead)** | 3 | 15.8 | 0.762 | **170 ± 16** | **122 ± 8** | 34.1 | 23.1 | 0.90 | 3.0 |
| CPU keyframe (Stage 5 best): m INT8 384x640, N=3, recorded | 3 | 32.1 | 0.766 | 480 ± 10 | 389 ± 22 | 38.3 | 27.4 | 0.00 | 3.2 |

CPU cores in this table use the count from before the 2026-12-11 fix, which also included
work between clips and usually ran about 0.2 cores high, up to 0.8; plugged-in re-measurements are in
[`docs/npu/README.md`](../npu/README.md). Energy is unaffected: it was always averaged over
the clips' own time windows.

- **Live: the NPU every frame takes 3.1x less energy per frame than the small model** (326 vs
  1009 mJ for the whole laptop, 215 vs 760 for the chip), with better IoU (0.771 vs 0.756).
- **Battery power limits hurt the small model, not the NPU.** The small model through PyTorch
  slows from 35.9 ms/frame plugged in to 63.6 on battery (8 cores at lower clocks), so live it
  runs about 1 s behind. The NPU configs barely slow down (recorded N=3: 15.8 vs 14.7 ms; the
  live ones still keep up at 30 fps), and the CPU keyframe pipeline goes from 29.8 to 32.1 ms.
- **A keyframe every 2nd frame saves another 24%** of whole-laptop energy (249 vs 326 mJ/frame)
  and 38% of the chip's, for 0.010 IoU.
- **For recorded video, NPU keyframing (N=3) is the cheapest config:** 170 mJ/frame, 2.8x less
  than the same pipeline with the model on the CPU and 5.9x less than the small model. It draws
  more power than the live runs (34 W) because it runs flat out, but finishes each frame in
  15.8 ms.
- **The NPU itself draws about 1 W.** Most of the energy above idle goes to the CPU cores (the
  model's float blocks and pre/post in Python, DIS flow) and the SoC.

Caveats:

- One run was dropped: NPU every frame, round 3, which started at 30% battery. Windows Energy
  Saver turns on at 30% by default; package power fell to 8 W and the pipeline fell behind
  (45 ms/frame). That config has 2 runs.
- Power drifts down as the battery drains (the small model: 29.3, 27.4, 25.1 W package over the
  3 rounds). Rotating the order spreads that drift across configs; the ± is the spread.
- Idle is high (23 W for the whole laptop) because the screen is on, HWiNFO polls every 100 ms,
  and background apps run. Net numbers subtract it; gross numbers are in `docs/energy/energy.json`.
- There's no separate iGPU power sensor on this chip; the iGPU is part of the SoC and package.
- The first attempt was ruined by the laptop going into Modern Standby. The runner now keeps the
  laptop awake (the lid still has to stay open) and records the largest gap between HWiNFO
  samples in each run; runs with a gap over 1 s are dropped.

Reproduce (start HWiNFO sensor logging to a CSV first, polling 100 ms, on battery):

```powershell
python scripts\bench_pipeline.py e2e data/DAVIS --davis --specs docs/energy/specs.json --power hwinfo:C:/logs/hwinfo.csv --idle 120 --repeats 3 --out runs/energy.json
python scripts\energy_table.py runs/energy.json
```

`docs/energy/specs.json` lists the 5 configs and the Python each runs in, relative to the repo
root: `.venv` (PyTorch, from [`reproduce.md`](../reproduce.md)) for the small model and `.venv-npu`
(from [`laptop.md`](../laptop.md)) for the rest. Edit the `python` keys if your venvs live elsewhere. `--from-runs runs/energy.runs.jsonl` recomputes energy
from a finished run log without rerunning. Every run, with all HWiNFO power channels:
[`docs/energy/energy.json`](energy.json).

[Back to the README](../../README.md)
