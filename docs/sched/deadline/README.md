# Keyframe at 30 fps: motion and deadlines

This study asks how often a person mask misses the next scheduled camera
arrival, and what happens to accuracy on fast-moving subjects. It uses local
NPU runs, not simulated savings in detector calls. The configurations are
experimental; the production default is unchanged.

[Watch four validation clips](../../video/deadline.mp4) ·
[Watch the other four](../../video/deadline-more.mp4) ·
[How the clips were rendered](../../video/README.md)

## Clean AC results, 2026-12-17/18

Plugged in, Windows *Best performance*, YOLO11m-seg INT8 288×512 on the NPU. Two
passes over all 36 clips; the second reverses the order. Any attempt in which
other processes used more than 1.0 CPU core was discarded and rerun (five
discards). Late and p95 pool every observation from both passes; IoU columns
use the eight validation clips of the same runs. "Fast val" is the GT-fast
validation group (114 frames).

| Method | Calls | Late, pass 1 / 2 | Pooled late | p95 ms | Step ms, pass 1 / 2 | CPU ms/frame, pass 1 / 2 | Val IoU | Fast val |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed N=3 sync | 822 | 2.53 / 8.34% | 5.44% | 33.52 | 14.95 / 15.73 | 18.32 / 21.20 | .8036 | .7330 |
| Fixed N=3, fast snap | 822 | 0.00 / 0.12% | 0.06% | 29.51 | 12.88 / 13.81 | 16.86 / 21.32 | .8035 | .7329 |
| Anticipate sync | 817 | 2.24 / 8.46% | 5.35% | 33.55 | 15.34 / 16.07 | 18.79 / 21.39 | .8106 | .7478 |
| Anticipate sync, fast snap | 817 | 0.08 / 0.37% | 0.23% | 29.71 | 13.23 / 14.12 | 18.17 / 20.97 | .8104 | .7481 |
| **Anticipate sync, fast snap + rescue** | 817 | 0.00 / 0.37% | 0.19% | 29.78 | 13.74 / 14.69 | 18.47 / 22.11 | **.8122** | **.7554** |
| Compact bounded | 597 | 0.17 / 0.37% | 0.27% | 20.65 | 10.11 / 10.39 | 18.93 / 21.31 | .7728 | .6898 |
| **Compact bounded, fast snap** | 597 | 0.00 / 0.00% | 0.00% | 17.67 | 8.00 / 8.37 | 18.93 / 21.17 | .7720 | .6886 |
| Delay-aware Compact bounded | 610 | 0.46 / 0.33% | 0.39% | 21.36 | 10.53 / 10.36 | 22.75 / 22.19 | .7727 | .6893 |
| YOLO11n every frame (384×640) | 2410 | 0 / 0% | 0% | 17.68 | 16.10 / 16.15 | 16.97 / 17.10 | .7380 | .6699 |
| YOLO11m every frame | 2410 | 0 / 0% | 0% | 27.54 | 25.87 / 25.75 | 35.24 / 34.53 | .8024 | .7574 |

[Plan](all36_bestperf/plan.json) · [pass 1](all36_bestperf/round1.jsonl) ·
[pass 2](all36_bestperf/round2.jsonl) · [CPU load per attempt](all36_bestperf/load.jsonl).
Synchronous IoU and calls were identical in both passes. Step time excludes
camera waits. CPU ms is process CPU time per frame, not latency or energy.

**What changed.** Instead of warping and refining before deciding, the
[thumbnail policy](../../../keyframe_lab/thumbnail.py) examines the current
grayscale image at one eighth of each dimension and the last detection.
Its 13 features describe mask geometry, age and changes inside and outside
the foreground. The small fitted trees are about 5 KB each, versus 96 KB
for the [earlier trigger](../live/README.md).

- **Anticipate** estimates the advantage of starting a one-frame-late
  refresh now instead of waiting. It also limits mask age under sustained
  motion. In the best-scoring configuration the detector actually runs
  synchronously. **Rescue** first checks whether tracked foreground points
  agree on a large translation. If they do, it shifts the mask and image
  before DIS estimates the remaining motion.
- **Compact** uses a lower training call budget and a different target.
  The bounded version lets the detector work in the background while
  the current input still receives a propagated mask.

**Session shift.** Pass 1 runs 1–7 ran under a CPU load check only;
pass 1 runs 8–10 and all of pass 2 ran under a gate that required three
minutes without keyboard or mouse input. In the later session the five
configurations with about one call every three frames took 0.74–0.95 ms
longer per step (Compact: 0.27–0.37 ms) and 2.3–4.5 more CPU ms per frame.
The every-frame YOLO timings changed little. Accepted background load was similar
(0.34–0.60 cores, except 0.82–0.97 for pass 1 runs 8–10). The cause is
unknown. Fixed N=3
swung from 2.5% to 8.3% late because its p95 sits on the 33.3 ms deadline;
the fast-snap configurations stayed at or below 0.37% in both sessions.

**Where the latency is.** For Anticipate + fast snap + rescue, propagated
frames took a median of 7.2 ms (p95 13.3 ms). All nine misses occurred on
synchronous keyframes. The median 26.1 ms measured by
[`_detect`](../../../keyframe_lab/refresh.py) includes **both detection and
edge snapping**, not just neural inference. Compact hid that wait by
deferring detections. Its p95 matched YOLO11n over both passes, but its
output used older detections, and its policy also made fewer calls.

**Where the calls went.** On 192 slow frames the adaptive method called
YOLO11m 37 times, versus 62 for fixed N=3. On 661 fast frames it made 305
calls versus 225. These groups span all 36 clips. On the 114 fast validation
frames, IoU rose from 0.73304 (fixed) to 0.74805 (Anticipate + fast snap)
to 0.75536 (also using rescue). The last comparison isolates rescue at
the same 50 calls. On the 45 slow validation frames the respective scores
were 0.80270, 0.79988 and 0.80069.

![Adaptive versus fixed cadence with fast snapping on both sides: four validation clips gained IoU, four lost; calls fell from 163 to 156.](validation.png)

The chart compares the two Keyframe panels from the videos. With fast
snapping held constant, the adaptive version gained .0087 frame-weighted
IoU. Giving every clip equal weight changes the means from .7976 to .8076.
The 10th percentile over validation frames rose from .6163 to .6466.

### Slow-detector emulation

Each NPU call padded to 35 ms (latency only; the CPU is unchanged). This
emulates the slower NPU seen on battery or in Balanced mode; it is not a
battery measurement. "Auto" defers a call only while its running
detector-plus-snap estimate exceeds 28 ms.

| Method | Calls | Pooled late | p95 ms | Val IoU |
|---|---:|---:|---:|---:|
| Fixed N=3 sync, padded | 822 | 34.69% | 44.90 | .8036 |
| Anticipate sync, fast snap + rescue, padded | 817 | 33.90% | 40.78 | .8122 |
| Auto, padded | 817 | 2.28% | 19.72 | .7924 |
| Compact bounded, fast snap, padded | 597 | 2.16% | 18.92 | .7720 |
| Auto, not padded | 817 | 0.02% | 28.87 | .8069 / .8068 |

[Plan](all36_slownpu/plan.json) · [pass 1](all36_slownpu/round1.jsonl) ·
[pass 2](all36_slownpu/round2.jsonl) · [CPU load](all36_slownpu/load.jsonl).

### Clip resampling

Paired whole-clip bootstrap using pass 1, 20,000 samples, NumPy
`default_rng(0)`, sum of IoU × frames divided by sampled frames, central
95%. Except for unpadded Auto the reported IoUs repeated exactly. The Anticipate and
Compact schedulers were trained on the 28 training clips, so their train28
numbers are in-sample.

| Comparison | Val8 IoU difference | Val clips better | Train28 |
|---|---:|---:|---:|
| Anticipate + fast snap + rescue − fixed N=3 | +.0086 (−.0018 to +.0214) | 4/8 | +.0033 (−.0026 to +.0104) |
| Fixed N=3 fast snap − fixed N=3 | −.0001 (−.0011 to +.0007) | 4/8 | −.0001 (−.0011 to +.0006) |
| Rescue − no rescue (Anticipate, fast snap) | +.0018 (.0000 to +.0052) | 4/8 | +.0009 (+.0001 to +.0023) |
| Compact fast snap − YOLO11n | +.0340 (−.0345 to +.1241) | 6/8 | +.0334 (+.0067 to +.0630) |
| Auto (not padded) − Anticipate sync + rescue | −.0053 (−.0109 to −.0011) | 0/8 | −.0014 (−.0040 to +.0010) |

These ranges describe sensitivity to the sampled clips, not between-session
uncertainty. Eight validation clips is a small set.

### Conclusions

1. **The fast guided filter is the deadline fix.** Fixed N=3 went from 5.44%
   to 0.06% late with identical calls and a −.0001 change in validation IoU.
2. **Anticipate + fast snap + rescue had the highest mean IoU in this study.**
   It used five fewer calls than fixed N=3 and stayed at or below 0.37% late
   in each pass. Its +.0086 validation IoU is not confirmed on eight clips.
3. **Compact bounded + fast snap matches YOLO11n latency.** It has the same
   p95, 0% late and +.034 IoU over YOLO11n at a quarter of the calls, but it
   is .032 below fixed N=3 on validation.
4. **The bottleneck is the synchronous detector.** Lean delay-aware
   retraining gave no validation gain. A [motion forecasting pilot](../forecast/README.md)
   that kept YOLO11m unchanged found that predicting a speedup does not pick
   useful calls; current motion near the person is the better lead.
5. **Auto switching is a safety net, not a default.** Under the 35 ms
   emulation it cut misses from 34% to 2.3% for −.020 IoU. On this hardware
   the 28 ms threshold sits too close to the 26 ms detector, so it deferred
   some calls and lost .0053 IoU. A higher threshold is untested.
6. This experiment did not measure energy. In the main study propagation
   configurations used about 17–23 CPU ms per frame, versus 17 for YOLO11n.

### Two offline controls

- [Flow rescue at fixed cadence](flow/summary_val_n3.csv) improved IoU on
  **propagated** validation frames from .7899 to .7942 at normal speed.
  With every second or third frame retained, the gains were .0066 and
  .0064 respectively. Those are displacement stress tests, not FPS gains.
- [Cached replay](parity.json) matched all four policy simulations exactly
  with the FP32 refiner. At a one-frame delay, Compact scored .77271 with
  117 validation calls; delay-aware retraining scored .77259 with 123.
  The live results above use the INT8 refiner and real adoption timing.

The all36_iter3 and val8_iter3 timings from earlier on 2026-12-17 are
invalid (a hung test process loaded the CPU) and excluded from this archive.
Of the five rejected attempts in the main load log, the first four were
removed after the initial run and the fifth was retried automatically.
The load log links attempts by round and position, not by a unique run ID.

## Comparison design

* **Device and timing.** Plugged in, 30 fps, no dropped inputs, 4 threads,
  YOLO11m INT8 288×512 on the NPU, INT8 refiner on the NPU. Each configuration
  runs in a separate process. The second pass reverses order. Compare against
  fixed N=3 in the same experiment, not the historical 29.3% on battery.
  The measured interval is scheduled arrival to mask output and includes
  backlog. A miss is strictly over 1000/30 ms; classify each observation
  **before** combining repeats. Report pooled frame quantiles, not the
  quantile of repeat-averaged latencies.
* **Data.** The 36 DAVIS clips contain 2,410 frames. Of these, 28 clips
  (1,934 frames) were used for training. The eight validation clips (476
  frames) are excluded from training and calibration, but have been used
  for comparisons during development. They are not a fresh blind test.
  Full-set timings cover the actual workload; use validation IoU when
  judging model generalization. Repeating a run does not add new clips.
* **Controls.** `fixed` runs the detector synchronously every third frame
  plus retries. `early` is synchronous Anticipate. `_fast` variants compute
  the guided-filter coefficients at half resolution (`snap_scale=2`);
  `early_rescue` adds gated foreground translation before DIS. The `_adopt`
  methods use a single background detector; the lean follow-up pairs Compact
  with a newly trained, delay-aware policy under the same guards and 25%
  training call budget. `auto` adds `deferred=True, defer_above_ms=28` to
  `early_rescue`. `slow_*` pad each detector call to 35 ms. `yolo11n` and
  `yolo11m` run their detector on every frame. Realized detector rates can
  differ. Compare each new method with its own contemporary control.
* **Load control.** `--when-free` (used for the clean runs after the first
  seven) starts a run only on AC power with no keyboard or mouse input for
  three minutes, at most 1.0 CPU core busy and every GPU engine at or below
  10% (`scripts/deadline_idle.py`); otherwise it exits with code 75 so a
  scheduler can retry later. Every run still records other processes' CPU
  load and is discarded above 1.0 core.
* **Deferral.** A normal submission emits a propagated mask on that frame.
  The **next** input allows 15 ms from processing start for the result.
  If not ready, propagate once more and adopt on the following input,
  waiting as needed and catching up through the missed frame. Initial,
  detected-loss and retry calls can still block. The 15 ms limit is not
  an end-to-end guarantee. Count every detector submission, including
  retries and unadopted calls at clip ends. Overhead is part of end-to-end
  latency. `scheduler_ms` alone measures `decide`, not thumbnail creation,
  key installation or catch-up.
* **Motion.** Use the change in consecutive DAVIS person masks, never
  scheduler predictions, for the groups. The reference detector selects
  DAVIS person IDs once per clip; the masks themselves are the union of the
  annotations for those IDs. Slow means centroid shift ≤3 px
  **and** mask change (1 − IoU) ≤0.10. Fast means shift ≥12 px **or** change
  ≥0.40. The first frame, missing pairs and intermediate motion are not in
  either group. Movement of a mask centroid is not the same as camera speed.
* **Isolated flow test.** At fixed N=3 with cached detections, no retries and
  the FP32 refiner, compare DIS to gated foreground LK plus recentered DIS
  on precisely the same propagated frames. Use the 15 px tracking window.
  Validation strides 1, 2 and 3 use all starting offsets. Larger strides
  stress displacement, not real-time throughput. Training data at strides
  2 and 3 use offset zero only. The previous ground-truth box is an
  idealized diagnostic, not the pipeline's actual predicted crop.

## Reproduction

Start from the [Stage 8 setup, caches and `sched_tables.py`](../README.md#reproduce).
From the repository root, train the three small policies **before** using
`deadline_bench.py`. The plans record each trigger's SHA-256. Model exports
and datasets are local; the archived JSONL files suffice for checking
aggregate timing and validation IoU without inference:
`python -m pytest -q tests/test_deadline_archive.py`.
Use clean output directories for new experiments. Do not run the hardware
processes in parallel with training, scoring or one another.

```powershell
$env:PYTHONPATH='.'
$sched = '.venv-sched\Scripts\python.exe'
$npu = '.venv-npu\Scripts\python.exe'
$env:OMP_NUM_THREADS='1'
& $sched scripts/deadline_train.py --out runs/deadline/v1
& $sched scripts/deadline_train.py --anticipate --out runs/deadline/v2
& $sched scripts/deadline_train.py --lean --out runs/deadline/lean25
Remove-Item Env:OMP_NUM_THREADS
```

Run the two studies separately. Finish a study before starting its report
or the next study. To analyze the archived runs instead of rerunning them,
pass the files under `docs/sched/deadline/` to `deadline_report.py`;
motion groups still require DAVIS annotations and reference caches.

```powershell
& $npu scripts/deadline_bench.py fixed fixed_fast early early_fast early_rescue compact_adopt compact_fast lean_adopt yolo11n yolo11m --all --rounds 2 --when-free --out runs/deadline/all36_bestperf
if ($LASTEXITCODE) { throw "Main study incomplete: $LASTEXITCODE" }
& $npu scripts/deadline_bench.py slow_fixed slow_early_rescue slow_auto slow_compact auto --all --rounds 2 --when-free --out runs/deadline/all36_slownpu
if ($LASTEXITCODE) { throw "Second study incomplete: $LASTEXITCODE" }
& $sched scripts/deadline_report.py runs/deadline/all36_bestperf/round1.jsonl runs/deadline/all36_bestperf/round2.jsonl
& $sched scripts/deadline_report.py runs/deadline/all36_slownpu/round1.jsonl runs/deadline/all36_slownpu/round2.jsonl
$env:OMP_NUM_THREADS='1'
& $sched scripts/motion_rescue_check.py data/DAVIS --split train --methods plain compact compact_w21 --strides 1 2 3 --out runs/rescue/compact_w15
& $sched scripts/motion_rescue_check.py data/DAVIS --split val --methods plain compact --strides 1 2 3 --all-offsets --out runs/rescue/compact_w15
& $sched scripts/motion_diagnosis.py --rescue runs/rescue/compact_w15 --out runs/rescue/diagnosis.csv
& $sched scripts/deadline_parity.py compact defer lean lean_late --out runs/deadline/lean25/parity.json
Remove-Item Env:OMP_NUM_THREADS
```

`--when-free` exits with code 75 when the machine is busy; rerun the same
command later and it resumes after the last accepted record.
`deadline_parity` uses the FP32 refiner and cached detections. It checks
keyframe placement and per-frame IoU for synchronous and one-frame
deferral only. Hardware-dependent adoption and rescue require live tests.
