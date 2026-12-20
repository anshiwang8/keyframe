# Learned Keyframe on the laptop NPU

[Stage 8](../README.md) · [Frozen plan](plan.json) · [First pass](round1.jsonl) · [Reverse pass](round2.jsonl) · [Third pass](round3.jsonl)

**Both learned settings beat YOLO11n on mean mask IoU and raw YOLO11m on
average processing time and process CPU time. Keep fixed N=3 as the default.**
It was faster and more accurate than the low target. The high target gained
0.0073 IoU over N=3 but took 74% more processing time per frame.

## Accuracy on the eight validation clips

| Configuration | Mean frame IoU | Mean clip IoU | Frame p10 | YOLO calls (retries included) |
|---|---:|---:|---:|---:|
| YOLO11n every frame | 0.7380 | 0.7289 | 0.4194 | 476 (0) |
| YOLO11m every frame | 0.8024 | 0.7982 | 0.6423 | 476 (0) |
| Keyframe, fixed N=6 | 0.7620 | 0.7549 | 0.5660 | 83 (0) |
| Keyframe, fixed N=3 (default) | 0.8036 | 0.7978 | 0.6181 | 163 (1) |
| Learned, low target | 0.7783 | 0.7761 | 0.5918 | 93 (1) |
| Learned, high target | 0.8109 | 0.8058 | 0.6431 | 188 (2) |

Each learned setting beat YOLO11n on six clips. The low target gained 0.2422
on `bike-packing` but lost 0.0770 on `parkour`. Its overall gain was +0.0403
(90% paired clip bootstrap: −0.0218 to +0.1131). The high target gained
+0.0729 (+0.0184 to +0.1422). These are percentile intervals over all 8⁸
ordered resamples of eight clips with replacement, pooling frames within
each resample. They describe sensitivity to the choice of clips.

The high target improved on fixed N=3 by 0.0073 IoU but spent 25 extra
detector calls. The low target also spent more than fixed N=6. Neither
comparison isolates the benefit of **when** the model fired.

## Does the timing of the calls help?

We ran [uniform controls](uniform_exact.jsonl) on the same NPU with **exactly
the same total detector calls**, including retries. Positive differences favor
learned scheduling.

| Calls | Uniform gap | Uniform IoU | Learned IoU | Difference (90% clip bootstrap) | Uniform / learned p10 |
|---:|---:|---:|---:|---:|---:|
| 93 | 5.284 | 0.7709 | 0.7783 | +0.0074 [−0.0092, +0.0266] | 0.5538 / 0.5918 |
| 188 | 31/12 | 0.8116 | 0.8109 | −0.0007 [−0.0047, +0.0037] | 0.6251 / 0.6431 |

Each learned schedule won on four of eight clips. There was a small mean
gain at 93 calls and essentially a tie at 188. Neither estimate rules out
no gain. The learned schedules improved the 10th percentile at both budgets.
The intervals resample clips with the schedules held fixed: calls match over
the original eight clips, not necessarily in each resample.

The [control script](../../../scripts/sched_live_uniform.py) sets regular
calls at `round(i × gap)` from frame zero in each clip. It selects one gap
for all clips using **only** the total call count, never IoU. On the initial
[0.001-frame grid](uniform.jsonl), 5.284 hit 93 calls exactly; 2.585 gave
187 calls (0.8118 IoU). To reach 188 we also tested the rounding boundaries:
at 31/12, 15.5 rounds up to 16 and 46.5 down to 46. Both controls reproduced
every predicted keyframe and retry. These runs were unpaced, for accuracy
only. Equal detector calls do not imply equal processing time.

## Cost on the same frames

Times are milliseconds per frame. The first column shows the three mean
step times in order. The remaining columns average the respective per-pass
statistics, including percentiles. Each pass reproduced the same per-clip
accuracy, detector calls and retries. The three original baselines also
reproduced the [earlier validation scores](../../validation/README.md) exactly.

| Configuration | Step by pass | Mean step | Step p95 | CPU ms | Busy cores | Latency p50 / p95 | Over 33.3 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 23.56 / 20.79 / 19.85 | 21.40 | 24.60 | 20.90 | 0.63 | 21.4 / 25.0 | 0.5% |
| YOLO11m | 38.93 / 38.10 / 32.47 | 36.50 | 40.92 | 46.21 | 1.25 | 135.9 / 356.2 | 83.9% |
| Fixed N=6 | 14.75 / 16.87 / 13.89 | 15.17 | 42.58 | 20.29 | 0.61 | 13.0 / 43.6 | 16.0% |
| Fixed N=3 | 20.35 / 19.61 / 18.96 | 19.64 | 44.25 | 24.84 | 0.75 | 17.7 / 44.9 | 34.2% |
| Learned, low | 38.72 / 25.44 / 23.16 | 29.11 | 74.40 | 34.92 | 0.90 | 41.4 / 848.9 | 53.4% |
| Learned, high | 35.86 / 35.90 / 30.83 | 34.20 | 79.06 | 42.77 | 1.06 | 59.0 / 628.9 | 69.5% |

- **Against raw YOLO11m**, the low target cut mean step time by 20.2% and
  CPU time by 24.4%. The high target cut them by 6.3% and 7.4%. Both were
  faster in each pass, though the low target's first pass was nearly tied.
  A reduction of 80.5% or 60.5% in YOLO calls did not translate into
  proportional time savings.
- **At 30 fps**, both learned settings had worse p95 latency than YOLO11m.
  When the trigger fires early, it has already warped and refined the mask
  and computed the trigger features before running the detector on that
  same frame. The resulting backlog can outlast the slow frame.
- **Deployment check only:** the saved all-36 tree at τ=0.10077275904403642
  produced 0.7753 mean IoU, 87 calls, 25.43 ms/step and 31.47 CPU ms/frame.
  It trained on these eight clips. It is not the model in the tables.

### Where the time went

In a [separate profile](profile.json) of the low target, feature extraction
(`ChainFeatures.step` and `.key`) accounted for **27.8%** of pipeline step
time, almost as much as the detector itself (28.6%). Evaluating the trees
took just **1.1%**. The pipeline evaluated the refiner and trigger on 473 of
484 inputs, including eight warm-up frames. In other words, the scheduler
usually paid for propagation before deciding whether to run YOLO too.
Reducing the cost of the features is a better first experiment than speeding
up tree traversal.

These are cumulative times from `python -m cProfile` on the same runner and
`plan.json` spec at index 1, not an extra timing pass in the table. Profiling
changes timings. The 476 scored frames reproduced the same clip IoUs and calls.

## What was measured

The [runner](../../../scripts/run_npu_async.py) processed the same 476 frames of
eight DAVIS validation clips on an AMD Ryzen AI 7 350, plugged in. OpenCV
and the detector's ONNX Runtime session were set to four threads; the NPU
refiner session used its default thread settings. Each configuration ran in
a fresh process with an eight-frame warm-up, resetting the chain per clip.
VitisAI was first in the provider list
for each detector and each applicable refiner; CPU fallback was enabled.
YOLO11m used 288×512 inputs, YOLO11n 384×640, as in the
[project baselines](../../validation/specs.json). No cached detections went
into the pipeline. YOLO11x masks selected the DAVIS person IDs for scoring.

The scheduler used the label-free DP advantage target (λ=0.3), monotone in
frames since the last detection. It was fitted on the 28 retained DAVIS
training clips. On those clips only, we replayed up to 501 score thresholds
and chose the closest retry-inclusive call count to each target. Neither
validation IoU nor validation call counts were used to set a threshold.

| Target | Threshold | Train calls / 1,934 | Validation calls / 476 |
|---|---:|---:|---:|
| Low (1/6) | 0.09863856 | 324 | 93 |
| High (1/3) | −0.02574136 | 644 | 188 |

The targets are not fixed intervals. The learned trigger can call early or
wait up to 16 frames. The training tables use a CPU FP32 refiner; live
Keyframe uses INT8 on the NPU. Replaying those same frozen thresholds on
the validation tables gave 94 and 189 calls (IoU 0.7789 and 0.8099), just one
call more than each live result. Most of the shift in call rate between train
and validation was already present offline.

The [cached replay checks](parity.json) compare keyframes, retries and
per-frame output on the eight clips. They do not measure latency.
The validation clips were excluded from this fit and threshold calibration,
but informed earlier research decisions.
This is exploratory validation, not a new test set. Repeats do not increase
the sample size.

**Step time** includes mask processing and scheduler work, not the wait for
the next frame. Decoding, label loading, model warm-up and scoring are outside
the timed loops. **CPU ms/frame** is process CPU time across threads divided
by frames (`cpu_cores_busy × ms_per_frame` in each pass). **Latency** is from
scheduled arrival to mask output, including any backlog at 30 fps. No late
frames were dropped. These metrics do not measure energy, FLOPs or NPU-only
execution time.

The second pass reversed configuration order. The low target took 38.72 and
25.44 ms/frame in these passes, so we added a full third pass in the original
order. No pass was discarded. The 30 fps input rate includes camera waits and
must not be used as a throughput benchmark.

## Reproduce

Start with the [Stage 8 environments, tables and all-clip export](../README.md#reproduce)
and [NPU setup](../../laptop.md).
Run from the repository root on AC, with no concurrent benchmarks:

```powershell
$env:PYTHONPATH='.'
$sched = '.venv-sched\Scripts\python.exe'
$npu = '.venv-npu\Scripts\python.exe'
$out = 'runs/sched/live'
$env:OMP_NUM_THREADS='4'
& $sched scripts/sched_live_check.py prepare --out $out
Remove-Item Env:OMP_NUM_THREADS
& $npu scripts/sched_live_check.py run --out $out --rounds 3
& $sched scripts/sched_live_summary.py "$out/round1.jsonl" "$out/round2.jsonl" "$out/round3.jsonl"
& $npu scripts/sched_live_uniform.py "$out/round1.jsonl" --out "$out/uniform_exact.jsonl"
```

Use a new output directory for a fresh experiment. `run` can resume a
partially completed pass. The archived plan records the original local
output directory; `prepare` writes a fresh plan using `$out`. The `all36`
tree includes the validation clips and is a separate deployment check,
not a held-out result.
