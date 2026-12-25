# Against both YOLO models: accuracy, time, CPU and power

Keyframe sits between two detectors that run on every frame. It should cost
less than the larger one (YOLO11m), be more accurate than the smaller one
(YOLO11n), and ideally also be faster and cheaper than the smaller one.

> **Newer:** [Keyframe 2](../unseen/README.md) and its fast setting are more accurate than
> *balanced* and *fast* on new footage, for less CPU time. It is the default now.

![Accuracy against time, CPU time and added chip power](tradeoff.png)

| Configuration | Val IoU | YOLO calls | Step ms | CPU ms/frame | Added chip power | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n every frame | .7380 | 2,410 | 14.06 | 7.66 | 4.35 W | **16.1 ms** |
| YOLO11m every frame | .8023 | 2,410 | 19.89 | 9.67 | 5.94 W | 21.9 ms |
| Keyframe accurate | **.8118** | 817 | 13.21 | 9.15 | 4.48 W | 24.5 ms |
| **Keyframe balanced** | .8011 | 822 | 11.58 | 7.54 | 3.84 W | 23.5 ms |
| **Keyframe fast** | .7815 | 615 | **9.98** | **6.75** | **3.75 W** | 23.1 ms |

All five rows use the same optimizations, including both baselines. Accuracy uses
the eight validation clips. Costs cover all 36 clips (2,410 frames at 30 fps) with
the laptop awake and plugged in: five passes for time and power, the last two for
CPU time. YOLO calls are per pass.

- **Balanced against YOLO11n:** +.063 IoU, 18% less time and 12% less added power.
  CPU time is a tie.
- **Fast against YOLO11n:** +.044 IoU, 29% less time, 12% less CPU and 14% less
  added power.
- **Balanced against YOLO11m:** the same accuracy within .0013, 42% less time, 22%
  less CPU and 35% less added power.
- **Where Keyframe still loses:** p95 latency. Frames that run the larger detector
  are slower than YOLO11n's.

> **Correction.** This page first reported 8% less CPU time than YOLO11n for the
> balanced setting. That came from a session with the display off and did not
> repeat with the laptop awake.

## What made the difference

The detector runs on the NPU, yet one YOLO11m call used about 50 ms of CPU
time. Profiling found two causes. Both fixes keep the weights and the network.

1. **One layer ran on the CPU.** The mask-prototype upsampling is a
   `ConvTranspose`, which this NPU garbles, so the
   [NPU export](../npu/README.md#getting-the-npu-to-agree-with-the-cpu) kept it
   on the CPU. It took 21.6 of 48 ms in a single-threaded profile. A 2×2
   upsampling with stride 2 equals a 1×1 convolution followed by a pixel
   shuffle, and the NPU runs both correctly. The shuffle overflows NPU memory
   at 1,024 channels, so it is split into groups. In floating point the outputs
   are identical; in INT8 the masks differ slightly (IoU .996 with the old
   export).
2. **Every anchor was decoded.** The graph computed boxes for all 3,024
   candidates. The [segmenter](../../keyframe_lab/ort_seg.py) now decodes only
   those above the score threshold. The masks are pixel-identical on 952 test
   frames.

Extra CPU threads mostly added overhead, so every row above uses one thread.
[`fast_upsample.py`](../../scripts/fast_upsample.py) implements both changes
and `export_onnx.py --npu-lean` applies them.

This session was timed with the display off, so compare it only with the
[display-off table](#earlier-session-with-the-display-off) below.

| Previous exports, 4 threads | Step ms | CPU ms/frame | Late |
|---|---:|---:|---:|
| YOLO11n | 21.17 | 24.92 | 0.00% |
| YOLO11m | 32.50 | 51.22 | 50.04% |
| Keyframe default | 20.62 | 30.83 | 36.64% |

The changes help YOLO11n too: it dropped from 24.9 to 11.4 CPU ms. Comparing a
new Keyframe with an old YOLO11n would have overstated the gain.

## The three settings

| Setting | Detector | Mask propagation |
|---|---|---|
| Accurate | [Anticipate](../sched/deadline/README.md) schedule with motion rescue | Snap coefficients at 1/2 resolution |
| Balanced | Every third frame, one retry | Snap at 1/4 resolution, tighter crop (8% + 8 px) |
| Fast | Every fourth frame, one retry | As balanced, with half-resolution flow for crops above 80,000 pixels |

The cheaper propagation was chosen on the 28 training clips. Offline, a tighter
crop cost .0006 IoU there, quarter-resolution snapping .0009, and
half-resolution flow for large people .0037. The refiner stays: without it,
validation IoU fell by .007 at N=3. This study did not change the default;
[Keyframe 2](../unseen/README.md) did later.

Later findings: on [new footage](../unseen/README.md) this refiner makes masks slightly
worse, and balanced is .009 behind YOLO11m. All settings here have since become a little
faster through [reused buffers](../../keyframe_lab/scratch.py), with identical masks.

## How sure is this?

Paired bootstrap over whole clips, 20,000 samples, central 95%:

| Difference in validation IoU | Mean | Range | Clips better |
|---|---:|---:|---:|
| Accurate − YOLO11n | +.074 | +.014 to +.155 | 6 of 8 |
| Balanced − YOLO11n | +.063 | +.009 to +.143 | 6 of 8 |
| Fast − YOLO11n | +.044 | −.011 to +.126 | 5 of 8 |
| Balanced − YOLO11m | −.001 | −.016 to +.009 | 4 of 8 |
| Fast − YOLO11m | −.021 | −.044 to −.005 | 2 of 8 |

- **Eight validation clips is a small set**, and they informed earlier design
  choices.

### Power and CPU time

| Paired difference over 36 clips | Added chip power | CPU ms/frame |
|---|---:|---:|
| Accurate − YOLO11n | +0.13 W (−0.36 to +0.58) | +1.50 (+0.72 to +2.29) |
| Balanced − YOLO11n | **−0.51 W** (−0.94 to −0.09) | −0.12 (−0.81 to +0.62) |
| Fast − YOLO11n | **−0.60 W** (−0.95 to −0.27) | **−0.91** (−1.55 to −0.23) |
| Balanced − YOLO11m | **−2.10 W** (−2.51 to −1.72) | **−2.13** (−2.81 to −1.40) |
| Fast − YOLO11m | **−2.19 W** (−2.57 to −1.80) | **−2.92** (−3.54 to −2.26) |

Power comes from the package energy counter that Windows exposes
([`energy_ac.py`](../../scripts/energy_ac.py)). It covers the CPU cores, the NPU
and the rest of the chip, and works while charging. To check that it sees the NPU,
we alternated NPU calls with a CPU load of equal core power: the rest of the chip
drew about 3.5 W more during the NPU calls, in 24 of 24 pairs.
The data of that check is not archived here.

- **The laptop was not quiet.** A browser tab kept about one core busy and other
  work came and went (1.5 cores on average). A first attempt with one process per
  configuration was abandoned because all five tries exceeded the one-core limit.
  Instead, all configurations took turns on each clip, seconds apart, together with
  an idle window of the same length.
- **Power is adjusted for that background work**, at the 5.7 W per busy core fitted
  within those turns. Without the adjustment, the savings against YOLO11m remain
  (−2.24 W and −2.20 W), but those against YOLO11n are no longer clear (−0.47 W,
  −1.29 to +0.31, and −0.43 W, −1.06 to +0.18).
- **CPU time uses the processor's cycle counter.** The ordinary process timer moves
  in steps of up to 15.6 ms. The first three passes only have that timer and agree:
  balanced tied with YOLO11n, fast 0.7 ms lower.
- **This is not battery life.** The display, storage, wireless and charging losses
  are excluded.

### Earlier session with the display off

| Configuration | Step ms | CPU ms/frame | p95 latency | Late |
|---|---:|---:|---:|---:|
| YOLO11n every frame | 17.39 | 11.39 | 20.5 ms | 0.02% |
| YOLO11m every frame | 23.90 | 14.65 | 27.0 ms | 0.12% |
| Keyframe accurate | 16.92 | 12.87 | 29.9 ms | 0.12% |
| Keyframe balanced | 14.72 | 10.44 | 28.5 ms | 0.08% |
| Keyframe fast | 12.90 | 9.47 | 28.3 ms | 0.10% |

Two passes in opposite orders, one process per run, in Windows Modern Standby on
AC power and the Balanced power plan. "Late" is the share of masks that arrive more
than 33⅓ ms after their frame. CPU time is from the ordinary process timer. Runs
during which other processes used more than one core were repeated
([load log](all36/load.jsonl)). The order of the configurations is the same as
above, except that balanced also used less CPU than YOLO11n here.

## Reproduce

[Set up the environments and caches](../sched/README.md#reproduce) and
[train the small policies](../sched/deadline/README.md#reproduction), then:

```powershell
$env:PYTHONPATH='.'
$py = '.venv-npu\Scripts\python.exe'
$calib = 'data/DAVIS/JPEGImages/480p/dance-twirl'
# --reuse quantizes the floating-point ONNX files that are already in weights/
& $py scripts/export_onnx.py --models m --imgsz 288 512 --reuse --quantize --npu-lean --calib $calib
& $py scripts/export_onnx.py --models n --imgsz 384 640 --reuse --quantize --npu-lean --calib $calib
& $py scripts/deadline_bench.py yolo11m yolo11n fixed m_lean n_lean kf_accurate kf_balanced kf_fast --all --rounds 2 --patience 240 --out runs/compute/all36
# awake, with power: all configurations take turns on each clip
& $py scripts/energy_ac.py run --rounds 3 --out runs/energy/session1.jsonl
& $py scripts/energy_ac.py run --rounds 2 --seed 200 --out runs/energy/session2.jsonl
& $py scripts/energy_ac.py report --out runs/energy/session1.jsonl runs/energy/session2.jsonl
.venv-sched\Scripts\python.exe scripts/compute_plot.py
```

Awake: [passes 1–3](energy/session1.jsonl) · [passes 4–5](energy/session2.jsonl)

Display off: [plan](all36/plan.json) · [pass 1](all36/round1.jsonl) · [pass 2](all36/round2.jsonl)

[Back to the README](../../README.md)
