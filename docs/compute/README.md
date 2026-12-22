# Beating both YOLO models: accuracy, time and CPU

Keyframe sits between two detectors that run on every frame. It should cost
less than the larger one (YOLO11m), be more accurate than the smaller one
(YOLO11n), and ideally also be faster and cheaper than the smaller one.
This study reaches all of that at once, on one laptop.

![Accuracy against CPU time and processing time per frame](tradeoff.png)

| Configuration | Val IoU | YOLO calls | Step ms | CPU ms/frame | p95 latency | Late |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n every frame | .7380 | 2,410 | 17.39 | 11.39 | **20.5 ms** | 0.02% |
| YOLO11m every frame | .8023 | 2,410 | 23.90 | 14.65 | 27.0 ms | 0.12% |
| Keyframe accurate | **.8118** | 817 | 16.92 | 12.87 | 29.9 ms | 0.12% |
| **Keyframe balanced** | .8011 | 822 | 14.72 | 10.44 | 28.5 ms | 0.08% |
| **Keyframe fast** | .7815 | 615 | **12.90** | **9.47** | 28.3 ms | 0.10% |

All five rows use the same optimizations, including both baselines. Step and
CPU times are means of two passes over all 36 clips (2,410 frames) in opposite
orders; accuracy uses the eight validation clips. "Late" is the share of masks
that arrive more than 33⅓ ms after their frame.

- **Balanced against YOLO11n:** +.063 IoU, 15% less time, 8% less CPU.
- **Fast against YOLO11n:** +.044 IoU, 26% less time, 17% less CPU.
- **Balanced against YOLO11m:** the same accuracy within .0013, 38% less time,
  29% less CPU.
- **Where Keyframe still loses:** p95 latency. A frame that runs the detector
  takes 26–30 ms, so the slowest frames are slower than YOLO11n's.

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

| Same session, same clips | Step ms | CPU ms/frame | Late |
|---|---:|---:|---:|
| YOLO11n, previous export, 4 threads | 21.17 | 24.92 | 0.00% |
| YOLO11m, previous export, 4 threads | 32.50 | 51.22 | 50.04% |
| Keyframe default, previous export, 4 threads | 20.62 | 30.83 | 36.64% |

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
validation IoU fell by .007 at N=3. The shipped default is unchanged.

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
- **The laptop was in standby.** Every accepted run happened on AC power with
  the display off, in Windows Modern Standby and the Balanced power plan. All
  rows shared that state, and the two passes agree within 3.5% on CPU time. An
  earlier check with the laptop awake, before the last propagation savings,
  gave 9.7 CPU ms for YOLO11n and 8.8 for a four-frame cadence on the
  validation clips. The balanced setting's 8% CPU lead has not been repeated
  awake, so treat it as provisional.
- **CPU time is not energy.** NPU power was not measured. Compare absolute
  times only within this table; the [earlier study](../sched/deadline/README.md)
  used a faster power mode.
- Runs during which other processes used more than one CPU core were discarded
  and repeated. [Load log](all36/load.jsonl).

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
.venv-sched\Scripts\python.exe scripts/compute_plot.py
```

[Plan](all36/plan.json) · [pass 1](all36/round1.jsonl) · [pass 2](all36/round2.jsonl)

[Back to the README](../../README.md)
