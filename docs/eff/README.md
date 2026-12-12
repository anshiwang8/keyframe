# Stage 7 efficiency experiments

> **Historical results.** These runs predate the DIS scale correction and
> detection retry. For the current accuracy, latency and battery comparison,
> see [Keyframe validation](../validation/README.md). The scope here is a
> laptop replay and simulated camera shake. No drone was tested.

Goal: test every idea for making the keyframe pipeline (YOLO11m-seg INT8 288x512 on the NPU on
keyframes, DIS warp in between) more efficient, pick the best, and say what to deploy on a
drone. The small model is not used inside any pipeline; it stays as a reference row only.
Same 36 DAVIS person clips (2,410 frames), IoU vs DAVIS hand labels, frames without a person
skipped, all measured on the laptop (Ryzen AI 7 350, NPU through Windows ML).

## Result

**Snap the masks to image edges.** A guided filter (radius 8, eps 1e-3, grey frame as guide,
inside the mask's box) on the NPU's keyframe masks and on every warped mask is the one change
that moves everything. It needs no training and costs 1.7 ms of one core per frame. The NPU
model's masks are decoded from 72x128 prototypes and upsampled, so their edges are soft and
a few pixels off; snapping fixes that, and it stops the chained warp from smearing.

**Then add a tiny refiner trained on the snapped chain, run on the NPU.** 16k parameters,
INT8, 0.6 ms per call on the NPU. It adds +0.004 IoU at N=2 and +0.016 at N=8 on top of the
snap (held-out val clips).

**Original Keyframe configuration.** YOLO11m-seg ran on the NPU every third frame,
with DIS warp, edge snapping and an NPU refiner. It scored 0.800 IoU on the eight
validation clips, compared with 0.802 for raw YOLO11m and 0.820 with edge snapping
every frame. In the separate simulated shake experiment, a gyro pre-warp added
0.011 IoU at N=3 and 0.030 at N=8 under strong shake.

### Ranked: live runs, frames paced at 30 fps, all 36 clips

Measured one at a time on the plugged-in laptop (`docs/eff/live.jsonl`). This session the NPU
was slower than in Stage 6 (NPU every frame: 36.5 ms/frame here vs 28-31 ms then), so compare
rows within this table.

| Rank | Config | IoU | p10 IoU | Big-model calls | ms/frame | Median latency | CPU cores | Peak memory |
|---|---|---|---|---|---|---|---|---|
| 1 | **Keyframe** (N=3 + snap + NPU refiner) | **0.791**\* | 0.655 | 1/3 | 34.8 | 31 ms | **1.18** | 1181 MB |
| 2 | N=4 + snap + NPU refiner | 0.785\* | 0.645 | 1/4 | 35.2 | 22 ms | 1.13 | 1178 MB |
| 3 | N=2 + snap + NPU refiner | 0.795\* | 0.664 | 1/2 | 36.4 | 42 ms | 1.25 | 1177 MB |
| 4 | N=2 + snap | 0.780 | 0.648 | 1/2 | 34.5 | 33 ms | 1.22 | 1163 MB |
| 5 | N=3 + snap | 0.768 | 0.626 | 1/3 | 35.2 | 25 ms | 1.03 | 1165 MB |
| 6 | NPU every frame + snap | 0.791 | 0.656 | 1 | 39.3 (falls behind) | 138 ms | 1.44 | 1156 MB |
| 7 | N=3 + snap + refiner on the CPU | 0.791\* | 0.655 | 1/3 | 36.5 | 42 ms | 1.26 | 1165 MB |
| ref | NPU every frame (Stage 6 live best) | 0.771 | 0.641 | 1 | 36.5 (falls behind) | 105 ms | 1.44 | 1156 MB |
| ref | NPU every 2nd frame + warp (Stage 6) | 0.761 | 0.635 | 1/2 | 33.4 | 32 ms | 1.16 | 1163 MB |
| ref | Small model every frame, CPU | 0.756 | 0.605 | 0 | 44.4 (falls behind) | 370 ms | 7.89 | 1154 MB |

\* The 36 clips include 24 used for refiner fitting and four for checkpoint selection.
The two 0.791 scores in this table are rounded all-clip results. They do not
establish equal validation accuracy. The call fractions describe YOLO detections
only. The refiner also uses the NPU. The original ranking prioritized all-clip
IoU, CPU use and detector calls.

### Offline, every lever (cached NPU masks, `docs/eff/offline.csv`)

IoU on all 36 clips and on the 8 held-out val clips; cheap-path ms per in-between frame on one
core, serial, idle laptop, 6 clips.

| Lever | N=2 IoU (val) | N=3 IoU (val) | N=8 IoU (val) | ms per in-between frame | Verdict |
|---|---|---|---|---|---|
| Baseline: DIS ultrafast in the mask box | 0.759 (0.793) | 0.748 (0.778) | 0.688 (0.701) | 2.0 | |
| **+ edge snap (keyframes and warps)** | **0.779 (0.810)** | **0.767 (0.793)** | **0.701 (0.707)** | 3.7 | **keep** |
| **+ snap + refiner trained on snapped chain** | 0.794 (**0.814**) | 0.790 (**0.800**) | 0.742 (**0.724**) | 6.9 CPU / NPU 0.6 ms call | **keep, on the NPU** |
| Refiner without snap (retrained, NPU keyframes, DAVIS labels) | 0.769 (0.798) | 0.763 (0.787) | 0.718 (0.718) | 5.2 | beaten by snap+refiner |
| DIS medium preset | 0.762 (0.797) | 0.752 (0.784) | 0.691 (0.710) | 10-12 | 5x the cost for +0.003 |
| DIS medium + snap | 0.780 (0.812) | 0.769 (0.797) | 0.703 (0.714) | 13 | not worth it |
| Variational refinement on ultrafast | 0.758 | 0.746 | 0.680 | 3.0 | worse |
| Forward-backward consistency (flow repair) | 0.755 | 0.741 | 0.673 | 9.5-10.7 | worse and 5x cost |
| Flow at 1/2 or 1/4 resolution | 0.755-0.756 | 0.739-0.741 | 0.664-0.671 | 1.7-1.9 | saves 0.2 ms, loses 0.005-0.02 |
| Motion gate (skip flow if the box barely changed) | 0.759 | 0.748 | 0.688 | 2.1 | never fires on DAVIS (1-3% of frames); harmless, kept for hover |
| DIS on the iGPU (OpenCL) | 0.759 | | | ~55 (kernel build fails, falls back) | broken on this driver |

Adaptive keyframe spacing does not beat fixed N at the same number of big-model calls (same
result as Stage 5), with any trigger (`docs/eff/main_sweep.csv`):

| Trigger (max gap 8) | Big-model calls | IoU | Fixed N at the same calls |
|---|---|---|---|
| Area change > 3% | 49% | 0.755 | 0.759 (N=2, 50%) |
| Area change > 5% | 37% | 0.746 | ~0.750 |
| Accumulated motion > 16 px | 42% | 0.743 | ~0.754 |
| Photometric residual > 14 | 50% | 0.738 | 0.759 |
| Flow inconsistency > 0.45 | 54% | 0.737 | 0.759 |

### Drone ego-motion (`docs/eff/ego_*.csv`)

DAVIS has no drone footage, so each clip is re-rendered through a virtual camera that sways and
jitters like a small drone (`keyframe_lab/ego.py`): pure rotation, so the render is exact, with
motion blur over a half-frame exposure. "Strong" moves the image 29 px per frame on average (p90
50 px), "mild" 10 px. A fake gyro reports each frame's rotation with noise (0.05 deg/frame) and a
constant bias (~0.5 deg/s). The NPU and small models were re-run on the rendered frames.

| Strong shake | N=2 | N=3 | N=4 | N=8 | ms per in-between frame |
|---|---|---|---|---|---|
| NPU every frame | 0.721 | | | | |
| NPU every frame + snap | 0.730 | | | | |
| Small every frame (reference) | 0.671 | | | | |
| Warp, no pre-warp | 0.700 | 0.678 | 0.660 | 0.596 | 2.2 |
| Warp + snap | 0.710 | 0.688 | 0.671 | 0.608 | 4.4 |
| **Warp + snap + gyro pre-warp** | **0.716** | **0.699** | **0.688** | **0.639** | 8.9 |
| Warp + snap + KLT/RANSAC pre-warp | 0.706 | 0.685 | 0.665 | 0.602 | 25.6 |

Mild shake: gyro pre-warp adds only +0.001 to +0.006 over snap; KLT/RANSAC loses 0.01 to 0.03
there. Feature-based homography costs 25 ms and is fooled by the person and parallax; the gyro is
free on a drone and helps most exactly where keyframes are far apart. The gyro pre-warp here is
numpy on float64 coordinates (8.9 ms); it is one 3x3 homography per frame, so a fused remap would
bring it near the plain warp's cost.

## Training options

- **E1, refiner, done here (CPU, 12 min).** Retrained `RefinerLite` on the 28 DAVIS train clips
  with the NPU model's keyframes, the snapped chain as input and DAVIS person labels as target
  (`models/refiner_lite_m288snap.*`). Trained on the unsnapped chain instead, it is worse than
  snap alone at N <= 4 and breaks when fed snapped masks (0.765 at N=2), so it must be trained on
  what it will see. INT8 (onnxruntime QDQ, per-channel) runs on the NPU in 0.6 ms per call (CPU
  FP32 1.8 ms, CPU INT8 2.6 ms); INT8 moves its output by 0.07 logits on average (outputs average
  1.3). The live NPU refiner rows above use the INT8 copy.
- **E2, QAT of YOLO11m so attention and upsample stay on the NPU: the biggest lever left, needs a
  GPU.** Measured on the NPU at 384x640 (`docs/eff/npu_float_cost.jsonl`): the all-INT8 export
  (every op on the NPU, but wrong masks) takes 22 ms and 8 CPU-ms per call; the deployed export,
  which keeps the C2PSA block and the proto upsample in float on the CPU, takes 53 ms and 37
  CPU-ms per call. So those two blocks are ~60% of each keyframe's latency and ~80% of its CPU
  time. Fixing their INT8 accuracy (QAT, or mixed precision such as A16W8 on those blocks if
  the VitisAI compiler accepts it) would cut keyframe CPU by ~4x. This laptop has CPU-only
  PyTorch (no CUDA, no DirectML or ROCm build for the Radeon 860M), and QAT of YOLO11m needs a
  COCO-scale person set; that is a Colab (or any CUDA GPU) job, not a laptop job. Not attempted,
  no numbers faked.
- **E3, Deep Feature Flow style feature warping: not recommended.** Warping backbone features
  still runs the neck and seg head (roughly half of YOLO11m) on every in-between frame, on the
  NPU, where the current in-between frame runs no network at all (3.7 ms of CPU, or +0.6 ms of
  NPU for the refiner). It would raise per-frame NPU energy, and it needs GPU training. Skipped.

## Candidate settings for a future drone test

1. Keyframe model: YOLO11m-seg INT8 288x512 on the NPU, every 3rd frame (N=4 if the battery
   matters more than ~0.006 IoU).
2. Between keyframes: DIS ultrafast in the mask's box, pre-warped by the gyro rotation, then the
   guided-filter snap (r=8, eps 1e-3), then the INT8 refiner on the NPU. Snap the keyframe mask
   too.
3. Skip: forward-backward checks, medium DIS, lower-resolution flow, adaptive keyframe triggers,
   feature-based (KLT/RANSAC) stabilization, DIS on the iGPU.
4. Next: get the two float blocks onto the NPU (E2, on a GPU) for ~4x less CPU per keyframe.

## Energy on battery

Measured on battery (79% down to 38%), HWiNFO logging, 120 s idle baseline, frames paced at 30
fps, 2 rounds in rotated order (`docs/eff/energy.json`, specs in `docs/eff/energy_specs.json`).
Energy per frame is above idle, over the clips' own time windows. The whole-system
column uses battery discharge. The CPU package and NPU columns use HWiNFO sensors.

| Config | IoU | Whole system mJ/frame | CPU package mJ/frame | NPU mJ/frame | CPU cores | Median latency |
|---|---|---|---|---|---|---|
| **Keyframe** (N=3 + snap + NPU refiner) | **0.791** | **234** (226 / 242) | 145 | 22 | 1.11 | 27 ms |
| NPU every frame | 0.771 | 309 (301 / 317) | 194 | 36 | 1.34 | 33 ms |
| NPU every frame + snap | 0.791 | 344 (327 / 361) | 225 | 38 | 1.37 | 55 ms |
| Small every frame, CPU | 0.756 | 977 (1007 / 947) | 750 | 0 | 7.74 | 1055 ms (falls behind) |
| Small every frame + snap, CPU | 0.774 | 1111 (1114 / 1107) | 796 | 0 | 7.74 | 1361 ms (falls behind) |

In this historical session Keyframe used **24% less energy above idle** than
raw YOLO11m every frame and 32% less than YOLO11m every frame with snapping.
Including idle draw, the differences were about 6% and 13%. Compare configurations
within a session because the idle power and the workload both changed between runs.

The NPU itself is a small part of the bill (22-38 mJ per frame); most of the saving is CPU and
SoC time not spent around each NPU call. That is why E2 (getting the two float blocks onto the
NPU) is the next lever.

## Reproduce

The original sweep commands below refer to the [Stage 7 revision](https://github.com/anshiwang8/keyframe/tree/185c8e5).
For a complete replay of the current comparison use the [validation commands](../validation/README.md#reproduce-the-checks).

```bash
PYTHONPATH=. python scripts/run_eff.py data/DAVIS --grid main --workers 8      # A/B/C levers
PYTHONPATH=. python scripts/run_eff.py data/DAVIS --grid snap2 --workers 6     # snap radius/strength
PYTHONPATH=. python scripts/train_refiner_lite.py data --snap --keyframes yolo11m-seg_288x512_int8_npu@npu \
    --target davis --max-gap 8 --data-out runs/eff/refiner_train_m288snap.npz
PYTHONPATH=. python scripts/train_refiner_lite.py train --data-out runs/eff/refiner_train_m288snap.npz \
    --out models/refiner_lite_m288snap.pt                                       # .venv-quark (has torch)
for L in strong mild; do
  PYTHONPATH=. python scripts/ego.py data/DAVIS --level $L --model weights/yolo11m-seg_288x512_int8_npu.onnx --device npu --tag m288npu
  PYTHONPATH=. python scripts/ego.py data/DAVIS --level $L --model weights/yolo11n-seg.pt --tag tiny   # system python
  PYTHONPATH=. python scripts/run_eff.py data/DAVIS --grid ego --ego runs/ego/$L --workers 3
done
PYTHONPATH=. python scripts/run_eff.py data/DAVIS --grid final --workers 6
# The original local timing wrapper was not versioned. The raw results are in this directory.
PYTHONPATH=. python scripts/eff_report.py
```

[Back to the README](../../README.md)
