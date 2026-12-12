# Keyframe

**Video segmentation for battery- and compute-limited devices: run an accurate model on keyframes, propagate its masks with optical flow. Measured on a laptop NPU.**

[Results](#results) · [Method](#method) · [Trade-offs](#engineering-decisions-and-trade-offs) · [Limitations](#limitations-and-failure-cases) · [Reproduce](#reproducing-the-results) · [Write-up by stage](#documentation)

![Side-by-side masks on DAVIS motocross-jump, parkour and soccerball, with live IoU, time and energy graphs](docs/video/keyframe.gif)

<sub>Left: YOLO11n-seg on every frame (CPU). Middle: YOLO11m-seg INT8 on every frame (NPU). Right: Keyframe, the Stage 7 live setup: YOLO11m-seg INT8 on every 3rd frame (NPU), DIS optical flow in between, masks snapped to image edges, plus a small refiner on the NPU. White outline: DAVIS hand label. Clips: `motocross-jump` (the small model loses the rider; Keyframe also drops here), `parkour` (all three close) and `soccerball` (the small model loses the ball). Full video with four person clips: [`keyframe.mp4`](docs/video/keyframe.mp4).</sub>

A drone that follows a person, a robot avoiding people, a body camera or a smart doorbell all
need a segmentation mask on every frame, from a battery, on a small chip that is also busy with
everything else: flight control, tracking, video encoding, the radio. Small models are cheap but
drop the subject on hard frames; larger models are more accurate but cost too much compute and
power to run on every frame. This project measures two ways around that on an AMD Ryzen AI
laptop, used here as a stand-in for an edge device with a neural processing unit (NPU): run the
larger model on the NPU, and run it only on some frames ("keyframes"), moving its mask along
with the motion in the frames in between. The idea is borrowed from frame generation in DLSS:
an expensive result every few frames, cheap motion-based ones in between.

What an edge device gets from that:

- **A shared accelerator.** Keyframe makes a third of the segmentation-model calls, so more of
  the NPU's time is left for other models, such as detection, tracking or depth.
- **CPU headroom.** Keyframe uses 1.1 CPU cores against 7.7 for the small model on the CPU,
  leaving the cores for control loops and everything else that has to run on time.
- **Battery.** Keyframe uses 234 mJ per frame against 309 mJ for the same model on every frame
  and 977 mJ for the small model on the CPU, at higher accuracy than either.

None of this was tested on a drone or on aerial footage. All results come from one laptop NPU
on ground-level DAVIS clips; see [what would change on a drone](#what-would-change-on-a-drone).

Every configuration was scored on all 36 DAVIS 2017 clips that contain people (2,410 frames)
against DAVIS's hand-drawn masks, and timed, profiled and power-logged on the laptop.

**Keyframe**, the best live setup (Stage 7), is the pipeline this repo recommends: the
off-the-shelf YOLO11m-seg (INT8) on the NPU on every 3rd frame, DIS flow in between,
every mask snapped to image edges with a guided filter, and a 16k-parameter refiner on the NPU.
Keyframe is the name of the pipeline, not a new model; YOLO11m-seg is its keyframe model.
It matches the big model's live accuracy with a third of its calls and less energy, and beats
the small model on every measure, even when the small model gets the same edge snapping.

| Live, 30 fps, on battery | IoU | p10 | Energy / frame | CPU cores | Latency p50 / p95 |
|---|---|---|---|---|---|
| **Keyframe** (YOLO11m every 3rd frame + flow + snap + refiner, NPU) | **0.791** | **0.655** | **234 mJ** | **1.1** | **27 / 186 ms** |
| YOLO11m every frame + snap, NPU | 0.791 | 0.656 | 344 mJ | 1.4 | 55 / 423 ms |
| YOLO11m every frame, NPU | 0.771 | 0.641 | 309 mJ | 1.3 | 33 / 58 ms |
| YOLO11n every frame + snap, CPU | 0.774 | 0.619 | 1111 mJ | 7.7 | falls behind |
| YOLO11n every frame, CPU | 0.756 | 0.605 | 977 mJ | 7.7 | falls behind |
| YOLO11n INT8 384x640 every frame, NPU\*\* | 0.741 | 0.544 | 369 mJ\*\* | 0.8\*\* | 20 / 23 ms |
| YOLO11n INT8 288x512 every frame, NPU\*\* | 0.727 | 0.511 | 332 mJ\*\* | 0.7\*\* | 17 / 19 ms |

\*\*YOLO11n power measured separately from other power measurements. ([`docs/nano`](docs/nano/)).

So Keyframe pays off live too: same IoU as the big model on every frame at 32% less
energy than that config with snapping (24% less than without it), and about a quarter of the
small model's energy at higher accuracy. Caveats: one laptop, DAVIS clips replayed at 30 fps
(ground-level footage, plus a simulated drone-shake test), not tested on a drone. The refiner was
trained on 28 of the 36 clips; on the 8 held-out clips Keyframe scores 0.800 vs 0.802 for the
big model on every frame. Keyframes still block the loop, hence the 186 ms p95 latency. Details:
[`docs/eff`](docs/eff/README.md).

**Why the small model runs on the CPU while everything else runs on the NPU:** the baseline
is YOLO11n as most people would run it, in float PyTorch on the CPU, which is also its most
accurate form (0.756 IoU). We tried it on the NPU too. There it gets faster (about 15 ms per
call at 288x512) but INT8 costs it 0.015 IoU (YOLO11m loses only 0.004), so it scores 0.741 at
384x640 and 0.727 at 288x512. YOLO11m on the NPU still beats it on 23 of 36 clips at 384x640
and 29 of 36 at 288x512. The NPU also favours the wider model: YOLO11m has about 12x the FLOPs
of YOLO11n but takes only about 2x the time per call, because the nano model's thin layers
leave most of the NPU idle and every call pays a fixed overhead.

For recorded video, running YOLO11m on the NPU on every 3rd frame with flow in between takes
**14.7 ms and 170 mJ per frame** at 0.762 IoU, the fastest and cheapest setup measured before
Stage 7 (that run had no edge snapping or refiner).

## Contents

- [Results](#results)
- [Method](#method)
- [Engineering decisions and trade-offs](#engineering-decisions-and-trade-offs)
- [Limitations and failure cases](#limitations-and-failure-cases)
- [Hardware requirements](#hardware-requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [References](#references)
- [License](#license)

## Results

All numbers in this section come from one laptop: AMD Ryzen AI 7 350 (8 Zen 5 cores, Radeon
860M, XDNA 2 NPU), Windows 11, NPU driver 32.0.20102. IoU is intersection over union with the
DAVIS person masks, averaged over all 2,410 frames; p10 is the 10th-percentile frame, because
the bad frames are what a viewer notices. Configurations ran one at a time on an otherwise idle
machine.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/laptop_dark.png">
  <img alt="Accuracy, CPU cores and energy per frame for seven configurations on battery, two of them older measurements" src="docs/assets/laptop_light.png">
</picture>

### Live camera

Frames are fed at 30 fps with no look-ahead, as from a live camera. Latency is from a frame's
arrival to its mask ([`docs/npu/live.jsonl`](docs/npu/live.jsonl)). These are Stage 6 runs,
before edge snapping and the refiner; bold marks the Stage 6 pick. Keyframe, the current
recommendation, is in the [Stage 7 table](#stage-7-edge-snapping-and-an-npu-refiner).

| Live, 30 fps | IoU | p10 | Latency p50 / p95 | CPU cores | Peak memory |
|---|---|---|---|---|---|
| YOLO11n every frame, CPU (PyTorch) | 0.756 | 0.605 | 79 / 325 ms, falls behind | 7.9 | 1150 MB |
| **YOLO11m INT8 288x512 every frame, NPU** | **0.771** | **0.641** | **28 / 32 ms** | **1.2** | **1156 MB** |
| YOLO11m INT8 288x512 every 2nd frame + flow, NPU | 0.761 | 0.635 | 26 / 34 ms | 0.7 | 1163 MB |
| YOLO11m INT8 384x640 every 2nd frame + flow, NPU | 0.772 | 0.635 | 37 / 48 ms | 0.9 | 1198 MB |
| YOLO11m INT8 384x640 every frame, NPU | 0.781 | 0.646 | 236 / 494 ms, falls behind | 1.2 | 1193 MB |
| YOLO11m INT8 288x512 every 2nd frame, catch-up warp, NPU | 0.703 | 0.520 | 11 / 485 ms | 1.0 | 1159 MB |
| YOLO11n INT8 384x640 every frame, NPU | 0.741 | 0.544 | 20 / 23 ms | 0.8\* | 1039 MB |
| YOLO11n INT8 288x512 every frame, NPU | 0.727 | 0.511 | 17 / 19 ms | 0.6\* | 1028 MB |

### Recorded video

The pipeline can read ahead, so the NPU computes the next keyframe while the CPU propagates
the frames before it ([`docs/npu/results.jsonl`](docs/npu/results.jsonl)). Inputs are 384x640.
Stage 6 runs, no edge snapping or refiner; bold marks the fastest recorded setup.

| Recorded | IoU | p10 | ms / frame | CPU cores | Peak memory |
|---|---|---|---|---|---|
| YOLO11n every frame, CPU (PyTorch) | 0.756 | 0.605 | 35.9 | 7.9 | 1154 MB |
| YOLO11m INT8 every 3rd frame + flow, CPU (serial, Stage 5) | 0.766 | 0.626 | 29.8 | 3.1 | 816 MB |
| YOLO11m FP32 every 3rd frame + flow, iGPU (DirectML) | 0.766 | 0.629 | 24.5 | 2.1* | 1123 MB |
| **YOLO11m INT8 every 3rd frame + flow, NPU** | **0.762** | **0.623** | **14.7** | **1.9** | **1199 MB** |
| YOLO11m INT8 every 2nd frame + flow, NPU | 0.772 | 0.635 | 20.5 | 1.7 | 1200 MB |
| YOLO11m INT8 every frame, NPU | 0.781 | 0.646 | 38.8 | 1.2 | 1194 MB |
| YOLO11n INT8 every frame, NPU | 0.741 | 0.544 | 18.5 | 1.3\* | 1040 MB |

With the same look-ahead as the NPU rows, the CPU pipeline takes 27.2 ms per frame.

CPU cores in both tables were re-measured plugged in on 2026-12-11, after a fix that stopped
the count from including JPEG decoding and scoring between clips; the other columns are from
the original runs ([`docs/npu/cpu_rerun.jsonl`](docs/npu/cpu_rerun.jsonl)). \*The iGPU row and the
YOLO11n NPU rows ([`docs/nano/results.jsonl`](docs/nano/results.jsonl)) were not re-run and still use the old count, which usually ran about 0.2 cores high and up to 0.8. In the re-run, the
288x512 every-frame config kept up at 30 fps with a 31 ms median latency (28 ms originally),
and the catch-up config scored 0.727 IoU (0.703 originally); catch-up is timing-sensitive.

### Energy

Whole-laptop energy per frame on battery, above a 2-minute idle baseline (23.3 W), from
HWiNFO sensor logs; mean ± spread of 3 runs in rotated order
([`docs/energy`](docs/energy/README.md)). Stage 6 session, before edge snapping and the
refiner; Keyframe's energy is in the [Stage 7 table](#stage-7-edge-snapping-and-an-npu-refiner).

| On battery | IoU | Energy / frame | CPU package / frame | NPU power |
|---|---|---|---|---|
| YOLO11n every frame, CPU, live 30 fps | 0.756 | 1009 ± 70 mJ | 760 ± 103 mJ | 0.00 W |
| **YOLO11m every frame, NPU, live 30 fps** | **0.771** | **326 ± 15 mJ** | **215 ± 3 mJ** | 1.10 W |
| YOLO11m every 2nd frame + flow, NPU, live 30 fps | 0.761 | 249 ± 6 mJ | 133 ± 18 mJ | 0.74 W |
| **YOLO11m every 3rd frame + flow, NPU, recorded** | **0.762** | **170 ± 16 mJ** | **122 ± 8 mJ** | 0.90 W |
| YOLO11m every 3rd frame + flow, CPU, recorded | 0.766 | 480 ± 10 mJ | 389 ± 22 mJ | 0.00 W |
| YOLO11n INT8 384x640 every frame, NPU, live 30 fps\*\* | 0.741 | 369 ± 9 mJ | 315 ± 4 mJ | 0.81 W |
| YOLO11n INT8 288x512 every frame, NPU, live 30 fps\*\* | 0.727 | 332 ± 4 mJ | 269 ± 6 mJ | 0.75 W |
| YOLO11n INT8 384x640 every frame, NPU, recorded\*\* | 0.741 | 299 ± 4 mJ | 248 ± 4 mJ | 1.01 W |

\*\*Old measurement, from an earlier battery session with a 14.6 W idle baseline
([`docs/nano/energy.json`](docs/nano/energy.json)); not directly comparable to the rows above.
In that session YOLO11m every frame on the NPU measured 479 mJ (326 here) and YOLO11m every
3rd frame + flow, recorded, measured 261 mJ (170 here), beating nano recorded on every axis.

On battery the small model slows from 35.9 to 63.6 ms per frame and falls further behind a 30
fps camera; the NPU configurations barely change (recorded, every 3rd frame: 14.7 to 15.8 ms).

### Stage 7: edge snapping and an NPU refiner

Same battery method as above, 2 runs per config in rotated order, 120 s idle baseline, run on
2026-12-11 ([`docs/eff`](docs/eff/README.md#energy-on-battery)). Net energy isn't comparable
across sessions (the idle baseline moves), so compare these rows with each other, not with the
table above.

| On battery, live 30 fps | IoU | Energy / frame | CPU package / frame | NPU / frame |
|---|---|---|---|---|
| **Keyframe** (YOLO11m every 3rd frame + flow + snap + NPU refiner) | **0.791** | **234 mJ** (226 / 242) | **145 mJ** | 22 mJ |
| YOLO11m every frame, NPU | 0.771 | 309 mJ (301 / 317) | 194 mJ | 36 mJ |
| YOLO11m every frame + snap, NPU | 0.791 | 344 mJ (327 / 361) | 225 mJ | 38 mJ |
| YOLO11n every frame, CPU | 0.756 | 977 mJ (1007 / 947) | 750 mJ | 0 |
| YOLO11n every frame + snap, CPU | 0.774 | 1111 mJ (1114 / 1107) | 796 mJ | 0 |

What made the difference: a guided filter (radius 8) that snaps the NPU model's soft,
upsampled mask edges and every warped mask onto image edges (+0.020 IoU on every frame, 1.7 ms
of one core), and the Stage 5 refiner retrained on the snapped chain with DAVIS labels and run
as INT8 on the NPU (0.6 ms per call). Forward-backward checks, slower DIS presets,
lower-resolution flow, adaptive keyframe triggers, feature-based stabilization and DIS on the
iGPU were all tested and lost. Under simulated drone shake, pre-warping with a gyro adds up to
+0.03 IoU.

### Per clip

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/per_clip_dark.png">
  <img alt="Per-clip IoU difference between YOLO11m on the NPU and YOLO11n on the CPU for 36 DAVIS clips" src="docs/assets/per_clip_light.png">
</picture>

The averages hide a split. YOLO11m on the NPU beats the small model on **19 of 36 clips** and
loses on 17; the median clip difference is +0.005. Its lead comes from a few hard clips where
the small model loses people for many frames (`bike-packing` +0.284, `motocross-jump` +0.197,
`motocross-bumps` +0.077). On most other clips the two are within 0.05 of each other, and on
`crossing` the small model wins by 0.125 ([`docs/npu/per_clip.csv`](docs/npu/per_clip.csv)).

### Summary

- **Live:** Keyframe (Stage 7) matches YOLO11m on every frame at 0.791 IoU with 24% less
  energy (32% less than the same model with snapping), and beats the small model on the CPU by
  0.035 IoU at about a quarter of its energy, on 1.1 cores instead of 7.7. Before snapping and
  the refiner (Stage 6), YOLO11m on the NPU on every frame was the live pick, and keyframing
  only traded IoU for energy.
- **Recorded:** NPU keyframing every 3rd frame is 2.4x faster than the small model at slightly
  higher IoU, and uses 2.8x less energy than the same pipeline with the model on the CPU.
- **Where it matters:** the gain is concentrated in hard frames where the small model drops the
  subject entirely. On DAVIS `soccerball` ([below](#limitations-and-failure-cases)), the small
  model misses the ball in 19 of 48 frames.

<details>
<summary><b>Earlier results on a 4-core cloud CPU (stages 1 to 5)</b></summary>

<br>

Before the NPU, every model ran on the CPU. Stages 2 to 4 used the largest model (YOLO11x-seg,
FP32) as the keyframe model and full-frame DIS flow; Stage 5 made the pipeline cheaper. Same 36
clips, cost model checked against end-to-end runs ([`docs/lean`](docs/lean/README.md),
[`docs/stage2`](docs/stage2/README.md)).

| Cloud CPU, 4 cores | IoU | p10 | ms / frame (measured) | Peak memory |
|---|---|---|---|---|
| YOLO11x-seg every frame | 0.802 | 0.671 | 487 | 1475 MB |
| Stage 2: YOLO11x-seg every 4th frame + full-frame DIS medium | 0.770 | 0.626 | 160 | 1491 MB |
| Stage 5: YOLO11m-seg INT8 every 3rd frame + DIS ultrafast in the mask's box | 0.763 | 0.625 | 51 | 335 MB |
| YOLO11n-seg every frame | 0.754 | 0.599 | 34 | 921 MB |

On the cloud CPU, keyframing never beat simply running the small model on every frame. That is
what motivated moving the keyframe model to the NPU.

</details>

## Method

### Recorded video: look-ahead pipeline

```mermaid
flowchart LR
    R["Reader thread<br/>decodes frames ahead"] -- "keyframe k+N,<br/>as soon as it is read" --> NPU["NPU worker<br/>YOLO11m-seg INT8, 384x640"]
    R -- "frames k+1 to k+N-1" --> F["DIS flow inside the<br/>mask's grown box (CPU)"]
    F --> W["warp the previous<br/>soft mask"]
    W --> M["mask for each frame"]
    NPU -- "keyframe mask; the loop waits<br/>only if it isn't back yet" --> M
    M -. "previous mask" .-> F
```

The NPU works on keyframe k+N while the CPU warps frames k+1 to k+N-1, so the steady-state cost
per frame is max(NPU time / N, flow time) rather than their sum. Every mask is identical to the
serial pipeline's, so accuracy can be scored from cached masks. The cost is latency: a mask is
ready about N frames plus one model call after its frame, which is fine for files and not for
a camera.

### Live camera: blocking pipeline (Keyframe)

```mermaid
flowchart LR
    C["camera frame t<br/>30 fps"] --> Q{"keyframe?<br/>every 3rd frame"}
    Q -- "yes" --> NPU["YOLO11m-seg INT8 on the NPU<br/>288x512, wait for the result"]
    NPU --> SK["edge snap<br/>(guided filter)"]
    Q -- "no" --> F["DIS flow inside the<br/>mask's grown box (CPU)"]
    F --> W["warp the previous mask,<br/>then edge snap"]
    W --> R["refiner, INT8<br/>on the NPU"]
    SK --> M["mask for frame t"]
    R --> M
    SK -. "previous mask" .-> F
    W -. "previous mask<br/>(unrefined)" .-> F
```

With no look-ahead, the loop waits for the NPU on keyframes. At 288x512 one NPU call takes
about 28 ms end to end, inside the 33 ms frame budget. Keyframe (Stage 7) calls it on every 3rd
frame and fills the frames between with the warped, snapped and refined mask, which scores the
same 0.791 IoU as running the model on every frame with the snap, on fewer CPU cores and less
energy. Keyframes still block the loop, so p95 latency is higher (186 ms on battery).

*Historical (Stage 6, before edge snapping and the refiner):* N=1 (no flow at all) was the most
accurate live setting, 0.771 IoU, and keyframing only traded IoU for energy. The alternative, a
non-blocking catch-up pipeline that warps a late keyframe result forward through the buffered
flows (Li et al., CVPR 2018), never waits but scored lower (last YOLO11m row of the live table).

### Optical-flow mask propagation

Between keyframes the mask is carried forward with OpenCV's DIS optical flow (Kroeger et al.,
ECCV 2016) in its ultrafast preset ([`keyframe_lab/lean.py`](keyframe_lab/lean.py)). For each
frame:

1. Take the bounding box of the previous mask, grown by 15% of its size plus 16 px.
2. Compute backward flow from the current frame to the previous one, inside that box only.
3. Remap the previous soft mask through the flow (bilinear) and threshold it at 0.5.

Restricting flow to the box made it cheaper and slightly more accurate, because flow errors far
from the person can no longer drag mask pixels around. With the box, DIS ultrafast at full
resolution (1.6 ms per frame for flow and warp on the cloud CPU) matches full-frame DIS medium
(16.5 ms) on accuracy. Warping frame to frame ("chained") beats one long warp from the keyframe
at every spacing above 2, and both beat reusing the last mask: 0.714 vs 0.530 IoU with a
keyframe every 8th frame ([`docs/stage2`](docs/stage2/README.md)).

### Keyframe selection

Keyframes are on a fixed schedule, every Nth frame. Two adaptive triggers were built and
measured, and neither beat the schedule at the same number of model calls:

| Trigger | How it works | Result |
|---|---|---|
| Learned (Stage 4) | Linear model predicts the warped mask's IoU from 6 cheap features; keyframe when the prediction drops below a threshold | Within ±0.03 IoU of every-N, and needs a reverse flow every frame for its features |
| Drift (Stage 5) | Photometric residual in the mask's edge band after warping, no extra flow call | 0.774 IoU at 44% keyframes vs 0.774 at 33% for every-N |

Details: [`docs/stage4`](docs/stage4/README.md), [`docs/lean`](docs/lean/README.md).

### Learned refiner

A warped mask drifts: its edges lag the person and errors pile up with each frame since the
keyframe. A small network that corrects the warped mask can buy back that accuracy without
another keyframe. Three refiners were trained. The Stage 7 one is part of Keyframe, the
recommended pipeline; the Stage 4 and Stage 5 ones are historical and not used by it.

| | Refiner (Stage 4, historical) | Refiner lite (Stage 5, historical) | Keyframe refiner (Stage 7, current) |
|---|---|---|---|
| Network | 118k-parameter U-Net | 16k-parameter U-Net (`RefinerLite`) | Same `RefinerLite` network, retrained |
| Input | current frame, warped mask, forward-backward flow confidence, at 256x144 | RGB frame + warped soft mask, 96x96 crop around the mask, no confidence input | Same as Stage 5, but the warped mask has already been edge-snapped |
| Output | correction to the warped mask's logit, upsampled and added at full resolution, so sharp edges survive where there is nothing to fix | logit correction inside the mask's edge band only | Same as Stage 5 |
| Trained on | YOLO11x-seg keyframes, YOLO11x-seg masks as target | YOLO11x-seg keyframes, YOLO11x-seg masks as target | YOLO11m-seg INT8 288x512 NPU keyframes, snapped chain as input, DAVIS hand labels as target (28 train clips) |
| Runs on | PyTorch, CPU | ONNX Runtime, CPU | ONNX Runtime INT8 (QDQ) on the NPU |
| Cost per frame | 14.7 ms, plus 37 ms for the reverse flow its confidence input needs | 2.8 ms | 0.6 ms per NPU call (1.8 ms FP32 on the CPU) |
| Gain on DAVIS val clips | +0.006 / +0.025 / +0.056 IoU at N=4 / 8 / 16 | +0.001 / +0.009 / +0.015 IoU at N=4 / 8 / 12 | +0.004 / +0.007 / +0.016 IoU at N=2 / 3 / 8, on top of the snap |
| Weights | `models/refiner.pt` | `models/refiner_lite.{pt,onnx}` | `models/refiner_lite_m288snap{.onnx,_int8.onnx,.json}` |

**Historical conclusion (stages 4 and 5, before edge snapping).** The Stage 4 refiner helps
more the further a frame is from its keyframe and lifts the worst frames most (p10 0.470 to
0.548 at N=8), but its +46 ms per frame cost more than calling the keyframe model more often.
The lite version cut the cost by 16x and raised edge-pixel accuracy from 0.72 to 0.86 on
held-out training clips, yet added at most 0.015 IoU on DAVIS validation clips, worth +0.005 to
+0.01 at equal compute and only at N of 8 or more. At that point neither was worth keeping:
at the short keyframe spacings the NPU allows (N of 1 to 3) there was little drift left to
correct. That conclusion held for the Stage 6 pipelines and is superseded for Stage 7.

**Current (Stage 7).** Two things changed. First, the guided-filter snap fixes the soft,
upsampled edges of the NPU model's masks, so what is left for a refiner is a different error
than before. Second, the refiner is now trained on exactly what it sees at run time: the NPU
model's keyframes, the snapped chain, and DAVIS labels instead of the big model's masks. A
refiner trained on the unsnapped chain is worse than the snap alone at N of 4 or less and
breaks when fed snapped masks (0.765 at N=2), so the snap settings and the refiner must stay
in sync. Running it as INT8 on the NPU makes it nearly free for the CPU (0.6 ms per call). In
Keyframe it runs on every in-between frame, after the warp and snap; keyframe masks are
snapped but not refined, and the next warp starts from the unrefined snapped mask
([`keyframe_lab/eff.py`](keyframe_lab/eff.py) `EffPipeline`). With the snap, it lifts live IoU
at N=3 from 0.768 to 0.791. The refiner's all-clip numbers include its 28 training clips; on
the 8 held-out clips Keyframe scores 0.800. Details in [`docs/eff`](docs/eff/README.md#training-options),
[`docs/stage4`](docs/stage4/README.md) and [`docs/lean`](docs/lean/README.md).

### NPU acceleration

YOLO11m-seg is exported to ONNX with a fixed input shape, quantized to INT8 (QDQ) with ONNX
Runtime, and run through AMD's VitisAI execution provider, which Windows ML downloads and
registers ([`keyframe_lab/winml_eps.py`](keyframe_lab/winml_eps.py),
[`keyframe_lab/ort_seg.py`](keyframe_lab/ort_seg.py)). Letterboxing and mask decoding run in
OpenCV and NumPy, with no PyTorch at run time.

Plain INT8 lost accuracy on the NPU: 0.728 IoU vs 0.785 for the same file on the CPU.
Comparing each block's output between CPU and NPU
([`scripts/npu_layer_diff.py`](scripts/npu_layer_diff.py)) showed blocks 0 to 9 matching
(correlation above 0.998), the C2PSA attention block collapsing (0.51) and the mask-prototype
upsample garbling its output (0.10). Keeping just those two blocks in float, on the CPU, brought
the NPU to 0.781 ([`docs/npu`](docs/npu/README.md#getting-the-npu-to-agree-with-the-cpu)).

### Evaluation

Each model runs once per clip and its masks and per-frame latency are cached. Strategies are
replayed from the caches through an oracle that counts every model, flow and warp call, so a
strategy can't under-report its cost. Timing claims are then checked with the real models end
to end, one configuration per process. DAVIS doesn't name object classes, so a DAVIS object
counts as a person if YOLO11x-seg covers more than half of it. Of the 53 DAVIS clips with
people, 17 were dropped because more than 25% of the detected person pixels fall on people
DAVIS didn't label (mostly crowds). Full protocol: [`docs/method.md`](docs/method.md);
per-clip decisions: [`docs/stage2/sequences.csv`](docs/stage2/sequences.csv).

## Engineering decisions and trade-offs

| Decision | Why | What it costs |
|---|---|---|
| YOLO11m (22.4M parameters) as the keyframe model, not YOLO11x (62.1M) | On the CPU, INT8 m at a short keyframe spacing beat INT8 x at a longer one for the same compute between about 35 and 75 ms/frame, and m fits the NPU's frame budget | 0.786 vs 0.802 IoU when each runs on every frame (FP32, cloud CPU) |
| INT8 with two blocks kept in float | Plain INT8 lost 0.057 IoU on the NPU | Those blocks run on the CPU on every keyframe |
| 288x512 input for live, 384x640 for recorded | One NPU call drops from about 38 to 29 ms, under the 33 ms budget | 0.781 to 0.771 IoU on every frame |
| Flow only inside the mask's grown box | At N=8, flow and warp went from 3.5 to 1.6 ms (ultrafast) and IoU went up slightly (0.709 to 0.714) | A person who appears outside the box is missing until the next keyframe |
| DIS ultrafast at full resolution | With the box, it matches full-frame DIS medium at a tenth of the time | Downscaling the flow further saved little and cost 0.02 to 0.03 IoU, so it stays at full resolution |
| Fixed every-N keyframe schedule | Learned, drift, area, motion and flow-consistency triggers didn't beat it (stages 4, 5, 7) | No early keyframe on a scene cut or sudden motion |
| Guided-filter edge snap on every mask (Stage 7) | +0.020 IoU on every frame, +0.019 at N=3, for 1.7 ms of one core | Can pull an edge onto a strong background edge next to the person |
| Refiner retrained on the snapped chain, INT8 on the NPU (Stage 7) | +0.004 to +0.016 IoU on held-out clips for 0.6 ms of NPU per frame; the Stage 5 refiner wasn't worth it without the snap | One more model to keep in sync with the snap settings: trained on unsnapped masks it hurts |
| Blocking live pipeline instead of catch-up | 0.761 vs 0.703 IoU at 30 fps with N=2 | Latency follows the NPU call on keyframes (p95 34 ms) |
| ONNX Runtime with OpenCV/NumPy pre- and post-processing, no PyTorch at run time | Less CPU work around each accelerator call | The VitisAI runtime adds about 380 MB, so memory ties the small model |

## Limitations and failure cases

- **The NPU model wins on 19 of 36 clips, not all of them.** On most clips the two models are
  within 0.05; on `crossing` the small model is 0.125 ahead at 288x512 (0.058 at 384x640). The
  average lead (0.771 vs 0.756) comes from a few hard clips.
- **Memory is a tie.** The NPU process peaks at 1.15 to 1.2 GB, the same as the small model
  through PyTorch. The VitisAI runtime and compiled model add about 380 MB over the same
  pipeline on the CPU (816 MB).
- **Look-ahead isn't available live.** The 14.7 ms recorded result reads keyframes ahead.
  Live, keyframes block the loop instead: Keyframe's median latency is 27 ms but its p95 is
  186 ms on battery. (Historical, Stage 6: without the snap and refiner, keyframing every 3rd
  frame with catch-up warping scored 0.732 IoU at 24 fps, below the small model.)
- **Occlusion breaks propagation.** A warped mask can't know the person went behind something,
  and a person who enters after a keyframe is missing until the next one. With a keyframe every
  8th frame, IoU on occlusion frames is 0.417 vs 0.708 on normal frames
  ([`docs/stage4`](docs/stage4/README.md)).
- **One laptop, one task.** Person masks (plus one soccer-ball clip) on DAVIS 2017, on one
  Ryzen AI 7 350. Energy comes from one battery session; idle draw was high (23.3 W, screen
  on) and is subtracted, and one run that started at 30% battery, where Windows Energy Saver
  throttles, was dropped.
- **No separate iGPU power sensor.** The Radeon 860M's power is inside the package figure.
- **No drone, no aerial footage.** Everything here is from one laptop on ground-level DAVIS
  clips; the drone framing is a target, not a result. See below.
- **No NPU webcam demo yet.** The live numbers come from DAVIS clips paced at camera rate;
  `scripts/live.py` (webcam) runs the Stage 3 CPU pipeline.

### What would change on a drone

These are the known gaps between the measured setup and a real drone, with what the repo
already says about each:

- **Ego-motion.** A drone's camera moves and shakes on its own, which DAVIS clips mostly don't.
  Flow then has to explain the whole image moving, and warped masks drift faster. Stage 7
  simulated drone shake on DAVIS (pure camera rotation plus jitter) and pre-warped each frame
  with a noisy fake gyro: +0.011 IoU at N=3 and +0.030 at N=8 under strong shake
  ([`docs/eff`](docs/eff/README.md)). A real drone would need its IMU/gyro feeding that
  pre-warp; feature-based stabilization (KLT/RANSAC) was slower and lost.
- **Aerial footage.** YOLO11m-seg was trained on COCO, which is mostly ground-level photos.
  People seen from above, small and far away, will likely need a fine-tune on aerial data such
  as VisDrone before any of these accuracy numbers mean anything there.
- **Energy in context.** Keyframe at 30 fps works out to about 7 W above idle on this laptop
  (234 mJ x 30). On a drone, the motors usually dominate the power budget, so segmentation
  savings extend flight time only a little. The bigger wins are CPU headroom and NPU time left
  for other models, and on devices without motors (cameras, wearables, small robots) the
  energy saving matters more.
- **Different chip.** The NPU, its INT8 quirks and the float fallback blocks are specific to
  AMD XDNA 2. Drone compute boards have other accelerators, and the trade-offs will shift.

Small, fast objects are the clearest case for the larger model. On DAVIS `soccerball` the small
model misses the ball in 19 of 48 frames:

![Soccer ball clip: the small model loses the ball, the NPU model keeps it](docs/video/soccerball.gif)

<sub>`soccerball`, half speed. IoU: YOLO11n every frame 0.558, YOLO11m on the NPU every frame 0.845, Keyframe 0.828 ([`soccerball.json`](docs/video/soccerball.json)).</sub>

## Hardware requirements

| Path | Hardware | Software |
|---|---|---|
| CPU (stages 1 to 5, tests, video rendering) | Any x86-64 machine; the cloud results used 4 cores | Python 3.10+, Linux or Windows |
| NPU | AMD Ryzen AI with an XDNA 2 NPU (tested: Ryzen AI 7 350) | Windows 11 24H2 or later, AMD NPU driver (tested: 32.0.20102), Windows App Runtime 1.8, Python 3.10 to 3.12 |
| iGPU | A DirectML-capable GPU (tested: Radeon 860M) | Windows, `onnxruntime-directml` |

Each benchmark process peaks at about 1.2 GB of RAM. No NVIDIA GPU is used anywhere.

## Installation

```bash
git clone https://github.com/anshiwang8/keyframe.git && cd keyframe
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,accel]"
pytest -q
```

Model weights (Ultralytics release v8.3.0):

```bash
mkdir weights && cd weights
curl -LO https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-seg.pt
curl -LO https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-seg.pt
curl -LO https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt
cd ..
```

Data: download [DAVIS-2017-trainval-480p.zip](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip)
(about 800 MB) and unzip it so that `data/DAVIS/JPEGImages/480p/<clip>/` exists.

NPU environment (Windows, separate venv): see
[`docs/laptop.md`](docs/laptop.md#2b-npu-windows-ml-no-ryzen-ai-installer-needed). The first
NPU session for a model compiles it, which takes minutes; later runs load the cache.

### Formatting and linting

Python under `keyframe_lab/`, `scripts/` and `tests/` is formatted and linted with
[Ruff](https://docs.astral.sh/ruff/) (configured in `pyproject.toml`: Python 3.10+, 100-character
lines, rules `E4`, `E7`, `E9`, `F` and `I`). Ruff is in the `dev` extra; it needs none of the ML
dependencies, so `pip install "ruff==0.16.9"` alone is enough:

```bash
ruff format keyframe_lab scripts tests          # format in place
ruff check --fix keyframe_lab scripts tests     # lint, and fix import order
ruff format --check keyframe_lab scripts tests && ruff check keyframe_lab scripts tests   # what CI runs
```

CI ([`.github/workflows/lint.yml`](.github/workflows/lint.yml)) runs the last line on every
push and pull request.

## Usage

### Recommended: Keyframe on the NPU, live at 30 fps

Keyframe runs YOLO11m-seg INT8 at 288x512 on the NPU on every 3rd frame, DIS flow (ultrafast,
inside the mask's box) on the CPU in between, guided-filter edge snapping on every mask, and
the INT8 refiner on the NPU. It is `scripts/run_npu_async.py` with `"mode":"eff"`, the exact
spec behind the Stage 7 live and battery rows ([`docs/eff/energy_specs.json`](docs/eff/energy_specs.json)).

**Environment.** Windows 11 24H2 or later on a Ryzen AI laptop with an XDNA 2 NPU and the AMD
NPU driver, plus two venvs ([`docs/laptop.md`](docs/laptop.md#2b-npu-windows-ml-no-ryzen-ai-installer-needed)):

- `.venv`, the main venv from [Installation](#installation) (`pip install -e ".[dev,accel]"`),
  with PyTorch and Ultralytics, for exporting the model and caching DAVIS masks.
- `.venv-npu` (Python 3.10 to 3.12), with `onnxruntime-windowsml`, the Windows App Runtime
  1.8 `wasdk` packages, NumPy, OpenCV, ONNX, pandas, psutil and Pillow, and the package
  installed with `pip install --no-deps -e .`. No PyTorch: the refiner loads through ONNX
  Runtime only.

**Files it needs.**

| File | Where it comes from |
|---|---|
| `weights/yolo11m-seg_288x512_int8_npu.onnx` | `scripts/export_onnx.py` from `weights/yolo11m-seg.pt` (step 1) |
| `models/refiner_lite_m288snap.json`, `models/refiner_lite_m288snap.onnx` | in the repo; the `"refiner"` path's `.json` and `.onnx` siblings are read, the `.pt` itself isn't needed |
| `models/refiner_lite_m288snap_int8.onnx` | in the repo; the copy that runs on the NPU (`"refiner_onnx"`) |
| `runs/davis/<clip>/yolo11x-seg.npz` | `scripts/cache_davis.py` from `weights/yolo11x-seg.pt` (step 2); only used to decide which DAVIS objects are people when scoring |
| `data/DAVIS/` | DAVIS 2017 trainval 480p, see [Installation](#installation) |

**Steps** (PowerShell, from the repo root):

```powershell
# 1. Export the NPU-safe INT8 model at 288x512 (main venv)
.venv\Scripts\activate
python scripts\export_onnx.py --models m --imgsz 288 512 --quantize --npu --calib data\DAVIS\JPEGImages\480p\dance-twirl
# 2. Cache YOLO11x masks, used only to pick which DAVIS objects are people (main venv)
python scripts\cache_davis.py data\DAVIS --weights weights\yolo11x-seg.pt
deactivate

# 3. Run Keyframe on the 36 DAVIS person clips, frames paced at 30 fps (NPU venv)
.venv-npu\Scripts\activate
python scripts\run_npu_async.py data\DAVIS --spec '{"mode":"eff","n":3,"snap":0.001,"snap_r":8,"snap_key":true,"refiner":"models/refiner_lite_m288snap.pt","refiner_onnx":"models/refiner_lite_m288snap_int8.onnx","refiner_device":"npu","heavy":"weights/yolo11m-seg_288x512_int8_npu.onnx","device":"npu","pace_fps":30}'
```

What the spec fields do (all read in `build()` in [`scripts/run_npu_async.py`](scripts/run_npu_async.py)):
`"n":3` keyframe every 3rd frame; `"snap":0.001` and `"snap_r":8` guided-filter eps and
radius; `"snap_key":true` also snaps the keyframe masks; `"refiner"` / `"refiner_onnx"` /
`"refiner_device":"npu"` load the refiner and run its INT8 copy on the NPU; `"heavy"` and
`"device":"npu"` pick the keyframe model and run it through the VitisAI execution provider;
`"pace_fps":30` feeds frames like a camera, with no look-ahead. Flow defaults to DIS ultrafast
inside the mask's box (`"flow":"ultrafast@1+roi"`).

The first NPU session for each ONNX file compiles it into `runs\vitisai_cache` (minutes); later
runs load the cache. Each run appends one JSON line (IoU, p10, ms/frame, latency p50/p95, CPU
cores, peak memory, providers) to `runs/npu_async/results.jsonl`; check that `providers` lists
`VitisAIExecutionProvider` first. The `--spec` quoting above needs PowerShell 7.3 or later;
Windows PowerShell 5.1 strips the inner double quotes, so there escape each one as `\"`.

### Baselines and earlier pipelines

These are the comparison rows in the tables, not the recommendation. All use the NPU venv
unless noted, and the same files as above.

YOLO11m on the NPU on every frame, live (Stage 6 live best, no snap):

```powershell
python scripts\run_npu_async.py data\DAVIS --spec '{"mode":"sync","pace_fps":30,"heavy":"weights/yolo11m-seg_288x512_int8_npu.onnx","device":"npu","n":1}'
```

Recorded-video keyframing on the NPU with look-ahead, every 3rd frame (Stage 6, 384x640, no
snap or refiner):

```powershell
python scripts\export_onnx.py --models m --imgsz 384 640 --quantize --npu --calib data\DAVIS\JPEGImages\480p\dance-twirl   # main venv
python scripts\run_npu_async.py data\DAVIS --spec '{"mode":"async","heavy":"weights/yolo11m-seg_384x640_int8_npu.onnx","device":"npu","n":3}'
```

Small-model baseline, YOLO11n on every frame in PyTorch on the CPU (main venv, needs
`weights/yolo11n-seg.pt`):

```powershell
python scripts\run_npu_async.py data\DAVIS --spec '{"mode":"tiny","pace_fps":30}'
```

Other spec fields: `"device":"cpu"` or `"dml"` for the keyframe model, `"causal":true` with
`"mode":"async"` for the catch-up variant, `"snap":0.001` on `"mode":"tiny"` for the small
model with the same edge snap.

Webcam demo (historical CPU pipeline from Stage 3, not Keyframe; three panels with live graphs):

```bash
python scripts/live.py                              # people
python scripts/live.py --target cup                 # person, ball, cup, bottle, dog, cat, car
```

## Reproducing the results

| Result | Commands |
|---|---|
| Live and recorded tables | [`docs/npu/README.md`](docs/npu/README.md#reproduce) |
| Energy table | [`docs/energy/README.md`](docs/energy/README.md) (HWiNFO logging, on battery) |
| Per-clip table and charts | `python scripts/per_clip.py data/DAVIS`, then `python scripts/readme_charts.py` |
| README videos | [`docs/video/README.md`](docs/video/README.md) |
| Cloud CPU results (stages 1 to 5) | [`docs/reproduce.md`](docs/reproduce.md) |

Run benchmarks one at a time on an idle machine; concurrent runs share cores, memory bandwidth
and the power budget, and skew each other. Keep the laptop lid open during NPU runs, since
Modern Standby suspends them.

## Repository layout

```
keyframe_lab/    library: models, DIS flow and warping, strategies, caches, evaluation,
                 ONNX Runtime segmenter (CPU / DirectML / VitisAI), NPU pipeline
scripts/         one script per experiment, benchmarks, video renderer, charts
docs/            write-up per stage, with the CSV/JSON behind every table and chart
models/          trained refiner weights (stages 4 and 5, and the Stage 7 Keyframe refiner)
tests/           pytest suite
```

Every module and script, one line each: [code map](docs/reproduce.md#code-map).

## Documentation

| Stage | Question | Write-up |
|---|---|---|
| Stage 1 | Does the pipeline work on one video? | [`docs/stage1`](docs/stage1/README.md) |
| Stage 2 | Does flow warping beat reusing masks, and the small model? | [`docs/stage2`](docs/stage2/README.md) |
| Stage 3 | What happens when keyframe results arrive late? | [`docs/stage3`](docs/stage3/README.md) |
| Stage 4 | Do a learned refiner and keyframe trigger help? Where does it fail? | [`docs/stage4`](docs/stage4/README.md) |
| Stage 5 | How cheap can flow and the keyframe model get on a CPU? | [`docs/lean`](docs/lean/README.md) |
| Stage 6 | What changes with the keyframe model on the NPU, recorded and live? | [`docs/npu`](docs/npu/README.md) |
| Stage 6 | How much energy per frame, on battery? | [`docs/energy`](docs/energy/README.md) |
| Stage 7 | Which efficiency ideas make keyframing worth it on a drone? | [`docs/eff`](docs/eff/README.md) |
| | Evaluation protocol and assumptions | [`docs/method.md`](docs/method.md) |
| | Timing and memory on the cloud CPU | [`docs/bench`](docs/bench/README.md) |
| | iGPU and NPU setup on Windows | [`docs/laptop.md`](docs/laptop.md) |

Stages 1 to 5 ran on a 4-core cloud CPU and Stage 6 on the laptop, so compare rows within a
table, not across stages.

## References

- X. Zhu, Y. Xiong, J. Dai, L. Yuan, Y. Wei. Deep Feature Flow for Video Recognition. CVPR 2017.
- Y. Li, J. Shi, D. Lin. Low-Latency Video Semantic Segmentation. CVPR 2018.
- Y.-S. Xu, T.-J. Fu, H.-K. Yang, C.-Y. Lee. Dynamic Video Segmentation Network. CVPR 2018.
- S. Jain, X. Wang, J. E. Gonzalez. Accel: A Corrective Fusion Network for Efficient Semantic Segmentation on Video. CVPR 2019.
- T. Kroeger, R. Timofte, D. Dai, L. Van Gool. Fast Optical Flow using Dense Inverse Search. ECCV 2016.
- N. Sundaram, T. Brox, K. Keutzer. Dense Point Trajectories by GPU-Accelerated Large Displacement Optical Flow. ECCV 2010.
- J. Pont-Tuset, F. Perazzi, S. Caelles, P. Arbeláez, A. Sorkine-Hornung, L. Van Gool. The 2017 DAVIS Challenge on Video Object Segmentation. arXiv:1704.00675, 2017.
- G. Jocher, J. Qiu. Ultralytics YOLO11. 2024. [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)

## License

AGPL-3.0, see [`LICENSE`](LICENSE). The project depends on Ultralytics YOLO11, which is
AGPL-3.0, and uses its pretrained weights. Its other dependencies (ONNX Runtime, ONNX, OpenCV,
NumPy, PyTorch, pandas, Matplotlib, Pillow, psutil) use permissive licenses that are compatible
with AGPL-3.0. The AMD NPU driver and VitisAI execution provider are installed through Windows
and are not distributed here. DAVIS frames appear in the rendered videos and figures under
`docs/`; please cite the DAVIS 2017 paper (above) if you use the data.
