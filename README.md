# Keyframe

Run an accurate person-segmentation model only on keyframes, move its mask along with optical
flow (OpenCV DIS) in between, and measure exactly when that beats the alternatives. Same idea
as frame generation in DLSS: an expensive render every few frames and cheap motion-based
frames in between. The flow and warping run on the CPU; the keyframe model runs on the CPU or,
from week 6, on the laptop's NPU.

Status: weeks 1 to 6 done. Weeks 1 to 5 were measured on a 4-core cloud x86 CPU (no GPU),
854x480 DAVIS frames. Week 6 moved the keyframe model onto the NPU of a Ryzen AI 7 350 laptop
and re-measured everything there, recorded video and a live camera feed, then measured energy
per frame on battery. Nothing is estimated.

## Results in one screen

On the laptop (Ryzen AI 7 350, XDNA 2 NPU), all 36 DAVIS 2017 clips with people (2,410
frames), scored against DAVIS's hand-drawn masks. The keyframe model is YOLO11m-seg INT8 on the
NPU; the reference is the small model (YOLO11n-seg) on every frame on the CPU.

**Recorded video** (the next keyframe can be read ahead, so the NPU runs in parallel with the
warps on the CPU):

| Laptop, recorded video | IoU vs DAVIS | p10 IoU | ms/frame | CPU cores busy | peak memory |
|---|---|---|---|---|---|
| Small model every frame (reference) | 0.756 | 0.605 | 35.9 | 8.7 | 1154 MB |
| Keyframe, m INT8 on CPU, N=3 (week 5 best) | 0.766 | 0.626 | 29.8 | 3.3 | 816 MB |
| **Keyframe, m INT8 on NPU, N=3** | **0.762** | **0.623** | **14.7** | **2.5** | **1199 MB** |
| Keyframe, m INT8 on NPU, N=2 | 0.772 | 0.635 | 20.5 | 1.9 | 1200 MB |

**Live camera** (frames arrive at 24 or 30 fps, no look-ahead; latency is camera frame to mask):

| Laptop, live | IoU | p10 | latency p50 / p95, 30 fps | CPU cores | peak memory |
|---|---|---|---|---|---|
| Small model every frame (reference) | 0.756 | 0.605 | 79 / 325 ms (falls behind; 35 / 61 at 24 fps) | 8.4 | 1151 MB |
| **m INT8 on NPU at 288x512, every frame** | **0.771** | **0.641** | **28 / 32 ms** | **1.0** | **1155 MB** |
| m INT8 on NPU at 288x512, keyframe every 2nd frame | 0.761 | 0.635 | 26 / 34 ms | 0.8 | 1162 MB |
| m INT8 on NPU at 288x512, N=2, catch-up warp | 0.740 | 0.602 | 11 / 485 ms | 0.9 | 1163 MB |

**Energy per frame on battery** (HWiNFO, above a 2-minute idle baseline, mean of 3 runs;
"system" is the battery's discharge rate, so the whole laptop):

| Laptop, on battery | IoU | ms/frame | system mJ/frame | CPU package mJ/frame | system W |
|---|---|---|---|---|---|
| Small model every frame, live 30 fps (reference) | 0.756 | 63.6 (falls behind) | 1009 | 760 | 39.2 |
| **NPU 288x512 every frame, live 30 fps** | **0.771** | **33.4** | **326** | **215** | **33.1** |
| NPU 288x512, keyframe every 2nd frame, live 30 fps | 0.761 | 33.1 | 249 | 133 | 30.8 |
| Keyframe on CPU, N=3, recorded (week 5 best) | 0.766 | 32.1 | 480 | 389 | 38.3 |
| **Keyframe on NPU, N=3, recorded** | **0.762** | **15.8** | **170** | **122** | **34.1** |

- **Recorded video: NPU keyframing beats the small model on speed and accuracy.** Every 3rd
  frame: 14.7 vs 35.9 ms/frame (2.4x faster) at 0.762 vs 0.756 IoU, on about a quarter of the
  CPU. Every 2nd frame buys +0.016 IoU and better bad frames for 20.5 ms.
- **Live, the NPU is fast enough to skip keyframing.** YOLO11m on the NPU at 288x512 on every
  frame scores 0.771 IoU at 28 ms median latency on one CPU core and keeps up at 30 fps (p95
  32 ms). The small model needs 8 cores, has 35 ms latency at 24 fps, and falls behind at 30.
- **The NPU uses about a third of the small model's energy per frame.** Live, NPU every frame
  is 326 vs 1009 mJ/frame for the whole laptop (3.1x less) at higher IoU. On battery the small
  model also slows to 63.6 ms/frame, about 1 s behind a 30 fps camera; the NPU doesn't slow down.
- **Live keyframing saves energy, at a small accuracy cost.** A keyframe every 2nd frame cuts
  energy by another 24% (249 mJ/frame) for -0.010 IoU. For recorded video, NPU keyframing at N=3
  is the cheapest config of all: 170 mJ/frame, 2.8x less than the same pipeline on the CPU.
  Details in [Energy per frame](#energy-per-frame-on-battery).
- **Catch-up warp did not close the live gap.** Warping late keyframe results forward to the
  current frame gives tiny median latency but 0.73 to 0.74 IoU, below the small model, and
  latency spikes at 30 fps when the warps and the NPU worker's Python pre/post compete for the
  main loop.

Limits, stated plainly:

- **Memory is a tie, not a win.** The NPU process peaks at 1.15 to 1.2 GB, the same as the small
  model through PyTorch. The VitisAI runtime and its compiled model cost about 380 MB more than
  the same pipeline on the CPU (816 MB).
- **Energy is one laptop, one session, on battery.** Idle is high (23 W for the whole laptop,
  screen on), the power limits drift down as the battery drains, and the run that started at 30%
  battery (where Windows Energy Saver turns on) was dropped. The spread across runs is in
  [Energy per frame](#energy-per-frame-on-battery).
- **Offline vs live.** The 14.7 ms recorded-video number reads keyframes ahead. Live, without
  look-ahead, keyframing at N=3 drops to 0.732 IoU, which is why the live winner is "NPU every
  frame", not keyframing.
- **One laptop, one task.** Person masks on DAVIS; the NPU needed two blocks kept in float to
  match the CPU's accuracy (details in week 6).

![Masks moving, with per-frame IoU and compute](docs/video/keyframe.gif)

The video shows the week 5 CPU config (cloud timings). DAVIS `parkour` at half speed. Left to
right: the big model (YOLO11x-seg) on every frame, the small model (YOLO11n-seg) on every
frame, and keyframe: YOLO11m-seg INT8 on every 3rd frame, with DIS ultrafast flow run only
inside the mask's grown box in between. The white outline is the DAVIS hand label. The graphs
fill in as the clip plays:

- **Accuracy** (top): IoU per frame. Keyframe stays within a few points of the big model and
  dips briefly between keyframes. On parkour: big model 0.87, keyframe 0.81.
- **Compute per frame** (bottom left, log scale): flat 476 ms for the big model, flat 35 ms for
  the small one. Keyframe spikes to 145 ms every 3rd frame and costs 1.6 ms in between.
- **Total compute so far** (bottom right): over the 100-frame clip, 47.6 s for the big model,
  5.0 s for keyframe, 3.5 s for the small model.

Full video with `tennis` and `stroller`: [`docs/video/keyframe.mp4`](docs/video/keyframe.mp4).
Rendered from cached masks by `scripts/render_video.py` (see [Render the video](#render-the-video)).

On the cloud CPU (weeks 1 to 5), against the big model:

| Cloud CPU | IoU vs DAVIS | p10 IoU | ms/frame (measured) | p95 frame ms | peak memory |
|---|---|---|---|---|---|
| Big model (YOLO11x-seg) every frame | 0.802 | 0.671 | 487 | 523 | 1475 MB |
| Keyframe: m INT8 every 3rd + DIS ultrafast in ROI | 0.763 | 0.625 | 51 | 149 | 335 MB |
| Small model (YOLO11n-seg) every frame | 0.754 | 0.599 | 34 | 41 | 921 MB |

Keyframe gets within 0.04 IoU of the big model at a tenth of the compute. Where keyframing
clearly wins on accuracy is small, fast objects: on DAVIS `soccerball` the small model loses
the ball in 19 of 48 frames (0.558), keyframe gets 0.694 (video in
[Week 4](#week-4-refiner-learned-trigger-failure-analysis)).

How it got here, in short: the first version (weeks 2 to 4: YOLO11x-seg every 4th to 8th
frame, full-frame DIS medium) lost to the small model, because full-frame flow cost as much
as the small model and the FP32 big model dominated the rest (0.770 IoU at 149 ms/frame for
N=4). Warping still beat repeating the last mask (0.714 vs 0.530 at N=8), chained beat
straight warping, catching up late results helped (0.42 vs 0.28 IoU at 12 frames of delay),
and neither a learned refiner nor a learned keyframe trigger paid for itself. Week 5 cut the
flow and keyframe-model costs on the CPU. Week 6 moved the keyframe model to the NPU, which
made it fast enough to run on every live frame. Details per week below.

## Making it leaner (week 5)

Goal: same pipeline (big model on keyframes, flow warp in between), less compute and memory,
accuracy close to the big model. The small model is not used anywhere in it; it stays on the
chart only as a reference point. Same 36 DAVIS person clips, scored against DAVIS hand labels.

![Lean Pareto](docs/lean/pareto.png)

| Config | IoU vs DAVIS | p10 IoU | Cost model ms/frame | Measured ms/frame | p95 frame ms | Peak RSS |
|---|---|---|---|---|---|---|
| Big x FP32, every frame | 0.802 | 0.671 | 516 | 487 | 523 | 1475 MB |
| Before: x FP32 + DIS medium full frame, N=4 | 0.770 | 0.626 | 143 | 160 | 522 | 1491 MB |
| x FP32 + DIS ultrafast in ROI, N=4 | 0.766 | 0.624 | 132 | 133 | 534 | 1472 MB |
| x INT8 + DIS ultrafast in ROI, N=4 | 0.762 | 0.628 | 56 | 59 | 217 | 434 MB |
| l INT8 + DIS ultrafast in ROI, N=4 | 0.751 | 0.611 | 45 | 43 | 155 | 343 MB |
| **m INT8 + DIS ultrafast in ROI, N=3** | **0.763** | **0.625** | **50** | **51** | **149** | **335 MB** |
| m FP32 @384 + DIS ultrafast in ROI, N=4 | 0.724 | 0.575 | 26 | 24 | 82 | 1096 MB |
| Small n every frame (reference only, not in the pipeline) | 0.754 | 0.599 | 45 | 34 | 41 | 921 MB |

Cost model = keyframe fraction x the keyframe model's median ms + the rest x the cheap path's
median ms, both timed on an idle machine in this session (`docs/lean/bench_heavy.json`, cheap
path timed inside the loop on 6 clips). Measured = `bench_pipeline.py e2e` on `dance-twirl`
with the real models, one subprocess per config, 15 s each (`docs/lean/e2e.json`). INT8 runs
through ONNX Runtime without PyTorch, which is most of the memory saving. Full table with
every config: [`docs/lean/summary.csv`](docs/lean/summary.csv).

**Best "accurate enough" config: YOLO11m-seg INT8 (384x640, ONNX Runtime) as the keyframe
model, every 3rd frame, DIS ultrafast flow at full resolution inside the mask's box.**
0.763 IoU (big model alone: 0.802), 50 ms/frame (10x less than the big model, 2.9x less than
the old N=4 setup), 335 MB peak (4.4x less). If a 30 fps budget (33 ms) is the hard limit,
take m FP32 at imgsz 384, N=4: 0.724 IoU at 26 ms.

What each lever did:

- **Flow in the mask's box only (ROI) is free accuracy.** At N=8 it cuts flow + warp from
  3.5 to 1.6 ms (ultrafast) or 16.5 to 6.7 ms (medium), and IoU goes *up* slightly (0.709 to
  0.714 ultrafast), because flow errors far from the person can no longer drag mask pixels
  around. With ROI, DIS ultrafast at full res (1.6 ms) matches DIS medium full frame (16.5 ms,
  0.714 at N=8). Downscaling the flow to 1/2 or 1/4 saves little more and costs 0.02 to 0.03 IoU.
- **The keyframe model is now the whole bill.** After the flow change, the cheap frames cost
  1.6 ms and the keyframes 145 to 516 ms. INT8 (the NPU thread's exporter, decode tail kept in
  float) is close to free accuracy: x 0.796 vs 0.802, m 0.785 vs 0.786, l 0.789 vs 0.789 on
  every frame. Smaller keyframe models lose less than they save, so m INT8 at small N beats x
  at larger N for the same compute between about 35 and 75 ms/frame (chart, left). Above
  that, x INT8 at N=2 is the best point (0.786 at 109 ms).
  Input 384 instead of 640 halves m's cost but loses 0.03 IoU; it only wins under ~35 ms.
- **The cheap refiner is marginal.** 16k parameters (vs 118k), ROI crop at 96x96, corrects
  only the edge band, no backward flow. 2.8 ms per frame with ONNX Runtime. It moves edge
  pixel accuracy from 0.72 to 0.86 on held-out training clips, but on DAVIS val clips it adds
  0.001 IoU at N=4, 0.009 at N=8 and 0.015 at N=12, worth +0.005 to +0.01 at equal compute,
  and only at N >= 8. It is off in the best config. Weights: `models/refiner_lite.{pt,onnx}`.
- **Drift-triggered early keyframes don't pay.** Calling the big model early when the
  photometric residual in the mask's edge band is high (no extra flow call) is worse than
  fixed every-N at the same number of big-model calls (e.g. 0.774 IoU at 44% keyframes vs
  0.774 at 33% for N=3). Same result as week 4's learned trigger. Dropped.

Not covered: the keyframe spike. Average cost is 50 ms but a keyframe frame takes ~150 ms
(p95 above), so a live view still needs the async catch-up path (week 3) or the
keyframe model on the iGPU/NPU in parallel ([Heavy model on the iGPU and NPU](#heavy-model-on-the-igpu-and-npu)).

Reproduce:

```bash
python scripts/cache_davis.py data/DAVIS --weights weights/yolo11{x,l,m,n}-seg.pt   # + --imgsz 384 for m
python scripts/export_onnx.py --models x l m --imgsz 384 640 --quantize --calib data/DAVIS/JPEGImages/480p/dance-twirl
python scripts/cache_ort.py data/DAVIS weights/yolo11{x,l,m}-seg_384x640_int8.onnx --seqs <kept clips>
python scripts/run_lean.py data/DAVIS --grid flow --tiny             # accuracy, all clips, parallel
python scripts/run_lean.py data/DAVIS --grid heavy --ns 1 2 3 4 5 6 8 12 16
python scripts/run_lean.py data/DAVIS --grid reset
python scripts/train_refiner_lite.py data && python scripts/train_refiner_lite.py train
python scripts/run_lean.py data/DAVIS --grid refine --split val --ns 4 8 12 16
python scripts/bench_heavy.py data/DAVIS/JPEGImages/480p/dance-twirl  # idle machine
S="parkour tennis stroller hike breakdance-flare motocross-jump"
python scripts/run_lean.py data/DAVIS --grid flow --ns 8 --timing --seqs $S     # idle machine
python scripts/run_lean.py data/DAVIS --grid refine --ns 8 --timing --seqs $S
python scripts/bench_pipeline.py e2e data/DAVIS/JPEGImages/480p/dance-twirl --specs docs/lean/e2e_specs.json --out docs/lean/e2e.json
python scripts/lean_report.py                                          # docs/lean/summary.csv + pareto.png
```

Timings in this section come from one session on the 4-core cloud CPU, so they differ a
little from the week 2 to 4 numbers (big model 516 vs 476 ms, DIS medium measured inside the
pipeline at 16.5 ms vs 37 ms in the old micro benchmark). Compare rows within a table, not
across sections.

## Keyframe model on the NPU (week 6)

Same pipeline as week 5 (YOLO11m-seg INT8 at 384x640 on keyframes, DIS ultrafast inside the
mask's box in between), with the keyframe model on the XDNA 2 NPU and running in parallel
with the warping on the CPU. Everything below was measured on the laptop (Ryzen AI 7 350,
Windows 11, NPU driver 32.0.20102), one config at a time, on the same 36 DAVIS clips
(2,410 frames), with frames decoded into memory first. ms/frame is wall clock.

| Config (laptop) | IoU vs DAVIS | p10 IoU | ms/frame | CPU cores busy | peak memory |
|---|---|---|---|---|---|
| Small model (YOLO11n-seg, PyTorch) every frame | 0.756 | 0.605 | 35.9 | 8.7 | 1154 MB |
| Week 5 best: m INT8 on CPU, N=3, serial | 0.766 | 0.626 | 29.8 | 3.3 | 816 MB |
| m INT8 on CPU, N=3, async (no NPU) | 0.766 | 0.626 | 27.2 | 4.0 | 815 MB |
| m FP32 on iGPU (DirectML), N=3, async | 0.766 | 0.629 | 24.5 | 2.1 | 1123 MB |
| m INT8 on NPU, N=3, serial | 0.762 | 0.623 | 17.6 | 1.8 | 1201 MB |
| **m INT8 on NPU, N=3, async** | **0.762** | **0.623** | **14.7** | **2.5** | **1199 MB** |
| **m INT8 on NPU, N=2, async** | **0.772** | **0.635** | **20.5** | **1.9** | **1200 MB** |
| m INT8 on NPU every frame (pipelined) | 0.781 | 0.646 | 38.8 | 1.4 | 1194 MB |
| m INT8 on NPU, N=3, live at 24 fps (causal catch-up) | 0.732 | 0.578 | 8.3 work / 41.7 camera | 1.0 | 1200 MB |

- **The NPU keyframe pipeline beats the small model on speed and accuracy.** N=3: 2.4x faster
  (14.7 vs 35.9 ms/frame) at +0.006 IoU. N=2: 1.75x faster at +0.016 IoU and better bad frames
  (p10 0.635 vs 0.605). It also uses a quarter to a third of the CPU.
- **It does not win on memory.** The process peaks at 1.2 GB, about 380 MB more than the same
  pipeline on the CPU (the VitisAI EP and its compiled model), and slightly more than the small
  model through PyTorch (1154 MB).
- **Most of the gain is the NPU itself; overlap adds 16%.** NPU every 3rd frame serially is 17.6
  ms/frame; overlapping the next keyframe with the warps takes it to 14.7. The NPU is now the
  bottleneck: one call takes ~40 ms (`session.run` ~34 ms plus letterbox, decode and the
  float blocks on the CPU), so the main loop waits ~29 ms per keyframe.
- **The NPU is 1.7x faster than the CPU per call** (~38 vs 66 ms for m INT8 at 384x640) and
  2x faster than the iGPU (~69 ms, DirectML FP32).
- **Week 5's CPU pipeline is faster on this laptop than in the cloud** (29.8 vs 51 ms), so the
  week 5 config already beat the small model here (35.9 ms) before the NPU.
- **Look-ahead vs live.** The async rows read the next keyframe ahead, so their masks are
  identical to the serial pipeline's, but each mask is ready about N frames + 40 ms late. That
  is fine for recorded video, not for a camera. Live results are in the next table.

### Live camera

Frames are fed at camera rate (the clip's 24 fps, and 30 fps), no look-ahead, and every frame
gets a mask as soon as possible. Latency is camera arrival to mask. Same 36 clips, one run at a
time. "Blocking" waits for the NPU on keyframes (the serial pipeline, paced); "catch-up warp"
never waits: a keyframe result lands 1 to 2 frames late and is warped forward to the current
frame through the flows in between.

| Live config | IoU | p10 | latency p50 / p95 @ 24 fps | latency p50 / p95 @ 30 fps | CPU cores | peak memory |
|---|---|---|---|---|---|---|
| Small (YOLO11n-seg, PyTorch) every frame | 0.756 | 0.605 | 35 / 61 ms | 79 / 325 ms (falls behind) | 8.4 | 1151 MB |
| **NPU m INT8 288x512, every frame, blocking** | **0.771** | **0.641** | **28 / 33 ms** | **28 / 32 ms** | **1.0** | **1155 MB** |
| NPU m INT8 288x512, N=2, blocking on keyframes | 0.761 | 0.635 | 27 / 33 ms | 26 / 34 ms | 0.8 | 1162 MB |
| NPU m INT8 384x640, every frame, blocking | 0.781 | 0.646 | 39 / 60 ms | falls behind | 1.3 | 1191 MB |
| NPU m INT8 384x640, N=2, blocking on keyframes | 0.772 | 0.635 | 36 / 46 ms | 38 / 48 ms | 0.9 | 1198 MB |
| NPU 384x640, N=3, catch-up warp | 0.727 | 0.567 | 5 / 37 ms | 11 / 876 ms | 1.1 | 1199 MB |
| NPU 288x512, N=2, catch-up warp | 0.740 | 0.602 | 5 / 26 ms | 11 / 485 ms | 0.9 | 1163 MB |
| NPU 256x448, N=2, catch-up warp | 0.731 | 0.593 | 5 / 25 ms | 9 / 433 ms | 0.8 | 1128 MB |

- **Live, the NPU beats the small model on accuracy, latency and CPU, and ties on memory.** The
  big model at 288x512 on every frame, no warping at all: 0.771 vs 0.756 IoU, 28 vs 35 ms
  median latency, 1 core vs 8, 1155 vs 1151 MB. It keeps up at 30 fps (p95 32 ms); the
  small model through PyTorch doesn't (36 ms per frame, so its queue grows).
- **The smaller input is what makes it work live.** One NPU call drops from 38 ms at 384x640
  to 29 ms at 288x512 (23 ms at 256x448), now under the 33 ms frame budget. Accuracy every
  frame goes 0.781 → 0.771 → 0.760.
- **Catch-up warp doesn't close the gap.** Mean latency is tiny (5 ms) because no frame waits,
  but every output is a mask warped from 1 to 2 frames back, so IoU stays at 0.73 to 0.74, below
  the small model. At 30 fps it also gets latency spikes (p95 0.4 to 0.9 s): the catch-up warps
  and the NPU worker's Python pre/post compete with the main loop, which then falls behind.
- With the NPU fast enough to run every frame, keyframing only pays off live as a CPU/power
  saving (N=2 blocking: 0.8 cores, 18 ms of work per frame, 0.761 IoU).

All live rows: [`docs/npu/live.jsonl`](docs/npu/live.jsonl).

**Getting the NPU to agree with the CPU.** Plain INT8 (week 5's export) runs on the NPU at
~33 ms but scores 0.728 IoU on DAVIS every frame vs 0.785 for the same file on the CPU: it
misses people entirely on some clips (shooting, paragliding, motocross-jump). Comparing each
block's output on CPU vs NPU (`scripts/npu_layer_diff.py`) showed blocks 0-9 matching (corr
> 0.998) and the C2PSA attention block (model.10) collapsing to corr 0.51, with every later
block inheriting it. The mask-prototype upsample (ConvTranspose) also overflows NPU memory
tiles and garbles the prototypes (corr 0.10). `export_onnx.py --npu` keeps both blocks in
float (they run on the CPU on 20x12 and 48x80 maps) and uses per-channel weights. NPU every
frame then scores 0.781 vs 0.785 on the CPU. Other things tried: float class head, percentile
calibration, 16-bit activations, power-of-two scales (didn't help or broke the model), the
legacy X1 backend (falls back to the CPU), BF16 (didn't finish compiling in 25 minutes).
AMD's Quark quantizer needs a C++ compiler to build its custom ops, which this laptop
doesn't have, so the INT8 model is ONNX Runtime's QDQ.

Reproduce (in the NPU venv, see [2b](#2b-npu-windows-ml-no-ryzen-ai-installer-needed)):

```powershell
python scripts\export_onnx.py --models m --imgsz 384 640 --quantize --npu --calib data\DAVIS\JPEGImages\480p\dance-twirl
python scripts\cache_davis.py data\DAVIS --seqs <kept clips>          # x masks pick the GT people
python scripts\run_npu_async.py data\DAVIS --spec '{"mode":"async","heavy":"weights/yolo11m-seg_384x640_int8_npu.onnx","device":"npu","n":3}'
# live (camera-paced, latency logged): blocking = "sync", catch-up warp = "async" + "causal"
python scripts\export_onnx.py --models m --imgsz 288 512 --quantize --npu --calib data\DAVIS\JPEGImages\480p\dance-twirl
python scripts\run_npu_async.py data\DAVIS --spec '{"mode":"sync","pace_fps":30,"heavy":"weights/yolo11m-seg_288x512_int8_npu.onnx","device":"npu","n":1}'
```

All rows: [`docs/npu/results.jsonl`](docs/npu/results.jsonl). `keyframe_lab/npu_async.py` has
the pipeline (look-ahead and live), `scripts/run_npu_async.py` the runner.

### Energy per frame (on battery)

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
| CPU keyframe (week 5 best): m INT8 384x640, N=3, recorded | 3 | 32.1 | 0.766 | 480 ± 10 | 389 ± 22 | 38.3 | 27.4 | 0.00 | 3.2 |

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
python scripts\bench_pipeline.py e2e data/DAVIS --davis --specs docs/energy/specs.json --power hwinfo:C:/Users/anshi/Desktop/DLSS/hwinfo.csv --idle 120 --repeats 3 --out runs/energy.json
python scripts\energy_table.py runs/energy.json
```

`docs/energy/specs.json` lists the 5 configs and the Python each runs in (the small model needs
PyTorch, the NPU configs the NPU venv). `--from-runs runs/energy.runs.jsonl` recomputes energy
from a finished run log without rerunning. Every run, with all HWiNFO power channels:
[`docs/energy/energy.json`](docs/energy/energy.json).

## Layout

```
keyframe_lab/
  video.py        frame sources (file / image folder / webcam), resize, frame cap
  models.py       YoloPersonSegmenter: YOLO-seg -> one HxW mask (person, ball, cup, ...) + latency; DirectML swap
  masks.py        IoU, bit-packed mask storage
  cache.py        run a model over a clip once, cache masks + per-frame ms (.npz)
  davis.py        DAVIS 2017 loader, automatic person-object selection
  flow.py         DIS flow, mask warping, flow composition, forward-backward confidence
  strategies.py   call-counting Oracle + FlowStore; heavy, tiny, hold-last, warp chained, warp straight
  latency.py      week 3: late heavy results; late hold-last, catch-up chained, catch-up straight
  learned.py      week 4: accumulated confidence, refiner hook, learned keyframe trigger
  refiner.py      week 4: tiny U-Net that corrects the warped mask's logit
  lean.py         week 5: LeanChained (ROI flow, any DIS preset/scale, drift reset) + LeanPipeline
  refiner_lite.py week 5: 16k-param edge-band refiner on the ROI crop, ONNX Runtime path
  online.py       real-model pipelines: SyncPipeline (benchmark), AsyncCatchUp (live demo)
  ort_seg.py      YOLO11-seg on ONNX Runtime (cpu / DirectML iGPU / VitisAI NPU), no torch at run time
  evaluate.py     per-frame IoU vs pseudo-GT and DAVIS GT, cost model
scripts/
  cache_davis.py      cache heavy + tiny masks for every DAVIS sequence
  run_davis.py        week 2: all strategies x N=1..16, both references
  plot_week2.py       week 2 Pareto chart
  confidence.py       week 2: does fb confidence find the wrong pixels?
  davis_spot_check.py contact sheet: DAVIS person GT vs heavy model, per sequence
  run_latency.py      week 3: latency sweep
  live.py             week 3: three-panel demo with graphs (webcam, video, or DAVIS replay)
  render_video.py     README video: strategy panels + live IoU and compute graphs, from caches
  week4.py            week 4: build data, train refiner + trigger, evaluate on DAVIS val
  plot_week4.py       week 4 charts + trigger-vs-every-N headline
  failures.py         week 4 failure breakdown + soccer ball
  run_lean.py         week 5: lean sweeps (flow, keyframe model, reset, refiner), --timing for idle runs
  bench_heavy.py      week 5: per-call ms of every keyframe-model variant (FP32, INT8, imgsz)
  cache_ort.py        week 5: mask caches from ONNX Runtime models (INT8)
  train_refiner_lite.py week 5: data + training for the cheap refiner
  lean_report.py      week 5: summary.csv + Pareto chart
  bench_pipeline.py   measured latency, end-to-end ms/frame, peak memory, energy (laptop)
  export_onnx.py      YOLO11-seg x/l/m -> fixed-shape ONNX (+ INT8 QDQ copy for the NPU)
  run_accel.py        heavy model on iGPU/NPU in a worker, flow + catch-up on CPU; per-frame logs
  cache_masks.py, run_baselines.py, plot_pareto.py, spot_check.py   week 1 (single video)
docs/week1..4, docs/bench   charts and the CSV/JSON behind every table here
docs/video                  README videos (mp4 + GIF) and the per-clip numbers behind them
```

## Setup

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
mkdir weights && cd weights
curl -LO https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-seg.pt
curl -LO https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt
cd ..
```

DAVIS: download [DAVIS-2017-trainval-480p.zip](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip)
(about 800 MB) and unzip it so that `data/DAVIS/JPEGImages/480p/<seq>/` exists.
`soccerball` goes in its own root, `data/DAVIS_ball/`, so it stays out of the person runs.

## Reproduce

```bash
python scripts/cache_davis.py data/DAVIS                                   # ~40 min on 4 cores
python scripts/cache_davis.py data/DAVIS_ball --out runs/davis_ball --target ball
python scripts/bench_pipeline.py micro data/DAVIS/JPEGImages/480p/dance-twirl   # runs/bench.json
python scripts/run_davis.py data/DAVIS --bench runs/bench.json --workers 4  # week 2
python scripts/plot_week2.py runs/davis
python scripts/confidence.py data/DAVIS
python scripts/run_latency.py data/DAVIS                                   # week 3
python scripts/week4.py data && python scripts/week4.py train --epochs 6   # week 4 (~45 min CPU); trained weights: models/refiner.pt
python scripts/bench_pipeline.py micro data/DAVIS/JPEGImages/480p/dance-twirl   # again, adds refiner ms
python scripts/week4.py eval && python scripts/plot_week4.py
python scripts/failures.py data/DAVIS
python scripts/bench_pipeline.py e2e data/DAVIS/JPEGImages/480p/dance-twirl --seconds 15
python scripts/render_video.py --seq parkour tennis stroller --out docs/video/keyframe.mp4 --gif docs/video/keyframe.gif --gif-width 1000 --gif-fps 8
pytest -q
```

## How evaluation works

1. Run the big model and the small model once on every frame of every clip, and cache the
   masks with per-frame latency.
2. Replay each strategy from the caches through an `Oracle` that counts every big-model,
   small-model, flow, warp and refiner call. Compute = calls x the median per-call latency
   from `bench_pipeline.py micro`, measured on an otherwise idle machine. A strategy can't
   under-report, because it never touches a model directly.
3. Score every frame against two references:
   - **DAVIS hand labels** (real accuracy). DAVIS labels objects without class names, so an
     object counts as a person if the big model covers more than half of its pixels over the
     clip. That keeps a rider and drops the horse.
   - **The big model on that frame** (pseudo-GT). Shows how far the cheap path drifts from
     what the big model would have said.
4. The end-to-end benchmark then reruns key strategies with the real models, no caches,
   to check that the cost model holds. It does: chained N=8 is predicted at 95.7 ms/frame and
   measured at 98.7.

**Clip selection.** I took all 53 DAVIS 2017 trainval clips with people and dropped 17
where more than 25% of the big model's person pixels fall on people DAVIS didn't label, which
are mostly crowds (breakdance, dance-twirl, india, judo, skate-park). Leaving those in would
penalize every strategy for finding real people. 36 clips and 2,410 frames remain. The
decision for each clip is in [`docs/week2/sequences.csv`](docs/week2/sequences.csv), and the
contact sheet [`docs/week2/davis_spot_check.jpg`](docs/week2/davis_spot_check.jpg) shows DAVIS
person labels in green and the big model's outline in red.

## Week 2: flow warping on DAVIS

![Pareto](docs/week2/pareto.png)

36 clips, 24 fps. "ms/frame" is compute per frame from the cost model. "p10" is the
10th-percentile frame, because the bad frames are what you see.

| Strategy | ms/frame | speedup vs big | IoU vs DAVIS | p10 vs DAVIS | IoU vs big model | p10 vs big |
|---|---|---|---|---|---|---|
| big model every frame | 476.3 | 1.0x | 0.802 | 0.671 | 1.000 | 1.000 |
| small model every frame | 34.5 | 13.8x | **0.754** | 0.599 | 0.835 | 0.679 |
| hold-last N=2 | 239.5 | 2.0x | 0.741 | 0.555 | 0.874 | 0.629 |
| hold-last N=4 | 120.8 | 3.9x | 0.645 | 0.370 | 0.729 | 0.403 |
| hold-last N=8 | 62.5 | 7.6x | 0.530 | 0.180 | 0.582 | 0.196 |
| hold-last N=16 | 33.2 | 14.3x | 0.425 | 0.047 | 0.461 | 0.056 |
| warp chained N=2 (DIS medium) | 258.6 | 1.8x | 0.793 | 0.664 | 0.942 | 0.848 |
| warp chained N=4 (DIS medium) | 149.3 | 3.2x | 0.770 | 0.626 | 0.875 | 0.716 |
| warp chained N=8 (DIS medium) | 95.7 | 5.0x | 0.714 | 0.519 | 0.786 | 0.537 |
| warp chained N=16 (DIS medium) | 68.8 | 6.9x | 0.616 | 0.304 | 0.671 | 0.321 |
| warp chained N=4 (DIS fast @0.5x) | 123.8 | 3.8x | 0.737 | 0.565 | 0.838 | 0.623 |
| warp chained N=8 (DIS fast @0.5x) | 66.0 | 7.2x | 0.660 | 0.406 | 0.728 | 0.426 |
| warp chained N=16 (DIS fast @0.5x) | 37.0 | 12.9x | 0.553 | 0.192 | 0.603 | 0.210 |
| warp straight N=4 (DIS medium) | 149.3 | 3.2x | 0.754 | 0.601 | 0.859 | 0.673 |
| warp straight N=8 (DIS medium) | 95.7 | 5.0x | 0.672 | 0.342 | 0.742 | 0.346 |
| warp straight N=16 (DIS medium) | 68.8 | 6.9x | 0.569 | 0.013 | 0.621 | 0.024 |

Full N=1..16 sweep: [`docs/week2/summary.csv`](docs/week2/summary.csv).

**Verdict.** Chained beats straight at every N > 2, and both beat hold-last. Warping roughly
halves the accuracy lost between keyframes. It does not beat the small model on the Pareto
frontier. To match the small model's 0.754 you need N <= 4, which costs 4.3x the small
model's compute. The reasons, in order of size:

1. The big model is only 13.8x the small one here. With N=16 the big-model calls alone cost
   29.8 ms/frame, nearly the whole small-model budget.
2. DIS medium costs as much as the small model (37 ms vs 34.5 ms per frame). The cheap DIS
   config is 13x faster but tracks much worse.
3. DAVIS is hard for flow. The top quarter of frames move 13.7+ px/frame inside the
   person (24 fps, sports, dancing, parkour). Webcam footage moves less.

**Forward-backward confidence.** Accumulated forward-backward consistency (Sundaram et al.,
ECCV 2010), measured near the mask with keyframes every 9 frames:

| frames since keyframe | wrong pixels | AUROC (low conf → wrong) | error rate, conf < 0.5 | error rate, conf ≥ 0.5 | errors flagged low-conf |
|---|---|---|---|---|---|
| 1 | 6.9% | 0.65 | 13.2% | 4.9% | 47% |
| 4 | 14.3% | 0.72 | 22.6% | 5.8% | 80% |
| 8 | 23.0% | 0.72 | 31.0% | 6.5% | 91% |
| all | 15.2% | 0.74 | 24.7% | 5.8% | 81% |

The confidence map knows where the warp is wrong. Pixels it trusts are wrong about 6% of the
time at any distance from the keyframe. But it is coarse: by 8 frames out it distrusts 68% of
the band around the mask, so it flags most errors by flagging most pixels. Example:
[`docs/week2/confidence.jpg`](docs/week2/confidence.jpg).

## Week 3: late results, and the live demo

Live, a big-model call on frame k comes back at frame k + d. At 476 ms, that's d = 12 frames
at 24 fps and d = 15 at 30 fps. Three ways to use a late result, scored only on frames
t ≥ d:

- **late hold-last:** show the newest result as-is.
- **catch-up chained:** keep per-frame flows in a ring buffer. When the late mask arrives, warp
  it through flows k+1..now in one go, then keep moving it with per-frame flow. This is the
  low-latency scheme from Li et al. (CVPR 2018), applied to masks. It needs no extra flow
  calls (they were computed anyway), d extra warps, and d flow fields of memory.
- **catch-up straight:** one flow(now, k) per frame.

![Latency](docs/week3/latency.png)

| d (frames late) | small model | late hold-last | catch-up chained | catch-up straight |
|---|---|---|---|---|
| 4 | 0.754 | 0.408 | **0.648** | 0.577 |
| 8 | 0.754 | 0.310 | **0.512** | 0.448 |
| 12 (measured, 24 fps) | 0.754 | 0.276 | **0.421** | 0.391 |
| 16 | 0.755 | 0.262 | 0.367 | **0.379** |

IoU vs DAVIS labels, big model runs every d frames (one worker, always busy). Catch-up
recovers a lot of what latency costs: +0.24 IoU at d=4 and +0.15 at the measured d=12. It
still loses to the small model, because a late mask is always at least d frames old before
warping. Past d ≈ 15, the long chain of warps drifts more than a single straight warp does.

**Demo.** `scripts/live.py` shows three panels, each with a scrolling graph underneath:
(1) the big model alone, showing each result when it lands, (2) the small model every frame,
(3) big model + DIS catch-up. All three share one big-model thread.

Still frame from the live demo: [`docs/week3/demo_frame.jpg`](docs/week3/demo_frame.jpg). The
offline video at the top of this README shows the same idea without live latency.

```bash
python scripts/live.py                                   # webcam, people
python scripts/live.py --target cup                      # person, ball, cup, bottle, dog, cat, car
python scripts/live.py --davis data/DAVIS --seq parkour --record demo.mp4   # adds IoU vs DAVIS labels
```

Graphs: frames of staleness, ms per frame, flow confidence, and a grey tick each time a
big-model result lands. In DAVIS replay they also show per-frame IoU. On the 4-core VM the
three panels together run at about 8.5 fps, because they share the cores. The isolated numbers
are in the efficiency table below. Over a 150-frame parkour replay: big model alone 0.294,
small model 0.867, big + flow 0.323. Parkour is one of the fastest clips.

## Week 4: refiner, learned trigger, failure analysis

Trained on 28 DAVIS train-split clips, scored on the 8 kept val-split clips (no clip in
both). The val set is small, so treat differences under about 0.02 as noise.

**Refiner.** A 118k-parameter U-Net sees the current frame, the warped mask, and the
accumulated confidence at 256x144. It outputs a correction to the warped mask's logit,
which is upsampled and added at full resolution, so sharp warped edges survive where it has
nothing to fix. It was trained against the big model's masks, 6 epochs, about 40 min on CPU.
It takes 14.7 ms per call, and its confidence input needs a reverse flow (+37 ms).

| val, every-N | ms/frame | IoU vs DAVIS | p10 | IoU vs big |
|---|---|---|---|---|
| small model every frame | 34.5 | 0.739 | 0.447 | 0.795 |
| warp chained N=4 | 149.6 | 0.787 | 0.619 | 0.875 |
| + refiner N=4 | 189.1 | 0.793 | 0.625 | 0.880 |
| warp chained N=8 | 95.3 | 0.723 | 0.470 | 0.786 |
| + refiner N=8 | 141.4 | 0.748 | 0.548 | 0.808 |
| warp chained N=16 | 69.6 | 0.623 | 0.304 | 0.665 |
| + refiner N=16 | 118.7 | 0.679 | 0.420 | 0.714 |

It helps more the further you get from the keyframe (+0.006 at N=4, +0.056 at N=16) and lifts
the bad frames most. The +46 ms comes mostly from the reverse flow. Feeding it no confidence
would save 37 ms of that, but that variant wasn't trained or scored here.

**Learned keyframe trigger.** A small linear model predicts the current warped mask's IoU
from cheap features: frames since keyframe, uncertainty inside the mask and on its edge,
mask-area change, flow magnitude, and whether the mask touches the border. Held-out
correlation with the true IoU is 0.57 (MAE 0.11). The big model runs when the prediction
drops below τ. The headline compares against every-N at the same number of big-model calls:

| τ | big calls / 100 frames | trigger IoU | every-N IoU at same calls | Δ IoU | Δ p10 |
|---|---|---|---|---|---|
| 0.60 | 12.8 | 0.696 | 0.720 | −0.025 | −0.030 |
| 0.70 | 18.7 | 0.757 | 0.754 | +0.004 | +0.029 |
| 0.75 | 26.1 | 0.762 | 0.788 | −0.026 | −0.044 |
| 0.80 | 36.8 | 0.799 | 0.797 | +0.002 | +0.016 |

![Week 4](docs/week4/trigger_refiner.png)

**No gain.** At equal big-model calls, the trigger is within ±0.03 of plain every-N and
costs more, because it needs the reverse flow every frame for its features. The predictor
isn't sharp enough (r = 0.57) to place keyframes better than a metronome on these clips.
Combined with the refiner it reaches +0.015 at τ = 0.7, which is still inside the noise.
Next steps, if this is pursued: train the trigger on the decision itself (did a keyframe here
raise the next k frames' IoU?) instead of on IoU regression, and use more val data.

**Failure breakdown.** Non-key frames at N=8, bucketed by what DAVIS labels show happening
since the keyframe:

![Failures](docs/week4/failures.png)

![Soccer ball](docs/video/soccerball.gif)

`soccerball` at half speed ([mp4](docs/video/soccerball.mp4)): the small model loses the ball
for long stretches, while keyframe (m INT8 every 3rd + ROI flow) carries the keyframe
model's mask through them (0.694 vs 0.558).

| bucket | frames | hold-last | warp chained | warp straight | small model |
|---|---|---|---|---|---|
| normal | 1537 | 0.513 | 0.708 | 0.671 | 0.750 |
| fast motion (≥ 13.7 px/frame) | 479 | 0.434 | 0.697 | 0.626 | 0.770 |
| new person entering | 50 | 0.344 | 0.645 | 0.433 | 0.748 |
| occlusion / leaving (area < 0.67x) | 28 | 0.249 | 0.417 | 0.335 | 0.604 |
| soccer ball (separate clip, `--target ball`) | 48 | 0.323 | **0.643** | 0.539 | 0.558 |

Chained warping holds up under fast motion (0.697 vs 0.708 normal), better than expected.
Occlusion is the real weak spot. A warped mask can't know that the person is now behind
something, and straight warping can't add a person who walked in after the keyframe.
On the ball, the big model gets 0.828 IoU and the small model misses the ball completely in
19 of 48 frames. That gap is what keyframing needs, and it's the one place here where
warping beats the small model.

## Render the video

`scripts/render_video.py` replays strategies from the mask caches through the same
call-counting Oracle as the evaluation, so the video shows exactly what was scored. No model
runs; only DIS flow is computed (seconds per clip). Needs the caches from
`cache_davis.py` for the clips you name, plus `cache_ort.py` with
`weights/yolo11m-seg_384x640_int8.onnx` for the default keyframe panel (`--target ball` for
`soccerball`). Output: an H.264 mp4, an optional GIF preview, and a
`.json` with each panel's mean IoU, ms/frame, ms/frame split by call type, and worst-frame ms per clip.

```bash
python scripts/render_video.py --seq parkour tennis stroller \
    --out docs/video/keyframe.mp4 --gif docs/video/keyframe.gif --gif-width 1000 --gif-fps 8
python scripts/render_video.py --davis data/DAVIS_ball --cache-root runs/davis_ball --seq soccerball \
    --gt all --out docs/video/soccerball.mp4 --gif docs/video/soccerball.gif --gif-width 1000 --gif-fps 8
```

Panels are strategy specs, `NAME [key=value ...] [flow=PRESET[@scale]] [label='...']`, so a
new config plugs in without editing the script. NAME is `heavy`, `tiny`, `hold_last`,
`warp_chained`, `warp_straight`, `late_hold_last`, `catchup_chained`, `catchup_straight`, or
`module:Class` for any class with a `run(oracle)` method:

```bash
python scripts/render_video.py --seq parkour \
    --panel "heavy" --panel "tiny" \
    --panel "warp_chained n=8 flow=fast@0.5 label='Keyframe + cheap flow'" \
    --panel "hold_last n=8 label='Big every 8th, no warp'"
```

Per-panel options: `cache=NAME` takes keyframes from `runs/davis/<seq>/NAME.npz` instead of
the big model, `key_ms=` bills each keyframe call at that cost, `cheap_ms=` bills each
non-key frame at a flat measured cost (for strategies timed end to end, like
`keyframe_lab.lean:LeanChained`), and `short=` sets the legend name. The default third panel is

```
keyframe_lab.lean:LeanChained n=3 preset=ultrafast scale=1 roi=True
    cache=yolo11m-seg_384x640_int8@cpu key_ms=144.8 cheap_ms=1.58
```

Up to four panels get their own palette color. Other costs come from `--bench` (default
`docs/bench/bench.json`), the same cost model as the tables above.

## Efficiency (measured, no estimates)

`bench_pipeline.py e2e`: each strategy runs with the real models in its own process, over the
dance-twirl clip looped for at least 15 s, single stream. Memory is peak resident set size of
that process. The budget for 30 fps is 33.3 ms/frame.

| strategy | ms/frame | p95 ms | speedup vs big | fits 30 fps? | peak RSS (MB) |
|---|---|---|---|---|---|
| big model every frame | 473.6 | 523.7 | 1.0x | no | 1462 |
| small model every frame | 42.9 | 53.5 | 11.0x | no | 928 |
| hold-last N=4 / 8 / 16 | 123.5 / 64.2 / 30.7 | 511 / 514 / 488 | 3.8x / 7.4x / 15.4x | no / no / **yes** | 1474 / 1454 / 1473 |
| warp chained N=4 / 8 / 16 (DIS medium) | 170.6 / 98.7 / 70.2 | 557 / 499 / 459 | 2.8x / 4.8x / 6.7x | no | 1468 / 1483 / 1497 |
| warp straight N=4 / 8 / 16 (DIS medium) | 159.9 / 102.0 / 71.9 | 532 / 528 / 466 | 3.0x / 4.6x / 6.6x | no | 1495 / 1490 / 1481 |
| warp chained + refiner N=4 / 8 / 16 | 169.8 / 115.6 / 87.0 | 509 / 515 / 466 | 2.8x / 4.1x / 5.4x | no | 1492 / 1490 / 1495 |
| warp chained N=8 (DIS fast @0.5x) | 64.6 | 469.4 | 7.3x | no | 1481 |
| async catch-up (live), cheap path only | 6.8 | 40.7 | n/a | yes, with the big model in a parallel thread | 1552 (flow buffer peak 59 MB) |

Notes:
- p95 is a keyframe frame for every keyframe strategy. A sequential pipeline stalls for about
  half a second at every keyframe, so the averages hide a visible stutter. The async version
  fixes this by running the big model in a separate thread.
- The refiner row here passes no confidence input (no reverse flow). That's the cheaper
  variant mentioned above, so it's timing only, not a scored config.
- Memory is dominated by PyTorch plus the models: 1.45 GB with the big model loaded, 0.9 GB
  with only the small one. Flow and warping add under 50 MB. The live catch-up buffer peaked
  at 59 MB (one 854x480x2 float32 field, 3.3 MB, per frame of latency).

**Per-frame overhead floor** (median per call, `docs/bench/bench.json`): DIS medium flow
37.0 ms, DIS fast @0.5x 2.8 ms, one mask warp 1.3 ms, refiner 14.7 ms, plus reverse flow when
confidence is used. So the cheapest warped frame costs about 4 ms. The best-quality one
(medium flow + confidence + refiner) costs about 90 ms.

**Real-time check on this machine:** at 30 fps, only hold-last at N=16 and the async live
pipeline's cheap path fit 33 ms. Even the small model alone (42.9 ms end to end) does not.

**Energy:** the cloud VM has no power sensors, so the table above has none. Energy per frame
was measured on the laptop, on battery, in week 6: see
[Energy per frame](#energy-per-frame-on-battery).

## Run it on the laptop

Windows, Ryzen AI 7 350 (Zen 5, Radeon 860M, XDNA 2 NPU):

```powershell
python scripts\bench_pipeline.py micro data\DAVIS\JPEGImages\480p\dance-twirl --threads 8 --out runs\bench_laptop.json
python scripts\bench_pipeline.py e2e  data\DAVIS\JPEGImages\480p\dance-twirl --threads 8 --seconds 60 --power wmi --out runs\bench_e2e_laptop.json
```

**Measuring energy.** Two power sources are supported. Idle power is measured for 30 s first
and subtracted, so the result is joules spent on the work per second of 30 fps video.

- `--power wmi`: battery discharge rate from Windows (`root/wmi BatteryStatus`), whole-system
  watts. Unplug the charger, close other apps, keep brightness fixed. The PowerShell poller
  itself costs a little CPU, but it's the same during idle and every run, so it mostly cancels.
- `--power hwinfo:C:\path\log.csv`: CPU package power from an HWiNFO sensor log. Start
  HWiNFO logging (1 s interval) before the benchmark and stop it after. Works on AC power,
  but measures CPU package only.

Use `--seconds 60` or more so each run spans enough power samples.

## Heavy model on the iGPU and NPU

The CPU numbers above have the big model and the flow fighting over the same cores. The
laptop has two other compute units sitting idle: the Radeon 860M iGPU and the XDNA 2 NPU.
`scripts/run_accel.py` puts the big model on one of them in a background worker, keeps DIS
flow + chained warp on the CPU in the main loop, and catches late results up through the
buffered flows (week 3's `AsyncCatchUp`, unchanged). The small model is not in this
pipeline; `--baseline` runs it every frame on the CPU as a comparison row only.

`keyframe_lab/ort_seg.py` runs YOLO11-seg straight on ONNX Runtime: letterbox in cv2, one
`session.run`, numpy mask decode for the target class. No PyTorch or Ultralytics at run
time, so the CPU-side overhead around an accelerator call is small and peak memory drops
(the small model every frame peaked at 369 MB here vs 928 MB through PyTorch in the
efficiency table above; cloud CPU, different clips, so treat it as a rough ratio).
Masks match Ultralytics' own output on the same ONNX file at IoU 0.989 (vtest, 10 frames).

### 1. Export (any env with ultralytics)

```powershell
python scripts\export_onnx.py --models x l m                    # weights\yolo11{x,l,m}-seg.onnx, 640x640
python scripts\export_onnx.py --models x l m --imgsz 384 640    # 16:9 input, ~40% less compute
```

384x640 loses nothing on DAVIS (854x480 letterboxes to 640x360 either way) but is the
wrong choice for 4:3 webcams, where it downsamples more than 640x640 does.

### 2a. iGPU (DirectML)

```powershell
python -m venv .venv-dml; .venv-dml\Scripts\activate
pip install -e . onnx psutil
pip uninstall -y onnxruntime; pip install onnxruntime-directml
python scripts\run_accel.py run --davis data\DAVIS --seq dance-twirl --model weights\yolo11x-seg.onnx --device dml
```

### 2b. NPU (Windows ML, no Ryzen AI installer needed)

Windows 11 24H2+ with the AMD NPU driver can download AMD's VitisAI execution provider through
Windows ML. `keyframe_lab/winml_eps.py` does that (once, ~30 s) and registers it with ONNX
Runtime; `ort_seg.make_session(..., "npu")` falls back to it when the Ryzen AI conda env's
provider isn't there. Python 3.10 to 3.12:

```powershell
py -V:3.11 -m venv .venv-npu; .venv-npu\Scripts\activate
pip install onnxruntime-windowsml "wasdk-Microsoft.Windows.AI.MachineLearning[all]==1.8.260508005" `
  "wasdk-Microsoft.Windows.ApplicationModel.DynamicDependency.Bootstrap[all]==1.8.260508005" `
  numpy opencv-python onnx pandas psutil pillow
# NPU-safe INT8 (export itself needs ultralytics + torch, any env)
python scripts\export_onnx.py --models m --imgsz 384 640 --quantize --npu --calib data\DAVIS\JPEGImages\480p\dance-twirl
```

The wasdk packages must match the installed Windows App Runtime (1.8 here). With the Ryzen AI
Software conda env instead, the same `--device npu` uses its provider directly.

The first NPU session for a model compiles it (minutes) into `runs\vitisai_cache`; later
runs load the cache. `session_load_s` in the summary shows which happened. Ops the NPU
can't run fall back to the CPU silently: read
`runs\vitisai_cache\<model>_report.json` after the first run to see the split. If most of
the graph is on the CPU, the NPU row is measuring the CPU.

INT8 notes: use `--npu` for the NPU (see week 6: plain INT8 loses ~0.06 IoU there). The head's decode tail (DFL, sigmoid, the concat of pixel boxes with 0..1
scores) is kept in float. Quantizing it to one int8 scale zeroes every class score (that
gave IoU 0.0 before the exclusion). With it excluded, ONNX Runtime's QDQ yolo11m matched FP32
IoU (0.754 vs 0.754) at about half the CPU latency (155 vs 304 ms) on a 20-frame cloud smoke
test, so INT8 is worth trying on the CPU path too. Check each int8 model's IoU on DAVIS before
trusting it; 16 calibration frames from one clip is the bare minimum, use `--calib-n 100`.

### 3. Sweep

```powershell
python scripts\run_accel.py sweep --davis data\DAVIS --seq dance-twirl `
  --models weights\yolo11x-seg.onnx weights\yolo11l-seg.onnx weights\yolo11m-seg.onnx `
  --devices cpu dml npu --baseline weights\yolo11n-seg.onnx --loops 3
```

One subprocess per model x device, so peak memory is per config. A device whose provider is
missing in the current env is skipped, so run the sweep once in the DirectML venv (cpu, dml)
and once in the Ryzen AI env (npu) with different `--out` folders. Frames arrive at
`--fps` (30) like a camera; the clip plays forward, backward, forward so looping never
feeds flow a scene cut.

Logged per frame (`runs/accel/<model>@<device>/frames.csv`): main-loop wall ms and CPU ms,
flow ms, and on frames where a heavy result lands its total / letterbox / `session.run` /
decode ms, the worker thread's CPU ms, the catch-up length in frames, and IoU vs DAVIS
labels for the caught-up mask and the raw stale mask. The summary adds p50/p95s, the share
of frames over the 33 ms budget, process CPU cores busy, heavy results per second, flow
buffer size, and peak working set. The iGPU's own allocations sit in driver-owned shared
memory and mostly don't show in the process figure; Task Manager's "Shared GPU memory" has
them.

What to look for: `heavy_run_ms_p50` per device (the latency the catch-up has to cover),
`cpu_cores_busy` (the point of offloading: it should fall well below the CPU row), and
whether `iou_mean` holds up as `latency_frames_mean` shrinks.

Don't run this while another benchmark is running on the laptop: they share cores, memory
bandwidth and the power budget, and both sets of numbers are wrong.

Measured results for the NPU and iGPU are in [week 6](#keyframe-model-on-the-npu-week-6),
which uses `scripts/run_npu_async.py` on all 36 clips rather than this single-clip sweep.

## Assumptions

- **Instances are unioned** into one person/background mask.
- **Both-empty frames score 1.0** for the pseudo-GT metric. DAVIS metrics skip frames with no
  labeled person.
- **Same settings for both models** (imgsz 640, conf 0.25, target class only, retina masks).
- **Costs add** in the sequential pipelines. The async demo overlaps the big model with the
  cheap path, which is why its cheap path is so fast.
- **Flows are DIS on grayscale.** "medium" is full resolution; "fast @0.5x" runs at half
  resolution and upsamples the flow field.
- **Latency sweep assumes N = d** (one big-model worker that is always busy).
- **Week 1's smoke test** on vtest.avi (10 fps) is in [`docs/week1/`](docs/week1/), now
  superseded by DAVIS.

## Prior art and credits

- Deep Feature Flow, Zhu et al., CVPR 2017: keyframe features propagated by flow.
- Low-Latency Video Semantic Segmentation, Li et al., CVPR 2018: the late-keyframe
  catch-up scheme that week 3 applies to masks.
- DVSNet, Xu et al., CVPR 2018 and Accel, Jain et al., CVPR 2019: adaptive keyframes and
  correcting propagated results.
- DIS optical flow, Kroeger et al., ECCV 2016 (OpenCV implementation).
- Forward-backward consistency check, Sundaram et al., ECCV 2010.
- DAVIS 2017, Pont-Tuset et al., 2017. YOLO11-seg, Ultralytics.
