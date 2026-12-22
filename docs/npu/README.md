# Stage 6: keyframe model on the NPU

Same pipeline as Stage 5 (YOLO11m-seg INT8 at 384x640 on keyframes, DIS ultrafast inside the
mask's box in between), with the keyframe model on the XDNA 2 NPU and running in parallel
with the warping on the CPU. Everything below was measured on the laptop (Ryzen AI 7 350,
Windows 11, NPU driver 32.0.20102), one config at a time, on the same 36 DAVIS clips
(2,410 frames), with frames decoded into memory first. ms/frame is wall clock.

| Config (laptop) | IoU vs DAVIS | p10 IoU | ms/frame | CPU cores busy | peak memory |
|---|---|---|---|---|---|
| Small model (YOLO11n-seg, PyTorch) every frame | 0.756 | 0.605 | 35.9 | 7.9 | 1154 MB |
| Stage 5 best: m INT8 on CPU, N=3, serial | 0.766 | 0.626 | 29.8 | 3.1 | 816 MB |
| m INT8 on CPU, N=3, async (no NPU) | 0.766 | 0.626 | 27.2 | 4.0* | 815 MB |
| m FP32 on iGPU (DirectML), N=3, async | 0.766 | 0.629 | 24.5 | 2.1* | 1123 MB |
| m INT8 on NPU, N=3, serial | 0.762 | 0.623 | 17.6 | 1.8* | 1201 MB |
| **m INT8 on NPU, N=3, async** | **0.762** | **0.623** | **14.7** | **1.9** | **1199 MB** |
| **m INT8 on NPU, N=2, async** | **0.772** | **0.635** | **20.5** | **1.7** | **1200 MB** |
| m INT8 on NPU every frame (pipelined) | 0.781 | 0.646 | 38.8 | 1.2 | 1194 MB |
| m INT8 on NPU, N=3, live at 24 fps (causal catch-up) | 0.732 | 0.578 | 8.3 work / 41.7 camera | 1.0* | 1200 MB |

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
- **Stage 5's CPU pipeline is faster on this laptop than in the cloud** (29.8 vs 51 ms), so the
  Stage 5 config already beat the small model here (35.9 ms) before the NPU.
- **Look-ahead vs live.** The async rows read the next keyframe ahead, so their masks are
  identical to the serial pipeline's, but each mask is ready about N frames + 40 ms late. That
  is fine for recorded video, not for a camera. Live results are in the next table.

## Live camera

Frames are fed at camera rate (the clip's 24 fps, and 30 fps), no look-ahead, and every frame
gets a mask as soon as possible. Latency is camera arrival to mask. Same 36 clips, one run at a
time. "Blocking" waits for the NPU on keyframes (the serial pipeline, paced); "catch-up warp"
never waits: a keyframe result lands 1 to 2 frames late and is warped forward to the current
frame through the flows in between.

| Live config | IoU | p10 | latency p50 / p95 @ 24 fps | latency p50 / p95 @ 30 fps | CPU cores | peak memory |
|---|---|---|---|---|---|---|
| Small (YOLO11n-seg, PyTorch) every frame | 0.756 | 0.605 | 35 / 61 ms | 79 / 325 ms (falls behind) | 7.9 | 1151 MB |
| **NPU m INT8 288x512, every frame, blocking** | **0.771** | **0.641** | **28 / 33 ms** | **28 / 32 ms** | **1.2** | **1155 MB** |
| NPU m INT8 288x512, N=2, blocking on keyframes | 0.761 | 0.635 | 27 / 33 ms | 26 / 34 ms | 0.7 | 1162 MB |
| NPU m INT8 384x640, every frame, blocking | 0.781 | 0.646 | 39 / 60 ms | falls behind | 1.2 | 1191 MB |
| NPU m INT8 384x640, N=2, blocking on keyframes | 0.772 | 0.635 | 36 / 46 ms | 38 / 48 ms | 0.9 | 1198 MB |
| NPU 384x640, N=3, catch-up warp | 0.727 | 0.567 | 5 / 37 ms | 11 / 876 ms | 1.1* | 1199 MB |
| NPU 288x512, N=2, catch-up warp | 0.740 | 0.602 | 5 / 26 ms | 11 / 485 ms | 1.0 | 1163 MB |
| NPU 256x448, N=2, catch-up warp | 0.731 | 0.593 | 5 / 25 ms | 9 / 433 ms | 0.8* | 1128 MB |

IoU, p10 and peak memory in this table are from the 24 fps runs. At 30 fps the blocking
configs score the same; the catch-up configs drop to 0.702 to 0.724 IoU because the main loop
falls behind (all rows: `live.jsonl`). CPU cores were re-measured at 30 fps, plugged in, on
2026-12-11 (`cpu_rerun.jsonl`); in that re-run the 288x512 N=2 catch-up config scored 0.727
and used 1.0 core. Catch-up is timing-sensitive, so its IoU moves between sessions.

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
  saving (N=2 blocking: 0.7 cores, 18 ms of work per frame, 0.761 IoU).

All live rows: [`docs/npu/live.jsonl`](live.jsonl).

**CPU cores.** Until 2026-12-11 `cpu_cores_busy` also counted JPEG decoding, label loading and
IoU scoring between clips, which usually ran about 0.2 cores high and up to 0.8. The
unstarred CPU-cores figures in both tables were re-measured plugged in after the fix
([`cpu_rerun.jsonl`](cpu_rerun.jsonl)); starred ones (\*) were not re-run and still use the old count.
In the re-run, 288x512 every frame kept up at 30 fps in two of three runs (median latency 31 ms,
30.6 ms/frame unpaced); the first run, straight after the small model, fell behind at 35.9 ms.

## Per clip

The averages hide a split. YOLO11m on the NPU (288x512, every frame) vs the small model on
every frame, mean IoU per clip ([`per_clip.csv`](per_clip.csv), `scripts/per_clip.py`):

- Ahead on 19 of 36 clips, behind on 17. Median difference +0.005, mean +0.017.
- The lead comes from a few hard clips where the small model loses people for many frames:
  `bike-packing` (0.411 vs 0.695), `motocross-jump` (0.512 vs 0.709), `motocross-bumps`,
  `horsejump-high`.
- On easy clips the small model ties or wins by 0.01 to 0.05 (`walking`, `stroller`,
  `hockey`). The one big loss is `crossing` (0.820 vs 0.695). At 384x640 the NPU model gets
  0.762 there, so most of that gap is the smaller input.

So the bigger model buys robustness on hard frames more than better edges on easy ones.

## Getting the NPU to agree with the CPU

Plain INT8 (Stage 5's export) runs on the NPU at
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

**Later:** the upsample can run on the NPU after all. Rewritten as a 1×1 convolution and a
pixel shuffle, it is the same function without the operator that fails, and a YOLO11m call
needs far less CPU time. See the [compute study](../compute/README.md).

## Reproduce

In the NPU venv (setup: [laptop.md, 2b](../laptop.md#2b-npu-windows-ml-no-ryzen-ai-installer-needed)):

```powershell
python scripts\export_onnx.py --models m --imgsz 384 640 --quantize --npu --calib data\DAVIS\JPEGImages\480p\dance-twirl
python scripts\cache_davis.py data\DAVIS --seqs <kept clips>          # x masks pick the GT people
python scripts\run_npu_async.py data\DAVIS --spec '{"mode":"async","heavy":"weights/yolo11m-seg_384x640_int8_npu.onnx","device":"npu","n":3}'
# live (camera-paced, latency logged): blocking = "sync", catch-up warp = "async" + "causal"
python scripts\export_onnx.py --models m --imgsz 288 512 --quantize --npu --calib data\DAVIS\JPEGImages\480p\dance-twirl
python scripts\run_npu_async.py data\DAVIS --spec '{"mode":"sync","pace_fps":30,"heavy":"weights/yolo11m-seg_288x512_int8_npu.onnx","device":"npu","n":1}'
# per clip: cache the NPU masks, then compare
python scripts\cache_ort.py data\DAVIS weights\yolo11m-seg_384x640_int8_npu.onnx weights\yolo11m-seg_288x512_int8_npu.onnx --device npu --seqs <kept clips>
python scripts\per_clip.py data\DAVIS
```

All rows: [`docs/npu/results.jsonl`](results.jsonl). `keyframe_lab/npu_async.py` has
the pipeline (look-ahead and live), `scripts/run_npu_async.py` the runner.

[Back to the README](../../README.md)
