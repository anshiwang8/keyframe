# Running on the laptop: CPU, iGPU and NPU

For the current default, Keyframe 2, use the [new-footage protocol](unseen/README.md#reproduce).
The [validation protocol](validation/README.md) covers the pipeline before it.
The earlier CPU, iGPU and NPU comparison is in [Stage 6](npu/README.md).

## Timing and energy benchmarks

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
buffered flows (Stage 3's `AsyncCatchUp`, unchanged). The small model is not in this
pipeline; `--baseline` runs it every frame on the CPU as a comparison row only.

`keyframe_lab/ort_seg.py` runs YOLO11-seg straight on ONNX Runtime: letterbox in cv2, one
`session.run`, numpy mask decode for the target class. No PyTorch or Ultralytics at run
time, so the CPU-side overhead around an accelerator call is small and peak memory drops
(the small model every frame peaked at 369 MB here vs 928 MB through PyTorch in the
efficiency table above; cloud CPU, different clips, so treat it as a rough ratio).
Masks match Ultralytics' own output on the same ONNX file at IoU 0.989 (vtest, 10 frames).

## 1. Export (any env with ultralytics)

```powershell
python scripts\export_onnx.py --models x l m                    # weights\yolo11{x,l,m}-seg.onnx, 640x640
python scripts\export_onnx.py --models x l m --imgsz 384 640    # 16:9 input, ~40% less compute
```

384x640 loses nothing on DAVIS (854x480 letterboxes to 640x360 either way) but is the
wrong choice for 4:3 webcams, where it downsamples more than 640x640 does.

## 2a. iGPU (DirectML)

```powershell
python -m venv .venv-dml; .venv-dml\Scripts\activate
pip install -e . onnx psutil
pip uninstall -y onnxruntime; pip install onnxruntime-directml
python scripts\run_accel.py run --davis data\DAVIS --seq dance-twirl --model weights\yolo11x-seg.onnx --device dml
```

## 2b. NPU (Windows ML, no Ryzen AI installer needed)

Windows 11 24H2+ with the AMD NPU driver can download AMD's VitisAI execution provider through
Windows ML. `keyframe_lab/winml_eps.py` does that (once, ~30 s) and registers it with ONNX
Runtime; `ort_seg.make_session(..., "npu")` falls back to it when the Ryzen AI conda env's
provider isn't there. Python 3.10 to 3.12:

First export the NPU-safe INT8 models. If you followed the
[installation](../README.md#installation), the Keyframe 2 one exists already. Export needs Ultralytics, PyTorch and ONNX Runtime's
quantizer, so run it in the main venv from [`reproduce.md`](reproduce.md), not the NPU venv:

```powershell
.venv\Scripts\activate; pip install -e ".[accel]"
python scripts\export_onnx.py --models m --imgsz 384 640 --quantize --npu --calib data\DAVIS\JPEGImages\480p\dance-twirl
python scripts\export_onnx.py --models m --imgsz 288 512 --quantize --npu --calib data\DAVIS\JPEGImages\480p\dance-twirl  # earlier live config
python scripts\export_onnx.py --models m --imgsz 288 512 --quantize --npu-lean --calib data\DAVIS\JPEGImages\480p\dance-twirl  # Keyframe 2
deactivate
```

Then the NPU venv. `--no-deps` installs the `keyframe_lab` package itself (so every script can
import it) without pulling PyTorch and Ultralytics, which the NPU path doesn't use:

```powershell
py -V:3.11 -m venv .venv-npu; .venv-npu\Scripts\activate
pip install onnxruntime-windowsml "wasdk-Microsoft.Windows.AI.MachineLearning[all]==1.8.260508005" `
  "wasdk-Microsoft.Windows.ApplicationModel.DynamicDependency.Bootstrap[all]==1.8.260508005" `
  numpy opencv-python onnx pandas psutil pillow
pip install --no-deps -e .
python -c "import keyframe_lab.ort_seg as o; print(o.make_session('weights/yolo11m-seg_288x512_int8_npu_lean.onnx', 'npu').get_providers())"
```

The last line should list `VitisAIExecutionProvider` first; the first call compiles the model
(minutes, see below).

The wasdk packages must match the installed Windows App Runtime (1.8 here). With the Ryzen AI
Software conda env instead, the same `--device npu` uses its provider directly.

The first NPU session for a model compiles it (minutes) into `runs\vitisai_cache`; later
runs load the cache. `session_load_s` in the summary shows which happened. Ops the NPU
can't run fall back to the CPU silently: read
`runs\vitisai_cache\<model>_report.json` after the first run to see the split. If most of
the graph is on the CPU, the NPU row is measuring the CPU.

INT8 notes: use `--npu` for the NPU (see Stage 6: plain INT8 loses ~0.06 IoU there). The head's decode tail (DFL, sigmoid, the concat of pixel boxes with 0..1
scores) is kept in float. Quantizing it to one int8 scale zeroes every class score (that
gave IoU 0.0 before the exclusion). With it excluded, ONNX Runtime's QDQ yolo11m matched FP32
IoU (0.754 vs 0.754) at about half the CPU latency (155 vs 304 ms) on a 20-frame cloud smoke
test, so INT8 is worth trying on the CPU path too. Check each int8 model's IoU on DAVIS before
trusting it; 16 calibration frames from one clip is the bare minimum, use `--calib-n 100`.

## 3. Sweep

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

Measured results for the NPU and iGPU are in [Stage 6](npu/README.md),
which uses `scripts/run_npu_async.py` on all 36 clips rather than this single-clip sweep.

[Back to the README](../README.md)
