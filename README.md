# Keyframe

Run an accurate segmentation model only on some frames, and move its mask with optical flow
on the frames in between. It's the frame-generation idea from DLSS applied to video
segmentation: an expensive result every few frames, cheap motion-based ones in between.

The final version runs on a Ryzen AI laptop with no NVIDIA GPU, with the keyframe model on
the laptop's NPU. Every variant was scored on all 36 DAVIS 2017 clips with people (2,410
frames) against DAVIS's hand-drawn masks. Every number below is measured, and the scripts
that produce each one are in this repo.

![YOLO11n on the CPU vs YOLO11m on the NPU, every frame and every 3rd frame with flow](docs/video/keyframe.gif)

Left: the small model (YOLO11n-seg) on every frame, on the CPU. Middle: a model with 8x the
parameters (YOLO11m-seg INT8) on every frame, on the NPU. Right: the same NPU model on every
3rd frame, with its mask moved by DIS optical flow in between. The white outline is the DAVIS
label. The clips are `motocross-jump`, where the small model loses the rider, and `parkour`,
where it's slightly better than the NPU model. The [mp4](docs/video/keyframe.mp4) has four
clips.

## Results

Laptop: AMD Ryzen AI 7 350 (8 Zen 5 cores, XDNA 2 NPU), Windows 11. IoU is against DAVIS
labels, averaged over all frames; p10 is the 10th-percentile frame. Energy is the whole
laptop on battery, above idle, per frame (HWiNFO, mean of 3 runs).

**Live camera** (frames arrive at 30 fps, no look-ahead; latency is camera frame to mask):

| Live, 30 fps | IoU | p10 | latency p50 / p95 | CPU cores | peak memory | energy / frame |
|---|---|---|---|---|---|---|
| YOLO11n every frame, CPU | 0.756 | 0.605 | 79 / 325 ms, falls behind | 8.4 | 1151 MB | 1009 mJ |
| **YOLO11m INT8 every frame, NPU** | **0.771** | **0.641** | **28 / 32 ms** | **1.0** | **1155 MB** | **326 mJ** |
| YOLO11m INT8 every 2nd frame + flow, NPU | 0.761 | 0.635 | 26 / 34 ms | 0.8 | 1162 MB | 249 mJ |

**Recorded video** (the next keyframe can be read ahead, so the NPU runs in parallel with
the flow on the CPU):

| Recorded | IoU | p10 | ms / frame | CPU cores | peak memory | energy / frame |
|---|---|---|---|---|---|---|
| YOLO11n every frame, CPU | 0.756 | 0.605 | 35.9 | 8.7 | 1154 MB | not measured |
| YOLO11m INT8 every 3rd frame + flow, CPU | 0.766 | 0.626 | 29.8 | 3.3 | 816 MB | 480 mJ |
| **YOLO11m INT8 every 3rd frame + flow, NPU** | **0.762** | **0.623** | **14.7** | **2.5** | **1199 MB** | **170 mJ** |
| YOLO11m INT8 every 2nd frame + flow, NPU | 0.772 | 0.635 | 20.5 | 1.9 | 1200 MB | not measured |

What that means:

- Live, the NPU wins outright. The bigger model on the NPU is more accurate than the small
  model on the CPU (0.771 vs 0.756), keeps up with 30 fps on one core where the small model
  needs eight and falls behind, and uses a third of the energy per frame.
- With the NPU that fast, live keyframing only saves energy. A keyframe every 2nd frame cuts
  energy by another 24% for 0.010 IoU.
- For recorded video, keyframing on the NPU is the cheapest setup measured: 14.7 ms and
  170 mJ per frame. That's 2.4x faster than the small model at slightly better IoU, and 2.8x
  less energy than the same pipeline with the model on the CPU.
- The average hides a split. Per clip, the NPU model is ahead on 19 of 36 and behind on 17
  (median +0.005). Its lead comes from hard clips where the small model loses people
  (`bike-packing` +0.28, `motocross-jump` +0.20); on easy clips the small model ties or wins
  by 0.01 to 0.05. Table: [`docs/npu/per_clip.csv`](docs/npu/per_clip.csv).

## Why it's useful

Most laptops sold now have an NPU that sits idle while video effects run on the CPU or GPU.
These results show what moving segmentation onto it buys you:

- **A better model at the same speed.** The NPU runs a model with 8x the parameters at 28 ms
  per frame, faster than the small model on the CPU, so you don't have to trade accuracy for
  frame rate.
- **The CPU stays free.** One core instead of eight, so the app that needs the mask (a video
  call, an editor, a game) keeps the rest.
- **Battery.** A third of the energy per frame live, and a sixth for recorded video with
  keyframing. On battery the small model also slows down and falls behind a 30 fps camera;
  the NPU doesn't.
- **Fewer dropouts.** The gain is concentrated on hard frames where the small model loses the
  person or object entirely, which is the failure people notice.

Where that applies:

- **Video calls and streaming:** background blur and replacement, which need a person mask on
  every camera frame, all day, on battery.
- **Video editing:** masking people or objects in recorded footage, where keyframing on the
  NPU is the fastest and cheapest setup measured (14.7 ms, 170 mJ per frame).
- **AR effects and camera apps** on laptops and other devices with an NPU.
- **Small, fast objects** like a ball in sports footage, where the small model misses it in
  40% of frames.

The keyframe-plus-flow part works with any per-frame model, so the same pipeline applies to
other segmentation targets on other NPUs. Only person and ball masks on one AMD laptop were
measured here.

## How it works

```mermaid
flowchart LR
    F[frame t] --> K{keyframe?}
    K -- "every Nth frame" --> M["YOLO11m-seg INT8<br/>on the NPU"]
    K -- "other frames" --> D["DIS flow inside the<br/>mask's box, CPU"]
    D --> W[warp the previous mask]
    M --> O[mask for frame t]
    W --> O
```

- **Keyframe model.** YOLO11m-seg exported to ONNX, quantized to INT8, run through ONNX
  Runtime with AMD's VitisAI execution provider (via Windows ML). Two blocks stay in float
  because the NPU gets them wrong in INT8 (below).
- **In-between frames.** OpenCV DIS flow (ultrafast preset), computed only inside the mask's
  grown bounding box, then the previous mask is warped along it (1.6 ms per frame on a
  4-core cloud CPU).
- **Recorded video:** the NPU computes the next keyframe while the CPU warps the frames
  before it. **Live:** no look-ahead, so the pipeline waits for the NPU on keyframes.

Evaluation replays each strategy from cached masks through an oracle that counts every
model, flow and warp call, then checks the cost model against end-to-end runs with the real
models. Details in [`docs/method.md`](docs/method.md).

## What I learned

1. **Warping beats reusing the last mask by a lot**, and chained frame-to-frame warping beats
   one long warp. With a keyframe every 8th frame: 0.714 vs 0.530 IoU
   ([week 2](docs/week2/README.md)).
2. **On a CPU, keyframing first lost to just running the small model.** Good full-frame
   optical flow cost as much as the small model (37 vs 34.5 ms), and the big model was only
   14x slower than the small one ([week 2](docs/week2/README.md)).
3. **Two changes fixed the cost side** ([week 5](docs/lean/README.md)): flow only inside the
   mask's box (1.6 ms instead of 16.5 ms for full-frame DIS medium, at the same accuracy,
   because flow errors far from the person can't drag the mask), and a mid-size INT8
   keyframe model instead of the largest FP32 one.
4. **The NPU changed the question.** Once the keyframe model fits in a 30 fps budget on the
   NPU, running it on every live frame beats keyframing on accuracy
   ([week 6](docs/npu/README.md)).
5. **Late results can be caught up, but not for free.** Warping a 12-frame-late result
   forward through buffered flows raises IoU from 0.28 to 0.42 (the low-latency scheme of Li
   et al., CVPR 2018). Live on the NPU, catch-up warping still scored below the small model
   (0.740 vs 0.756; [week 3](docs/week3/README.md), [week 6](docs/npu/README.md#live-camera)).
6. **Learned add-ons didn't pay for themselves.** A refiner (+0.025 IoU at N=8 for +46 ms),
   a learned keyframe trigger and a drift-based trigger all landed within noise of a fixed
   every-N schedule ([week 4](docs/week4/README.md), [week 5](docs/lean/README.md)).
7. **INT8 on the NPU needs checking layer by layer.** Plain INT8 scored 0.728 on the NPU vs
   0.785 on the CPU. Comparing every block's output showed the attention block and the mask
   upsample collapsing; keeping just those two in float brought it to 0.781
   ([week 6](docs/npu/README.md#getting-the-npu-to-agree-with-the-cpu)).
8. **Small, fast objects are where the bigger model matters most.** On DAVIS `soccerball` the
   small model loses the ball in 19 of 48 frames (0.558 IoU). YOLO11m on the NPU scores 0.845,
   and every 3rd frame with flow 0.767 ([video](docs/video/soccerball.mp4),
   [week 4](docs/week4/README.md)).

## Limits

- Memory is a tie. The NPU process peaks at about 1.2 GB, the same as the small model
  through PyTorch; the VitisAI runtime adds about 380 MB over the same pipeline on the CPU.
- One laptop, one task (person masks on DAVIS), one battery session for energy. Idle draw was
  high (23 W, screen on) and is subtracted; the spread across runs is in
  [`docs/energy`](docs/energy/README.md).
- The 14.7 ms recorded-video number reads keyframes ahead. Live, keyframing every 3rd frame
  drops to 0.732 IoU, which is why the live winner is "NPU on every frame".

## Run it

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,accel]"
pytest -q
```

The headline NPU numbers, on a Ryzen AI laptop in the NPU venv from
[`docs/laptop.md`](docs/laptop.md), with DAVIS in `data/DAVIS`:

```powershell
python scripts\export_onnx.py --models m --imgsz 288 512 --quantize --npu --calib data\DAVIS\JPEGImages\480p\dance-twirl
python scripts\cache_davis.py data\DAVIS     # big-model masks pick which DAVIS objects are people
python scripts\run_npu_async.py data\DAVIS --spec '{"mode":"sync","pace_fps":30,"heavy":"weights/yolo11m-seg_288x512_int8_npu.onnx","device":"npu","n":1}'
```

The webcam demo from week 3 (CPU, three panels with live graphs) is `python scripts/live.py`.
DAVIS download, model weights and the commands behind every table are in
[`docs/reproduce.md`](docs/reproduce.md).

## Write-up by stage

| Stage | What it tested | Notes |
|---|---|---|
| Week 1 | Pipeline, caching, one test video | [`docs/week1`](docs/week1/README.md) |
| Week 2 | Flow warping vs reusing masks vs the small model, 36 DAVIS clips | [`docs/week2`](docs/week2/README.md) |
| Week 3 | Late keyframe results and catch-up warping; live demo | [`docs/week3`](docs/week3/README.md) |
| Week 4 | Learned refiner, learned keyframe trigger, failure analysis | [`docs/week4`](docs/week4/README.md) |
| Week 5 | Cheaper flow and keyframe model on the CPU | [`docs/lean`](docs/lean/README.md) |
| Week 6 | Keyframe model on the NPU, live camera | [`docs/npu`](docs/npu/README.md) |
| Week 6 | Energy per frame on battery | [`docs/energy`](docs/energy/README.md) |
| | End-to-end timing and memory on the cloud CPU | [`docs/bench`](docs/bench/README.md) |
| | How the videos are rendered | [`docs/video`](docs/video/README.md) |

Weeks 1 to 5 ran on a 4-core cloud CPU, week 6 on the laptop, so compare rows within a
table, not across stages.

## Repo layout

```
keyframe_lab/    the library: models, flow, strategies, caches, evaluation, NPU pipeline
scripts/         one script per experiment, plus the renderer and benchmarks
docs/            write-up per stage, with the CSV/JSON behind every table and chart
models/          trained refiner weights (week 4 and 5)
tests/           pytest suite
```

Every module and script, one line each: [code map](docs/reproduce.md#code-map).

## Prior art

- Deep Feature Flow, Zhu et al., CVPR 2017: keyframe features propagated by flow.
- Low-Latency Video Semantic Segmentation, Li et al., CVPR 2018: the late-keyframe catch-up
  scheme used in week 3.
- DVSNet, Xu et al., CVPR 2018, and Accel, Jain et al., CVPR 2019: adaptive keyframes and
  correcting propagated results.
- DIS optical flow, Kroeger et al., ECCV 2016 (OpenCV).
- Forward-backward consistency, Sundaram et al., ECCV 2010.
- DAVIS 2017, Pont-Tuset et al. YOLO11-seg, Ultralytics.
