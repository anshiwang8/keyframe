# Rendering the videos

## Keyframe 2 against both YOLO models

![YOLO11n, YOLO11m and Keyframe 2 on motocross-jump](keyframe2.gif)

| Video | DAVIS clips | Scores and calls |
|---|---|---|
| [Part 1 · MP4](keyframe2.mp4) | `motocross-jump`, `paragliding-launch`, `bike-packing`, `parkour` | [JSON](keyframe2.json) |
| [Part 2 · MP4](keyframe2-more.mp4) | `horsejump-high`, `lab-coat`, `loading`, `shooting` | [JSON](keyframe2-more.json) |

YOLO11n and YOLO11m run on every frame, [Keyframe 2](../unseen/README.md) runs YOLO11m on
every third. All eight validation clips are shown. Per-frame IoU and detector calls on all
24 clip panels are those of the [archived run](../unseen/val.jsonl). On `motocross-jump`
YOLO11m misses the rider on two frames, which Keyframe 2 bridges. On `loading` it scores
slightly below both others.

## Following a person with a drone

| Video | What it shows |
|---|---|
| [Simulated flight · MP4](drone-sim.mp4) · [GIF](drone-sim.gif) | ArduPilot in its simulator, steered by Keyframe live. The log of the flight is replayed; the camera pictures are rendered again for the logged positions. |
| [Three steered cameras · MP4](drone-loop.mp4) · [GIF](drone-loop.gif) | The same person followed by three trackers, each steering its own window in a 4K recording, on a simulated computer eight times slower than the laptop. Three held-out scenes chosen by a rule: the largest gain of Keyframe live over the zoomed YOLO11n, one in the middle, and its largest loss. The GIF shows the first. |

[What was tested, and the commands](../drone/README.md). Both contain frames or people from
[Okutama-Action](http://okutama-action.org) and are licensed
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).

## Keyframe balanced against both YOLO models

![YOLO11n, YOLO11m and Keyframe on motocross-jump](compute.gif)

| Video | DAVIS clips | Scores and calls |
|---|---|---|
| [Part 1 · MP4](compute.mp4) | `motocross-jump`, `paragliding-launch`, `bike-packing`, `parkour` | [JSON](compute.json) |
| [Part 2 · MP4](compute-more.mp4) | `horsejump-high`, `lab-coat`, `loading`, `shooting` | [JSON](compute-more.json) |

YOLO11n and YOLO11m run on every frame. Keyframe is the *balanced* setting of the
[compute study](../compute/README.md): YOLO11m on every third frame. All eight
validation clips are shown. Per-frame IoU, detector calls and retries are
identical to the [first benchmark pass](../compute/all36/round1.jsonl) on all 24
clip panels.

## Deadline comparison: all eight validation clips

![Detector and mask comparison on motocross-jump](deadline.gif)

| Video | DAVIS clips | Frame-level experiment |
|---|---|---|
| [Part 1 · MP4](deadline.mp4) | `motocross-jump`, `paragliding-launch`, `bike-packing`, `parkour` | [Scores and calls](deadline.json) |
| [Part 2 · MP4](deadline-more.mp4) | `horsejump-high`, `lab-coat`, `loading`, `shooting` | [Scores and calls](deadline-more.json) |

Each panel uses **the same YOLO11m-seg INT8 288×512**. The left panel runs
it on every frame. The center uses a fixed three-frame cadence and fast
edge snapping. The right uses Anticipate, fast snapping and foreground
motion rescue. Anticipate predicts the value of a refresh and applies
motion guards. It is **not** the separate [acceleration forecast](../sched/forecast/README.md).

Compare the two kinds of motion in part 1. On `motocross-jump`, switching
from the middle to the right panel raises IoU from .678 to .724 with five
extra detector calls. On `paragliding-launch`, it raises IoU from .827 to
.855 with nine fewer. There are counterexamples: on `loading` IoU falls
from .898 to .892. Showing all eight clips avoids selecting just the wins.

This is a replay from cached detections, **not a speed test**.
[The hardware study](../sched/deadline/README.md) measures arrival-to-mask
latency. The [first pass](../sched/deadline/all36_bestperf/round1.jsonl)
records per-frame IoU and keyframe indices, not the raw predicted masks.

## Original person and sports ball comparisons

The [person comparison](keyframe.mp4) and [sports ball example](soccerball.mp4)
replay the same YOLO11n and YOLO11m INT8 model configurations used for the
[validation runs](../validation/specs.json). Detections come from NPU caches.
The [renderer](../../scripts/render_video.py) recomputes flow, edge snapping and
the INT8 refiner for the Keyframe panel.

| Panel | Input shape | Detector schedule |
|---|---|---|
| YOLO11n | 384×640 | Every frame |
| YOLO11m | 288×512 | Every frame |
| Keyframe | 288×512 | Every third frame, plus one retry after losing a mask |

The white outline is the selected DAVIS label. Color shows the predicted mask.
Each header shows the current frame's IoU and the cumulative count of YOLO calls.
The graph shows frame IoU, and its legend shows the mean so far. Each slot in
the bottom strip is one frame. Green marks scheduled YOLO11m calls for Keyframe
and yellow marks a retry. The strip excludes refiner calls. Energy and latency
are measured over real replays and reported [separately](../validation/README.md).
The animations play at half the original 24 fps.

- In `motocross-jump`, Keyframe emits an empty mask on displayed frame 16
  and detects the rider again on frame 17. The [JSON summary](keyframe.json)
  uses zero-based indices, so the retry is recorded as `16`.
- In `parkour`, YOLO11n scores slightly higher than both alternatives.
  The MP4 also includes `bike-packing` and `tennis`.
- The [ball example](soccerball.json) switches both detectors to the sports
  ball class. It uses the same person-trained refiner. It is outside the 36
  person clips and has no associated power measurement.

## Commands

### Keyframe 2 videos

Export the lean models first ([compute study](../compute/README.md#reproduce)). The zoomed
detector calls and the edge network run on the NPU, everything else comes from the caches:

```powershell
$env:PYTHONPATH='.'
$py = '.venv-npu\Scripts\python.exe'
$clips = 'motocross-jump','paragliding-launch','bike-packing','parkour'
$more = 'horsejump-high','lab-coat','loading','shooting'
$models = 'weights/yolo11n-seg_384x640_int8_npu_lean.onnx','weights/yolo11m-seg_288x512_int8_npu_lean.onnx'
& $py scripts/cache_ort.py data/DAVIS $models --device npu --threads 1 --seqs ($clips + $more)
& $py scripts/render_video.py --preset keyframe2 --seq $clips --out docs/video/keyframe2.mp4 --panel-width 440 `
    --gif docs/video/keyframe2.gif --gif-seqs motocross-jump --gif-width 864 --gif-fps 12 --gif-colors 80
& $py scripts/render_video.py --preset keyframe2 --seq $more --out docs/video/keyframe2-more.mp4 --panel-width 440
```

### Drone videos

Run the [simulated flights and the steered cameras](../drone/README.md#reproduce) first:

```powershell
$env:PYTHONPATH='.'
$py = '.venv-npu\Scripts\python.exe'
& $py scripts/drone_video.py sim docs/video/drone-sim.mp4 --gif docs/video/drone-sim.gif --gif-start 17 --gif-seconds 10
& $py scripts/drone_video.py loop docs/video/drone-loop.mp4 --gif docs/video/drone-loop.gif --gif-start 0.5 --gif-seconds 11
```

### Compute videos

Export and cache the lean models first ([compute study](../compute/README.md#reproduce)):

```powershell
$env:PYTHONPATH='.'
$py = '.venv-npu\Scripts\python.exe'
$clips = 'motocross-jump','paragliding-launch','bike-packing','parkour'
$more = 'horsejump-high','lab-coat','loading','shooting'
$models = 'weights/yolo11n-seg_384x640_int8_npu_lean.onnx','weights/yolo11m-seg_288x512_int8_npu_lean.onnx'
& $py scripts/cache_ort.py data/DAVIS $models --device npu --threads 1 --seqs ($clips + $more)
& $py scripts/render_video.py --preset compute --npu-refiner --seq $clips --out docs/video/compute.mp4 --panel-width 440 `
    --gif docs/video/compute.gif --gif-seqs motocross-jump --gif-width 864 --gif-fps 12 --gif-colors 80
& $py scripts/render_video.py --preset compute --npu-refiner --seq $more --out docs/video/compute-more.mp4 --panel-width 440
```

### Deadline videos

Complete the [NPU and cache setup](../sched/README.md#reproduce), then
[fit the thumbnail policies](../sched/deadline/README.md#reproduction).
There is no need to rerun the timed benchmarks. The preset uses the
cached YOLO11m masks, the fitted `v2` policy and the NPU refiner. Install
FFmpeg with libx264 on the path. Run from the repository root:

```powershell
$env:PYTHONPATH='.'
$py = '.venv-npu\Scripts\python.exe'
& $py scripts/render_video.py --preset deadline --npu-refiner `
    --seq motocross-jump paragliding-launch bike-packing parkour `
    --out docs/video/deadline.mp4 --panel-width 440 `
    --gif docs/video/deadline.gif --gif-seqs motocross-jump --gif-width 864 --gif-fps 12 --gif-colors 80
& $py scripts/render_video.py --preset deadline --npu-refiner `
    --seq horsejump-high lab-coat loading shooting `
    --out docs/video/deadline-more.mp4 --panel-width 440
```

### Original videos

First [set up the project](../../README.md#installation), including the NPU
exports and the YOLO11x reference caches. Install FFmpeg with libx264 and put it
on the path. For the additional example, put the DAVIS `soccerball` sequence
under `data/DAVIS_ball` with matching `JPEGImages/480p` and `Annotations/480p`
directories. Keep person and ball caches in separate roots. The cache filenames
do not include the target class.

```powershell
.venv\Scripts\Activate.ps1
python scripts/cache_davis.py data/DAVIS_ball --seqs soccerball --target ball --out runs/davis_ball --weights weights/yolo11x-seg.pt
deactivate
.venv-npu\Scripts\Activate.ps1
$models = 'weights/yolo11n-seg_384x640_int8_npu.onnx','weights/yolo11m-seg_288x512_int8_npu.onnx'
$clips = 'motocross-jump','parkour','bike-packing','tennis'
python scripts/cache_ort.py data/DAVIS $models --device npu --seqs $clips
python scripts/cache_ort.py data/DAVIS_ball $models --device npu --seqs soccerball --target ball --out runs/davis_ball
python scripts/render_video.py --npu-refiner --seq $clips --out docs/video/keyframe.mp4 `
    --gif docs/video/keyframe.gif --gif-seqs motocross-jump parkour --panel-width 440 --gif-width 864 --gif-fps 12 --gif-colors 80
python scripts/render_video.py --npu-refiner --davis data/DAVIS_ball --cache-root runs/davis_ball --seq soccerball --gt all `
    --out docs/video/soccerball.mp4 --gif docs/video/soccerball.gif --panel-width 440 --gif-width 960 --gif-fps 12
```

The renderer writes JSON with mean IoU, detector counts and retry frames next to
each MP4. Omit `--npu-refiner` for a CPU preview with the FP32 refiner. The
preview can produce slightly different masks and is labeled accordingly.

## Custom panels

Custom panels retain the earlier cost model. Supply a strategy spec in the form `NAME [key=value ...] [flow=PRESET[@scale]] [label='...']`, where NAME is `heavy`, `tiny`, `hold_last`,
`warp_chained`, `warp_straight`, `late_hold_last`, `catchup_chained`, `catchup_straight`, or
`module:Class` for any class with a `run(oracle)` method.

```bash
python scripts/render_video.py --preset cpu --seq parkour \
    --panel "heavy" --panel "tiny" \
    --panel "warp_chained n=8 flow=fast@0.5 label='Keyframe + cheap flow'" \
    --panel "hold_last n=8 label='Big every 8th, no warp'"
```

Per-panel options: `cache=NAME` takes keyframes from `runs/davis/<seq>/NAME.npz` instead of
the big model, `key_ms=` bills each keyframe call at that cost, `cheap_ms=` bills each
non-key frame at a flat measured cost (for strategies timed end to end, like
`keyframe_lab.lean:LeanChained`), `mj=` adds energy per frame, and `short=` sets the legend
name. `--preset cpu` gives the Stage 5 cloud panels (big model, small model, YOLO11m INT8 on
the CPU every 3rd frame), billed from `docs/bench/bench.json`. Up to four panels get their
own palette color.

[Back to the README](../../README.md)
