# Keyframe

**Video segmentation with the accuracy of a larger model, for less than the cost of
a small one.** Keyframe runs YOLO11m-seg on every third or fourth frame, moves the
mask with optical flow and corrects its edges in between.

| 81 new clips for accuracy, 36 clips for cost | Mask IoU | Time per frame | CPU per frame | Added chip power | Latency (p95) |
|---|---:|---:|---:|---:|---:|
| YOLO11n every frame (small) | 0.769 | 15.8 ms | 9.2 ms | 3.1 W | 19.9 ms |
| YOLO11m every frame (larger) | 0.807 | 22.5 ms | 12.5 ms | 4.2 W | 27.7 ms |
| **Keyframe 2** | **0.818** | 11.9 ms | 7.6 ms | 2.5 W | 28.2 ms |
| **Keyframe 2 fast** | 0.817 | **10.2 ms** | **6.7 ms** | **2.3 W** | 27.1 ms |
| **Keyframe 2 live** | 0.814 | 13.2 ms | 8.6 ms | 2.8 W | **12.2 ms** |

No setting was tuned on the 81 clips. One AMD Ryzen AI laptop, plugged in and in use,
with NPU inference, 30 fps video and the same optimizations for every row.

- **Read it as the accuracy of YOLO11m for a third of the detector calls, not as better.**
  Keyframe 2 also remembers people and zooms in. With the same memory and zoom, YOLO11m on
  every frame ties with it at 0.820. In crowds of small people Keyframe 2 is only level with
  YOLO11n.
- **Power is adjusted for other programs** that ran at the same time, and is what the
  processor chip draws beyond idle, not the whole laptop. Without the adjustment, Keyframe 2
  still clearly draws less than YOLO11n, but *fast* and *live* do not. All three draw less
  than YOLO11m either way.
- **Live** runs the detector in the background. That it needs less CPU time than YOLO11n is
  not certain. The other two deliver 1.2% and 0.9% of their masks after the next frame has
  already arrived, YOLO11n none.

[Method, uncertainty and limits](docs/unseen/README.md) · [Run it](#usage)

[Results](#results) · [Drones](docs/drone/README.md) · [Videos](docs/video/README.md) · [Method](#method) · [Setup](#installation) · [Reproduce](#reproducing-the-results)

![YOLO11n, YOLO11m and Keyframe 2 on motocross-jump, with mask IoU and the frames on which Keyframe 2 calls the detector](docs/video/keyframe2.gif)

White outlines are the hand labels; color shows each prediction. The smaller model
loses the rider for long stretches, the larger one for two frames. Keyframe 2 calls the
larger model on 14 of 40 frames; here it scores between the two. The videos show mask
quality, not real-time playback.

[Watch part 1](docs/video/keyframe2.mp4) · [Watch part 2](docs/video/keyframe2-more.mp4) · [Earlier comparisons](docs/video/README.md)

## Results

### Does it hold on new footage?

Eight DAVIS clips are few, so we added 83 videos that no setting was tuned on: 81 clips
and two crowd videos.

| Mask IoU | 81 new clips | 8 DAVIS clips | 2 crowd videos | Detector calls per frame |
|---|---:|---:|---:|---:|
| YOLO11n every frame | 0.769 | 0.738 | 0.850 | 1.00 |
| YOLO11m every frame | 0.807 | 0.802 | 0.853 | 1.00 |
| YOLO11m every frame, with memory and zoom | 0.820 | 0.829 | 0.867 | 1.00 |
| Keyframe balanced | 0.798 | 0.801 | 0.811 | 0.34 |
| **Keyframe 2** | 0.818 | 0.814 | 0.848 | 0.33 |

The earlier *balanced* setting turned out to be slightly behind YOLO11m on the new clips
instead of level with it, and weak in crowds. Keyframe 2 is more accurate than *balanced* on
all three and uses less CPU time. YOLO11m with the same memory and zoom ties with Keyframe 2
on the new clips and stays ahead on DAVIS and in crowds, for three times the detector calls.
Timing the calls better gains almost nothing over a fixed rhythm. [Results, ablations and limits](docs/unseen/README.md)

### Following a person with a drone

![A drone in ArduPilot's simulator follows a walking person behind a hedge and around corners](docs/video/drone-sim.gif)

Give Keyframe one person, and it steers a drone so that they stay in the picture. Here
ArduPilot, the software that flies many real drones, runs in its own simulator, in gusty wind.
The pictures are rendered. Finding the person and steering happen in real time on the laptop.
**No real drone has been flown yet.**

- **Cheaper than the small model, and at least as good.** On 31 held-out drone flights, YOLO11m
  on every third picture was on the person 96.8% of the time at 10.2 ms per picture. YOLO11n
  with the same zoom on every picture reached 94.2% at 14.3 ms. The 95% range of the lead
  touches zero.
- **Slower computers.** On a simulated computer, four times slower than the laptop, *Keyframe
  live* knew where the person was 92% of the time. Waiting for each detection gave 85%, the
  zoomed YOLO11n 88%.
- **Its own camera.** Steering a camera inside 4K drone footage on a simulated computer eight
  times slower, it kept people in the picture 95% of the time, the zoomed YOLO11n 90%. At four
  times slower that YOLO11n was better, 99% against 95%.
- **Failures.** At 3 m/s the simulated drone stopped within about two seconds when the person
  vanished, the program's loop froze, or the pilot took over. When the whole program was
  killed, it took 4.3 seconds and 11 m, with ArduPilot's default timeout.
- **Safe distance.** The faster somebody runs, the further back it stays. When a runner at 4
  m/s stopped dead, it came no closer than 7.4 m; when they turned round and walked towards it,
  4.2 m.

[Results, limits and how to try it](docs/drone/README.md) ·
[Whole flight](docs/video/drone-sim.mp4) ·
[Three trackers steer their own cameras](docs/video/drone-loop.mp4)

### Studies of the earlier pipeline

These used the [pipeline before Keyframe 2](#the-earlier-pipeline) and have not been repeated
since. In short:

- **Battery.** It used 31.5% less energy above rest than YOLO11m on every frame, and 15.2%
  less than YOLO11n on average, though YOLO11n used less in one of three rounds.
- **Late masks.** A cheaper edge filter cut them from 5.44% to 0.06%. Keyframe 2 filters at
  an even lower resolution.
- **Forecasting.** Predicting when a person will speed up did not help choose detector calls.

<details>
<summary><b>Tables: late masks, forecasting, accuracy and battery</b></summary>

### How often does the mask arrive late?

This study also had a faster power mode and the previous model exports, so compare
its times only with each other.

Each method processed 2,410 frames twice on AC, in opposite orders. A miss
means the mask arrived more than one frame interval (33⅓ ms) after the
scheduled input, including backlog. Calls are per pass, including retries.
Timing covers all 36 clips; IoU uses just the eight held-out clips.

| Method | YOLO calls | Late | p95 latency | Validation IoU |
|---|---:|---:|---:|---:|
| Fixed N=3 (then the default) | 822 | 5.44% | 33.52 ms | 0.8036 |
| Fixed N=3 + fast snap | 822 | **0.06%** | 29.51 ms | 0.8035 |
| Anticipate + fast snap + motion rescue | 817 | 0.19% | 29.78 ms | **0.8122** |
| Compact + fast snap, deferred detections | 597 | 0.00% | 17.67 ms | 0.7720 |
| YOLO11n every frame | 2,410 | 0.00% | 17.68 ms | 0.7380 |
| YOLO11m every frame | 2,410 | 0.00% | 27.54 ms | 0.8024 |

**Fast snap** computes filter coefficients at half resolution, then applies
them to the full-resolution image. **Anticipate** estimates the value of
refreshing a mask, not future speed. With motion rescue it improved IoU on
fast validation frames from 0.7330 to 0.7554. Its overall gain is uncertain:
it won on four of eight clips. **Compact** matched YOLO11n's p95 by using
older detections, but lost 0.032 IoU against fixed N=3.

We did not measure the energy use of these variants. The battery results below are a separate experiment, not a baseline
for AC latency. [Both passes, controls, and limitations](docs/sched/deadline/README.md)

### Can we predict when a person will speed up?

Not usefully, in [an offline pilot](docs/sched/forecast/README.md) that kept
YOLO11m unchanged. Small models trained on grayscale thumbnails ranked
two-frame speedups above chance, but on held-out clips no better than the
current flow speed near the person (average precision 0.22 vs 0.29; base
rate 0.12). Even the true speedup labels did not pick useful moments to
move or add a detector call. Adding calls where **current** motion was high
did help offline (+0.005 IoU from 12 calls), but 93% of that gain came
from one clip. That trigger still needs more clips and a live test.

### Original accuracy comparison on eight validation clips

We compared the same **476 frames** in every configuration. The refiner was
developed on 28 other clips. Higher intersection over union (IoU) means a
closer match to the hand-drawn mask. The 10th percentile (p10) shows how
well each configuration handled harder frames.

| NPU configuration | Mean IoU | p10 IoU | YOLO calls |
|---|---:|---:|---:|
| **Keyframe** | **0.8036** | **0.6181** | **163** |
| YOLO11m every frame | 0.8024 | 0.6423 | 476 |
| YOLO11m every frame + edge snap | 0.8198 | 0.6478 | 476 |
| YOLO11n every frame | 0.7380 | 0.4194 | 476 |

Keyframe beat raw YOLO11m on four clips and lost on four. Giving each clip
equal weight changes the means to 0.7978 and 0.7982 respectively. The small
difference changes sign, and raw YOLO11m has the better p10. The evidence
supports similar **mean** accuracy here. It does not establish equivalence.
[Per-clip scores and sensitivity checks](docs/validation/README.md#accuracy)

### Battery and latency on all 36 clips

All four configurations processed the same **2,410 frames** in each of three
rounds on battery. The replay simulated arrivals at 30 fps and processed every
frame. Energy is the whole laptop's battery draw during the processing
windows, minus the draw at rest, divided by the frames processed.

| NPU configuration | YOLO calls | mJ/frame | CPU cores | Latency p50 / p95 | Over 33.3 ms |
|---|---:|---:|---:|---:|---:|
| **Keyframe** | **822** | **337 ± 38** | **0.90** | **21.2 / 51.0 ms** | **29.3%** |
| YOLO11m every frame | 2,410 | 493 ± 51 | 1.35 | 34.2 / 50.6 ms | 53.5% |
| YOLO11m every frame + edge snap | 2,410 | 539 ± 14 | 1.39 | 60.9 / 487.5 ms | 88.5% |
| YOLO11n every frame | 2,410 | 398 ± 27 | 0.64 | 18.5 / 30.8 ms | 1.9% |

Energy is the mean ± standard deviation of three runs. Latencies are the
averages of the three per-run percentiles, measured from scheduled arrival
to mask output. The call count covers YOLO only. The small refiner also uses
the NPU. YOLO11m uses 288×512 inputs and YOLO11n uses 384×640.

- **Against raw YOLO11m**, Keyframe used less energy in every round.
  The average saving was 31.5%. The median latency improved, while p95
  stayed near 51 ms.
- **Against YOLO11m with edge snapping**, Keyframe used 37.3% less energy
  and gave up 0.0162 validation IoU.
- **Against YOLO11n**, Keyframe had higher mean validation IoU. YOLO11n used
  fewer CPU cores and met the deadline more often. Keyframe used 15.2% less
  energy on average, but YOLO11n used less in one of the three rounds.

The [raw trace](docs/validation/energy.json) and [measurement notes](docs/validation/README.md#battery-and-latency)
include all 12 runs, clip windows, sensor limitations and the all-clip IoUs.
The 28 development clips make the all-clip average optimistic for Keyframe.

</details>

## Method

Keyframe borrows an idea from DLSS frame generation. It uses motion to carry an
expensive result forward. Here the video already exists and the result is a
binary mask covering all people in the frame. A keyframe is a frame on which
YOLO runs. The other frames still get a mask.

### Keyframe 2

The [default pipeline](keyframe_lab/keyframe2.py) uses only frames that have already
arrived.

1. **Detect.** Run YOLO11m-seg at 288x512 on frame 0 and every third frame after
   that, and at once when the video cuts to another scene. If everybody fits in part
   of the frame, every second call looks only at that part. A guided filter
   (grayscale guidance, radius 4, ε = 0.001) aligns the mask to image edges.
2. **Propagate.** On the frames in between, estimate backward motion with OpenCV DIS
   ultrafast inside a box around the previous mask. Bilinearly sample the previous
   soft mask at the displaced coordinates and align its edges again. Large people are
   carried at half resolution.
3. **Correct edges.** A [63k-parameter network](keyframe_lab/edge_net.py), trained on
   823 more videos, corrects the outline that is shown. The uncorrected mask is carried
   on, so corrections do not accumulate. People who are too small for the network are
   left alone.
4. **Remember.** Somebody the detector misses is carried on for up to two more calls,
   but never across a cut.

*Keyframe 2 fast* calls the detector on every fourth frame. *Keyframe 2 live* runs it in
the background: a frame gets the carried mask at once, and the detection becomes the
starting point of the next frame.

### The earlier pipeline

[This pipeline](keyframe_lab/eff.py) was the default before Keyframe 2, and several
studies here used it. It has the same detector and rhythm. Its edge filter has radius 8,
a [16k-parameter refiner](keyframe_lab/refiner_lite.py) trained on DAVIS corrects the
edges, and there is no memory. If a scheduled detection loses a nonempty mask, it emits
the empty result and runs YOLO once more on the next frame. A miss at frame 3 gives
detector calls at frames 0, 3, **4**, 6 and 9.

### Recorded video

The [look-ahead pipeline](keyframe_lab/npu_async.py) can process a future keyframe
while the CPU works on earlier frames. It has a different latency model. See the
[recorded-video experiments](docs/npu/README.md) for those results. None of
the live comparisons above reads future frames. Compact can submit a
detection in the background and use it on a later input.

### NPU acceleration

The detector and the small networks use INT8 ONNX models through AMD's VitisAI execution
provider. In [the original NPU investigation](docs/npu/README.md#getting-the-npu-to-agree-with-the-cpu),
a direct INT8 export degraded two blocks. Keeping the attention and mask upsampling
blocks in floating point recovered most of that loss. The CPU handles fallback
operators, letterboxing, mask decoding, optical flow and filtering. The
[ONNX wrapper](keyframe_lab/ort_seg.py) runs without PyTorch.

### Evaluation

DAVIS supplies hand-drawn masks for object IDs without class names. As in
[Stage 2](docs/stage2/sequences.csv), we assign an ID to the person class if
YOLO11x-seg covers more than half its pixels over a clip. The selection excluded
17 of 53 candidate clips where more than 25% of the detector's person pixels
fell outside the selected labels. This can bias the sample toward scenes that
the detector handles well.

IoU is the intersection of a predicted mask and the selected DAVIS mask divided
by their union. Each labeled frame gets equal weight. Frames without a labeled
person are skipped. The [method notes](docs/method.md) cover earlier cached
experiments. The [current benchmark](scripts/run_npu_async.py) runs the actual
models for every requested call. The cached YOLO11x masks are only used for
class assignment when scoring.

## Engineering decisions and trade-offs

These were measured on the earlier pipeline. Keyframe 2 keeps the first three. It replaces
the last two with its memory, and prevents the ghosts of the last row by noticing cuts: after
[564 artificial cuts](docs/unseen/README.md#cuts) to scenes without people, it never showed
anybody who was gone.

| Decision | Evidence and cost |
|---|---|
| Warp between adjacent frames | In the [CPU sweep](docs/stage2/README.md), chaining at N=8 scored 0.714 IoU vs 0.530 for holding the last mask. A new person outside the crop can still be missed. |
| Restore the DIS scale before every call | On OpenCV 5.1.0 a small crop affected later frames. Reusing a pipeline across clips changed 636 masks before the fix and zero after it. In [four AC passes](docs/validation/README.md#full-npu-replay-on-ac-power), p95 latency fell from 442–758 ms to 50–54 ms, with a 0.0014 drop in all-clip IoU before retry. |
| Snap both detected and warped masks | The [filter sweep](docs/eff/README.md) improved edges on average. Strong nearby background edges can attract the mask. |
| Use one extra detection after a miss | Six retries increased validation IoU from 0.8003 to 0.8036. The only validation clip that changed was `motocross-jump`, which motivated the test. |
| Leave the missed frame empty | Continuing the old mask through a scheduled miss improved scores on person frames but created false foreground in [144 of 144 simulated cuts](docs/validation/recovery.cuts.csv) to empty backgrounds. |

## Limitations and failure cases

- **Small, selected validation set.** The eight validation clips were held out
  from fitting the refiner. They informed design choices, including the retry.
  Keyframe 2 was also tested on [83 new videos](docs/unseen/README.md), but only
  two of them show crowds.
- **Newcomers.** Flow cannot discover a new person between detector calls, and every second
  call may look only at the part of the frame with people. Somebody who enters outside that
  part can go unseen for 5 frames, 7 in *fast* and 6 in *live*: about 0.2 seconds at 30 fps.
- **Battery life.** Only the earlier pipeline was measured on battery. Keyframe 2's power is
  that of the processor chip, plugged in.
- **Lost subjects.** Somebody who leaves or is hidden can be shown for up to two more
  calls. Only sudden cuts were tested, not fades.
- **Latency.** Every frame is processed, including late ones. A 30 fps input
  can build a queue. There is no webcam capture or frame dropping in this
  benchmark. [The webcam demo](scripts/live.py) uses the earlier Stage 3 CPU pipeline.

### What would change on a drone

The drone follower was tested on recorded flights and in a simulator, not in the air. Its slower
computers are the laptop's times multiplied, not measurements. A real flight adds vibration,
motion blur, badly timed pictures and people who react. Before that, it needs its speed, memory
and power measured on the drone's own computer. No gain in flight time was measured.
[Limits of the tests](docs/drone/README.md#limitations)

### A different target

![Soccer ball masks and detector calls on DAVIS](docs/video/soccerball.gif)

In this [48-frame example](docs/video/soccerball.json), the target class is
sports ball. YOLO11n scored 0.6114 IoU, YOLO11m scored 0.8448 and Keyframe
scored 0.8269 using 16 YOLO11m calls. The refiner was developed for people.
This clip is separate from the person benchmark and its energy measurements.

## Hardware requirements

| Path | Tested environment |
|---|---|
| Current NPU pipeline | AMD Ryzen AI 7 350 with XDNA 2, Windows 11, AMD NPU driver, Windows App Runtime 1.8, Python 3.11 |
| CPU experiments and unit tests | Python 3.10+ on Linux or Windows |
| DirectML experiments | Windows and a DirectML-capable GPU, tested on Radeon 860M |

## Installation

Run from PowerShell 7.3 or newer for the JSON arguments below.

```powershell
git clone https://github.com/anshiwang8/keyframe.git
cd keyframe
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,accel]"
python -m pytest -q
```

Download [DAVIS 2017 trainval at 480p](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip)
and extract it so `data/DAVIS` contains `JPEGImages`, `Annotations` and `ImageSets`.
Fetch the segmentation weights, export the detector and cache the reference masks.
The export scripts use the main environment.

```powershell
New-Item -ItemType Directory -Force weights | Out-Null
foreach ($size in 'x','m','n') {
    $filename = "yolo11$size-seg.pt"
    Invoke-WebRequest "https://github.com/ultralytics/assets/releases/download/v8.3.0/$filename" -OutFile "weights/$filename"
}
$calib = 'data/DAVIS/JPEGImages/480p/dance-twirl'
python scripts/export_onnx.py --models m --imgsz 288 512 --quantize --npu-lean --calib $calib
# The smaller model is only needed for comparisons.
python scripts/export_onnx.py --models n --imgsz 384 640 --quantize --npu-lean --calib $calib
# Studies of the earlier pipeline use exports made with --npu instead of --npu-lean.
$seqs = (Import-Csv docs/stage2/sequences.csv | Where-Object kept -eq 'True').seq
python scripts/cache_davis.py data/DAVIS --weights weights/yolo11x-seg.pt --seqs $seqs
deactivate
```

Create the [separate Windows ML environment](docs/laptop.md#2b-npu-windows-ml-no-ryzen-ai-installer-needed)
for NPU inference. The [small networks](models/) are included. The first session
for each ONNX file can take several minutes to compile. Subsequent runs reuse
`runs/vitisai_cache`.

### Formatting and linting

```powershell
.venv\Scripts\ruff.exe format --check keyframe_lab scripts tests
.venv\Scripts\ruff.exe check keyframe_lab scripts tests
python scripts/check_repo.py   # Markdown links resolve; no data, runs or weights; files <= 10 MB
```

GitHub Actions runs these checks and the offline tests on every pull request
and on `main` ([workflow](.github/workflows/lint.yml)).

## Usage

From the repository root:

```powershell
.venv-npu\Scripts\Activate.ps1
python scripts/run_npu_async.py data/DAVIS --details                    # Keyframe 2
python scripts/run_npu_async.py data/DAVIS --details --setting live     # or fast
```

Append `--seqs motocross-jump parkour` for a short check. Each run appends a JSON
record to `runs/npu_async/results.jsonl`. Check that `providers` and
`refiner_providers` list `VitisAIExecutionProvider` first. With `--details` the
record includes per-clip IoU, actual detector calls and validation metrics.
`val_iou` on a subset only covers the validation clips you ran.

On your own video, from Python:

```python
from scripts.run_npu_async import build, keyframe2

pipe, _ = build(keyframe2("live"), threads=1)
for mask, info in pipe.run(frames):  # BGR images one after the other, about 854x480
    ...  # mask: True where there is a person
pipe.close()
```

To follow one person, in a recording, from a webcam or with a drone:

```powershell
python -m keyframe_lab.drone clip.mp4        # click on the person; --help lists the rest
```

It shows what it would tell a drone, and steers one only with `--steer`.
[Drones and safety](docs/drone/README.md#try-it)

The [earlier pipeline](#the-earlier-pipeline) and the every-frame baselines are in
[these specs](docs/validation/specs.json): index `0` is the earlier Keyframe, `1` raw
YOLO11m, `2` YOLO11m with edge snapping and `3` YOLO11n.

```powershell
$specs = Get-Content -Raw docs/validation/specs.json | ConvertFrom-Json
$spec = $specs[0] | ConvertTo-Json -Compress
python scripts/run_npu_async.py data/DAVIS --spec $spec --details
```

The [runner](scripts/run_npu_async.py) also supports recorded video and the earlier CPU
experiments.

## Reproducing the results

**No laptop NPU or DAVIS download needed to verify the deadline table.**
With Python, NumPy and pytest, run `python -m pytest -q tests/test_deadline_archive.py`
from the repository root. The checks recompute latency, deadline misses
and validation IoU from the [archived traces](docs/sched/deadline/all36_bestperf/).

- [New footage](docs/unseen/README.md#reproduce) covers the table at the top.
- [Compute study](docs/compute/README.md#reproduce) covers the balanced and fast settings.
- [Drones](docs/drone/README.md#reproduce) covers the recorded flights, the steered cameras
  and the simulated flights.
- [Deadline study](docs/sched/deadline/README.md#reproduction) covers the
  AC measurements, scheduler training and slow-detector emulation.
- [Motion forecasting](docs/sched/forecast/README.md) tests whether past
  and current frames predict a speed increase over the next two frames.
- [Current measurements and commands](docs/validation/README.md) cover battery
  logging, per-clip scores, scale isolation, matched NPU replays and empty scenes.
- [Renderer instructions](docs/video/README.md) reproduce the videos from cached
  masks and the INT8 refiner.
- [CPU reproduction guide](docs/reproduce.md) includes the
  [code map](docs/reproduce.md#code-map) and earlier experiments.

## Repository layout

| Directory | Contents |
|---|---|
| [keyframe_lab](keyframe_lab/) | Segmentation, flow, scheduling, refinement and evaluation |
| [scripts](scripts/) | Model export, benchmarks, training, analysis and rendering |
| [docs](docs/) | Experiment notes, raw results and videos |
| [models](models/) | Refiner checkpoints and ONNX exports |
| [tests](tests/) | CPU regression suite |

## Documentation

The earlier stages explain how the design evolved. Their measurements use the
code and hardware of those experiments. [New footage](docs/unseen/README.md) covers the
current default.

| Experiment | Question |
|---|---|
| [Stage 1](docs/stage1/README.md) | Does the pipeline work on one video? |
| [Stage 2](docs/stage2/README.md) | Does flow beat holding the last mask? |
| [Stage 3](docs/stage3/README.md) | What happens when a detection arrives late? |
| [Stage 4](docs/stage4/README.md) | Can a learned refiner or trigger improve propagation? |
| [Stage 5](docs/lean/README.md) | How cheap can a CPU pipeline get? |
| [Stage 6](docs/npu/README.md) | How do recorded and paced workloads differ on the NPU? |
| [Stage 6 energy](docs/energy/README.md) | How did those configurations compare on battery? |
| [Stage 7](docs/eff/README.md) | How do edge snapping, refinement and simulated camera motion affect accuracy? |
| [Stage 8](docs/sched/README.md) · [NPU test](docs/sched/live/README.md) | Does learning when to call the detector improve accuracy or reduce processing time? |
| [Compute](docs/compute/README.md) | Can Keyframe beat the smaller model on accuracy, time, CPU and power? |
| [Drones](docs/drone/README.md) | Can it steer a drone that follows one person, on a slow computer? |
| [New footage: Keyframe 2](docs/unseen/README.md) | Do the results hold on videos it has never seen, and what fixes the gaps? |
| [30 fps deadlines](docs/sched/deadline/README.md) | What fixes late masks, and where does motion rescue help? |
| [Motion forecasting](docs/sched/forecast/README.md) | Can a model predict a speed increase before it happens? |
| [Earlier default](docs/validation/README.md) | What survives a controlled rerun with the fixes? |
| [Laptop setup](docs/laptop.md) | How are the Windows execution providers configured? |

## References

- X. Zhu, Y. Xiong, J. Dai, L. Yuan, Y. Wei. Deep Feature Flow for Video Recognition. CVPR 2017.
- Y. Li, J. Shi, D. Lin. Low-Latency Video Semantic Segmentation. CVPR 2018.
- Y.-S. Xu, T.-J. Fu, H.-K. Yang, C.-Y. Lee. Dynamic Video Segmentation Network. CVPR 2018.
- S. Jain, X. Wang, J. E. Gonzalez. Accel: A Corrective Fusion Network for Efficient Semantic Segmentation on Video. CVPR 2019.
- T. Kroeger, R. Timofte, D. Dai, L. Van Gool. Fast Optical Flow using Dense Inverse Search. ECCV 2016.
- N. Sundaram, T. Brox, K. Keutzer. Dense Point Trajectories by GPU-Accelerated Large Displacement Optical Flow. ECCV 2010.
- J. Pont-Tuset, F. Perazzi, S. Caelles, P. Arbeláez, A. Sorkine-Hornung, L. Van Gool. The 2017 DAVIS Challenge on Video Object Segmentation. arXiv:1704.00675, 2017.
- N. Xu, L. Yang, Y. Fan, D. Yue, Y. Liang, J. Yang, T. Huang. YouTube-VOS: A Large-Scale Video Object Segmentation Benchmark. arXiv:1809.03327, 2018.
- P. Voigtlaender, M. Krause, A. Osep, J. Luiten, B. B. G. Sekar, A. Geiger, B. Leibe. MOTS: Multi-Object Tracking and Segmentation. CVPR 2019.
- M. Mueller, N. Smith, B. Ghanem. A Benchmark and Simulator for UAV Tracking. ECCV 2016.
- M. Barekatain, M. Martí, H.-F. Shih, S. Murray, K. Nakayama, Y. Matsuo, H. Prendinger. Okutama-Action: An Aerial View Video Dataset for Concurrent Human Action Detection. CVPR Workshops 2017.
- G. Jocher, J. Qiu. Ultralytics YOLO11. 2024. [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)

## License

AGPL-3.0, see [`LICENSE`](LICENSE). The project depends on Ultralytics YOLO11, which is
AGPL-3.0, and uses its pretrained weights. Its other dependencies (ONNX Runtime, ONNX, OpenCV,
NumPy, PyTorch, pandas, Matplotlib, Pillow, scikit-learn, psutil) use permissive licenses that are compatible
with AGPL-3.0. The AMD NPU driver and VitisAI execution provider are installed through Windows
and are not distributed here. DAVIS frames appear in the rendered videos and figures under
`docs/`. Please cite the DAVIS 2017 paper (above) if you use the data.

`docs/video/drone-sim` and `docs/video/drone-loop` (MP4 and GIF) show frames and people from
Okutama-Action. They are licensed [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)
like that dataset, not AGPL-3.0.

The edge network in `models/` was trained on DAVIS and on YouTube-VOS, whose videos are
[released for non-commercial research only](https://youtube-vos.org/dataset/term/). Check
those terms before using these weights for anything else. No YouTube-VOS or MOTS20 frames
or masks are included here.
