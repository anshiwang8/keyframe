# Keyframe Lab

Run a slow, accurate person-segmentation model only on keyframes, slide its mask along with
optical flow in between, and measure exactly when that beats the alternatives.

Status: **week 1** (baselines, pseudo ground truth, IoU + timing harness). CPU only.

## Layout

```
keyframe_lab/
  video.py        frame sources (file / webcam), resize, frame cap
  models.py       YoloPersonSegmenter: any YOLO-seg weights -> one HxW person mask + latency
  masks.py        IoU, bit-packed mask storage
  cache.py        run a model over a clip once, cache masks + per-frame ms (.npz)
  strategies.py   Oracle (counts every model call) + strategies: heavy, tiny, hold-last(N)
  evaluate.py     per-frame IoU vs pseudo-GT, cost model, summary row
scripts/
  cache_masks.py  build heavy (pseudo-GT) and tiny caches for a clip
  run_baselines.py  evaluate all strategies, write summary.csv + per_frame.csv.gz
  plot_pareto.py  IoU vs compute chart
  spot_check.py   contact sheet to eyeball pseudo-GT quality
tests/            unit tests on synthetic moving masks (no models needed)
docs/week1/       smoke-test chart, spot-check sheet, summary.csv
data/  weights/  runs/   gitignored
```

Planned additions: `flow.py` (DIS, forward-backward confidence) and warp strategies in week 2,
`live.py` (webcam, async catch-up, split screen) in week 3, `refiner.py` / `trigger.py` in week 4.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"            # torch from PyPI works on CPU
curl -L -o data/vtest.avi https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi
python scripts/cache_masks.py data/vtest.avi --weights yolo11x-seg.pt --max-frames 300 --threads 4
python scripts/cache_masks.py data/vtest.avi --weights yolo11n-seg.pt --max-frames 300 --threads 4
python scripts/run_baselines.py runs/vtest
python scripts/plot_pareto.py runs/vtest
python scripts/spot_check.py data/vtest.avi runs/vtest --every 50
pytest -q
```

Ultralytics downloads the weights on first use.

## How evaluation works

1. Run the heavy model on every frame once and cache it. That cache is the pseudo ground truth.
2. Run the tiny model on every frame once and cache it.
3. Every strategy is replayed from the caches through an `Oracle` that counts heavy, tiny and
   (from week 2) flow calls. Cost = calls x median measured latency. A strategy cannot
   under-report cost because it never touches a model directly.

This makes a full N=1..16 sweep take seconds instead of re-running YOLO11x 16 times.

Compute unit: **model-ms per second of video**, wall clock at a fixed thread count. Under 1000
means the strategy keeps up in real time on this machine.

## Week 1 results (smoke test, not the real dataset)

Clip: OpenCV `vtest.avi`, first 300 frames, 768x576, **10 fps**, many small pedestrians.
Machine: 4-thread cloud CPU, torch 2.x, imgsz 640.

| Strategy | mean IoU | p10 IoU | heavy calls | compute (ms / s video) |
|---|---|---|---|---|
| heavy every frame (YOLO11x-seg, 674 ms/frame) | 1.000 | 1.000 | 300 | 6735 |
| tiny every frame (YOLO11n-seg, 51 ms/frame) | 0.867 | 0.807 | 0 | 508 |
| hold-last N=2 | 0.827 | 0.565 | 150 | 3368 |
| hold-last N=4 | 0.610 | 0.266 | 75 | 1684 |
| hold-last N=8 | 0.406 | 0.095 | 38 | 853 |
| hold-last N=16 | 0.260 | 0.054 | 19 | 427 |

![Pareto](docs/week1/pareto.png)

What this says so far:

- **Tiny is a strong baseline here.** 0.87 IoU at 13x less compute than heavy. Week 2's warp
  strategies have to beat 0.87 at under ~500 ms/s to matter on this kind of footage.
- **Hold-last collapses fast** on small, moving people at 10 fps. A pedestrian a few dozen
  pixels wide that moves 5 px/frame loses most of its overlap within a few frames. This is
  close to the worst case for hold-last and good for showing why warping is needed.
- Real-time on this CPU needs hold-last N >= 7 at 10 fps, or N >= 21 at 30 fps (heavy is
  ~1.5 fps). The heavy model can't be anywhere near real time on CPU, which is the premise.
- Pseudo-GT looks clean on the contact sheet ([`docs/week1/spot_check.jpg`](docs/week1/spot_check.jpg)): every visible
  pedestrian is segmented; tiny mostly agrees but misses partly-occluded and distant people.

## Assumptions (week 1)

- **Pseudo-GT = YOLO11x-seg** on every frame, so heavy scores 1.0 by definition. All IoU
  numbers mean "agreement with the heavy model", not "accuracy". DAVIS 2017 is the stretch
  check for real accuracy.
- **Instances are unioned** into one person/background mask. Simpler metric; per-instance
  tracking is out of scope.
- **Both-empty frames score 1.0.** `mean_iou_nonempty` excludes them; the clip had none.
- **Same settings for both models** (imgsz 640, conf 0.25, person class only, retina masks),
  so only model size differs.
- **Offline idealization:** a heavy result is usable on the frame it was requested. Live, it
  arrives ~d frames later. Week 3's async catch-up deals with that, and will also add a
  "hold-last with real latency" baseline, which is the honest naive comparison for the demo.
- **Costs add up** sequentially. Latency is the median of batch-1 calls after 2 warm-up calls.
- **Smoke-test clip is 10 fps.** The project's premise assumes 30 fps webcam footage, where
  motion per frame is ~3x smaller and every N-based strategy looks better. Re-run on own
  30 fps footage before drawing conclusions.

## Next (week 2)

- `flow.py`: OpenCV DIS (`PRESET_FAST` / `MEDIUM`), timed like the models; forward-backward
  consistency map.
- Strategies: warp chained frame to frame, warp straight from keyframe. Add flow cost.
- First real Pareto chart on 30 fps own footage (2-3 clips: slow walk, fast motion, occlusion).

## Prior art

Deep Feature Flow (Zhu et al., CVPR 2017); Low-Latency Video Semantic Segmentation (Li et al.,
CVPR 2018); DVSNet (Xu et al., 2018); Accel (Jain et al., CVPR 2019).
