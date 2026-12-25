# Reproduce

Commands for stages 1 to 5 (cloud CPU). Stage 6 runs on the laptop: commands are at the end of
[`npu/README.md`](npu/README.md) and [`energy/README.md`](energy/README.md), setup in
[`laptop.md`](laptop.md).

For the current experiments see [scheduler training and caches](sched/README.md#reproduce),
[the two 30 fps studies](sched/deadline/README.md#reproduction),
[motion forecasting](sched/forecast/README.md), [new footage and Keyframe 2](unseen/README.md)
and [video rendering](video/README.md).

## Setup

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
mkdir weights && cd weights
curl -LO https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-seg.pt
curl -LO https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-seg.pt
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
python scripts/run_davis.py data/DAVIS --bench runs/bench.json --workers 4  # Stage 2
python scripts/plot_stage2.py runs/davis
python scripts/confidence.py data/DAVIS
python scripts/run_latency.py data/DAVIS                                   # Stage 3
python scripts/stage4.py data && python scripts/stage4.py train --epochs 6   # Stage 4 (~45 min CPU); trained weights: models/refiner.pt
python scripts/bench_pipeline.py micro data/DAVIS/JPEGImages/480p/dance-twirl   # again, adds refiner ms
python scripts/stage4.py eval && python scripts/plot_stage4.py
python scripts/failures.py data/DAVIS
python scripts/bench_pipeline.py e2e data/DAVIS/JPEGImages/480p/dance-twirl --seconds 15
python scripts/render_video.py --preset cpu --seq parkour tennis stroller --out runs/keyframe_cpu.mp4   # README videos: docs/video/README.md
pytest -q
```

## Code map

```
keyframe_lab/
  video.py        frame sources (file / image folder / webcam), resize, frame cap
  models.py       YoloPersonSegmenter: YOLO-seg -> one HxW mask (person, ball, cup, ...) + latency; DirectML swap
  masks.py        IoU, bit-packed mask storage
  cache.py        run a model over a clip once, cache masks + per-frame ms (.npz)
  davis.py        DAVIS 2017 loader, automatic person-object selection
  flow.py         DIS flow, mask warping, flow composition, forward-backward confidence
  strategies.py   call-counting Oracle + FlowStore; heavy, tiny, hold-last, warp chained, warp straight
  latency.py      Stage 3: late heavy results; late hold-last, catch-up chained, catch-up straight
  learned.py      Stage 4: accumulated confidence, refiner hook, learned keyframe trigger
  refiner.py      Stage 4: tiny U-Net that corrects the warped mask's logit
  lean.py         Stage 5: LeanChained (ROI flow, any DIS preset/scale, drift reset) + LeanPipeline
  refiner_lite.py Stage 5: 16k-param edge-band refiner on the ROI crop, ONNX Runtime path
  online.py       real-model pipelines: SyncPipeline (benchmark), AsyncCatchUp (live demo)
  ort_seg.py      YOLO11-seg on ONNX Runtime (cpu / DirectML iGPU / VitisAI NPU), no torch at run time
  npu_async.py    Stage 6: keyframe model on the NPU in parallel with the warps (look-ahead and live)
  winml_eps.py    Stage 6: fetch and register AMD's VitisAI provider through Windows ML
  eff.py          The earlier default pipeline: fixed cadence, retries, edge snapping
  schedule.py     Stage 8: replay tables, oracles and learned trigger inference
  thumbnail.py    Pre-warp scheduling from recent low-resolution images
  refresh.py      Synchronous refresh and causal background detection
  motion_rescue.py Foreground tracking and translation-compensated DIS
  drone.py        Follow one person with a drone: the command-line tool (docs/drone)
  follow.py       whom: zoomed detections, identity, search; LiveFollower never waits for the detector
  guide.py        how to turn and fly to keep them in the picture, and when to stop
  autopilot.py    commands over MAVLink or to an ANAFI, and the safety rules around them
  onboard.py      a slower computer in simulated time
  virtual_camera.py a camera that can be steered inside a 4K recording
  stage.py        pictures for ArduPilot's simulator
  uav123.py, okutama.py   the drone footage: people, identities, tuning / held-out split
  keyframe2.py    Keyframe 2, the default: memory, zoom, background detection (docs/unseen)
  edge_net.py     its 63k-param edge correction, applied as a threshold
  zoom.py         which part of the frame the detector should look at
  scratch.py      reused buffers for large arrays
  ytvos.py, mots.py   new test footage: YouTube-VOS people videos, MOTS20 streets
  evaluate.py     per-frame IoU vs pseudo-GT and DAVIS GT, cost model
scripts/
  cache_davis.py      cache heavy + tiny masks for every DAVIS sequence
  run_davis.py        Stage 2: all strategies x N=1..16, both references
  plot_stage2.py      Stage 2 Pareto chart
  confidence.py       Stage 2: does fb confidence find the wrong pixels?
  davis_spot_check.py contact sheet: DAVIS person GT vs heavy model, per sequence
  run_latency.py      Stage 3: latency sweep
  live.py             Stage 3: three-panel demo with graphs (webcam, video, or DAVIS replay)
  render_video.py     README videos: predictions, IoU and call timelines from caches
  sched_*.py          Scheduler tables, training, plots and live comparisons
  deadline_*.py       Pre-warp policies, latency traces and grouped metrics
  forecast_motion.py  Offline two-frame speed increase prediction
  fast_upsample.py    Graph changes behind export_onnx.py --npu-lean (docs/compute)
  energy_ac.py        Chip power and CPU time on AC power, configurations interleaved
  follow_uav123.py, follow_slow.py   Following in recorded flights: every frame, slower computers
  follow_zoom_check.py   What zooming the detector gains, without a follower
  drone_loop.py       Trackers steer a virtual camera through 4K drone footage
  drone_sim.py, sitl.sh   The whole system against ArduPilot's simulator, with failures on purpose
  drone_video.py      Videos of both
  okutama_shift.py    By how many frames the labels of Okutama-Action are off, per video
  unseen_cache.py, unseen_select.py, unseen_study.py   Accuracy on new footage (docs/unseen)
  timing_limit.py     What better timed detector calls could gain at most
  check_cuts.py       Does anybody stay on screen after a cut to an empty scene?
  edge_net_train.py   Data, training and INT8 export of the edge network
  stage4.py           Stage 4: build data, train refiner + trigger, evaluate on DAVIS val
  plot_stage4.py      Stage 4 charts + trigger-vs-every-N headline
  failures.py         Stage 4 failure breakdown + soccer ball
  run_lean.py         Stage 5: lean sweeps (flow, keyframe model, reset, refiner), --timing for idle runs
  bench_heavy.py      Stage 5: per-call ms of every keyframe-model variant (FP32, INT8, imgsz)
  cache_ort.py        Stage 5: mask caches from ONNX Runtime models (INT8)
  train_refiner_lite.py Stage 5: data + training for the cheap refiner
  lean_report.py      Stage 5: summary.csv + Pareto chart
  bench_pipeline.py   measured latency, end-to-end ms/frame, peak memory, energy (laptop)
  export_onnx.py      YOLO11-seg x/l/m -> fixed-shape ONNX (+ INT8 QDQ copy for the NPU)
  run_accel.py        heavy model on iGPU/NPU in a worker, flow + catch-up on CPU; per-frame logs
  run_npu_async.py    Stage 6: NPU pipeline over the 36 clips, recorded or camera-paced (live)
  npu_layer_diff.py   Stage 6: per-block CPU vs NPU output comparison, finds the INT8 blocks that break
  energy_table.py     Stage 6: energy table from a bench_pipeline.py e2e --davis run
  per_clip.py         Stage 6: per-clip IoU, NPU vs small model
  cache_masks.py, run_baselines.py, plot_pareto.py, spot_check.py   Stage 1 (single video)
docs/stage1..4, lean, npu, energy, bench   write-up per stage + the CSV/JSON behind every table
docs/video                                README videos (mp4 + GIF) and the numbers behind them
```

[Back to the README](../README.md)
