# Stage 1: pipeline and smoke test

The first version ran on one video, OpenCV's `vtest.avi` (pedestrians, 768x576, 10 fps, 300
frames), on a 4-core cloud CPU. The big model (YOLO11x-seg) on every frame served as the
reference, so accuracy here is agreement with the big model, not with hand labels.

- Big model: 674 ms/frame. Small model (YOLO11n-seg): 51 ms/frame.
- Small model every frame: 0.867 IoU vs the big model.
- Reusing the last big-model mask: 0.83 IoU with a keyframe every 2nd frame, 0.41 every 8th.

![Pareto](pareto.png)

What carried over: run each model once per clip and cache masks with per-frame latency, then
replay strategies from the caches through a call-counting oracle ([method](../method.md)).
What didn't: 10 fps footage moves too much between frames for flow, and agreement with the
big model isn't accuracy. Stage 2 switched to DAVIS 2017 at 24 fps with hand labels.

Files: [`summary.csv`](summary.csv) (every strategy and N), [`spot_check.jpg`](spot_check.jpg)
(masks side by side). Commands: `scripts/cache_masks.py`, `run_baselines.py`,
`plot_pareto.py`, `spot_check.py`.

[Back to the README](../../README.md)
