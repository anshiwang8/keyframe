# Stage 3: late results, and the live demo

Live, a big-model call on frame k comes back at frame k + d. At 476 ms, that's d = 12 frames
at 24 fps and d = 15 at 30 fps. Three ways to use a late result, scored only on frames
t ≥ d:

- **late hold-last:** show the newest result as-is.
- **catch-up chained:** keep per-frame flows in a ring buffer. When the late mask arrives, warp
  it through flows k+1..now in one go, then keep moving it with per-frame flow. This is the
  low-latency scheme from Li et al. (CVPR 2018), applied to masks. It needs no extra flow
  calls (they were computed anyway), d extra warps, and d flow fields of memory.
- **catch-up straight:** one flow(now, k) per frame.

![Latency](latency.png)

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

Still frame from the live demo: [`docs/stage3/demo_frame.jpg`](demo_frame.jpg). The
[README video](../../README.md) shows the same idea offline, without live latency.

```bash
python scripts/live.py                                   # webcam, people
python scripts/live.py --target cup                      # person, ball, cup, bottle, dog, cat, car
python scripts/live.py --davis data/DAVIS --seq parkour --record demo.mp4   # adds IoU vs DAVIS labels
```

Graphs: frames of staleness, ms per frame, flow confidence, and a grey tick each time a
big-model result lands. In DAVIS replay they also show per-frame IoU. On the 4-core VM the
three panels together run at about 8.5 fps, because they share the cores. The isolated numbers
are in [`docs/bench`](../bench/README.md). Over a 150-frame parkour replay: big model alone 0.294,
small model 0.867, big + flow 0.323. Parkour is one of the fastest clips.

[Back to the README](../../README.md)
