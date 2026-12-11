# Stage 2: flow warping on DAVIS

![Pareto](pareto.png)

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

Full N=1..16 sweep: [`docs/stage2/summary.csv`](summary.csv).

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
[`docs/stage2/confidence.jpg`](confidence.jpg).

[Back to the README](../../README.md)
