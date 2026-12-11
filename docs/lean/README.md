# Stage 5: making it leaner

Goal: same pipeline (big model on keyframes, flow warp in between), less compute and memory,
accuracy close to the big model. The small model is not used anywhere in it; it stays on the
chart only as a reference point. Same 36 DAVIS person clips, scored against DAVIS hand labels.

![Lean Pareto](pareto.png)

| Config | IoU vs DAVIS | p10 IoU | Cost model ms/frame | Measured ms/frame | p95 frame ms | Peak RSS |
|---|---|---|---|---|---|---|
| Big x FP32, every frame | 0.802 | 0.671 | 516 | 487 | 523 | 1475 MB |
| Before: x FP32 + DIS medium full frame, N=4 | 0.770 | 0.626 | 143 | 160 | 522 | 1491 MB |
| x FP32 + DIS ultrafast in ROI, N=4 | 0.766 | 0.624 | 132 | 133 | 534 | 1472 MB |
| x INT8 + DIS ultrafast in ROI, N=4 | 0.762 | 0.628 | 56 | 59 | 217 | 434 MB |
| l INT8 + DIS ultrafast in ROI, N=4 | 0.751 | 0.611 | 45 | 43 | 155 | 343 MB |
| **m INT8 + DIS ultrafast in ROI, N=3** | **0.763** | **0.625** | **50** | **51** | **149** | **335 MB** |
| m FP32 @384 + DIS ultrafast in ROI, N=4 | 0.724 | 0.575 | 26 | 24 | 82 | 1096 MB |
| Small n every frame (reference only, not in the pipeline) | 0.754 | 0.599 | 45 | 34 | 41 | 921 MB |

Cost model = keyframe fraction x the keyframe model's median ms + the rest x the cheap path's
median ms, both timed on an idle machine in this session (`docs/lean/bench_heavy.json`, cheap
path timed inside the loop on 6 clips). Measured = `bench_pipeline.py e2e` on `dance-twirl`
with the real models, one subprocess per config, 15 s each (`docs/lean/e2e.json`). INT8 runs
through ONNX Runtime without PyTorch, which is most of the memory saving. Full table with
every config: [`docs/lean/summary.csv`](summary.csv).

**Best "accurate enough" config: YOLO11m-seg INT8 (384x640, ONNX Runtime) as the keyframe
model, every 3rd frame, DIS ultrafast flow at full resolution inside the mask's box.**
0.763 IoU (big model alone: 0.802), 50 ms/frame (10x less than the big model, 2.9x less than
the old N=4 setup), 335 MB peak (4.4x less). If a 30 fps budget (33 ms) is the hard limit,
take m FP32 at imgsz 384, N=4: 0.724 IoU at 26 ms.

What each lever did:

- **Flow in the mask's box only (ROI) is free accuracy.** At N=8 it cuts flow + warp from
  3.5 to 1.6 ms (ultrafast) or 16.5 to 6.7 ms (medium), and IoU goes *up* slightly (0.709 to
  0.714 ultrafast), because flow errors far from the person can no longer drag mask pixels
  around. With ROI, DIS ultrafast at full res (1.6 ms) matches DIS medium full frame (16.5 ms,
  0.714 at N=8). Downscaling the flow to 1/2 or 1/4 saves little more and costs 0.02 to 0.03 IoU.
- **The keyframe model is now the whole bill.** After the flow change, the cheap frames cost
  1.6 ms and the keyframes 145 to 516 ms. INT8 (the NPU thread's exporter, decode tail kept in
  float) is close to free accuracy: x 0.796 vs 0.802, m 0.785 vs 0.786, l 0.789 vs 0.789 on
  every frame. Smaller keyframe models lose less than they save, so m INT8 at small N beats x
  at larger N for the same compute between about 35 and 75 ms/frame (chart, left). Above
  that, x INT8 at N=2 is the best point (0.786 at 109 ms).
  Input 384 instead of 640 halves m's cost but loses 0.03 IoU; it only wins under ~35 ms.
- **The cheap refiner is marginal.** 16k parameters (vs 118k), ROI crop at 96x96, corrects
  only the edge band, no backward flow. 2.8 ms per frame with ONNX Runtime. It moves edge
  pixel accuracy from 0.72 to 0.86 on held-out training clips, but on DAVIS val clips it adds
  0.001 IoU at N=4, 0.009 at N=8 and 0.015 at N=12, worth +0.005 to +0.01 at equal compute,
  and only at N >= 8. It is off in the best config. Weights: `models/refiner_lite.{pt,onnx}`.
- **Drift-triggered early keyframes don't pay.** Calling the big model early when the
  photometric residual in the mask's edge band is high (no extra flow call) is worse than
  fixed every-N at the same number of big-model calls (e.g. 0.774 IoU at 44% keyframes vs
  0.774 at 33% for N=3). Same result as Stage 4's learned trigger. Dropped.

Not covered: the keyframe spike. Average cost is 50 ms but a keyframe frame takes ~150 ms
(p95 above), so a live view still needs the async catch-up path (Stage 3) or the
keyframe model on the iGPU/NPU in parallel ([Stage 6](../npu/README.md)).

Reproduce:

```bash
python scripts/cache_davis.py data/DAVIS --weights weights/yolo11{x,l,m,n}-seg.pt   # + --imgsz 384 for m
python scripts/export_onnx.py --models x l m --imgsz 384 640 --quantize --calib data/DAVIS/JPEGImages/480p/dance-twirl
python scripts/cache_ort.py data/DAVIS weights/yolo11{x,l,m}-seg_384x640_int8.onnx --seqs <kept clips>
python scripts/run_lean.py data/DAVIS --grid flow --tiny             # accuracy, all clips, parallel
python scripts/run_lean.py data/DAVIS --grid heavy --ns 1 2 3 4 5 6 8 12 16
python scripts/run_lean.py data/DAVIS --grid reset
python scripts/train_refiner_lite.py data && python scripts/train_refiner_lite.py train
python scripts/run_lean.py data/DAVIS --grid refine --split val --ns 4 8 12 16
python scripts/bench_heavy.py data/DAVIS/JPEGImages/480p/dance-twirl  # idle machine
S="parkour tennis stroller hike breakdance-flare motocross-jump"
python scripts/run_lean.py data/DAVIS --grid flow --ns 8 --timing --seqs $S     # idle machine
python scripts/run_lean.py data/DAVIS --grid refine --ns 8 --timing --seqs $S
python scripts/bench_pipeline.py e2e data/DAVIS/JPEGImages/480p/dance-twirl --specs docs/lean/e2e_specs.json --out docs/lean/e2e.json
python scripts/lean_report.py                                          # docs/lean/summary.csv + pareto.png
```

Timings in this section come from one session on the 4-core cloud CPU, so they differ a
little from the Stage 2 to 4 numbers (big model 516 vs 476 ms, DIS medium measured inside the
pipeline at 16.5 ms vs 37 ms in the old micro benchmark). Compare rows within a table, not
across sections.

[Back to the README](../../README.md)
