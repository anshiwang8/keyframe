# End-to-end timing and memory, cloud CPU (stages 2 to 4)

`bench_pipeline.py e2e`: each strategy runs with the real models in its own process, over the
dance-twirl clip looped for at least 15 s, single stream. Memory is peak resident set size of
that process. The budget for 30 fps is 33.3 ms/frame.

| strategy | ms/frame | p95 ms | speedup vs big | fits 30 fps? | peak RSS (MB) |
|---|---|---|---|---|---|
| big model every frame | 473.6 | 523.7 | 1.0x | no | 1462 |
| small model every frame | 42.9 | 53.5 | 11.0x | no | 928 |
| hold-last N=4 / 8 / 16 | 123.5 / 64.2 / 30.7 | 511 / 514 / 488 | 3.8x / 7.4x / 15.4x | no / no / **yes** | 1474 / 1454 / 1473 |
| warp chained N=4 / 8 / 16 (DIS medium) | 170.6 / 98.7 / 70.2 | 557 / 499 / 459 | 2.8x / 4.8x / 6.7x | no | 1468 / 1483 / 1497 |
| warp straight N=4 / 8 / 16 (DIS medium) | 159.9 / 102.0 / 71.9 | 532 / 528 / 466 | 3.0x / 4.6x / 6.6x | no | 1495 / 1490 / 1481 |
| warp chained + refiner N=4 / 8 / 16 | 169.8 / 115.6 / 87.0 | 509 / 515 / 466 | 2.8x / 4.1x / 5.4x | no | 1492 / 1490 / 1495 |
| warp chained N=8 (DIS fast @0.5x) | 64.6 | 469.4 | 7.3x | no | 1481 |
| async catch-up (live), cheap path only | 6.8 | 40.7 | n/a | yes, with the big model in a parallel thread | 1552 (flow buffer peak 59 MB) |

Notes:
- p95 is a keyframe frame for every keyframe strategy. A sequential pipeline stalls for about
  half a second at every keyframe, so the averages hide a visible stutter. The async version
  fixes this by running the big model in a separate thread.
- The refiner row here passes no confidence input (no reverse flow). That's the cheaper
  no-confidence variant from [Stage 4](../stage4/README.md), so it's timing only, not a scored config.
- Memory is dominated by PyTorch plus the models: 1.45 GB with the big model loaded, 0.9 GB
  with only the small one. Flow and warping add under 50 MB. The live catch-up buffer peaked
  at 59 MB (one 854x480x2 float32 field, 3.3 MB, per frame of latency).

**Per-frame overhead floor** (median per call, `docs/bench/bench.json`): DIS medium flow
37.0 ms, DIS fast @0.5x 2.8 ms, one mask warp 1.3 ms, refiner 14.7 ms, plus reverse flow when
confidence is used. So the cheapest warped frame costs about 4 ms. The best-quality one
(medium flow + confidence + refiner) costs about 90 ms.

**Real-time check on this machine:** at 30 fps, only hold-last at N=16 and the async live
pipeline's cheap path fit 33 ms. Even the small model alone (42.9 ms end to end) does not.

**Energy:** the cloud VM has no power sensors, so the table above has none. Energy per frame
was measured on the laptop, on battery, in Stage 6: see
[Energy per frame](../energy/README.md).

[Back to the README](../../README.md)
