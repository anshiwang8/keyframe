# How evaluation works

> The [current default](unseen/README.md), Keyframe 2, is also tested on YouTube-VOS and MOTS20.
> Its page describes that protocol. This page covers DAVIS and the earlier experiments.

The [validation of the earlier pipeline](validation/README.md) runs the detector and refiner
on demand, logs the actual detector calls and reports the eight DAVIS validation
clips separately from the 28 clips used for refiner development. The dataset
selection below is shared across stages. That comparison uses 288×512
YOLO11m and 384×640 YOLO11n inputs, timed replay and a battery trace.

## Earlier CPU experiments

1. Run the big model and the small model once on every frame of every clip, and cache the
   masks with per-frame latency.
2. Replay each strategy from the caches through an `Oracle` that counts every big-model,
   small-model, flow, warp and refiner call. Compute = calls x the median per-call latency
   from `bench_pipeline.py micro`, measured on an otherwise idle machine. A strategy can't
   under-report, because it never touches a model directly.
3. Score every frame against two references:
   - **DAVIS hand labels** (real accuracy). DAVIS labels objects without class names, so an
     object counts as a person if the big model covers more than half of its pixels over the
     clip. That keeps a rider and drops the horse.
   - **The big model on that frame** (pseudo-GT). Shows how far the cheap path drifts from
     what the big model would have said.
4. The end-to-end benchmark then reruns key strategies with the real models, no caches,
   to check that the cost model holds. It does: chained N=8 is predicted at 95.7 ms/frame and
   measured at 98.7.

**Clip selection.** I took all 53 DAVIS 2017 trainval clips with people and dropped 17
where more than 25% of the big model's person pixels fall on people DAVIS didn't label, which
are mostly crowds (breakdance, dance-twirl, india, judo, skate-park). Leaving those in would
penalize every strategy for finding real people. 36 clips and 2,410 frames remain. The
decision for each clip is in [`docs/stage2/sequences.csv`](stage2/sequences.csv), and the
contact sheet [`docs/stage2/davis_spot_check.jpg`](stage2/davis_spot_check.jpg) shows DAVIS
person labels in green and the big model's outline in red.

## Assumptions for the earlier CPU experiments

- **Instances are unioned** into one person/background mask.
- **Both-empty frames score 1.0** for the pseudo-GT metric. DAVIS metrics skip frames with no
  labeled person.
- **Same settings for both models** (imgsz 640, conf 0.25, target class only, retina masks).
- **Costs add** in the sequential pipelines. The async demo overlaps the big model with the
  cheap path, which is why its cheap path is so fast.
- **Flows are DIS on grayscale.** "medium" is full resolution; "fast @0.5x" runs at half
  resolution and upsamples the flow field.
- **Latency sweep assumes N = d** (one big-model worker that is always busy).
- **Stage 1's smoke test** on vtest.avi (10 fps) is in [`docs/stage1`](stage1/README.md), now
  superseded by DAVIS.

[Back to the README](../README.md)
