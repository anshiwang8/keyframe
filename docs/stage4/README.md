# Stage 4: refiner, learned trigger, failure analysis

Trained on 28 DAVIS train-split clips, scored on the 8 kept val-split clips (no clip in
both). The val set is small, so treat differences under about 0.02 as noise.

**Refiner.** A 118k-parameter U-Net sees the current frame, the warped mask, and the
accumulated confidence at 256x144. It outputs a correction to the warped mask's logit,
which is upsampled and added at full resolution, so sharp warped edges survive where it has
nothing to fix. It was trained against the big model's masks, 6 epochs, about 40 min on CPU.
It takes 14.7 ms per call, and its confidence input needs a reverse flow (+37 ms).

| val, every-N | ms/frame | IoU vs DAVIS | p10 | IoU vs big |
|---|---|---|---|---|
| small model every frame | 34.5 | 0.739 | 0.447 | 0.795 |
| warp chained N=4 | 149.6 | 0.787 | 0.619 | 0.875 |
| + refiner N=4 | 189.1 | 0.793 | 0.625 | 0.880 |
| warp chained N=8 | 95.3 | 0.723 | 0.470 | 0.786 |
| + refiner N=8 | 141.4 | 0.748 | 0.548 | 0.808 |
| warp chained N=16 | 69.6 | 0.623 | 0.304 | 0.665 |
| + refiner N=16 | 118.7 | 0.679 | 0.420 | 0.714 |

It helps more the further you get from the keyframe (+0.006 at N=4, +0.056 at N=16) and lifts
the bad frames most. The +46 ms comes mostly from the reverse flow. Feeding it no confidence
would save 37 ms of that, but that variant wasn't trained or scored here.

**Learned keyframe trigger.** A small linear model predicts the current warped mask's IoU
from cheap features: frames since keyframe, uncertainty inside the mask and on its edge,
mask-area change, flow magnitude, and whether the mask touches the border. Held-out
correlation with the true IoU is 0.57 (MAE 0.11). The big model runs when the prediction
drops below τ. The headline compares against every-N at the same number of big-model calls:

| τ | big calls / 100 frames | trigger IoU | every-N IoU at same calls | Δ IoU | Δ p10 |
|---|---|---|---|---|---|
| 0.60 | 12.8 | 0.696 | 0.720 | −0.025 | −0.030 |
| 0.70 | 18.7 | 0.757 | 0.754 | +0.004 | +0.029 |
| 0.75 | 26.1 | 0.762 | 0.788 | −0.026 | −0.044 |
| 0.80 | 36.8 | 0.799 | 0.797 | +0.002 | +0.016 |

![Stage 4](trigger_refiner.png)

**No gain.** At equal big-model calls, the trigger is within ±0.03 of plain every-N and
costs more, because it needs the reverse flow every frame for its features. The predictor
isn't sharp enough (r = 0.57) to place keyframes better than a metronome on these clips.
Combined with the refiner it reaches +0.015 at τ = 0.7, which is still inside the noise.
Next steps, if this is pursued: train the trigger on the decision itself (did a keyframe here
raise the next k frames' IoU?) instead of on IoU regression, and use more val data.

**Failure breakdown.** Non-key frames at N=8, bucketed by what DAVIS labels show happening
since the keyframe:

![Failures](failures.png)

![Soccer ball](../video/soccerball.gif)

`soccerball` at half speed ([mp4](../video/soccerball.mp4)), rendered with the Stage 6 laptop
setup: the small model loses the ball for long stretches (0.558). YOLO11m on the NPU finds it
on almost every frame (0.845), and the same model every 3rd frame with flow in between carries
its mask through most of them (0.767). With Stage 5's CPU keyframe config the clip scored 0.694.

| bucket | frames | hold-last | warp chained | warp straight | small model |
|---|---|---|---|---|---|
| normal | 1537 | 0.513 | 0.708 | 0.671 | 0.750 |
| fast motion (≥ 13.7 px/frame) | 479 | 0.434 | 0.697 | 0.626 | 0.770 |
| new person entering | 50 | 0.344 | 0.645 | 0.433 | 0.748 |
| occlusion / leaving (area < 0.67x) | 28 | 0.249 | 0.417 | 0.335 | 0.604 |
| soccer ball (separate clip, `--target ball`) | 48 | 0.323 | **0.643** | 0.539 | 0.558 |

Chained warping holds up under fast motion (0.697 vs 0.708 normal), better than expected.
Occlusion is the real weak spot. A warped mask can't know that the person is now behind
something, and straight warping can't add a person who walked in after the keyframe.
On the ball, the big model gets 0.828 IoU and the small model misses the ball completely in
19 of 48 frames. That gap is what keyframing needs, and it's the one place here where
warping beats the small model.

[Back to the README](../../README.md)
