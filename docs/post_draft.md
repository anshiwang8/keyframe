# Post draft (for review, not published)

## Hook options (pick one)

A. "I tried DLSS-style frame generation for computer vision on a laptop CPU. The small model won, and that turned out to be the interesting part."

B. "Running a big segmentation model every 8th frame and sliding its mask with optical flow is 2x more accurate than reusing the last mask. It still loses to a model 14x smaller. Here's why."

C. "The big model was 12 frames late. Warping its answer forward to the present raised IoU from 0.28 to 0.42. Here's what that does and doesn't buy you."

## Body

DLSS renders an expensive frame every so often and fills in the rest from motion. I wanted
to know whether the same trick works for segmentation: run an accurate model (YOLO11x-seg,
476 ms per frame on CPU) only on keyframes, and move its mask with optical flow in between.

I measured it on 36 DAVIS 2017 clips with people, against hand-drawn masks, with every model
call and every flow call billed at its measured CPU cost.

What I found:

- Flow warping beats reusing the last mask by a lot. With a keyframe every 8 frames, IoU is
  0.71 vs 0.53, and the worst 10% of frames go from 0.18 to 0.52.
- Warping frame-to-frame beats one big warp from the keyframe at every spacing.
- It still doesn't beat just running the small model (YOLO11n-seg) every frame: 0.75 IoU at
  35 ms. On a CPU the big model is only 14x slower than the small one, and good optical flow
  costs as much as the small model.
- When the big model's answer arrives 12 frames late, as it would live, showing it as-is
  gives 0.28 IoU. Warping it forward through buffered flows (the low-latency scheme from Li
  et al., CVPR 2018) gives 0.42.
- A tiny learned refiner helps a little (+0.025 IoU). A learned "when should I re-run the big
  model" trigger did no better than a fixed schedule.
- The one place keyframing clearly won was a soccer ball. The small model lost the ball in 19
  of 48 frames, and the warped big-model mask didn't.

So keyframe + flow isn't a free lunch for common classes on CPU. It earns its keep when the
small model is unreliable, which describes small, fast or unusual objects. Next I'm running
the same benchmark on a Ryzen AI laptop's iGPU, where the cost ratios change, and measuring
energy per second of video.

Code, every number, and the scripts to reproduce them: github.com/anshiwang8/keyframe

[demo clip: three panels, big model alone / small model / big model + flow, needs a recording]
