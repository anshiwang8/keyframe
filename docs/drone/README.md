# Following one person in drone footage

Can Keyframe stay on one person from a moving drone, starting from nothing but
their position in the first frame? This is an offline test on recorded footage.
No drone was flown and nothing here is a flight controller.

| 31 held-out clips, 30,691 frames | On target | Lost | YOLO calls per frame | CPU ms/frame | Step ms |
|---|---:|---:|---:|---:|---:|
| YOLO11n, whole frame, every frame | 80.1% | 12.9% | 1.00 | 15.8 | 21.5 |
| YOLO11n, zoomed, every frame | 92.9% | 2.6% | 1.00 | 15.6 | 21.5 |
| YOLO11m, whole frame, every frame | 89.3% | 7.7% | 1.00 | 19.5 | 28.1 |
| YOLO11m, zoomed, every frame | **96.7%** | **1.3%** | 1.00 | 19.0 | 27.9 |
| YOLO11m, whole frame, every third frame | 87.9% | 8.9% | 0.48 | | |
| **Keyframe with YOLO11m, zoomed, every third frame** | 95.2% | 2.5% | 0.46 | 11.6 | 15.6 |
| Keyframe with YOLO11m, zoomed, every sixth frame | 93.6% | 3.6% | 0.34 | | |
| Keyframe with YOLO11n, zoomed, every third frame | 91.4% | 5.3% | 0.48 | **10.1** | **12.9** |

"On target" is the share of frames whose predicted center lies inside the
labelled box, averaged over clips. Every row uses the same matching and search
rules, and no row is ever re-initialized. The detectors are the
[lean exports](../compute/README.md) at their usual input sizes. "Every third
frame" is the schedule while the target is locked; contact, a miss or a search
triggers extra calls.

**Zooming brings the accuracy, Keyframe brings the savings.** Zooming raised
YOLO11n by 13 points and YOLO11m by 7, with no skipped frames at all. Running
the detector on every third frame then gave back 1.5 points (95% range −3.8 to
+0.4) and cut CPU time by 39% and processing time by 44%.

| Keyframe with YOLO11m, zoomed, against | On target | 95% range | Better / worse | CPU |
|---|---:|---:|---:|---:|
| YOLO11n, whole frame, every frame | +15.1 points | +7.3 to +24.7 | 22 / 0 | −26% |
| YOLO11n, zoomed, every frame | +2.3 points | +0.1 to +5.9 | 5 / 2 | −26% |
| YOLO11m, whole frame, every frame | +5.9 points | +1.2 to +13.8 | 9 / 2 | −41% |
| YOLO11m, zoomed, every frame | −1.5 points | −3.8 to +0.4 | 3 / 4 | −39% |

Ranges resample whole flights. "Better" and "worse" count clips that differ by
more than one point.

## Why zooming helps

The detector input is fixed at 288×512. Shrinking a whole 1280×720 frame to that
size leaves a distant person a few pixels tall. While the target is locked,
[`follow.py`](../../keyframe_lab/follow.py) shows the detector a crop around the
predicted position instead: same model, same input size, same cost.

On 820 sampled frames of the tuning clips, we centered the crop on the label
from three frames earlier, like a slightly outdated prediction. The share of
people found (IoU at least .5, confidence at least .10) was:

| Person's height in the frame | Whole frame | Crop |
|---|---:|---:|
| Under 50 px | 66% | 85% |
| 50–80 px | 92% | 95% |
| 80–120 px | 94% | 95% |
| Over 120 px | 94% | 96% |

The gain is in distant people. In the closed loop, zooming alone did **not**
help at first (88.6% against 89.0% on the tuning clips); identity and search
mistakes hid it. These rules fixed them:

- **Do not learn during contact.** When two people touch, YOLO often reports one
  box around both. The first version then learned the blend and followed the
  wrong person. While someone else touches the target, its colors are no longer
  updated, its expected size changes slowly (10% per detection), a suddenly larger
  box is ignored, and the detector runs on every frame until they separate.
- **Notice a failing mask.** If the carried mask stops showing the target's
  colors, the detector runs at once instead of at the next scheduled frame.
- **Search where a person can be.** A lost person can only have walked so far.
  A moderate color match is enough within that distance (capped at six body
  heights); elsewhere it must be nearly certain.
- **Remove camera motion** from the optical flow and from the target's velocity,
  using background points. A gyro homography can replace them, but has only been
  tested on synthetic scenes.

## Protocol

[UAV123](https://ivul.kaust.edu.sa/benchmark-and-simulator-uav-tracking-dataset)
(Mueller et al., ECCV 2016) has real 720p drone clips with a box around one
target in every frame. We use its 55 real clips of people and leave out the
three simulator clips. Flights were split at random into 24 tuning clips and 31
held-out clips, so parts of one flight never fall on both sides. All rules and
thresholds were set on the tuning clips with YOLO11m on every third frame. Those
two rows, zoomed and not, were then run once on the held-out clips. The other
rows are reference settings run afterwards; the zoomed every-frame rows came last,
after a review asked for them. The rules were not changed after seeing held-out
results.

| Zoomed − whole frame, YOLO11m, every third frame | On target | 95% range | Better / worse |
|---|---:|---:|---:|
| Tuning clips | +8.2 points | +2.2 to +14.6 | 10 / 2 |
| Held-out clips | +7.4 points | +1.5 to +16.4 | 10 / 1 |

[Per-clip results](per_clip.csv)

## Limitations

- **Two held-out clips fail.** In `group1_4` the follower spends a third of the
  time on the wrong person. In `person21` it loses the target for most of the
  clip.
- **Clothing colors are the only identity cue.** People dressed alike can still
  be confused.
- **720p limits the detail.** Beyond 2.5× the crop is enlarged and adds no
  detail. Higher-resolution cameras leave more room, but that is untested.
- **Timing** covers the first 240 frames of each held-out clip on the laptop, on
  AC power with the display off, for the six rows with times. Video decoding is
  excluded. It says nothing about a drone's computer.
- UAV123 labels boxes, not masks, so mask quality from the air is unmeasured.
  Its frames are not redistributed here.

## Reproduce

Put the UAV123 people sequences and annotations in the layout described in
[`uav123.py`](../../keyframe_lab/uav123.py), then:

```powershell
$env:PYTHONPATH='.'
$py = '.venv-npu\Scripts\python.exe'
$m = 'weights/yolo11m-seg_288x512_int8_npu_lean.onnx'
$n = 'weights/yolo11n-seg_384x640_int8_npu_lean.onnx'
& $py scripts/follow_uav123.py run zoom3 full3 full1 zoom6 zoom1 --part test --weights $m
& $py scripts/follow_uav123.py run full1 zoom3 zoom1 --tag '@n' --part test --weights $n
& $py scripts/follow_uav123.py report --part test
& $py scripts/follow_uav123.py time "zoom3@$m" "zoom1@$m" "full1@$m" "zoom3@$n" "zoom1@$n" "full1@$n" --part test
```

[Back to the README](../../README.md)
