# Following one person in drone footage

Can Keyframe stay on one person from a moving drone, starting from nothing but
their position in the first frame? This is an offline test on recorded footage.
No drone was flown and nothing here is a flight controller.

| 31 held-out clips, 30,691 frames | On target | Lost | YOLO calls per frame | CPU ms/frame | Step ms |
|---|---:|---:|---:|---:|---:|
| YOLO11n, whole frame, every frame | 80.1% | 12.9% | 1.00 | 15.6 | 21.7 |
| YOLO11m, whole frame, every frame | 89.3% | 7.7% | 1.00 | 19.5 | 28.8 |
| YOLO11m, whole frame, every third frame | 87.9% | 8.9% | 0.48 | | |
| Keyframe with YOLO11n, zoomed | 91.4% | 5.3% | 0.48 | | |
| Keyframe with YOLO11m, zoomed, every sixth frame | 93.6% | 3.6% | 0.34 | | |
| **Keyframe with YOLO11m, zoomed, every third frame** | **95.2%** | **2.5%** | 0.46 | **11.8** | **15.7** |

"On target" is the share of frames whose predicted center lies inside the
labelled box, averaged over clips. Every row uses the same matching and search
rules, and no row is ever re-initialized. The detectors are the
[lean exports](../compute/README.md) at their usual input sizes.

**Against YOLO11n on every frame**, the zoomed Keyframe was on target 15 points
more often (95% range over flights: +7 to +25), better on 22 clips and worse on
none, with 25% less CPU time and 28% less processing time.
**Against YOLO11m on every frame** it gained 6 points (+1 to +14) with 40% less
CPU time.

## Why zooming helps

The detector input is fixed at 288×512. Shrinking a whole 1280×720 frame to that
size leaves a distant person a few pixels tall. While the target is locked,
[`follow.py`](../../keyframe_lab/follow.py) shows the detector a crop around the
predicted position instead: same model, same input size, same cost.

On 820 sampled frames of the tuning clips, the share of people found
(confidence at least .10) was:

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
  wrong person. Size and colors are now frozen while someone else touches the
  target, and the detector runs on every frame until they separate.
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
thresholds were set on the tuning clips. The two main rows (every third frame,
zoomed and not) were then run once on the held-out clips, and the other rows
are reference settings run afterwards. The rules were not changed after seeing
held-out results.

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
- **720p limits the zoom to 2.5×.** Higher-resolution cameras leave more room,
  but that is untested.
- **Timing** covers the first 240 frames of each held-out clip on the laptop, on
  AC power with the display off, for the three rows shown. Video decoding is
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
& $py scripts/follow_uav123.py run zoom3 full3 full1 zoom6 --part test --weights $m
& $py scripts/follow_uav123.py run full1 zoom3 --tag '@n' --part test --weights $n
& $py scripts/follow_uav123.py report --part test
& $py scripts/follow_uav123.py time "zoom3@$m" "full1@$m" "full1@$n" --part test
```

[Back to the README](../../README.md)
