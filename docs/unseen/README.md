# Keyframe 2, tested on new footage

Until now, accuracy was judged on eight DAVIS clips. This study adds 83 videos that no
setting was tuned on: 81 clips and two crowd videos. New footage showed that parts of the
old pipeline do not carry over, which led to Keyframe 2. YOLO11m-seg, its weights and its
288×512 input are unchanged, and so are the shipped defaults.

![Accuracy on new footage against time, CPU time and added chip power](tradeoff.png)

| Configuration | 81 new clips | 8 DAVIS clips | 2 crowd videos | YOLO calls per frame |
|---|---:|---:|---:|---:|
| YOLO11n every frame | .769 | .738 | .850 | 1.00 |
| YOLO11m every frame | .807 | .802 | .853 | 1.00 |
| Keyframe balanced | .798 | .801 | .811 | 0.34 |
| Keyframe fast | .791 | .781 | .792 | 0.25 |
| **Keyframe 2** | .819 | .815 | .848 | 0.33 |
| **Keyframe 2 fast** | .817 | .795 | .839 | 0.25 |
| **Keyframe 2 live** | .815 | .799 | .832 | 0.33 |

Mask IoU, averaged over labelled frames. *Fast* calls the detector on every fourth
frame instead of every third. *Live* runs it in the background, so that a frame never
waits for it. No setting of Keyframe 2 was tuned on these videos
([how often each was scored](#protocol)). A call that zooms in and finds nobody is repeated
on the whole frame at once: 51 times in Keyframe 2's 3,998 calls on the new clips, which
the table does not count.

| 30 fps, plugged in | Step ms | CPU ms/frame | Added chip power | p95 latency | Late |
|---|---:|---:|---:|---:|---:|
| YOLO11n every frame | 15.7 | 8.8 | 2.9 W | 20.5 ms | 0.0% |
| YOLO11m every frame | 22.3 | 12.0 | 4.1 W | 28.2 ms | 0.6% |
| Keyframe balanced | 12.7 | 8.4 | 2.5 W | 27.5 ms | 0.5% |
| Keyframe fast | 10.8 | 7.3 | 2.3 W | 26.4 ms | 0.5% |
| **Keyframe 2** | 11.8 | 7.3 | 2.3 W | 28.5 ms | 1.4% |
| **Keyframe 2 fast** | 10.2 | 6.5 | 2.0 W | 27.6 ms | 1.1% |
| **Keyframe 2 live** | 13.1 | 8.4 | 2.6 W | 13.1 ms | 0.1% |

All seven took turns on each of the 36 DAVIS clips, six times over two sessions, with the
same optimizations. A step is all the work for one frame, in the background too. Late
masks arrive more than 33⅓ ms after their frame, when the next one is already there.
[How this is measured](../compute/README.md#power-and-cpu-time)

- **Against YOLO11n,** Keyframe 2 is more accurate on the new clips and on DAVIS, and level
  with it in crowds. It takes 25% less time, 17% less CPU time and 20% less added power.
- **Against YOLO11m,** it is more accurate on the new clips and slightly behind in crowds.
  It takes 47% less time, 39% less CPU time and 44% less added power.
- **Against the balanced setting,** it is more accurate everywhere, with 13% less CPU time.
- **Fast** saves 35%, 26% and 30% against YOLO11n. It loses .020 on the DAVIS clips, where
  people move fast, and .009 in crowds.
- **Live** has the shortest delays: 95% of its masks arrive within 13 ms, against 21 ms for
  YOLO11n. It costs up to .016 of accuracy, and its savings in CPU time and power against
  YOLO11n are not certain.
- **Slowest frames.** In the other two modes, a frame that waits for the detector takes
  longer than YOLO11n's. A few masks are late, more than with either YOLO model.

## How sure is this?

| Difference on the 81 new clips | IoU | 95% range | Better / worse |
|---|---:|---:|---:|
| Keyframe 2 − YOLO11m | **+.011** | +.003 to +.020 | 42 / 24 |
| Keyframe 2 − YOLO11n | **+.050** | +.035 to +.066 | 66 / 7 |
| Keyframe 2 − balanced | **+.020** | +.013 to +.028 | 57 / 9 |
| fast − YOLO11m | **+.010** | +.002 to +.018 | 44 / 25 |
| fast − YOLO11n | **+.049** | +.033 to +.065 | 64 / 13 |
| live − YOLO11m | +.007 | −.001 to +.016 | 43 / 30 |
| live − YOLO11n | **+.046** | +.031 to +.062 | 63 / 12 |
| balanced − YOLO11m | **−.009** | −.017 to −.001 | 22 / 44 |

| Paired difference over 36 clips | Added chip power | CPU ms/frame |
|---|---:|---:|
| Keyframe 2 − YOLO11m | **−1.8 W** (−2.1 to −1.5) | **−4.7 ms** (−5.1 to −4.2) |
| Keyframe 2 − YOLO11n | **−0.6 W** (−0.9 to −0.3) | **−1.5 ms** (−2.0 to −1.0) |
| Keyframe 2 − balanced | −0.2 W (−0.5 to +0.1) | **−1.1 ms** (−1.4 to −0.8) |
| fast − YOLO11m | **−2.1 W** (−2.4 to −1.7) | **−5.5 ms** (−5.9 to −5.0) |
| fast − YOLO11n | **−0.9 W** (−1.2 to −0.5) | **−2.3 ms** (−2.8 to −1.9) |
| live − YOLO11m | **−1.5 W** (−1.8 to −1.2) | **−3.6 ms** (−4.2 to −3.0) |
| live − YOLO11n | −0.3 W (−0.6 to 0.0) | −0.4 ms (−1.0 to +0.2) |

Ranges resample whole clips. "Better" and "worse" count clips that differ by more
than .005. Bold differences exclude zero. With only two crowd videos, no range is given
for them.

The laptop was in use: other programs kept 1.8 cores busy on average. The second session
was the quieter one. In it YOLO11n took 14.5 ms, 7.7 ms of CPU time and 4.0 W, as in the
[earlier study](../compute/README.md), and Keyframe 2 took 10.6 ms, 6.2 ms and 3.0 W.

## What changed

All of it is in [`keyframe2.py`](../../keyframe_lab/keyframe2.py).

| Part | What it does | 81 new clips without it | 2 crowd videos without it |
|---|---|---:|---:|
| Edge network | Trained on 823 other videos. Moves mask edges on carried frames | **−.007** (−.009 to −.006) | +.004 |
| Memory | Somebody the detector misses is carried for up to two more calls | −.003 (−.009 to +.003) | +.007 |
| Zoom | Every second call looks only at the part of the frame with people | .000 (−.003 to +.004) | .000 |

Only the edge network's gain is certain on the new clips. In the crowds, the network and the
memory both made masks slightly worse. The zoom gained nothing here. It is meant for somebody
alone and far away, as in the [drone footage](../drone/README.md).

The numbers in this list come from tuning runs that are not archived here.

- **The edge network** ([`edge_net.py`](../../keyframe_lab/edge_net.py)) has 63,000
  parameters against the old refiner's 16,000. On the NPU that takes 0.4 ms longer and
  no more CPU time. The old one was trained on 24 DAVIS clips. On the tuning part of the
  new footage it made masks *worse*, by .006 (.002 to .009).
- **It leaves small people alone.** A person who is a few of the network's input pixels
  wide has no outline it could judge.
- **A narrower filter.** The filter that pulls a mask to image edges had a radius of 8
  pixels and ate into people who are 20 pixels wide. It is 4 now.
- **Memory** only covers whole people. Leftovers of somebody who was found again are a
  mask that lagged behind. Keeping those cost .011 on fast DAVIS clips.
- **Carrying a mask costs less.** The state is a box instead of a whole frame, large
  people are tracked at half resolution on the same flow grid, and large arrays are
  reused. Windows takes back every freed megabyte, and getting a new one costs several
  times the work done on it. [`scratch.py`](../../keyframe_lab/scratch.py) speeds up all
  older modes and both baselines too, with identical masks.
- **Live** serves the carried mask first and then starts the detector. Its result is
  the starting point of the next frame. Only the first frame and cuts wait.
- **A crash is fixed.** OpenCV 5.1's optical flow reads memory outside of a crop that is
  wide but under 32 rows high, such as the top of a head at the bottom edge. Every
  Keyframe mode could hit it. [`flow.py`](../../keyframe_lab/flow.py) now pads such
  crops. All other results are unchanged.

### The same help for the baselines

| Memory and zoom, detector on every frame | 81 new clips | 8 DAVIS clips | 2 crowd videos |
|---|---:|---:|---:|
| YOLO11n | .785 | .780 | .863 |
| YOLO11m | .820 | .829 | .867 |

The memory and the zoom help the detectors too. On the new clips, Keyframe 2 reaches the
same score as this YOLO11m with a third of its calls. On DAVIS and in crowds it stays .015
and .020 behind.

## Timing the calls gains almost nothing

Calling the detector when the picture changes sounds better than a fixed rhythm. The
table compares it with fixed rhythms that make as many calls:

| Calls timed by the change of the picture | Calls per frame | IoU against a fixed rhythm |
|---|---:|---:|
| 81 new clips | 0.24 | +.003 (.000 to +.006) |
| 8 DAVIS clips | 0.33 | +.002 (−.004 to +.011) |
| 4 crowd videos | 0.21 | .000 (−.005 to +.003) |

None of these differences is certain, and it makes the fewest calls in crowds, where a mask
ages fastest. There is also little to win. On the tuning footage we measured how much
accuracy each clip loses per carried frame. Even the best rhythm for every clip, known in
hindsight, gains at most .006 over the same rhythm for all of them. Chosen
on one half of a clip and used on the other half, it gains .001.

So the rhythm is fixed. Only a cut in the video still triggers a call at once.
[`timing_limit.py`](../../scripts/timing_limit.py) repeats this measurement.

## Protocol

- **81 new clips.** The [YouTube-VOS 2019](https://youtube-vos.org/dataset/vos) test
  videos: real 720p footage at 30 fps, with hand-made masks on every fifth frame. 201 of
  the 541 videos label a person. As for DAVIS, a video is dropped if more than a quarter
  of the person pixels found by YOLO11x lie outside the labels, because not everybody
  in a picture is labelled. YOLO11x takes part in no comparison. A hash of the video's id
  puts 47 of the remaining 128 in a tuning set and 81 in the test set.
- **Crowd videos.** The four labelled [MOTS20](https://motchallenge.net/data/MOTS/)
  sequences, with every pedestrian masked in every frame. Two were used for tuning, the
  other two (09 and 11) only for checking.
- **Tuning** used the 47 tuning clips, the two tuning crowds and the 28 DAVIS training
  clips. The edge network was trained on 823 videos of people from the YouTube-VOS
  *training* set and on the DAVIS training clips. None of those videos is in a test set.
- **The test clips were scored twice.** A first version was frozen and scored once. The
  crowd videos came after that and showed its weakness:

| Mask IoU | 81 new clips | Calls | 4 crowd videos | Calls |
|---|---:|---:|---:|---:|
| YOLO11n every frame | .769 | 1.00 | .835 | 1.00 |
| YOLO11m every frame | .807 | 1.00 | .848 | 1.00 |
| Keyframe balanced | .798 | 0.34 | .807 | 0.33 |
| **First version** | .821 | 0.24 | .780 | 0.21 |
| First version without the edge network | .806 | 0.24 | .810 | 0.21 |
| **Keyframe 2, final** | .819 | 0.33 | .840 | 0.33 |

  Its edge network damaged small people, and its timed calls came too rarely for them.
  Both were changed on tuning footage, the code was frozen again, and everything was
  scored once more: the 81 clips, the DAVIS clips and the crowds. All other tables are from
  that second run. The eight DAVIS clips had also guided earlier versions of Keyframe.
- Frames are scaled to 480p, the size of every other study here.

## Limits

- **Crowds.** Keyframe 2 is only level with YOLO11n there and behind YOLO11m, on two videos.
- **Same family of labels.** The edge network and the 81 new clips share an annotation
  style, though no videos. Without the network, Keyframe 2 scores .811 on them, which is
  level with YOLO11m (−.004 to +.012).
- **People who leave** can be shown for up to two more calls. On test frames without a
  labelled person, Keyframe 2 marks 0.15% of the picture and YOLO11m 0.07%.
- **Fast motion.** Live is .016 behind Keyframe 2 on the DAVIS clips, because its detections
  arrive one frame late.
- Labels cover every fifth frame of the new clips, which last up to six seconds, and one
  laptop was used.

## Tried and dropped

Measured on the tuning footage, in runs that are not archived here:

| Idea | Result |
|---|---|
| Coarser flow for large people | −.009 IoU |
| Finer flow | at most +.003, for four times as many patches to match |
| Fewer flow iterations, or a sparser patch grid | −.002 to −.015 |
| Starting the flow from the last one | no change |
| Zoom without regular whole-frame calls | −.008: it stops seeing anybody outside the crop |
| Remembering every leftover, not only whole people | +.020 on the 47 tuning clips, −.011 on DAVIS |
| Clothing color or movement checks in the memory | no gain over the simple rule |
| The old refiner on fresh detections | +.010 on its training clips, −.002 on the 47 tuning clips |
| AMD's `opt_level` 1 to 3 for the NPU programs | identical masks, at most 3% faster |

## Reproduce

```powershell
$env:PYTHONPATH='.'
$npu = '.venv-npu\Scripts\python.exe'; $sched = '.venv-sched\Scripts\python.exe'
# 1. Put the YouTube-VOS 2019 test videos (all frames), their labels and meta.json in
#    data/YTVOS/test, and MOTS20 in data/MOTS/train, laid out as described in
#    keyframe_lab/ytvos.py and keyframe_lab/mots.py. Nothing is redistributed here.
$big = 'weights/yolo11m-seg_288x512_int8_npu_lean.onnx'
$small = 'weights/yolo11n-seg_384x640_int8_npu_lean.onnx'
& $npu scripts/unseen_cache.py npu $big
& $npu scripts/unseen_cache.py npu $small
& $npu scripts/unseen_cache.py npu $big --part mots
& $npu scripts/unseen_cache.py npu $small --part mots
$davis = (Import-Csv docs/stage2/sequences.csv | Where-Object kept -eq 'True').seq
& $npu scripts/cache_ort.py data/DAVIS $big $small --device npu --threads 1 --seqs $davis
python scripts/unseen_cache.py reference weights/yolo11x-seg.pt --threads 8   # needs PyTorch
& $sched scripts/unseen_select.py dev test
# 2. Accuracy, timing and cost.
foreach ($part in 'test', 'val', 'mots') {
    & $npu scripts/unseen_study.py run --part $part --out "runs/unseen/$part.jsonl"
    & $npu scripts/unseen_study.py report --out "runs/unseen/$part.jsonl"
}
& $npu scripts/timing_limit.py run --out runs/unseen/timing.json
$all = 'n_lean', 'm_lean', 'kf_balanced', 'kf_fast', 'kf2', 'kf2_fast', 'kf2_live'
& $npu scripts/energy_ac.py run --rounds 3 --seed 300 --methods $all --out runs/energy/kf2.jsonl
& $npu scripts/energy_ac.py report --out runs/energy/kf2.jsonl
```

The lean exports come from the [compute study](../compute/README.md#reproduce).
[`edge_net_train.py`](../../scripts/edge_net_train.py) trains the edge network from the
YouTube-VOS training set.

Archives: [new clips](test.jsonl) · [DAVIS validation](val.jsonl) · [crowds](mots.jsonl) ·
[timing](timing.json) · cost, [first](energy1.jsonl) and [second](energy2.jsonl) session ·
[first version](first_version.json) · [selected videos](kept.json) ·
[settings](specs.json)

[Back to the README](../../README.md)
