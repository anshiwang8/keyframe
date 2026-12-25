# Following a person with a drone

Keyframe can steer a drone so that one chosen person stays in the picture. This page tests that
on real drone footage and with a real autopilot in its simulator. **It has not been flown on a
real drone.**

![A drone in ArduPilot's simulator follows a walking person behind a hedge and around corners](../video/drone-sim.gif)

ArduPilot, the software that flies many real drones, runs in its own simulator, in gusty wind.
Its camera pictures are rendered. Finding the person and steering happen in real time on the
laptop. [Whole flight](../video/drone-sim.mp4)

- **Never wait for the detector.** A drone's computer is usually slower than a laptop. On a
  simulated one, four times slower, *Keyframe live* knows where the person is 92% of the time.
  It follows them from picture to picture while the detector works in the background. Waiting
  for every detection gives 85%. The better of two YOLO11n baselines, with the same zoom, gives
  88%.
- **It can steer its own camera.** Turning a camera inside 4K recordings, on a simulated
  computer eight times slower than the laptop, Keyframe live kept people in the picture 95% of
  the time, the zoomed YOLO11n 90%. At four times slower the zoomed YOLO11n was the better one,
  99% against 95%.
- **The autopilot obeys.** In 4 m/s of gusty wind the simulated drone kept 8.1 m of distance
  (90% of the time 6.8 to 9.9 m) to somebody walking and jogging. The goal was 8 m, and more
  behind a runner.
- **When something fails, it stops.** We made the person vanish, froze the program's loop and
  killed the whole program. Flying at 3 m/s, the drone stopped after 2 seconds, or after 4.3
  when the program was gone.
- **It keeps a safe distance.** The faster somebody runs, the further back the drone stays.
  When a runner at 4 m/s stopped dead, it came no closer than 7.4 m; when they turned round and
  walked towards it, 4.2 m.
- **It costs less than the small model.** Following with YOLO11m on every third picture takes
  10.2 ms per picture on the laptop and was on the person 96.8% of the time. The zoomed YOLO11n
  on every picture takes 14.3 ms and reached 94.2%.

## Try it

You need the [Windows NPU setup](../../README.md#installation), or `--device cpu`. Start with a
recording or a webcam:

```powershell
python -m keyframe_lab.drone clip.mp4                 # click on the person to follow
python -m keyframe_lab.drone clip.mp4 --box 600 300 660 460 --out followed.mp4 --log commands.csv
python -m keyframe_lab.drone 0                        # webcam
```

The window shows whom it follows and what it would tell the drone. With a drone that speaks
MAVLink (`pip install pymavlink`), first only watch, then add `--steer`:

```powershell
python -m keyframe_lab.drone rtsp://DRONE/live --link udp:0.0.0.0:14550 --hfov 70 --delay 0.2
python -m keyframe_lab.drone rtsp://DRONE/live --link udp:0.0.0.0:14550 --hfov 70 --delay 0.2 --steer
```

`--hfov` is the camera's horizontal field of view in degrees. `--delay` is the age of a picture
on arrival; measure it by filming a clock. Keep it well below 0.8 s: the drone flies only while
its last detection is younger than that, and otherwise hovers and turns. **Before steering a
real drone, repeat the [simulator flights](#reproduce) with its settings, fly over open ground,
and keep a thumb on the mode switch.** There is no obstacle avoidance, and flying near people
has rules of its own.

There is also a link for the Parrot ANAFI (`--link anafi:192.168.42.1`, key `g` hands over).
Its messages were checked against Parrot's Olympe 8.5, but it has never been flown, not even in
a simulator. Olympe needs Linux, where this laptop's NPU cannot be used.

## Slower computers

A camera takes 30 pictures per second no matter how slow the computer is. At each of them we
compare the newest finished estimate with where the person is **now**. The footage is recorded:
31 held-out flights of
[UAV123](https://ivul.kaust.edu.sa/benchmark-and-simulator-uav-tracking-dataset).

| Newest estimate on the person | As fast as the laptop | 2× slower | 4× slower | 8× slower |
|---|---:|---:|---:|---:|
| YOLO11n, whole picture | 83.4% | 83.4% | 79.0% | 65.4% |
| YOLO11n, zoomed | 94.0% | 94.0% | 88.5% | 75.1% |
| YOLO11m, zoomed | **96.8%** | 88.4% | 81.8% | 63.3% |
| Keyframe, waits for the detector | 96.5% | 92.5% | 85.4% | 75.8% |
| **Keyframe live** | 96.4% | **96.3%** | **92.3%** | **90.4%** |

On a fast computer, waiting is just as good. Against the waiting follower, live gained 7.0
points (2.9 to 11.6) at 4× and 14.6 points (8.6 to 21.0) at 8×. Against the zoomed YOLO11n it
gained 3.8 points (0.8 to 8.1) and 15.3 points (9.5 to 21.2).

Detections are real. Their duration is simulated: each step takes as long as on the laptop
(15.1 ms for YOLO11n, 21.7 ms for YOLO11m, 2.5 ms for a live step), times the factor. Nothing
here was measured on a drone's computer, and the factors stand for no particular one. A live
follower keeps two units busy at once, such as a CPU and an accelerator; a computer with only
one would be slower than shown.

**What goes wrong.** In groups it can end up on another member and stay there. In `group1_3` at
4× and `group2_2` at 8× it was on the right person only 9% and 33% of the time. Others did
better there: the zoomed YOLO11n reached 90% in the first, the waiting follower 67% in the
second. In `person21` every tracker fails.

## Steering a camera

In a recording, the next picture does not depend on what a tracker decided. On a drone it does:
a small mistake turns the camera, and the person can leave the picture. We test this with real
pictures by moving a 1280×720 window inside 4K drone videos of
[Okutama-Action](http://okutama-action.org). Every tracker steers its own window. It reacts
with the lag we assume for a turning drone (0.3 s) and a gimbal (0.15 s).

![Three trackers follow the same person, each with its own window in the 4K recording](../video/drone-loop.gif)

This is the scene in which live gained most over the zoomed YOLO11n at 8×.
[The video](../video/drone-loop.mp4) also shows one in the middle and the largest loss.

56 held-out scenes of 6 to 20 seconds, people on their feet:

| In the picture | As fast as the laptop | 2× slower | 4× slower | 8× slower |
|---|---:|---:|---:|---:|
| YOLO11n, whole picture | 90.8% | 92.6% | 89.6% | 85.1% |
| YOLO11n, zoomed | 97.5% | 96.7% | **98.5%** | 89.9% |
| YOLO11m, zoomed | **98.6%** | 97.3% | 95.3% | 84.8% |
| Keyframe, waits for the detector | 98.1% | 96.4% | 92.4% | 86.2% |
| **Keyframe live** | 98.5% | **99.0%** | 94.8% | **95.2%** |

| Tracker on the person | As fast as the laptop | 2× slower | 4× slower | 8× slower |
|---|---:|---:|---:|---:|
| YOLO11n, whole picture | 76.1% | 79.0% | 73.2% | 65.9% |
| YOLO11n, zoomed | 89.4% | **87.5%** | **87.4%** | 77.8% |
| YOLO11m, zoomed | **91.0%** | 87.2% | 82.3% | 68.3% |
| Keyframe, waits for the detector | 89.6% | 85.2% | 78.6% | 70.9% |
| **Keyframe live** | 90.8% | 87.4% | 83.4% | **82.6%** |

Live against the others, percentage points in the picture (95% range over videos):

| Live against | As fast as the laptop | 2× slower | 4× slower | 8× slower |
|---|---:|---:|---:|---:|
| YOLO11n, whole picture | +7.7 (+2.1 to +13.4) | +6.5 (+1.3 to +12.0) | +5.2 (+1.2 to +9.4) | +10.1 (+4.0 to +15.5) |
| YOLO11n, zoomed | +1.1 (−2.4 to +5.2) | +2.3 (+0.1 to +5.7) | −3.7 (−7.2 to −0.8) | +5.3 (+0.4 to +11.0) |
| YOLO11m, zoomed | −0.1 (−3.0 to +2.8) | +1.7 (−0.1 to +4.3) | −0.5 (−2.8 to +1.2) | +10.4 (+4.2 to +18.4) |
| Keyframe, waits for the detector | +0.5 (−0.8 to +2.3) | +2.6 (+0.0 to +5.6) | +2.4 (−0.6 to +5.5) | +9.0 (+3.7 to +15.8) |

**Not every column is a win.** At 4× the zoomed YOLO11n kept more people in the picture than
live, 98.5% against 94.8%, and the range excludes zero. It was also on the right person more
often, 87.4% against 83.4%. At that speed the small model still looks at every second picture,
which seems to be enough here. At full speed the two are level; live is ahead at 8× and,
narrowly, at 2×. Live lost sight of the person for more than a second in 2 of the 56 scenes at
full speed, 6 at 4× and 6 at 8×, the zoomed YOLO11n in 3, 2 and 10.

**Who is it?** In these videos people meet, hug, shake hands and carry things together, in dark
winter clothes. Clothing colors are all the tracker has to tell them apart. Live is on somebody
else 3% of the time at full speed and 5% at 8×. In the scenes where that happened for more than
5% of the time, the right person was still in the picture 99% of the time.

**Everybody.** With people who sit or lie counted as well, 71 scenes, live keeps 96% in the
picture at 8×, the zoomed YOLO11n 91%. At 4× the zoomed YOLO11n stays ahead, 99% against 96%,
and at 2× the two are level.

**A video link.** A small drone can also send its video to a laptop on the ground, which delays
every picture. With 0.3 s of delay and the laptop at full speed, live loses almost nothing:

| Video link with 0.3 s of delay | In the picture | In its middle | Tracker on the person |
|---|---:|---:|---:|
| YOLO11n, whole picture | 91.1% | 66.8% | 77.9% |
| YOLO11n, zoomed | 96.4% | 72.1% | 88.0% |
| YOLO11m, zoomed | 96.0% | 72.8% | 88.1% |
| Keyframe, waits for the detector | 97.9% | 74.0% | 90.6% |
| **Keyframe live** | 98.4% | 75.0% | 91.3% |

## A real autopilot

ArduCopter 4.7.3 flew in its own simulator with 4 m/s of gusty wind. The tool received rendered
pictures, 80 ms old and with people cut out of Okutama-Action, found the person with YOLO11m on
the NPU and steered over MAVLink, all in real time. A second connection played the pilot.

In 45 seconds the person walked, jogged at 3 m/s, turned four corners, passed two others and
went behind a hedge. The drone kept 8.1 m of distance (90% of the time 6.8 to 9.9 m). The
person was in the picture 99.6% of the time. A step took 5.5 ms (95th percentile 6.8 ms) while
the same laptop also drew the pictures. Behind the hedge the drone hovered, looked around and
found them again.

| What happens at 3 m/s | Stops after | Distance |
|---|---:|---:|
| The person vanishes | 2.1 s | 4.2 m |
| The program's loop freezes | 2.1 s | 4.7 m |
| The program is killed | 4.3 s | 11.2 m |
| The program is killed, `GUID_TIMEOUT` 1 s | 2.4 s | 5.4 m |
| The pilot takes over | 2.0 s | 3.1 m |

Stopped means slower than 0.3 m/s; in this wind it never stands quite still. Afterwards the
drone followed again as soon as it could: when the person came back, when the program woke up,
and when the pilot handed over again. While the pilot was flying, the program sent no steering
commands, only one message that stops the gimbal. ArduPilot's `GUID_TIMEOUT` is 3 seconds by
default; 1 second halves the distance after a crash of the program.

**A runner who stops dead.** As in traffic, the drone flies towards the person only as fast as
it should still be able to stop about 4 m from them, even if they turn round. The older the
pictures, the more room it leaves. At the default 8 m and with fresh pictures, this changes
nothing for somebody who walks. With older pictures or a shorter distance, the drone stays
further back behind a walker, too. Behind somebody running at 4 m/s it stayed 13.7 m back
instead of 8. The drone flew 8 m high.

| Somebody runs away at 4 m/s and | Nearest, over the ground | Without this rule |
|---|---:|---:|
| stops dead | 7.4 m | 1.8 m |
| turns round and walks towards the drone | 4.2 m | 0.2 m |

The rules behind all this, in [`autopilot.py`](../../keyframe_lab/autopilot.py) and
[`guide.py`](../../keyframe_lab/guide.py):

- The program never arms, takes off, lands or changes a flight mode. It steers only while the
  drone is in guided mode, so one switch takes it back. Without `--steer` it only asks the
  drone for its telemetry.
- The drone moves over the ground only while the person is really seen. Unseen for 0.8 s, it
  hovers. Lost, it looks where they went, then swings to both sides. After 20 s it gives up and
  follows nobody until the pilot chooses again.
- Commands expire after half a second, and so does the drone's reported position. When the
  program ends, even with an error, its last word is to hover.
- It keeps 8 m away, and approaches only as fast as it should still be able to stop 4 m from a
  person who turns round and walks towards it. Somebody who runs at it can come closer. It
  flies at most 5 m/s, brakes to a stop below 2 m of height, and slows down in time to stay
  within 60 m of where it was handed over. All of these are settings.

## How it follows

1. **Zoom.** The detector sees a crop around the person, so that somebody far away is not
   shrunk to a few pixels. Same model, same input size, same cost.
2. **From picture to picture**, the pixels under the person's mask are searched for near the
   place where the camera's motion and their own speed take them. The first version used
   optical flow for this. Its patches are wider than a distant person and mostly saw the ground
   behind.
3. **Late detections.** *Live* judges a detection on the picture it was made for, then corrects
   today's position by the same amount. If the person was not followed since, it catches up
   through the pictures in between.
4. **Who is it?** A detection counts if the person can have walked there since they were last
   seen, and if it has about their size and colors. A box that suddenly doubles holds two
   people and is ignored. While somebody touches them, nothing new is learned about them. And
   if the detector misses somebody whose pixels are still followed, nobody goes searching for
   two seconds.
5. **Steering.** The person's direction is kept as an angle in the world, computed with the
   camera's position at the moment of the picture. That way delay does not matter much: with
   the labels in place of a tracker and 0.3 s of delay, people stayed in the picture 99.6% of
   the time.

## Every picture processed

The same flights without a clock: how well does each tracker follow if it may process every
picture, and what does that cost on the laptop?

| 31 held-out clips, 30,691 pictures | On target | Lost | Detector calls per picture | CPU per picture | Time per picture |
|---|---:|---:|---:|---:|---:|
| YOLO11n, whole picture, every picture | 83.8% | 10.1% | 1.00 | 8.4 ms | 14.2 ms |
| YOLO11n, zoomed, every picture | 94.2% | 2.0% | 1.00 | 8.3 ms | 14.3 ms |
| YOLO11m, whole picture, every picture | 91.4% | 4.5% | 1.00 | 11.9 ms | 21.1 ms |
| YOLO11m, zoomed, every picture | 97.2% | 0.9% | 1.00 | 11.8 ms | 21.1 ms |
| YOLO11m, whole picture, every third | 86.1% | 7.3% | 0.48 | – | – |
| **Keyframe with YOLO11m, zoomed, every third** | 96.8% | 2.4% | 0.45 | 5.9 ms | 10.2 ms |
| Keyframe with YOLO11m, zoomed, every sixth | 95.8% | 3.7% | 0.32 | – | – |
| Keyframe with YOLO11n, zoomed, every third | 92.5% | 5.5% | 0.48 | 4.6 ms | 7.2 ms |

"On target" means that the predicted center lies inside the labeled box, averaged over clips.
Every row uses the same matching and search rules, and no row is ever re-initialized. "Every
third" is the rhythm while all is well; contact, a miss or a search adds calls. The detectors
are the [lean exports](../compute/README.md) at their usual input sizes. Times are for the
first 240 pictures of every clip, on AC power, without video decoding; a dash means not
measured.

**Keyframe is cheaper than the small model and at least as good.** With YOLO11m on every third
picture it is 2.6 points (0.0 to 6.6) ahead of the zoomed YOLO11n on every picture, with 29%
less CPU time and 29% less processing time. The range touches zero, so the lead itself is not
certain. It is 0.4 points (0.0 to 1.2) behind YOLO11m on every picture, for 52% less processing
time. The
[first version](https://github.com/anshiwang8/keyframe/blob/4e52443/docs/drone/README.md) of
the follower reached 95.2% and took 15.6 ms.

Zooming helps because a distant person is only a few pixels tall in the detector's 288×512
input. On 820 sampled pictures of the tuning clips, the share of people found was:

| Person's height in the picture | Whole picture | Zoomed |
|---|---:|---:|
| Under 50 px | 66% | 85% |
| 50–80 px | 92% | 95% |
| 80–120 px | 94% | 95% |
| Over 120 px | 94% | 96% |

## Protocol

- **UAV123**: its 55 real clips of people, split by flight into 24 for tuning and 31 held out.
  The held-out clips had been scored once with the first version of the follower. This is their
  second use; the changes since were decided on the tuning clips and Okutama's training videos.
- **Okutama-Action**: the 33 training videos of the dataset for tuning, its 10 test videos held
  out and run once. Two of the 56 scenes were first dropped by a bug: the video file promises
  more pictures than it holds. They were run afterwards with the same code and settings.
- Scenes are drawn by a fixed rule from the labels. That the main table counts only people on
  their feet was decided on training videos, where a "person to follow" turned out to be lying
  on a bench. In 24 of the 43 videos the labels run up to 27 pictures ahead;
  [`okutama_shift.py`](../../scripts/okutama_shift.py) measured by how many with YOLO11m. As a
  check, YOLO11n gave the same number in 8 of the 10 test videos and one picture more or less
  in the other two.
- Every tracker uses the same follower code, guide and camera. Only the detector, its rhythm,
  the zoom and whether it waits differ.
- Ranges resample whole flights or videos.

## Limitations

- **No real flight.** Wind, vibration, motion blur, a rolling shutter, GPS errors and a badly
  timed video stream will make it harder than any test here.
- **The virtual camera turns but does not fly.** Its perspective stays that of the recording,
  whose own drone movements act like gusts. The simulator flies, but over drawn, level ground.
- **No obstacle avoidance.** It can fly backwards when the person approaches.
- **People dressed alike** can be confused, above all while they touch.
- **Mask quality from the air** is unmeasured: both datasets label boxes.

## Reproduce

```powershell
$env:PYTHONPATH='.'
$py = '.venv-npu\Scripts\python.exe'
$m = 'weights/yolo11m-seg_288x512_int8_npu_lean.onnx'
$n = 'weights/yolo11n-seg_384x640_int8_npu_lean.onnx'
New-Item -ItemType Directory -Force runs/drone | Out-Null
Copy-Item docs/drone/cost.json runs/drone/      # or measure your computer: drone_loop.py cost
```

Recorded flights, with UAV123 in the layout described in
[`uav123.py`](../../keyframe_lab/uav123.py):

```powershell
& $py scripts/follow_slow.py run --part test --out runs/follow/slow_test
& $py scripts/follow_uav123.py run zoom3 full3 full1 zoom6 zoom1 --part test --weights $m
& $py scripts/follow_uav123.py run full1 zoom3 zoom1 --tag '@n' --part test --weights $n
& $py scripts/follow_uav123.py report --part test
& $py scripts/follow_uav123.py time "zoom3@$m" "zoom1@$m" "full1@$m" "zoom3@$n" "zoom1@$n" "full1@$n" --part test
```

Steered cameras, with Okutama-Action as in [`okutama.py`](../../keyframe_lab/okutama.py) (18
GB):

```powershell
& $py scripts/drone_loop.py run --part test --out runs/drone/test
& $py scripts/drone_loop.py run --part test --out runs/drone/test_link --link 0.3 --slow 1
& $py scripts/drone_loop.py run labels --part test --out runs/drone/test_labels --link 0.3 --slow 1
& $py scripts/drone_loop.py report runs/drone/test --base live
```

Simulated flights, with ArduPilot under WSL or Linux:

```powershell
pip install pymavlink                        # in the NPU environment
wsl bash scripts/sitl.sh 4 0.3               # in a terminal of its own
& $py scripts/drone_sim.py people            # needs Okutama-Action, once
& $py scripts/drone_sim.py fly
& $py scripts/drone_sim.py fly halt back --tag _norule --guide react=0 brake=1e9 returns=0
```

[Videos](../video/README.md#following-a-person-with-a-drone) · The [archived results](.) hold
the numbers behind the result tables, and [a test](../../tests/test_drone_archive.py)
recomputes them. Not archived: the table by height
([`follow_zoom_check.py`](../../scripts/follow_zoom_check.py)). UAV123 frames are not
redistributed. The videos show frames and cut-out people from Okutama-Action (Barekatain et
al., *Okutama-Action: An Aerial View Video Dataset for Concurrent Human Action Detection*, CVPR
Workshops 2017), licensed
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/); those two videos and
their GIFs carry the same license.

[Back to the README](../../README.md)
