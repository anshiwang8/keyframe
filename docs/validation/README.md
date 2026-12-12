# Keyframe validation

[Project overview](../../README.md) · [Run configurations](specs.json) · [Battery trace and per-clip scores](energy.json) · [Reproduction](#reproduce-the-checks)

We evaluated a crop-size correction to DIS and a one-frame detection retry on the
same laptop used for Stage 7. We also reran the two YOLO11m controls and a smaller
YOLO11n control in one battery session. None of the 12 runs was discarded.

## Accuracy

The [retained set](../stage2/sequences.csv) contains 36 DAVIS 2017 clips.
The [refiner training code](../../scripts/train_refiner_lite.py) split the
28 retained DAVIS train clips into 24 for fitting and four for checkpoint
selection. The other eight are from the DAVIS validation split. The retry was
motivated by a failure on one of those eight, so these results are exploratory.

| Configuration | Validation mean | Validation p10 | All clips mean | All clips p10 |
|---|---:|---:|---:|---:|
| Keyframe | 0.8036 | 0.6181 | 0.7908 | 0.6531 |
| YOLO11m every frame | 0.8024 | 0.6423 | 0.7708 | 0.6413 |
| YOLO11m every frame + snap | 0.8198 | 0.6478 | 0.7906 | 0.6563 |
| YOLO11n every frame | 0.7380 | 0.4194 | 0.7409 | 0.5441 |

All three runs of each configuration produced identical per-clip means and
call counts. Replaying a clip three times does not increase the validation
sample size. The primary mean is over the 476 labeled validation frames.
P10 is the 10th percentile of frame IoUs. Every evaluated frame had a labeled
person. The [class assignment and inclusion rules](../method.md) are shared
by the four configurations.

| Validation clip | Frames | Keyframe | Raw YOLO11m | YOLO11m + snap | YOLO11n |
|---|---:|---:|---:|---:|---:|
| `bike-packing` | 69 | 0.6901 | 0.6952 | 0.7045 | 0.4157 |
| `horsejump-high` | 50 | 0.7044 | 0.7079 | 0.7237 | 0.6452 |
| `lab-coat` | 47 | 0.9535 | 0.9320 | 0.9491 | 0.9360 |
| `loading` | 50 | 0.8990 | 0.9075 | 0.9185 | 0.9145 |
| `motocross-jump` | 40 | 0.6762 | 0.7090 | 0.7250 | 0.5051 |
| `paragliding-launch` | 80 | 0.8272 | 0.8120 | 0.8375 | 0.8004 |
| `parkour` | 100 | 0.8569 | 0.8529 | 0.8802 | 0.8634 |
| `shooting` | 40 | 0.7747 | 0.7695 | 0.7721 | 0.7509 |

Weighting the eight clips equally gives **0.7978 vs 0.7982** for Keyframe and
raw YOLO11m. Removing each clip in turn gives a frame-weighted difference
(Keyframe minus raw) between **−0.0016 and +0.0043**. With edge snapping, the
every-frame YOLO11m baseline leads Keyframe by **0.0132 to 0.0185** throughout
that check. These ranges describe sensitivity to clip choice. No equivalence
margin was set, and the frames within each video are correlated.

## Battery and latency

Each of the three rounds used the same four [specs](specs.json) and a new process
for each pass. The order rotated one position per round. Within a pass, each
clip started with fresh mask state. JPEG decoding, loading the reference masks
and scoring happened outside the timed windows. There were 12 seconds of rest
after each pass and a shared 120-second idle period before the first pass.

| Configuration | Total mJ/frame by round | Above idle mJ/frame by round | Mean step time | Latency p50 / p95 | Over 33.3 ms |
|---|---|---|---:|---:|---:|
| Keyframe | 841 / 890 / 797 | 336 / 384 / 292 | 20.2 ms | 21.2 / 51.0 ms | 29.3% |
| Raw YOLO11m | 1,017 / 1,054 / 933 | 509 / 546 / 424 | 31.1 ms | 34.2 / 50.6 ms | 53.5% |
| YOLO11m + snap | 1,090 / 1,104 / 1,071 | 539 / 555 / 521 | 35.5 ms | 60.9 / 487.5 ms | 88.5% |
| YOLO11n | 941 / 881 / 885 | 436 / 377 / 381 | 20.2 ms | 18.5 / 30.8 ms | 1.9% |

The [runner](../../scripts/run_npu_async.py) schedules frame `i` at `i / 30`
seconds after clip start. The first frame is available immediately. **Step time**
measures processing. **Latency** includes waiting behind earlier frames, which
explains the high p95 for the snapped baseline. Each latency column averages
the three per-run statistics. CPU cores busy equal process CPU seconds divided
by elapsed seconds in the clip loops. This protocol keeps late frames and
excludes camera acquisition and display.

### How the energy estimate is calculated

The [benchmark](../../scripts/bench_pipeline.py) polls Windows WMI
`BatteryStatus.DischargeRate`. Let `P` be the mean of readings inside the
36 processing windows, `T` their combined duration in seconds and `F` the
2,410 processed frames. Idle power was 15.2287 W.

- Total laptop energy per frame in mJ is `1000 × P × T / F`.
- Energy above idle per frame in mJ is `1000 × (P − 15.2287) × T / F`.
- Reported savings use the ratio of the unrounded run means. The ± values in
  the [overview](../../README.md#battery-and-latency-on-all-36-clips) are
  population standard deviations across three passes.

Keyframe used **17.3%, 15.6% and 14.5%** less total energy than raw YOLO11m
in the respective rounds. The mean reduction was **15.8% total** or **31.5%
above idle**. Compared with snapped YOLO11m it was **22.6% total** or **37.3%
above idle**. YOLO11n was more responsive and used slightly less total energy
than Keyframe in round two. Its average across rounds was higher.

### Measurement limits and sensitivity

- The battery fell from 79% to 51%. No run switched to AC power or crossed
  the 30% cutoff. The largest gap between samples was 0.328 s or less.
- The 5,286 sensor reads contain just 200 changes in reported discharge rate.
  Readings can reflect earlier activity. Individual frames cannot be assigned
  a measured energy cost. Shifting every clip's **power sampling window** forward
  by 0 through 12 seconds in one-second increments put the estimated total saving
  vs raw YOLO11m between 15.2% and 16.1%. This checks sensitivity to lag without
  claiming to calibrate the sensor.
- As another check, including the gaps from the first clip's start to the final
  clip's end in both the power average and elapsed time gave 1,008 vs 1,195
  mJ/frame for Keyframe and raw YOLO11m. That includes reference loading and
  scoring between clips. The headline estimate uses the clip windows only.
- The whole trace integrates to about 10.9 Wh. The laptop's remaining-capacity
  readings just outside the session fell from 32,896 to 21,093 mWh, about
  11.8 Wh. Both readings come from laptop telemetry. Absolute energy estimates
  have uncertainty, and neither constitutes external meter validation.
- This is one battery session with a single shared idle baseline and a rotated,
  partially balanced order. Estimates include the display and other system
  activity. They cannot establish a battery-life gain on other devices or
  isolate energy attributable to the NPU.

## Does a small crop affect the next clip?

On this laptop, OpenCV 5.1.0 initialized DIS ultrafast at `getFinestScale() == 2`.
During `paragliding`, a small crop reduced that value to 0. Later large crops
inherited the finer setting. Each of the DIS wrappers in [eff.py](../../keyframe_lab/eff.py),
[lean.py](../../keyframe_lab/lean.py) and [flow.py](../../keyframe_lab/flow.py)
now saves the preset's original value and restores it before **each** call.
OpenCV can still adapt to the current input.

[The order check](../../scripts/check_flow_order.py) compares one pipeline reset between
clips with a fresh pipeline for each clip. Both receive identical cached YOLO11m
masks at N=3, with edge snapping and no refiner or retries. In the normal clip order,
[the original code](order-before.csv) changed **636 of 2,410 masks** across all 14 clips
following `paragliding`. [The fix](order-fixed.csv) changed **zero**. A separate
[regression test](../../tests/test_flow.py) passes a 64×64 crop followed by a 240×320
image through each wrapper.

We also ran the recommended INT8 NPU pipeline, including the refiner and retry,
in [reverse clip order](reverse.jsonl). All 36 per-clip IoUs, detector counts and
retry frame lists matched the [forward replay](retry.jsonl). These unpaced runs
test output consistency only. The AC timing test below used separate passes.

### Full NPU replay on AC power

We ran the original and fixed implementations in A–B–B–A order, with 10 seconds of
rest between passes. Each pass used all 36 clips, 30 fps pacing, the Stage 7 N=3
pipeline and the INT8 refiner. Recovery was disabled to isolate the scale change.
[Run records](ac-check.jsonl) include the actual order and software versions.

| Pass | DIS | Mean work/frame | p95 latency | Over 33.3 ms | CPU cores | IoU |
|---|---|---:|---:|---:|---:|---:|
| 1 | Original | 23.80 ms | 442.4 ms | 38.9% | 1.03 | 0.79090 |
| 2 | Restored | 20.36 ms | 54.4 ms | 32.5% | 0.81 | 0.78953 |
| 3 | Restored | 20.32 ms | 49.9 ms | 32.0% | 0.83 | 0.78953 |
| 4 | Original | 25.83 ms | 758.4 ms | 45.7% | 1.06 | 0.79090 |

Restoring the scale cost 0.00137 all-clip IoU and eliminated the order dependence.
Both fixed passes used less CPU time and had shorter latency tails. Backlog can make
arrival-to-mask latency much longer than a single step. The wide range on AC is a
reason to report both passes. Use the battery results above to compare energy.

## Does a retry help after a missed detection?

[Two unpaced NPU replays](retry.jsonl) differed only in `retry_empty`. The schedule
resets at the start of each clip. A scheduled call that changes a nonempty mask to
empty still emits an empty mask. It triggers one extra detection on the next frame.
That retry cannot schedule another retry, and the next regular keyframe stays put.
For example, after a miss at frame 3 the calls are 0, 3, **4**, 6, 9.
Existing specs that omit `retry_empty` retain the fixed schedule.

| Setting | YOLO11m calls | All 2,410 frames | 476 validation frames | Validation p10 |
|---|---:|---:|---:|---:|
| Fixed N=3 | 816 | 0.78953 | 0.80026 | 0.61556 |
| N=3 with one retry | 822 | 0.79080 | 0.80359 | 0.61813 |

Only three clips triggered a retry. Frame indices below start at zero.

| Clip | Split | Retry frames | IoU before | IoU after |
|---|---|---|---:|---:|
| `motocross-jump` | Validation | 16 | 0.63656 | 0.67620 |
| `paragliding` | Development | 7, 25, 61, 67 | 0.15640 | 0.17739 |
| `scooter-gray` | Development | 13 | 0.72051 | 0.72051 |

**All of the validation gain came from the clip that prompted the retry.**
Removing `motocross-jump` leaves both versions at 0.81527 over 436 frames.
This is an exploratory fix for a specific failure mode. The matched battery runs
measure the complete pipeline and do not isolate the energy cost of those six calls.

### Stress tests with cached detections

[Recovery replay](recovery.csv) uses cached NPU masks and the FP32 CPU refiner.
The third variant also warps the previous mask onto the missed frame. Start offsets
discard one or two frames before resetting the schedule, so compare methods **within**
a row. The last row forces an empty detection at zero-based frames 3, 18, 33, …
in each clip. This artificial failure rate is a stress test.

| Scenario | Frames | Extra calls | Fixed IoU | Retry IoU | Propagate + retry IoU |
|---|---:|---:|---:|---:|---:|
| Original start | 2,410 | 6 | 0.78946 | 0.79073 | 0.79205 |
| Skip one frame | 2,374 | 4 | 0.79007 | 0.79070 | 0.79140 |
| Skip two frames | 2,338 | 7 | 0.78930 | 0.79142 | 0.79329 |
| Injected misses | 2,410 | 175 | 0.62354 | 0.73589 | 0.79176 |

Each IoU is the sum of frame IoUs divided by the sum of `scored` in that row's
scenario. The rows reuse the same videos. They are not independent replications.

**Why leave the missed frame empty?** The person benchmark skips frames with no
labeled person. It rewards carrying the old mask across a miss even if that approach
also produces ghosts on real exits. We cut from the first three frames of each
of the 36 person clips to six frames of each of four backgrounds (`bear`,
`blackswan`, `goat` and `gold-fish`). The [detector audit](backgrounds.csv)
found zero person detections on those 24 background frames at each of five widths.
The [cut replay](recovery.cuts.csv) fixed the corresponding masks to empty to
isolate propagation. Extending the old mask left foreground on **144 of 144** first
frames after the cut. The median spurious mask covered **4.5% of the frame**.
The retry-only policy kept all 864 background outputs empty. These are synthetic
cuts exactly on a scheduled detection.
Exits between detections, partial misses and sustained occlusions can still fail.

## Reproduce the checks

Use the [setup and export steps](../../README.md#installation) with the NPU environment
active, including the YOLO11n export for the fourth configuration. Run the following
from the repository root in PowerShell 7.3 or newer. The JSON specs and pipeline are
the ones tested at [6e0c2fc](https://github.com/anshiwang8/keyframe/tree/6e0c2fc).
Make a fresh output directory for each experiment. The per-run logger appends JSON
lines. Use the same local weights, DAVIS files and YOLO11x references for each pass.

### Quality and missed detections

```powershell
$specs = Get-Content -Raw docs/validation/specs.json | ConvertFrom-Json
$seqs = (Import-Csv docs/stage2/sequences.csv | Where-Object kept -eq 'True').seq
$cfg = $specs[0]
$cfg.PSObject.Properties.Remove('pace_fps')
foreach ($retry in $false, $true) {
    $cfg.retry_empty = $retry
    python scripts/run_npu_async.py data/DAVIS --details --spec ($cfg | ConvertTo-Json -Compress) --out runs/checks/retry.jsonl
}
$reverse = $seqs.Clone()
[array]::Reverse($reverse)
python scripts/run_npu_async.py data/DAVIS --seqs $reverse --details --spec ($cfg | ConvertTo-Json -Compress) --out runs/checks/reverse.jsonl
python scripts/cache_ort.py data/DAVIS weights/yolo11m-seg_288x512_int8_npu.onnx --device npu --seqs $seqs
python scripts/check_recovery.py data/DAVIS --out runs/checks/recovery.csv
python scripts/check_recovery.py data/DAVIS --audit-backgrounds --out runs/checks/backgrounds.csv
python scripts/check_flow_order.py data/DAVIS --out runs/checks/order-fixed.csv
```

The order probe loads the library from its working directory. To run the old code on
the same data, extract just the necessary source files into a separate directory.

```powershell
$root = (Get-Location).Path
New-Item -ItemType Directory -Force runs/checks/before | Out-Null
git archive --format=tar --output=runs/checks/before.tar 185c8e5 keyframe_lab scripts docs/stage2/sequences.csv
tar -xf runs/checks/before.tar -C runs/checks/before
Push-Location runs/checks/before
try {
    python "$root/scripts/check_flow_order.py" "$root/data/DAVIS" --run-root "$root/runs/davis" --out "$root/runs/checks/order-before.csv"
} finally {
    Pop-Location
}
```

For the AC comparison also extract `2ef2766` into `runs/checks/scale` in the
same way. Run each revision's runner from the repository root so relative weight
and NPU cache paths remain the same. The third entry in the original Stage 7
specs is the N=3 configuration without retries.

```powershell
$ac = (Get-Content -Raw docs/eff/energy_specs.json | ConvertFrom-Json)[2]
$ac.PSObject.Properties.Remove('python')
foreach ($rev in 'before','scale','scale','before') {
    python "runs/checks/$rev/scripts/run_npu_async.py" data/DAVIS --spec ($ac | ConvertTo-Json -Compress) --out runs/checks/ac.jsonl
    Start-Sleep -Seconds 10
}
```

The published AC file adds pass number, version, AC status, OpenCV and ONNX Runtime
versions to each runner record.

### Hardware and models

The runs used an AMD Ryzen AI 7 350 laptop on Windows, Python 3.11.9, OpenCV 5.1.0,
NumPy 2.4.6 and ONNX Runtime for Windows ML 1.23.5. The detector and Keyframe's
refiner listed `VitisAIExecutionProvider` first, with CPU fallback. The CPU also
handles preprocessing, mask decoding, DIS and guided filtering. Operators assigned
to each device can vary with the compiled graph.

| Model file | SHA-256 |
|---|---|
| `yolo11m-seg_288x512_int8_npu.onnx` | `b50b8c0267152a0bf01b1b6e283074a0db52ecd0407f315682f63e2356ce1aaa` |
| `yolo11n-seg_384x640_int8_npu.onnx` | `8f76a762dde82473ed248d5524a51d60b66e082b81184f43824fce0b06aa4eb6` |
| `refiner_lite_m288snap_int8.onnx` | `7e0cde1ba775f4091c1993180332aabdf6f2c666b8d260aa67219b5ac2eadca1` |
| `refiner_lite_m288snap.onnx` | `0f7aec9045db86657a7f1ec20ea34e3c7fc730d25ded4639bf6c9050235fcd92` |

An export with different tool versions or calibration data can produce different
weights. The refiner files are versioned. The YOLO exports and compiled caches are
local and excluded from Git.

### Battery run

Warm all three ONNX sessions first so compilation stays outside the measurement.
Disconnect external power and leave the lid open. Keep background work low and the
display and power mode unchanged throughout. Each spec runs in a fresh process,
preloads each clip, then feeds all frames at simulated 30 fps without dropping any.

```powershell
$specs = Get-Content -Raw docs/validation/specs.json | ConvertFrom-Json
foreach ($s in $specs) {
    python scripts/run_npu_async.py data/DAVIS --seqs motocross-jump --details --spec ($s | ConvertTo-Json -Compress) --out runs/checks/warmup.jsonl
}
# Unplug before the next command.
python scripts/bench_pipeline.py e2e data/DAVIS --davis --details --specs docs/validation/specs.json `
    --power wmi --idle 120 --repeats 3 --cooldown 12 --min-battery 35 --threads 4 --out runs/checks/energy.json
python scripts/energy_table.py runs/checks/energy.json
```

To read the checked-in session on any machine with NumPy, run
`python scripts/energy_table.py docs/validation/energy.json`. The JSON contains
all sampled times and discharge rates in watts, the idle window and each
clip's start and end times. The DAVIS root has been normalized to `data/DAVIS`.

The [evidence tests](../../tests/test_validation.py) independently recompute energy and
scores from the checked-in data. Run `python -m pytest -q tests/test_validation.py`
from the repository root. The tests need only NumPy and pytest.

[Back to Keyframe](../../README.md)
