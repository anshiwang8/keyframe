# Can we warn before a person speeds up?

**Forecast horizon: the next two frames.** The [deadline study](../deadline/README.md)
found that the remaining misses in its highest-IoU configuration happened
on synchronous keyframes. An early warning might let us start a detection
before motion makes a carried mask unreliable. This pilot keeps YOLO11m-seg
INT8 at **288×512**. It does not change the live schedule or measure a
latency improvement.

The existing *Anticipate* scheduler estimates how much a detector call
would help segmentation. Here the target is different: will **any tracked
person speed up** in the image? A person already moving fast at constant
speed is not a positive example.

> **Result: forecasting acceleration is not the lever.** On held-out clips
> the learned forecasters ranked speedups no better than current flow speed
> near the person (AP .22 vs .29, base rate .12). Even the true speedup labels
> did not choose useful detector calls. What helped was **current motion**:
> 12 extra calls triggered by region flow speed added .0050 IoU offline,
> about 2.4× the value per call of a denser fixed cadence. That lead comes
> almost entirely from one clip (93% of the gain) and has not been tested live.

## What counts as a speedup?

For each DAVIS person ID, measure the distance in pixels between consecutive
mask centroids. At frame `t`, compare the two most recent distances with
the next two:

```text
                observation | forecast
                  t−2 → t−1 → t → t+1 → t+2
past speed   = mean of the two steps ending at t−1 and t
future speed = mean of the two steps ending at t+1 and t+2
speedup      = future speed ≥ 8 px/frame AND future − past ≥ 4 px/frame
```

Only compare an ID visible across all five frames. A window is positive
if at least one eligible ID meets both conditions; omit windows with no
eligible person. This avoids confusing one person's exit with another's
arrival. Perspective, camera motion, changes of pose and partial occlusion
can still move a centroid. This is **image-plane speed**, not physical
acceleration. It predicts a faster two-frame average, not the exact instant
at which acceleration starts.

## Why this target might matter

On the eight validation clips, 54 of 444 eligible windows were positive
(12.2%). They form 27 contiguous groups. In the
[recorded fixed N=3 replay](../deadline/all36_bestperf/round1.jsonl),
the masks were often still good at the moment a warning would be needed.

| Ground-truth group | Windows | Fixed IoU now | Fixed IoU over next two frames | Anticipate + rescue over next two |
|---|---:|---:|---:|---:|
| Speedup | 54 | .8208 | .7933 | .8171 |
| Other | 390 | .8040 | .8100 | .8160 |

For each eligible `t`, average the recorded IoUs at `t+1` and `t+2`,
then average over windows in the group. This weights overlapping windows
separately. The last column is the existing policy, **not** a forecast
intervention. The comparison suggests where to test a warning; it does
not show that an extra or earlier call caused the difference.

## What the predictor can see

The [pilot](../../../scripts/forecast_motion.py) uses grayscale thumbnails
at one eighth of each image dimension. It compares motion in the whole
frame with motion near the last available YOLO11m mask. At `t` the detector
anchor is `3 × floor((t−1)/3)`: the previous fixed-cadence keyframe,
**never a detection from the current or a later frame**. The features never
request extra detector calls or use retry results.

The two baselines rank frames by region flow speed and its recent change.
The learned alternatives are logistic regression and small boosted trees.
They see differences in brightness, flow magnitude and direction, recent
changes in those measurements, mask coverage and age. DAVIS annotations
and the YOLO11x person-ID selection are for **labels only**.

The 28 training clips and eight validation clips are disjoint. Training
estimates use four folds grouped by clip, not random frames. For final
validation each model is fitted on all 28 training clips. A warning uses
the 90th percentile of training scores as a threshold. This is not a
guarantee that 10% of unseen frames will trigger a warning.

Average precision (AP) measures ranking across thresholds. At a fixed
threshold, **precision** is the fraction of warnings followed by a speedup;
**recall** is the fraction of positive windows flagged. Both are window
metrics, not the number of distinct motion events detected.

## Can the speedups be predicted?

| Method | Train AP, grouped out-of-fold | Validation AP | Val precision / recall | Val alarms |
|---|---:|---:|---:|---:|
| Base rate (no model) | .203 | .122 | | |
| Region flow speed, p90 | .347 | **.293** | .31 / .17 | 6.5% |
| Change in region flow speed | .364 | .188 | .25 / .13 | 6.3% |
| Logistic regression | .417 | .216 | .20 / .06 | 3.4% |
| Boosted trees | **.420** | .225 | .38 / .11 | 3.6% |

Training: 370 positives in 1,822 eligible windows. Validation: 54 in 444,
the same count as the independent label check above. Every method ranks
speedups above chance. The learned models led in cross-validation on the
training clips but not on the held-out clips. Paired whole-clip bootstrap
of validation AP minus the region-speed baseline (20,000 samples, central
95%): logistic −.171 to +.012, boosted trees −.163 to +.086, speed change
−.222 to +.046. Eight clips cannot separate these methods, and nothing here
supports a learned forecaster over the one-feature baseline. The learned
models also alarmed on only 3–4% of validation windows, short of the 10%
targeted on the training scores.

## Would acting on a warning help?

An alarm should earn its cost. We test two actions at `t = k+1`, one frame
after a regular keyframe `k`, using the [Stage 8 tables](../README.md#exact-replay-from-tables).
This is an offline control with full-resolution snapping, the FP32 refiner
and **no retries in either arm**. The fixed schedule has 162 YOLO11m calls
on 476 validation frames and scores .80015 IoU, not the retry-enabled live
score.

- **Move a call earlier (same budget).** Move the detection scheduled for
  `k+3` to `k+2`; leave `k+6` untouched. Two passes consider alternating
  opportunities (`k = 6, 12, …` or `k = 3, 9, …`), so each forecast's anchor
  stays unchanged and changed outputs cannot overlap within a pass. Gains
  are divided by `2 × 476` frames.
- **Add a call now (one more call each).** Run the detector synchronously on
  `t` itself. Each addition changes only frames `t` and `t+1` before `k+3`
  re-anchors, so the changes add up exactly. Gains are divided by 476 frames.

Skip `k = 0` because there is no two-step history at `t = 1`. Each alarm
uses the model fitted on all training clips and the 90th percentile of its
training scores. `P(random ≥)` is the share of 20,000 random selections of
the same size from the 146 opportunities that gain at least as much.

| Selection | Move earlier: moves, IoU change | Add a call now: calls, IoU change | P(random ≥) |
|---|---:|---:|---:|
| Every opportunity | 146, −.00796 | 146, +.01348 | |
| Hindsight: only the moves or calls that help | 55, +.00918 | 104, +.02201 | |
| **True speedup labels** | 18, −.00037 | 18, +.00207 | .34 |
| Region flow speed, p90 | 12, −.00039 | 12, **+.00498** | **.013** |
| Change in region flow speed | 13, −.00448 | 13, **+.00504** | **.015** |
| Logistic regression | 6, +.00056 | 6, +.00081 | .30 |
| Boosted trees | 5, +.00019 | 5, +.00013 | .70 |

(P-values are for adding a call. Moving earlier was not significant for any
selection; the best was logistic regression at .13.)

**A perfect acceleration forecast would not have helped.** Moving calls to
the true speedups lost a little, and adding calls there was no better than
random. Whether a fresh detection beats the carried mask depends on whether
propagation is failing, which a speedup does not determine.

**Current motion near the person is the useful signal.** Adding calls at
the region-speed alarms gained .198 summed IoU per call, against .044 for a
random opportunity and .084 for moving from N=3 to N=2 (77 more calls). Treat
it as a lead rather than a result:

- Six of the 12 alarms were on `motocross-jump`, and they supplied 2.21 of
  the 2.37 summed gain. The other six were worth .026 per call, less than a
  random opportunity. The random-selection test ignores this clustering,
  and five selections and two actions were tried.
- It is offline, without retries, and on top of fixed N=3. Anticipate
  already refreshes more often under sustained motion, so the test that
  matters is this trigger on top of Anticipate, at matched calls, live.

[Training and validation scores](scores.csv) · [Opportunities and alarms](decisions.csv) · [Summary](summary.json)

## Reproduce

Build the [Stage 8 tables and caches](../README.md#reproduce) first. Then,
from the repository root (about a minute on one core):

```powershell
$env:PYTHONPATH='.'
.venv-sched\Scripts\python.exe scripts/forecast_motion.py --out runs/forecast_motion
.venv-sched\Scripts\python.exe -m pytest -q tests/test_forecast_motion.py
```

<details>
<summary>Recompute the opportunity table from the local Stage 8 caches</summary>

Run the following Python from the repository root after
[building the replay tables](../README.md#reproduce). Here `t` is zero-based.

```python
import csv
import sys
from keyframe_lab.schedule import Table, score_keys
from scripts.sched_live_check import clips

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    ["clip", "t", "phase", "scheduled_frame", "advanced_frame", "delta_iou_sum", "extra_now_delta"]
)
for name in clips()[1]:
    tab = Table.load(f"runs/sched/tables/{name}.npz")
    keys = list(range(0, tab.T, 3))
    fixed = score_keys(tab, keys).ious
    for k in range(3, tab.T - 3, 3):
        moved = keys.copy()
        moved[moved.index(k + 3)] -= 1
        delta = (score_keys(tab, moved).ious - fixed).sum()
        extra = (score_keys(tab, sorted(keys + [k + 1])).ious - fixed).sum()
        writer.writerow([name, k + 1, (k // 3) % 2, k + 3, k + 2, delta, extra])
```

</details>
