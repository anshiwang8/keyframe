# Stage 8: when is a keyframe needed?

> [Live NPU comparison](live/README.md): measured processing time, CPU use and accuracy
> on eight DAVIS validation clips. The offline experiments below measure only IoU and
> detector calls. No energy measurements were made for the learned trigger.

> [30 fps deadline study](deadline/README.md): separate, smaller pre-warp
> policies, bounded detector adoption and foreground motion rescue. Latency
> includes camera backlog, not just model runtime.

> [Forecasting speed increases](forecast/README.md) is a different task:
> predict a change in a person's motion, not the value of a detector call.

The shipped Keyframe pipeline calls YOLO11m on every 3rd frame. A scheduler that calls it
only when the propagated mask is about to go wrong could save calls in calm footage and spend
them where motion or occlusion breaks the flow. Stage 4 (a linear IoU predictor) and Stage 7
(area, motion, residual and flow-consistency thresholds) found no trigger that beat a fixed
N at equal calls. This stage first measures how much *any* scheduler could gain, then tests
learned and label-free schedulers against that ceiling.

## Exact replay from tables

In the Keyframe chain, the mask on a non-key frame depends only on the last keyframe and
the frames since: the chain is warped and snapped step by step, and the refiner corrects
the output without feeding back. So for each clip we tabulate the output at frame k + d
when the last keyframe was k, for every k and every gap d ≤ 24
([`schedule.py`](../../keyframe_lab/schedule.py), [`sched_tables.py`](../../scripts/sched_tables.py)).
Any schedule's per-frame outputs are entries of that table. That allows:

- exact replay of any schedule with the shipped keyframe and retry rules,
- dynamic programming for the best schedule at a given number of calls (an oracle),
- exact decision-level training targets for a learned trigger.

**Parity check.** For all 36 clips, the table replay of N = 2, 3 and 5 with retries
reproduced `EffChained.run` exactly: the same detector calls and the same IoU on every frame
([108 of 108 runs](parity.csv)). The chain is the shipped spec (snap r=8, eps 1e-3 on keyframes and
warps, RefinerLite m288snap FP32 on the CPU, cached YOLO11m INT8 288x512 NPU masks).
Building the tables took 338 s on 8 processes.

All numbers below are frame-weighted IoU against DAVIS person labels. Detector calls per
frame include retries. "Val" is the 8 DAVIS-val clips (476 frames) and "all" is the 36 kept
clips. The refiner was fitted on 28 of the 36, so all-clip numbers are optimistic for every
method alike.

## How much could scheduling gain?

![Oracle headroom](oracle.png)

| At N=3's budget (0.34 calls/frame) | Val IoU | All IoU | Calls to match N=3's IoU (val / all) |
|---|---:|---:|---:|
| Fixed N=3 (shipped) | 0.8035 | 0.7907 | baseline |
| Oracle: best fixed N per clip | 0.809 | 0.804 | 18% / 39% fewer |
| Oracle: placement from agreement with the detector (no labels) | 0.805 | 0.794 | 14% / 25% fewer |
| Oracle: placement from DAVIS labels | 0.837 | 0.834 | 56% / 67% fewer |

([`sched_oracle.py`](../../scripts/sched_oracle.py); oracle rows are interpolated on
their Pareto frontier at 1/3 calls.)

- **The ceiling is real.** With ground truth, keyframes placed well match N=3's accuracy with
  about a third of the calls. With each clip's call count held at N=3's, placement alone adds
  +0.031 (val) and +0.039 (all) IoU.
- **About half of it is not about timing.** Keeping the N=3 schedule but rejecting the
  detections that are worse than the carried mask adds +0.014 (val) and +0.017 (all). The
  label-based oracle partly wins by avoiding frames where the detector is bad, which no
  causal scheduler can see.
- **At N=3 the curve is flat.** From every frame to every 3rd frame, IoU moves only between
  0.791 and 0.796 on all clips: the refined chain is about as accurate as the detector. The
  room for scheduling grows at lower budgets. At 0.1 to 0.2 calls per frame, even the
  label-free oracle beats fixed N by up to 0.05 IoU.

## Label-free rate control: negative

[`sched_rate.py`](../../scripts/sched_rate.py) sets the next gap from the previous segment's
drift, measured as disagreement between the carried mask and the fresh detection at each
keyframe (exponential smoothing across segments, drift modeled as growing with gap^p).
Hyperparameters were chosen on the 28 train clips.

| Clips | IoU change at 1/3 calls | 90% CI (clip bootstrap) | Calls to match N=3's IoU |
|---|---:|---:|---:|
| Val (8) | −0.0084 | −0.0126 to +0.0013 | 19% more |
| All (36) | −0.0026 | −0.0098 to +0.0006 | 9% more |

All 30 settings tried lost 0.004 to 0.015 IoU on the train clips, and the more
smoothing (closer to a fixed rate), the less they lost. Disagreement with the detector is
high both when the chain has drifted and when the detector itself is wrong or flickers. Here
the refined chain is often better than the detector, so the signal calls the detector most
where it helps least.

## Learned triggers: no gain at N=3, fewer calls at low budgets

[`sched_train.py`](../../scripts/sched_train.py) trains gradient-boosted trees (and a
ridge baseline) on the 30 live features in [`schedule.py`](../../keyframe_lab/schedule.py)
to predict the value of calling the detector now, computed exactly from the tables. The
best target is the dynamic-programming advantage of firing now over the best continuation,
with a per-call price λ matched to the operating point (λ = 0.3, about 1/6 calls per frame).
The *label-free* version, which only needs agreement with the detector, was as good as or
better than the version trained on DAVIS labels. Each clip is scored by a model that never
saw it (6-fold cross-validation grouped by clip), and a model trained on the 28 train clips
is also scored on the 8 val clips. Longest gap 16, retries on, monotone in frames since
the keyframe. 90% clip-bootstrap intervals ([`sched_report.py`](../../scripts/sched_report.py)).

![Learned triggers vs fixed N](learned.png)

| Method (36 clips, CV) | IoU change at 1/3 calls | IoU change at 1/6 calls | Calls saved at N=6's IoU |
|---|---:|---:|---:|
| Trees, DP advantage, label-free | +0.002 [−0.003, +0.005] | **+0.010 [+0.001, +0.016]** | **18% [+5%, +24%]** |
| Trees, DP advantage, DAVIS labels | +0.001 [−0.003, +0.004] | +0.007 [−0.007, +0.013] | 8% [+2%, +18%] |
| Ridge, 6-frame gain, DAVIS labels | −0.005 [−0.010, +0.001] | +0.008 [−0.001, +0.017] | 15% [+1%, +25%] |
| Refiner correction since keyframe > τ (one feature) | n/a | +0.008 [−0.002, +0.012] | 10% [+3%, +21%] |
| Global frame difference > τ (Stage 7 style; longest gap 12 run) | −0.034 | −0.031 | worse |

On the 8 val clips the label-free model gave +0.012 [−0.005, +0.029] at 1/6 calls.

- **No scheduler helps at the shipped N=3.** Every method is within ±0.005 of fixed N
  there, which reproduces Stages 4 and 7. The curve is flat and half the oracle's headroom
  is detection quality.
- **Below about 1/4 calls per frame it pays.** A model trained without labels reaches N=6's
  accuracy with about 18% fewer detector calls in cross-validation. This excludes the
  cost of deciding when to call the detector. Fixed N=3 remains the default.
- **It is not a motion detector.** Calls track whether propagation is failing, not raw
  motion (r = 0.20 with log motion per clip). Lost or tiny subjects (`paragliding`,
  `motocross-jump`) get the most calls; fast but smoothly tracked clips (`longboard`,
  `tuk-tuk`, 10 to 12 px per frame) get about as few as slow ones (`hike`, `kite-walk`).
  Motion and frame-difference thresholds are the worst triggers.

![Calls per clip](per_clip_calls.png)

## Accepting or rejecting a detection

The oracle says rejecting bad detections is worth +0.014 to +0.017 at N=3 with no extra
calls. [`sched_accept.py`](../../scripts/sched_accept.py) trains a gate on the same features
plus agreement between the carried mask and the new detection. Trained on DAVIS labels it
adds +0.005 [−0.002, +0.014] (CV) and +0.0025 [−0.001, +0.010] (val) at N=3, about a quarter
of the oracle and not significant. The label-free gate almost never rejects (agreement
with later detections favors accepting). This is the only lever with a positive estimate at
N=3, so it is worth revisiting with more labeled clips.

## Using it

`EffChained` and the live `EffPipeline` accept `trigger="learned"` with
`trigger_model` (a numpy-only `TreeEnsemble`, no scikit-learn at run time), `tau` and `n`
(the longest gap). The refiner output is computed before the decision because it is a
feature, and it is reused as the frame's output. [`tests/test_learned_trigger.py`](../../tests/test_learned_trigger.py)
checks that the offline strategy, the table replay and the live pipeline agree exactly.
The commands below create `models/sched_adv03_agree.npz`
(fit on all 36 clips; the numbers above are cross-validated). For this model, a threshold of
`0.10077275904403642` gave 323 calls in 1,934 training frames at `n=16`. This is a target
rate, not a hard budget. See the [NPU results and frozen configurations](live/README.md)
for the separate 28-clip fit used to evaluate accuracy.

## Reproduce

Start with [installation and detector exports](../../README.md#installation)
and the [Windows ML environment](../laptop.md). That setup creates the
YOLO11x reference caches used only for assigning person IDs. Cache YOLO11m
predictions for all retained frames as well. The CPU research environment
is separate from the NPU runtime. Use matched OpenCV versions for replay;
the measurements used Python 3.11, OpenCV 5.1.0.95, NumPy 2.4.6 and
scikit-learn 1.9.1.

```powershell
$env:PYTHONPATH='.'
py -3.11 -m venv .venv-sched
$py = '.venv-sched\Scripts\python.exe'
& $py -m pip install -e '.[sched,dev]'
$seqs = (Import-Csv docs/stage2/sequences.csv | Where-Object kept -eq 'True').seq
& .venv-npu\Scripts\python.exe scripts/cache_ort.py data/DAVIS weights/yolo11m-seg_288x512_int8_npu.onnx --device npu --seqs $seqs
```

The [deadline study](deadline/README.md#reproduction) only needs the
first command below. The remaining commands reproduce the original
Stage 8 sweep and export its all-clip model for the separate live check.

```powershell
& $py scripts/sched_tables.py data/DAVIS --workers 8            # 6 min, parity check included
& $py scripts/sched_oracle.py                                   # seconds
& $py scripts/sched_rate.py
& $py scripts/sched_train.py --out runs/sched/train_g16m_v2 --gmax 16 --monotone `
    --targets gain3 gain6 adv --lams 0.3 --metrics iou agree --ridge gain6 `
    --feats cum_ref_delta --export hgb:adv0.3:agree
Copy-Item runs/sched/train_g16m_v2/model_hgb_adv0.3_agree.npz models/sched_adv03_agree.npz
& $py scripts/sched_accept.py
& $py scripts/sched_plots.py --run runs/sched/train_g16m_v2
```

[Back to the README](../../README.md)
