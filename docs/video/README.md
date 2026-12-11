# Rendering the videos

`scripts/render_video.py` replays strategies from the mask caches through the same
call-counting oracle as the evaluation, so each video shows exactly what was scored. No model
runs here; only DIS flow is computed (seconds per clip).

The README videos use the Stage 7 laptop setup (`--preset npu`, the default):

| Panel | Masks from | ms/frame shown | mJ/frame shown |
|---|---|---|---|
| YOLO11n every frame, CPU | `yolo11n-seg.npz` | 35.9 (laptop, plugged in) | 977 (live, battery) |
| YOLO11m INT8 every frame, NPU, 288x512 | `yolo11m-seg_288x512_int8_npu@npu.npz` | 33 (live latency p50) | 309 |
| Keyframe: YOLO11m INT8 every 3rd frame + DIS ultrafast in the mask's box + edge snap + refiner, NPU, 288x512 | same cache, replayed through `keyframe_lab.eff:EffChained` | 33 on keyframes, 4.3 between (3.7 CPU flow + snap, 0.6 NPU refiner) | 234 (live, battery) |

The ms come from `docs/eff/energy.json`, `docs/eff/offline.csv` and `docs/eff/refiner_npu.json`,
the energy from `docs/eff/energy.json` (one battery session). The video replays the refiner's
FP32 ONNX copy on the CPU; the live runs used its INT8 copy on the NPU. Energy is a flat per-frame average, so the energy graph is a
straight line per panel. The IoU in each video is computed from the cached masks against the
DAVIS labels, and matches the per-clip numbers in [`docs/npu/per_clip.csv`](../npu/per_clip.csv)
for the every-frame panels.

Clip choice: `motocross-jump` and `bike-packing` are clips where the small model loses
people; `parkour` and `tennis` are clips where it's as good as or slightly better than the
NPU model. The GIF in the README shows `motocross-jump` and `parkour`, then `soccerball`. Per-clip IoU for all 36 clips
is in `per_clip.csv`.

## Commands

The NPU mask caches come from the laptop (`scripts/cache_ort.py ... --device npu`), the
others from `scripts/cache_davis.py` (soccer ball: `--target ball`, own root `runs/davis_ball`).

```bash
python scripts/cache_ort.py data/DAVIS weights/yolo11m-seg_384x640_int8_npu.onnx weights/yolo11m-seg_288x512_int8_npu.onnx \
    --device npu --seqs motocross-jump parkour bike-packing tennis
python scripts/render_video.py --seq motocross-jump parkour bike-packing tennis \
    --out docs/video/keyframe.mp4 --gif docs/video/keyframe.gif --gif-seqs motocross-jump parkour --gif-width 880 --gif-fps 8
python scripts/render_video.py --davis data/DAVIS_ball --cache-root runs/davis_ball --seq soccerball --gt all \
    --out docs/video/soccerball.mp4 --gif docs/video/soccerball.gif --gif-width 1000 --gif-fps 8
```

The README GIF is the person GIF followed by the soccer ball GIF, re-paletted together to stay
under 10 MB:

```bash
python scripts/render_video.py --seq motocross-jump parkour --out /tmp/p.mp4 --gif /tmp/p.gif --gif-seqs motocross-jump parkour --gif-width 880 --gif-fps 8
python scripts/render_video.py --davis data/DAVIS_ball --cache-root runs/davis_ball --seq soccerball --gt all --out /tmp/s.mp4 --gif /tmp/s.gif --gif-width 880 --gif-fps 8
ffmpeg -i /tmp/p.gif -i /tmp/s.gif -filter_complex "[0:v][1:v]concat=n=2:v=1[c];[c]split[a][b];[a]palettegen=max_colors=64:stats_mode=full[pal];[b][pal]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" -loop 0 docs/video/keyframe.gif
```

Each run also writes a `.json` next to the mp4 with every panel's mean IoU, ms/frame (split
by call type), worst-frame ms and mJ/frame per clip.

## Custom panels

Panels are strategy specs, `NAME [key=value ...] [flow=PRESET[@scale]] [label='...']`, so a
new config plugs in without editing the script. NAME is `heavy`, `tiny`, `hold_last`,
`warp_chained`, `warp_straight`, `late_hold_last`, `catchup_chained`, `catchup_straight`, or
`module:Class` for any class with a `run(oracle)` method:

```bash
python scripts/render_video.py --preset cpu --seq parkour \
    --panel "heavy" --panel "tiny" \
    --panel "warp_chained n=8 flow=fast@0.5 label='Keyframe + cheap flow'" \
    --panel "hold_last n=8 label='Big every 8th, no warp'"
```

Per-panel options: `cache=NAME` takes keyframes from `runs/davis/<seq>/NAME.npz` instead of
the big model, `key_ms=` bills each keyframe call at that cost, `cheap_ms=` bills each
non-key frame at a flat measured cost (for strategies timed end to end, like
`keyframe_lab.lean:LeanChained`), `mj=` adds energy per frame, and `short=` sets the legend
name. `--preset cpu` gives the Stage 5 cloud panels (big model, small model, YOLO11m INT8 on
the CPU every 3rd frame), billed from `docs/bench/bench.json`. Up to four panels get their
own palette color.

[Back to the README](../../README.md)
