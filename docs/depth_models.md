# Monocular depth models for MANA's camera-only mode

MANA's ground reader (`mana_perception.depth`, `depth_node`) reads drops, steps, stairs, ramps and
what stands in the path from a metric depth image and the camera's height and tilt. A monocular
depth model can make that image from a colour camera alone. The phone demo does this already with
Depth Anything V2 Metric Indoor Small (`demo/depth.py`). This page compares the newer models,
including Depth Anything 3, checks each checkpoint's licence, and measures the candidates in
Gazebo against the true depth.

Checked on 8 to 9 December 2026. Every licence below is the one on the model card or in the
repository's LICENSE at that date.

## The models

| Model | Checkpoint (params) | Licence | Metric? | Needs the focal length? | Use in MANA |
|---|---|---|---|---|---|
| Depth Anything 3 Metric Large | `depth-anything/DA3METRIC-LARGE` (0.35 B) | Apache-2.0 | Yes: `focal * output / 300` | Yes (pixels) | Yes |
| Depth Anything 3 Small, Base | `depth-anything/DA3-SMALL` (0.08 B), `DA3-BASE` (0.12 B) | Apache-2.0 | No (depth up to a scale) | Optional | Only with a scale from the floor |
| Depth Anything 3 Mono Large | `depth-anything/DA3MONO-LARGE` (0.35 B) | Apache-2.0 | No (relative, with sky) | No | Not measured |
| Depth Anything 3 Large, Giant, Nested Giant-Large | `DA3-LARGE-1.1`, `DA3-GIANT-1.1`, `DA3NESTED-GIANT-LARGE-1.1` | CC BY-NC 4.0 | Nested: yes | - | Excluded (non-commercial) |
| Depth Anything V2 Metric Indoor / Outdoor Small | `depth-anything/Depth-Anything-V2-Metric-{Indoor,Outdoor}-Small-hf` (24.8 M) | Small: Apache-2.0 per the main README; the metric cards carry no tag (issue #245 open) | Yes (indoor to 20 m, outdoor to 80 m) | No | Yes (the phone demo's) |
| Depth Anything V2 Metric Base, Large | `...-Base-hf`, `...-Large-hf` | CC BY-NC 4.0 per the README | Yes | No | Excluded |
| Video Depth Anything Small (metric) | `depth-anything/Metric-Video-Depth-Anything-Small` (28.4 M) | Apache-2.0 | Yes | No | Yes (the phone demo's `--depth vda`) |
| Video Depth Anything Base, Large | | CC BY-NC 4.0 | | | Excluded |
| MoGe-2 ViT-S, ViT-B (normal) | `Ruicheng/moge-2-vits-normal` (35 M), `moge-2-vitb-normal` (104 M) | MIT (code: MIT, DINOv2 parts Apache-2.0) | Yes | Optional (field of view) | Yes |
| Metric3D v2 ViT-S | `JUGGHM/Metric3D` `metric_depth_vit_small_800k.pth` | Code BSD-2-Clause; the weights state none | Yes (`focal / 1000`) | Yes | Measured, not offered: weights licence unstated |
| UniDepth v2, UniK3D | `lpiccinelli/unidepth-v2-*`, `unik3d-*` | CC BY-NC 4.0 | Yes | Optional | Excluded |
| Depth Pro (Apple) | `apple/DepthPro` | Apple ML research licence (research only) | Yes | No | Excluded; also about 0.3 s a frame on a large GPU |
| MetricAnything | `yjh001/metricanything_student_*` (326 M, 877 M) | Apache-2.0 (repository) | Yes | Depth map: yes | Not measured: too large for the 1.5 GB we may use on the lab's shared GPU |
| Prompt Depth Anything | `depth-anything/prompt-depth-anything-vits` | Apache-2.0 (repository) | Yes | - | Not applicable: it needs a depth sensor's low-resolution depth as a prompt |

Sources: [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) (README: licences
per checkpoint, the metric formula in its FAQ; paper arXiv 2511.10647),
[DA3METRIC-LARGE card](https://huggingface.co/depth-anything/DA3METRIC-LARGE),
[DA3-SMALL card](https://huggingface.co/depth-anything/DA3-SMALL),
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and
[issue #245](https://github.com/DepthAnything/Depth-Anything-V2/issues/245),
[Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything),
[MoGe](https://github.com/microsoft/MoGe), [Metric3D](https://github.com/YvanYin/Metric3D),
[UniDepth](https://github.com/lpiccinelli-eth/UniDepth),
[Depth Pro licence](https://huggingface.co/apple/DepthPro/raw/main/LICENSE),
[MetricAnything](https://github.com/Metric-Anything/metric-anything),
[Prompt Depth Anything](https://github.com/DepthAnything/PromptDA).

What the papers report. These are other people's numbers on their benchmarks, not ours. In the
DA3 paper's metric table (Table 11, δ1 / AbsRel), DA3 Metric reaches 0.963 / 0.070 on NYUv2 and
0.953 / 0.086 on KITTI, against UniDepth v2's 0.968 / 0.064 and 0.968 / 0.076. On ETH3D it leads
(0.917 / 0.104 against 0.863 / 0.152). A 2026 Jetson Orin study (arXiv 2610.27199) measured DA3
Metric Large at 33 ms with FP16 TensorRT, and the lowest metric error of the models it ran
(12.3 % AbsRel on Middlebury, against 29.9 % for DA V2 Small Indoor and 33.3 % for MoGe-2 ViT-S).
Neither tests a camera on a wheelchair, nor what a ground reader makes of the depth: that is what
we measured.

## Measured in Gazebo

### How

- **Frames** (`tools/mono_depth_collect.py`): a probe with a colour camera and a depth camera at
  the same pose, standing where the SAHARA chair would in the campus5 world, with the chair's lens
  (1.2 rad across, 640 x 480). 522 views: every named place both ways, sweeps up to the hazards
  (the tops of five stairs down, the stairwells, the entrance steps, the plaza kerb, the curb cuts,
  the kerb up from the road, the ramps, the glass door, the cables) and 140 random places on the
  level maps. Each view at two mounts: the 3D camera's (`depth_link`: 1.20 m up, 0.6 rad down),
  where camera-only mode puts its colour camera, and the colour camera's (`camera_link`: 1.25 m,
  0.3 rad). A second set of 131 views in low light (the world's sun and ambient light dimmed to
  dusk, the corridor lights on). Gazebo's depth camera gives the true depth; it sees glass.
- **Split** (`tools/mono_depth_eval.py`): by place or sweep, so a sweep is never in both: 136 dev
  frames and 386 test frames a mount. Only the dev frames choose anything (one scale a model and
  mount, below). Every number here is on the test frames.
- **The models** at their own input sizes (V2 518, DA3 504, MoGe-2 its default), in half
  precision on the lab's RTX 4000 Ada. Another user holds most of that GPU, so a model was run on
  the CPU when it did not fit in about 1.3 GB; its time is then the CPU's. DA3's `prediction.depth`
  comes back at the size the network saw (378 x 504 for these 640 x 480 frames, checked on the lab
  with the package), so its focal is taken at that size (`mono_depth.da3_metres`).
- **What MANA reads.** The depth goes through what `depth_node` runs (`depth.read_ground`,
  `structure.find`) at 320 x 240, as `mono_depth_node` sends it. The true depth's reading is the
  reference. An *edge* is a drop or stairs down the true depth reads within 3 m; it counts when
  the model's depth reads a step down (drop, stairs down or curb) no more than 0.3 m farther than
  the truth. A *curb* counts when read as any step. *Flat read as a step*: frames whose true
  ground is flat or a ramp, read as a drop, stairs or a curb (the core slows or stops for
  nothing). *Obstacles*: the nearest thing in the path within 3 m, found in both, and its distance
  error; *false obstacles*: found in the model's depth where the true depth has none.
- **Pixels.** AbsRel, δ1 and RMSE are **pooled over the pixels** of all the test frames, not a
  mean of each frame's (the papers above average per image). *Valid*: the share of true pixels
  (0.1 to 10 m) the model gave a depth for; MoGe-2 masks what it is unsure of, the others give
  every pixel.
- **Scaling.** *raw*: the model's own metres. *held*: what `mono_depth_node` does
  (`mono_depth.Scale`). Each frame is scaled so the floor at the bottom of the picture lies at
  the camera's height, but only when that scale is at most about 5 % below a held one
  (`blind_m / (h + blind_m)`: lower ground than that under the camera may be an edge) or 15 %
  above it; otherwise the held one is kept, so a kerb or the top of stairs under the camera still
  reads as a drop. The held scale follows only the frames it takes, and is learned again only when
  10 frames in a row disagree one way (downwards, only while the chair travels 1 m through them).
  In these stills it starts at the dev frames' median and runs over each place, and over each
  sweep from its farthest view to its nearest, as the chair would drive up to the hazard.
  *frame*: each frame's own floor scale always: the least noise, but a drop under the camera is
  scaled away, so it is shown only for comparison.
- **The numbers** come from `tools/mono_depth_eval.py table` on the scores committed in
  `docs/results/depth_models/{day,night}/<model>.json.gz` (one row a frame and mount): `--md
  held` prints a row of the tables below, and without `--md` it prints all the counts, among them
  the ones quoted in the text (`ramp_as_step_*`, `far_stairs_down_as_ramp`).

### Results

The 3D camera's mount, test frames (the true depth reads 38 edges, 62 curbs, 271 flat or ramp
frames, 114 obstacles). Time: the model alone (with its resizing), median. AbsRel by the true
depth's range, pooled over pixels.

| Model | ms | GPU MB | AbsRel 0.1-2 m | AbsRel 2-5 m | δ1 0.1-10 m | Valid | Flat read as a step | Edges in time | Curbs | Obstacles found | Obstacle error (median) | False obstacles |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *raw (metric models)* | | | | | | | | | | | | |
| DA V2 Metric Indoor Small | 23 | 120 | 0.433 | 0.235 | 0.58 | 100 % | 204/271 (75 %) | 29/38 | 42/62 | 93/114 | 0.42 m | 96/272 |
| DA V2 Metric Outdoor Small | 18 | 120 | 4.032 | 3.633 | 0.00 | 100 % | 271/271 (100 %) | 38/38 | 62/62 | 51/114 | 1.42 m | 120/272 |
| MoGe-2 ViT-S | 82 | 1153 | 21.871 | 0.399 | 0.29 | 94 % | 234/271 (86 %) | 36/38 | 53/62 | 78/114 | 0.29 m | 13/272 |
| MoGe-2 ViT-B | 8183 (CPU) | - | 22.422 | 0.346 | 0.40 | 96 % | 227/271 (84 %) | 37/38 | 57/62 | 78/114 | 0.17 m | 15/272 |
| **DA3 Metric Large** | 51 | 919 | **0.168** | **0.105** | **0.84** | 100 % | 192/271 (71 %) | 27/38 | 36/62 | 101/114 | 0.21 m | 37/272 |
| *held (camera-only mode)* | | | | | | | | | | | | |
| DA V2 Metric Indoor Small | | | 0.287 | 0.166 | 0.68 | 100 % | 151/271 (56 %) | 19/38 | 34/62 | 103/114 | 0.23 m | 94/272 |
| DA V2 Metric Outdoor Small | | | 0.344 | 0.264 | 0.64 | 100 % | 206/271 (76 %) | 25/38 | 32/62 | 102/114 | 0.53 m | 163/272 |
| DA3 Small (relative) | 48 | 230 | 0.327 | 0.147 | 0.68 | 100 % | 164/271 (61 %) | 21/38 | 30/62 | 100/114 | 0.30 m | 55/272 |
| MoGe-2 ViT-S | | | 16.529 | 0.183 | 0.69 | 94 % | 106/271 (39 %) | 22/38 | 12/62 | 90/114 | 0.19 m | 19/272 |
| MoGe-2 ViT-B | | | 18.415 | 0.199 | 0.64 | 96 % | 113/271 (42 %) | 32/38 | 20/62 | 85/114 | 0.14 m | 22/272 |
| **DA3 Metric Large** | | | **0.162** | **0.143** | **0.85** | 100 % | **77/271 (28 %)** | 17/38 | 22/62 | 93/114 | **0.12 m** | 29/272 |
| *frame (not safe, for comparison)* | | | | | | | | | | | | |
| DA V2 Metric Indoor Small | | | 0.188 | 0.120 | 0.86 | 100 % | 56/271 (21 %) | 9/38 | 18/62 | 104/114 | 0.15 m | 129/272 |
| DA3 Metric Large | | | 0.143 | 0.117 | 0.91 | 100 % | 13/271 (5 %) | 12/38 | 18/62 | 100/114 | 0.09 m | 26/272 |

DA3 Small has no metres of its own, so it has no raw row. MoGe-2's AbsRel within 2 m is not
comparable: pooled over pixels, a few frames where it puts the near floor many times too far
dominate it, while about two thirds of its pixels are within 25 % (δ1). Not measured: Metric3D v2
ViT-S (its
code needs mmcv, not installed on the lab PC) and Video Depth Anything (its streaming code needs a
C compiler for Triton, which the lab PC does not have).

Time on the CPU (4 threads, the lab PC busy with other jobs: load about 50 on 28 cores): V2 Small
0.75 s a frame, DA3 Metric Large 25 s. DA3 needs the GPU.

Low light (dusk, 131 views, the same mount, 104 test frames: 7 edges, 21 curbs, 66 flat, 40
obstacles), held:

| Model | AbsRel 0.1-2 m | δ1 | Flat read as a step | Edges in time | Curbs | Obstacles found | Obstacle error | False obstacles |
|---|---|---|---|---|---|---|---|---|
| DA V2 Metric Indoor Small | 0.306 | 0.54 | 29/66 (44 %) | 3/7 | 19/21 | 34/40 | 0.24 m | 27/64 |
| DA3 Small (relative) | 0.773 | 0.57 | 41/66 (62 %) | 4/7 | 9/21 | 38/40 | 0.16 m | 16/64 |
| MoGe-2 ViT-S | 10.512 | 0.54 | 38/66 (58 %) | 7/7 | 12/21 | 34/40 | 0.09 m | 13/64 |
| **DA3 Metric Large** | 0.233 | 0.81 | **16/66 (24 %)** | 2/7 | 5/21 | 35/40 | 0.09 m | 14/64 |

### What the numbers say

- **Depth Anything 3 Metric Large is the best of the models we may use.** In its own metres its
  depth error within 2 m is less than half V2 Small's (AbsRel 0.168 against 0.433, δ1 0.84
  against 0.58). Held to the floor as the node holds it, it reads flat floor as a step in 28 % of
  frames, the fewest (V2 Small 56 %, MoGe-2 S 39 %, MoGe-2 B 42 %), with the smallest obstacle
  error held (0.12 m; V2 Small 0.23 m) and under a third of V2 Small's false obstacles (29
  against 94). The others read more edges in time (V2 Small 19, MoGe-2 B 32 of 38 against 17),
  but only with more flat frames read as steps. At dusk DA3 still reads the fewest flat frames as
  a step (24 % against 44 % to 62 %). It costs about 0.9 GB of GPU memory and 51 ms a frame on
  the lab's GPU; V2 Small 120 MB and 23 ms.
- **No monocular model reads the ground as the 3D camera does.** The ground reader finds a step
  as a 4 cm change in height between 5 cm bins; a 10 % depth error at 2 m is about 10 cm of height.
  Even DA3 Metric Large, held to the floor, reads 17 of 38 edges in time and 22 of 62 curbs. Its
  depth smooths a step into a slope: of the 18 frames with stairs down more than 0.5 m ahead it
  read 11 as a ramp. For the core a ramp only slows the chair ("Ramp ahead, slowing down"). So
  camera-only mode can stand in for the 3D camera's obstacles, not for its drops: MANA keeps the
  3D camera for the ground. Taking every ramp the camera reads for a step does not fix it: held,
  DA3 would then catch 35 of 38 edges but stop on 191 of 271 flat frames.
- **The one-sided hold costs false steps and buys the drop under the camera.** With the 15 %
  gate both ways (before the review of #412) DA3 read 17 % of flat frames as steps, but a kerb up
  to about 0.21 m under the camera was scaled away. Holding the scale within 5 % below makes the
  model's own frame-to-frame scale noise read as lower ground more often (28 %), and keeps that
  kerb a step (`tests/test_mono_depth.py`).
- **Scaling to the floor matters more than the model's own metres.** The relative DA3 Small and
  the outdoor V2 (four times too far indoors) are useless raw and close to the others once held to
  the floor; the floor scale is what the phone demo learned first (`demo/depth.py`, #131).
- **The colour camera as mounted cannot be read at all.** At `camera_link` (0.3 rad down) the
  nearest floor in view is 1.25 m ahead, past the reader's 1.2 m for the nearest ground, so even
  the true depth reads "unknown" on level floor (`--mount cam` in the scores of V2 and DA3 Small).
  That is why camera-only mode puts its colour camera in the 3D camera's place.

### MANA's stops in the campus world

`tools/mono_depth_stops.py`: the SAHARA chair with MANA in the campus5 world
(`sahara_campus.launch.py`), the user holding the joystick straight ahead at 0.8 m/s, MANA's gate
deciding. Where the chair's front (the footrest) stopped, short of the edge or of the person (their
0.25 m radius). One run each; the true depth is the front 3D camera's, camera-only mode is
`depth:=mono` with the model named. Each run's record is in
`docs/results/depth_models/stops/<scenario>_<depth>.json` (`margin_m`, `travelled_m`, what MANA
said); `v1_` are the runs with the scale's first gate, 15 % both ways, before the review of #412,
and `v0_` the first ones of all, with the front reader's floor noise still Gazebo's zero. The
quotes are what MANA said most in each run.

| Run | True depth (3D camera) | DA3 Metric Large, first gate (`v1_`) | DA V2 Small, one-sided gate | DA V2 Small, first gate (`v1_`) |
|---|---|---|---|---|
| Plaza kerb, 0.15 m down | stopped 0.58 m short ("Step ahead, stopping") | stopped 0.85 m short ("Obstacle ahead, stopping") | did not move ("Something on the floor ahead", once "Drop ahead") | did not move ("Something on the floor ahead") |
| Entrance steps, two down | stopped 0.56 m short ("Stairs down ahead, stopping") | **footrest 0.24 m past the edge**, wheels still on the top: "Ramp ahead, slowing down" all the way, never a stop | stopped 1.57 m short ("Obstacle ahead, stopping") | stopped 0.81 m short ("Obstacle ahead, stopping") |
| Stairs down, 1.33 m from the edge | did not move ("Stairs down ahead, stopping") | did not move | did not move | did not move |
| A person 4 m ahead | stopped 0.80 m short | stopped 0.79 m short | did not move ("Step ahead" and "Obstacle ahead", 4 times each) | stopped 3.50 m short |

DA3 Metric Large with the one-sided gate could not be run. On each of five tries (all at the kerb:
four with Gazebo on the GPU, one with Gazebo rendering on the CPU to leave DA3 the GPU) another
user's jobs had left the GPU too little memory and the model failed again and again (11 to 21 lines
"depth model failed" a run; the node logs at most one every 5 s, so that is not a count of
frames). Two of those tries were stopped before their end and left no record; the three others
are `oom_kerb_mono_da3b_*.json`, and every try is listed with its gate and rendering in
`oom_tries.json`. Those runs say something too, and so do three like them with the first gate
(`v1_oom_*.json`: one where the node died, before it skipped failed frames). With no depth from
the camera the core said "Waiting for the ground sensors (1 of 2 up: the camera)" (first gate) or
"Cannot see the ground ahead" (one-sided), and only slowed: the chair crept on until its footrest
was 0.24 to 0.25 m past the kerb (five runs: two with the first gate, three with the one-sided),
and in one run (first gate) past the steps. That is the core's rule for a missing 3D camera (slow,
not stop: `depth_required`), and in camera-only mode it is the one ground sensor that sees a drop.
The first DA V2 runs (`v0_`), with the reader's floor noise left at Gazebo's zero, never moved (at
the kerb: "Something low across the path, no way round"); the launch now gives the reader a real
camera's noise in camera-only mode.

So with DA3 Metric Large camera-only mode stopped for a person as the 3D camera does (0.79 m
against 0.80 m) and for the kerb (earlier, as an obstacle), but drove to the edge of the entrance
steps, as the frames said it would: the steps read as a ramp. That run had the first gate. The
one-sided gate changes the scale of the whole frame, so it changes what is read ahead too (DA3's
flat frames read as a step, 17 % with the first gate and 28 % with it); but on the frames it did
not change how the stairs down were read: DA3 read 11 of 18 far stairs-down frames as a ramp with
either gate. So the one-sided gate would be expected to read the steps as a ramp too; the run was
not repeated, so that is a prediction. With V2 Small it hardly moves, more so with the one-sided
gate.

## Camera-only mode

```bash
ros2 launch mana_sim sahara_campus.launch.py world:=campus5 depth:=mono \
  depth_path:=<depth_anything_3 and its packages> torch_path:=<torch> \
  depth_weights:=<DA3METRIC-LARGE folder, or the Hugging Face id offline>
```

The front 3D camera is replaced by a colour camera at its mount (the URDF's `mono_rgb`, on
`/mono/image`), and `mana_perception mono_depth_node` publishes its depth on `/depth/image` and
`/depth/camera_info`, which the front reader already reads: nothing after it changes. For the
core it is still the one 3D camera's report (source `DEPTH_CAMERA`), so the two-sensor rules
hold as before. `depth_model:=dav2-indoor-s` runs the phone demo's model instead (120 MB, no
`depth_anything_3` needed).

On the lab PC the model's code is in `~/g3_models` (DA3 from its GitHub repository with only the
packages inference needs, `stubs/` for two it imports for export only) and its weights in
`~/g3_models/hf`.

## The phone demo

`python -m demo.server --depth da3-metric-l` uses Depth Anything 3 Metric Large through the same
`mana_perception.mono_depth`. Depth Anything V2 Small stays the default: DA3 needs a GPU (it ran
on the lab's, not on a laptop CPU), and on the phone demo the depth's ground is not sent to the
core by default anyway (`demo/README.md`); what DA3 improves there is the distance to what is in
the path.
