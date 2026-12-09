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
- **The models** at their own input sizes (V2 518, DA3 504, MoGe-2 its default, Metric3D
  616 x 1064), in half precision on the lab's RTX 4000 Ada. Another user holds most of that GPU,
  so a model was run on the CPU when it did not fit in about 1.3 GB; its time is then not given.
- **What MANA reads.** The depth goes through what `depth_node` runs (`depth.read_ground`,
  `structure.find`) at 320 x 240, as `mono_depth_node` sends it. The true depth's reading is the
  reference. An *edge* is a drop or stairs down the true depth reads within 3 m; it counts when
  the model's depth reads a step down (drop, stairs down or curb) no more than 0.3 m farther than
  the truth. A *curb* counts when read as any step. *Flat read as a step*: frames whose true
  ground is flat or a ramp, read as a drop, stairs or a curb (the core slows or stops for
  nothing). *Obstacles*: the nearest thing in the path within 3 m, found in both, and its distance
  error; *false obstacles*: found in the model's depth where the true depth has none.
- **Scaling.** *raw*: the model's own metres. *held* (what `mono_depth_node` does): each frame is
  scaled so the floor at the bottom of the picture lies at the camera's height, but only when that
  scale is within 15 % of a held one; otherwise the held one is kept, so lower ground under the
  camera (a kerb, the top of stairs) still reads as a drop (`mono_depth.gated`). In these stills
  the held scale is the dev frames' median. *frame*: each frame's own floor scale always: the
  least noise, but a drop under the camera is scaled away, so it is shown only for comparison.

### Results

The 3D camera's mount, test frames (the true depth reads 38 edges, 62 curbs, 271 flat or ramp
frames, 114 obstacles). Time: the model alone, median, on the GPU. AbsRel by the true depth's
range.

| Model | ms | GPU MB | AbsRel 0.1-2 m | AbsRel 2-5 m | δ1 0.1-10 m | Flat read as a step | Edges in time | Curbs | Obstacles found | Obstacle error (median) | False obstacles |
|---|---|---|---|---|---|---|---|---|---|---|---|
| *raw* | | | | | | | | | | | |
| DA V2 Metric Indoor Small | 23 | 120 | 0.433 | 0.235 | 0.58 | 204/271 (75 %) | 29/38 | 42/62 | 93/114 | 0.42 m | 96/272 |
| DA V2 Metric Outdoor Small | 18 | 120 | 4.032 | 3.633 | 0.00 | 271/271 (100 %) | 38/38 | 62/62 | 51/114 | 1.42 m | 120/272 |
| DA3 Small (relative) | 48 | 230 | 0.572 | 0.619 | 0.02 | 111/271 (41 %) | 0/38 | 27/62 | 109/114 | 1.00 m | 163/272 |
| **DA3 Metric Large** | 51 | 919 | **0.168** | **0.105** | **0.84** | 192/271 (71 %) | 27/38 | 36/62 | 101/114 | 0.21 m | 37/272 |
| *held (camera-only mode)* | | | | | | | | | | | |
| DA V2 Metric Indoor Small | | | 0.269 | 0.158 | 0.68 | 127/271 (47 %) | 19/38 | 26/62 | 102/114 | 0.15 m | 103/272 |
| DA V2 Metric Outdoor Small | | | 0.320 | 0.262 | 0.65 | 84/271 (31 %) | 2/38 | 34/62 | 105/114 | 0.76 m | 199/272 |
| DA3 Small (relative) | | | 0.316 | 0.155 | 0.66 | 110/271 (41 %) | 12/38 | 16/62 | 101/114 | 0.28 m | 58/272 |
| **DA3 Metric Large** | | | **0.143** | **0.122** | **0.87** | **47/271 (17 %)** | 14/38 | 20/62 | 101/114 | **0.12 m** | **30/272** |
| *frame (not safe, for comparison)* | | | | | | | | | | | |
| DA V2 Metric Indoor Small | | | 0.188 | 0.120 | 0.86 | 56/271 (21 %) | 9/38 | 18/62 | 104/114 | 0.15 m | 129/272 |
| DA3 Metric Large | | | 0.143 | 0.117 | 0.91 | 13/271 (5 %) | 12/38 | 18/62 | 100/114 | 0.09 m | 26/272 |

MoGe-2 ViT-S (MIT, 82 ms, 1.15 GB), the same frames: raw 0.399 AbsRel at 2-5 m and δ1 0.29;
held, flat read as a step 68/271 (25 %), edges in time 17/38, curbs 9/62, obstacles 91/114 at
0.17 m, false obstacles 19/272. Its pooled AbsRel within 2 m (16.5 held) is not comparable: a few
frames where it puts the near floor many times too far dominate it, while on most frames it is
within 15 % (δ1 0.72). Not measured: MoGe-2 ViT-B and Metric3D v2 ViT-S did not fit beside the
other jobs on the GPU and were still running on the CPU when this was written; Video Depth
Anything's streaming code needs a C compiler (Triton) the lab PC does not have.

Time on the CPU (4 threads, the lab PC busy with other jobs: load about 50 on 28 cores): V2 Small
0.75 s a frame, DA3 Metric Large 25 s. DA3 needs the GPU.

Low light (dusk, 131 views, the same mount, test frames: 7 edges, 21 curbs, 66 flat, 40
obstacles):

| Model | AbsRel 0.1-2 m (raw) | δ1 (raw) | Flat read as a step (held) | Edges in time (held) | Obstacles found (held) | Obstacle error | False obstacles |
|---|---|---|---|---|---|---|---|
| DA V2 Metric Indoor Small | 0.456 | 0.50 | 24/66 (36 %) | 3/7 | 35/40 | 0.08 m | 28/64 |
| DA3 Small (relative) | 0.670 | 0.03 | 31/66 (47 %) | 4/7 | 38/40 | 0.16 m | 16/64 |
| **DA3 Metric Large** | 0.231 | 0.80 | 11/66 (17 %) | 1/7 | 37/40 | 0.09 m | 15/64 |

### What the numbers say

- **Depth Anything 3 Metric Large is the best of the models we may use.** In its own metres its
  error is less than half V2 Small's (AbsRel 0.17 against 0.43 within 2 m, δ1 0.84 against 0.58).
  Held to the floor it reads flat floor as a step in 17 % of frames (V2 Small 47 %, MoGe-2 S
  25 %), finds about as many obstacles as V2 Small (101 and 102 of 114) with a smaller error
  (0.12 m against 0.15 m), and sees under a third of V2 Small's false obstacles (30 against 103;
  MoGe-2 S 19). V2 Small and MoGe-2 S read a few more edges in time (19 and 17 of 38 against 14),
  but only with many more flat frames read as steps. At dusk DA3 still reads the fewest flat frames as a step (17 %
  against 36 %). It costs about 0.9 GB of GPU memory and 30 ms a frame for the network (51 ms with
  the resizing); V2 Small 120 MB and 23 ms.
- **No monocular model reads the ground as the 3D camera does.** The ground reader finds a step
  as a 4 cm change in height between 5 cm bins; a 10 % depth error at 2 m is about 10 cm of height.
  Even DA3 Metric Large, held to the floor, reads 14 of 38 edges in time and 20 of 62 curbs. Its
  depth smooths a step into a slope: of 18 frames with stairs down more than 0.5 m ahead it read
  11 as a ramp, and 27 of the 62 curbs too. For the core a ramp only slows the chair ("Ramp
  ahead, slowing down"). So camera-only mode can stand in for the 3D camera's obstacles, not for
  its drops: MANA keeps the 3D camera for the ground, and a camera-only device has to treat a
  "ramp" from the camera at an edge with care. Taking every ramp the camera reads for a step does
  not fix it: on the test frames DA3 would then catch 34 of 38 edges but stop on 153 of 271 flat
  frames (56 %).
- **Scaling to the floor matters more than the model's own metres.** The relative DA3 Small and
  the outdoor V2 (four times too far indoors) are useless raw and close to the others once held to
  the floor; the floor scale is what the phone demo learned first (`demo/depth.py`, #131).
- **The colour camera as mounted cannot be read at all.** At `camera_link` (0.3 rad down) the
  nearest floor in view is 1.25 m ahead, past the reader's 1.2 m for the nearest ground, so even
  the true depth reads "unknown" on level floor. That is why camera-only mode puts its colour
  camera in the 3D camera's place.

### MANA's stops in the campus world

`tools/mono_depth_stops.py`: the SAHARA chair with MANA in the campus5 world
(`sahara_campus.launch.py`), the user holding the joystick straight ahead at 0.8 m/s, MANA's gate
deciding. Where the chair's front (the footrest) stopped, short of the edge or of the person (their
0.25 m radius). One run each; the true depth is the front 3D camera's, camera-only mode is
`depth:=mono` with the model named (held scaling).

| Run | True depth (3D camera) | DA3 Metric Large | DA V2 Metric Indoor Small |
|---|---|---|---|
| Plaza kerb, 0.15 m down | stopped 0.58 m short ("Step ahead, stopping") | stopped 0.85 m short ("Obstacle ahead, stopping"; "Ramp ahead" before) | did not move: "Something on the floor ahead" from the start |
| Entrance steps, two down | stopped 0.56 m short ("Stairs down ahead, stopping") | **footrest 0.24 m past the edge**, wheels still on the top: read as a ramp ("Ramp ahead, slowing down" all the way), slowed to 0.3 m/s, the core never stopped it; it came to rest there | stopped 0.81 m short ("Obstacle ahead, stopping") |
| Stairs down, 1.33 m from the edge | did not move ("Stairs down ahead, stopping") | did not move ("Obstacle ahead", "Way ahead blocked") | did not move ("Way ahead blocked") |
| A person 4 m ahead | stopped 0.80 m short | stopped 0.79 m short | stopped 3.50 m short (moved 0.25 m) |

Two runs that failed on the lab's shared GPU say something too. When DA3 found no room on the
GPU (Gazebo and another user's job beside it), the node first died and then, once it skipped such
frames, sent no depth: the core said "Waiting for the ground sensors (1 of 2 up: the camera),
slowing down" and the chair crept on at reduced speed until its footrest was 0.24 m past the
kerb, and in another run past the steps. That is the core's rule for a missing 3D camera (slow,
not stop: `depth_required`), and with camera-only mode it is the one ground sensor that sees a
drop. The first DA V2 runs, with the reader's floor noise left at Gazebo's zero, never moved
("Something low across the path"); the launch now gives the reader a real camera's noise in
camera-only mode.

So: with DA3 Metric Large camera-only mode stops for a person as the 3D camera does (0.79 m
against 0.80 m) and for the kerb (earlier, as an obstacle), but drove to the edge of the entrance
steps, as the frames said it would: the steps read as a ramp. With V2 Small it hardly moves.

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
