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

RESULTS_PENDING
