# Datasets

The datasets the MANA models are trained and tested on: where each one comes from, its licence, its size, and the split we use. None of the data is kept in git, except six SANPO test frames, scaled down with boxes drawn on them, in `docs/failures/` as pictures of the detector's failures (#51; CC BY 4.0, credited there). One script fetches all of it into `datasets/` (git ignores that folder):

```bash
tools/fetch_datasets.sh            # every dataset
tools/fetch_datasets.sh --list     # names, sizes and which one needs a login
tools/fetch_datasets.sh coco speech
MANA_DATA=/mnt/big/mana tools/fetch_datasets.sh   # put the data somewhere else
```

A dataset that is already on disk is skipped, and a stopped download picks up where it left off. Every archive is checked before it is unpacked (the CRC of each zip member, the gzip stream, and Zenodo's MD5 for UrbanSound8K), so a cut-off download is never used, and a failed dataset is not marked done. Only StairNet needs a manual step (see below). The full licence list is in [`NOTICE`](../NOTICE).

| Dataset | Used for | Licence | Size we fetch | How |
|---|---|---|---|---|
| [StairNet](#stairnet) | MobileNetV2 ground classifier (#38) | Not stated by the authors; access through IEEE DataPort | 92 GB zip, about 515,000 images | Manual download, then the script unpacks it |
| [SANPO](#sanpo) | YOLO26s and YOLOv8s fine-tuning, YOLOE-26 zero-shot test (#49) | CC BY 4.0 | About 3 GB, 890 frames (a subset) | Automatic |
| [COCO 2017 val](#coco) | Check of the pretrained COCO detector (YOLO26n) | Annotations CC BY 4.0; images under their Flickr licences | 1.1 GB, 5,000 images | Automatic |
| [Speech Commands v2](#speech-commands-v2) | BC-ResNet-8 command words (#46) | CC BY 4.0 | 2.4 GB, 105,829 clips | Automatic |
| [UrbanSound8K](#urbansound8k) | EfficientAT-mn10 siren and horn detection (#47) | CC BY-NC 4.0 (non-commercial) | 6.0 GB, 8,732 clips | Automatic |
| [Office Localization](#office-localization-wi-fi-csi) | Wi-Fi sensing: people and their zone from ESP32 CSI (#194) | CC BY 4.0 | About 950 MB, 11 sessions | `tools/wifi_csi.py --fetch` |
| [Mendeley RGB-D stairs](#mendeley-rgb-d-stairs) | Extra training frames for the stairs segmenter `rgb_mend_s2.pt` (#296), one of the two stairs weights of the chair's cameras | CC BY 4.0 (Mendeley Data); the upstream paper's licence not checked | About 2,900 frames (48 blocks of 60) | `tools/prep_mendeley_stairs.py` |

EfficientAT-mn10 starts from the authors' weights, which are already trained on AudioSet, so we do not download AudioSet. We only test on UrbanSound8K: both models are used as they come, with no fine-tuning (#183), and its licence (CC BY-NC 4.0) keeps it to non-commercial use.

## StairNet

- **Source:** Kurbis, Kuzmenko, Ivanyuk-Skulskiy, Mihailidis and Laschowski, *StairNet: visual recognition of stairs for human–robot locomotion*, BioMedical Engineering OnLine 23:20, 2024. Data on [IEEE DataPort](https://ieee-dataport.org/documents/stairnet-computer-vision-dataset-stair-recognition), DOI 10.21227/12jm-e336.
- **Access:** the download needs an IEEE DataPort subscription. IEEE student members have one, and the university library may too. Log in, download `StairNet.zip` (91.96 GB) and the ReadMe, put the zip at `datasets/downloads/StairNet.zip`, then run `tools/fetch_datasets.sh stairnet` to unpack it into `datasets/stairnet/`.
- **Licence:** the DataPort page and the paper do not name a licence for the data (the paper itself is CC BY 4.0). We use it for academic research only, cite the paper, and never put the images in this repository or in a release.
- **Contents:** about 515,000 egocentric images from a chest-mounted phone, 1280 × 720 at 5 frames per second, indoors and outdoors, taken from the ExoNet dataset and relabelled. Four classes, very unbalanced:

  | Class | Meaning | Share of images | MANA ground type |
  |---|---|---|---|
  | LG | level ground | about 86 % | flat |
  | LG-IS | level ground, stairs coming up ahead | about 3 % | stairs |
  | IS | on incline stairs (going up) | about 9 % | stairs |
  | IS-LG | top of the stairs: the landing is in view, the last steps are still ahead | about 2 % | stairs |

  These are the demo's `STAIR_CLASSES` (`level`, `to_stairs`, `stairs`, `to_level`) in `demo/vision.py`, in the same order. The classifier keeps all four classes; only LG means flat ground. IS-LG still has steps between the chair and the landing (the paper's Table 1 needs "the horizontal face of the last step prior to level ground" in view), so it is reported as stairs. Going back to wheels is not the classifier's call anyway: the core waits until the IMU says the chair is level. `stair_ground()` maps it so (#38).
- **Split:** the dataset has no fixed split. The authors found that a random split of frames leaks near-identical neighbouring frames into the test set (98.4 % test accuracy for MobileNetV2 with a random split, in the "Baseline model" section and Table 2 of Kurbis et al. 2024; 97.2 % when retested on a split by video, in the Discussion, after Table 3). We split **by video**: 70 % of the videos for training, 15 % for validation and 15 % for testing, with a fixed seed. The training script for #38 writes the exact list of videos in each part next to the model, so the split can be repeated.
- **Limits:** StairNet has only stairs going **up** and has no ramps. Stairs going down, drops and ramps come from the 3D camera (#39), not from this classifier.

## SANPO

- **Source:** Waghmare et al., *SANPO: A Scene Understanding, Accessibility, Navigation, Pathfinding, Obstacle Avoidance Dataset*, arXiv:2309.12172, 2023. Data in the public Google Cloud bucket `gs://gresearch/sanpo_dataset/v0`, [code and documentation](https://github.com/google-research-datasets/sanpo_dataset).
- **Licence:** CC BY 4.0. Faces and number plates are already blurred by the authors.
- **Contents:** SANPO-Real has 701 walking sessions filmed from a chest camera and a head camera (stereo pairs, 2208 × 1242 PNG frames), with depth maps and segmentation masks on the left image (in the sessions we checked, only one of the two cameras has masks). SANPO-Synthetic adds 113,000 rendered frames. The whole dataset is about 6 TB.
- **What we fetch:** `tools/fetch_sanpo.py` (called by the main script) uses plain HTTPS, so no Google tools are needed. For each chosen session it keeps only the left frames that have a mask, and one of every 10 of those (frames next to each other are almost the same picture). By default that is 40 training sessions and 10 test sessions, spread evenly over each official list so they are not all from the same few places: 890 frames (705 for training, 185 for testing) and about 3 GB, measured. Sessions differ a lot in how many frames are annotated, from a handful to several hundred. A request that fails is tried again three times (after 1, 2 and 4 s); a file that is still missing is skipped and reported, and the run then exits with an error, so the next run fills the gap. Change it with `SANPO_TRAIN`, `SANPO_TEST` and `SANPO_EVERY`, for example `SANPO_EVERY=5` for twice the frames. Depth maps, the right lens and SANPO-Synthetic are left out.
- **Layout:** `datasets/sanpo/<train|test>/<session>/<camera>/video_frames/<frame>.png`, with the matching mask under `segmentation_masks/`, plus `labelmap.json`, `labeltype.json` and `splits/`.
- **Labels:** 31 classes in `labelmap.json`. Masks are RGB PNG files: in the frames we checked, the red channel holds the class id, and the green and blue channels hold the instance id (green looks like the high byte: it is 0 to 4 while blue goes up to 255). "Stuff" classes such as road and sidewalk always have instance 0. SANPO has masks, not boxes, so #49 turns each instance of a "thing" class (`labeltype.json` marks them `panoptic`, for example `stairs`, `pedestrian`, `vehicle`, `pole`, `opening-door`, `obstacle`) into a YOLO box before training: `python3 tools/sanpo_to_yolo.py --root datasets/sanpo --out datasets/sanpo_yolo` writes the images, the labels and the `data.yaml` that `yolo detect train` reads, with SANPO's test sessions as the test part and 10 % of its training sessions held out for validation by session.
- **What the default subset holds** (`python3 tools/fetch_sanpo.py --masks-only --count`, about 20 MB; objects of at least 100 pixels):

  | Class | Train objects (frames) | Test objects (frames) |
  |---|---|---|
  | vehicle | 2,090 (453) | 410 (113) |
  | obstacle | 1,389 (420) | 704 (174) |
  | pedestrian | 1,251 (383) | 994 (116) |
  | tree | 1,128 (422) | 481 (121) |
  | pole | 396 (358) | 290 (167) |
  | opening-door | 46 (34) | 0 |
  | **stairs** | **61 (61)** | **7 (7)** |

  **Stairs are rare.** Seven stairs in the default subset's test sessions is far too few to report a stairs recall against the 0.85 target with any confidence: one miss moves it by 14 points. So we scanned the masks of every session (10 November 2026, one annotated frame in 10, 11,383 masks, about 190 MB):

  ```
  python3 tools/fetch_sanpo.py --root datasets/sanpo-masks --train -1 --test -1 --every 10 \
      --masks-only --sessions stairs --workers 16
  ```

  | | Sessions | With masks | With stairs | Stairs frames (of their masks) | Stairs objects |
  |---|---|---|---|---|---|
  | Train | 560 | 189 | 45 | 700 (of 2,228) | 795 |
  | Test | 141 | 48 | **6** | 65 (of 304) | 76 |

  Only a third of SANPO's sessions have masks at all. Training is not short of stairs: 45 walks and 700 frames, ten times the default subset, and `--only datasets/sanpo-masks/sessions_with_stairs.txt` fetches exactly those walks. **The authors' test split holds only 6 walks with stairs.** A frame-level recall over 65 frames looks firmer than it is, because neighbouring frames of one walk are near copies; the honest unit is the walk, and six walks cannot show 0.85 with confidence. We keep the authors' test split (moving training walks into it would break the comparison with their figures) and report stairs recall both per frame and per walk, with the number of walks. A firmer stairs figure needs stairs from outside SANPO: our own phone recordings (#89) and the iPhone stairs frames used in #131.

- **Split:** the authors' own lists, `splits/train_session_ids.txt` (560 sessions) and `splits/test_session_ids.txt` (141 sessions), so a test walk is never seen in training. We take sessions spread evenly over each list (every 14th of the 560, every 14th of the 141), so every member gets the same ones, and hold out 10 % of the training sessions (by session) for validation.

## Mendeley RGB-D stairs

- **Source:** "RGB-D stair dataset", Beihang University, Mendeley Data, DOI [10.17632/6kffmjt7g2.1](https://data.mendeley.com/datasets/6kffmjt7g2/1). It derives from Wang et al., *Stair dataset with depth maps*, 2023.
- **Licence:** CC BY 4.0 on Mendeley Data; we credit the dataset and its authors here and in the weights' notes (`src/mana_sim/docs/sahara_mana.md`, "Stairs weights"). The licence of the upstream data of Wang et al. has not been checked separately: check it before any release of weights trained on it.
- **What we use:** the train and val folders' colour images and their stair masks (riser and tread merged into one stairs class), converted by `tools/prep_mendeley_stairs.py` to SANPO's layout under `train/` only. The test folder has no masks and is not used. The frames are close-ups of stairs; they are only ever training data (`train_stair_seg.py --extra-root`), never scored.
- **Trained on it:** the `rgb_mend` weights of #296 (SANPO + Mendeley, colour only); `rgb_mend_s2.pt` is one of the two stairs weights of the game and the scenario suite.

## COCO

- **Source:** Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014, [cocodataset.org](https://cocodataset.org).
- **Licence:** the annotations are CC BY 4.0. Each image keeps its own Flickr licence, which is listed in the annotation file. We do not redistribute the images.
- **What we fetch:** only the 2017 validation set (5,000 images, 815 MB) and the 2017 annotations (253 MB), into `datasets/coco/val2017/` and `datasets/coco/annotations/`. The pretrained YOLO26n was trained on COCO train2017, so val2017 is the fair set to check it on. It is also a source of extra person, bicycle and car examples if SANPO alone is not enough.
- **Split:** val2017 is used only as a test set.

## Speech Commands v2

- **Source:** Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, arXiv:1804.03209, 2018.
- **Licence:** CC BY 4.0.
- **Contents:** 105,829 one-second 16 kHz WAV clips of 35 words from 2,618 speakers (2.4 GB), plus background-noise recordings. MANA's ten command words (`COMMAND_WORDS` in `demo/speech.py`: stop, go, yes, no, left, right, up, down, on, off) are among them.
- **Split:** the official one. `validation_list.txt` and `testing_list.txt` inside the archive name the validation and test clips (split by speaker, so a speaker is in one part only); every other clip is training. The separate official test set (`speech_commands_test_set_v0.02`, 113 MB: 4,074 clips of the ten words, 408 other words, 408 of noise alone) goes to its own folder and is read with `tools/command_words.py --official`. `docs/results.md` reports both the testing list and this set. Noise for tests is the last quarter of each `_background_noise_` file; training uses the rest.

## UrbanSound8K

- **Source:** Salamon, Jacoby and Bello, *A Dataset and Taxonomy for Urban Sound Research*, ACM Multimedia 2014, [Zenodo record 1203745](https://zenodo.org/records/1203745).
- **Licence:** CC BY-NC 4.0, as listed on the Zenodo record: free for research and teaching, **not for commercial use**. A model fine-tuned on it inherits that limit, which is fine for this project but must be noted if MANA is ever sold.
- **Contents:** 8,732 labelled clips of up to 4 seconds in 10 classes (6.0 GB). MANA uses `siren` and `car_horn` against the other eight.
- **Split:** the 10 official folds. The authors ask that results are reported with 10-fold cross-validation on these folds and never with a random split (clips from the same recording sit in the same fold). We report the mean over the 10 folds.

## Office Localization (Wi-Fi CSI)

- **Source:** Gad, Batool, Fouda, Verma and Fadlullah, *WiFi Sensing-Based Human Activity Recognition For Smart Home Applications Using Commodity Access Points*, IEEE, 2026; [Hugging Face: gadgadgad/OfficeLocalization](https://huggingface.co/datasets/gadgadgad/OfficeLocalization).
- **Licence:** CC BY 4.0: free to use, with credit.
- **Contents:** two ESP32-C6 boards 3 m apart in an office (one sending, one receiving), 802.11n at 20 MHz, about 200 packets a second, each one esp-csi `CSI_DATA` row: RSSI and 64 subcarriers as I/Q pairs. Sessions of 7 to 17 minutes with the room empty (5 sessions) or a person in zone 1, 2 or 5 (2 each); about 950 MB. Where the zones are in the room is not published.
- **Split:** the authors' own, by session: `*_1` to fit, `*_2` to test. MANA also uses `empty_3` to `empty_5` as test sessions, to count false alarms. `tools/wifi_csi.py --fetch` downloads it to `datasets/office_csi/` (not in git); the fitted model, a few kilobytes, is in `demo/csi_model/`.

## Our own phone recordings

Walks recorded with `python -m demo.server --record` (#89, see [`demo/README.md`](../demo/README.md#record-a-walk-and-play-it-again)) are kept out of git in `recordings/`. They hold camera frames of real places and the people in them, and GPS positions, so they stay with the team. Before a frame from one goes into a report or a slide, the faces must be blurred, the GPS left out, and anyone recorded asked first.

## Door hardware (push plates, pull handles)

Used by tools/door_hardware_data.py for the guess in demo/door_hardware.py. None of these
labels a pull handle apart from a lever except where a Roboflow export does; no push-plate set
was found among the sources below, so a model trained on DoorDetect alone has no push_plate.

| Dataset | Content | Licence |
|---|---|---|
| [DoorDetect](https://github.com/MiguelARD/DoorDetect-Dataset) (Arduengo et al., 2021), 1213 images | door, handle, cabinet door, refrigerator door boxes, YOLO format; images from Open Images V4 and MCIndoor20000 | none stated in the repository, which asks to cite the paper: research use with citation; the images keep their Open Images licences (CC BY 2.0, to be checked per image) |
| [Open Images](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) "Door handle" | handle boxes, no direction | annotations CC BY 4.0, images CC BY 2.0 (Google does not vouch for each image) |
| [DeepDoors2](https://github.com/gasparramoa/DeepDoors2) | door masks and open/closed/semi-open classes, no handles | none stated, cite the paper; not used |
| Roboflow Universe ("Door-detection[type,push/pull]", "door_handle_detection") | user-labelled door and handle boxes | CC BY 4.0 as listed on each page; needs a login to download, so put the export in ~/doorhw/extra/ by hand |
| Niu et al., ICCV Workshops 2017, "A Wearable Assistive Technology for the Visually Impaired with Door Knob Detection and Real-Time Feedback for Hand-to-Handle Manipulation" | door knob and handle detection for the blind, with its own annotated set | paper only; not used |
## Cables and litter on the floor

Used by tools/floor_hazards.py for the floor model in mana_perception/floor_hazards.py
(docs/results.md, "Cables and litter on the floor"). `fetch` reads each licence from the source's
own page or API before it downloads, and writes LICENCES.md next to the data (on the lab PC, not
in git).

| Dataset | Content | Licence |
|---|---|---|
| [Indoor Waste Image Dataset](https://data.mendeley.com/datasets/dy7smxr93r) (Mendeley Data, 2025) | 4,000 frames (1280x720) of 400 videos from a sweeping robot's camera a few centimetres above shiny indoor floors; 6,968 boxes of paper, plastic, cap and shell, all used as "litter"; no frame without litter | CC BY 4.0 (from the Mendeley API) |
| [REMODEL electric wires](https://amsacta.unibo.it/id/eprint/6654) (University of Bologna, 2020) | 28,584 chroma-key composites of wires on other backgrounds with masks, and 62 real photos of wires in 4 scenes (among them a parquet floor, a metal floor and printed boards), seen from close above; the 62 photos and 47 composites (of 400 asked for) were read out of the 39 GB archive before training, as the server gives about 0.2 MB/s | CC BY 4.0 (the page and its README) |
| SANPO (above) | negatives: frames with nothing standing in the lower middle and mostly walkable ground there | CC BY 4.0 |
| [TACO](https://github.com/pedropro/TACO) | litter in the wild | not used: code MIT, but 715 of its 1,500 images carry no licence, 466 ODbL, 319 just "CC" |
| Roboflow "cable-segmentation" (yolo-elkjk) | cables | not used: the download needs an account key |
