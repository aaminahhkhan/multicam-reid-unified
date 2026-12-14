# Four-camera CPU replay benchmark

The samples branch starts at `76a88b5`. This experiment uses the four checked-in clips in `four_camera_test/videos/` on a separate branch. All four contain 625 frames at 360×288 and 25 FPS. The replay analyzes one in three source frames, keeps the camera observations from the same source frame together, and uses a fresh tracker and identity gallery for each start. No label feeds either tracker.

## Reproduce

Install the optional DeepSORT package in the project environment with `python -m pip install -e ".[test,room-replay]"`. Use CPU PyTorch and make FFmpeg and FFprobe available on PATH for exports. Supply the following checkpoints and verify their SHA-256 hashes. The weights are downloaded separately from the repo.

| File | SHA-256 |
| --- | --- |
| `yolo11n.pt` | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| `osnet-msmt17.pth`, OSNet-AIN x1.0 trained on MSMT17 | `8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f` |
| `mobilenetv2-msmt17.pth`, MobileNetV2 x1.0 trained on MSMT17 | `6457ad0e33df6d425ca0be6dfc19885a4661551e0ad9a755544024ecaabf8987` |

[Ultralytics YOLO11n weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) · [OSNet model zoo](https://github.com/KaiyangZhou/deep-person-reid/blob/master/docs/MODEL_ZOO.md) · [OSNet checkpoint](https://drive.google.com/file/d/1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal/view) · [MobileNetV2 checkpoint](https://drive.google.com/file/d/1j50Hv14NOUAg7ZeB3frzfX-WYLi7SrhZ/view)

Run from the repo root. Repeat with `--start-frame 375` and a different output directory to start at 15 s. The optional calibration files contain pixel-to-floor homographies in metres. Omit `--calibration` to run appearance-only comparisons. Each run writes private outputs under the ignored `outputs/` directory.

```sh
python tools/replay_room.py --detector models/yolo11n.pt --osnet models/osnet-msmt17.pth --light-weights models/mobilenetv2-msmt17.pth --labels four_camera_test/room-checkpoints.csv --calibration four_camera_test/room-floor-homographies.json --start-frame 0 --step 3 --threads 2 --output outputs/four-room/start-0 --export
```

The baseline reuses the repository’s sequential global associator and feeds it one DeepSORT tracker per camera. The synchronized variant scores all current cross-camera pairs before making assignments. The tracklet variant aggregates up to 12 crops and can evaluate top-clipped crops separately. The calibrated variant also compares projected footpoints, with guards against same-camera collisions and incompatible bindings. A local ID that changes people can be corrected when two already-associated views corroborate the competing floor match. The DeepSORT tracks stay fixed across all association and global embedding comparisons.

The room views match the EPFL Laboratory 4p scene. The repository’s cameras 1–4 correspond to EPFL cameras 1, 0, 2, 3, respectively. A shared cable junction projects to within about 3 cm across the four published matrices. The outdoor transfer set uses a separate EPFL Terrace 1 recording with different lighting, angles, and participants visible in the selected excerpt. The recordings, rather than adjacent frames, define the split. The publisher draws from the same lab population, so person-disjoint generalization across the wider dataset is unverified. [EPFL sequences and calibration](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/)

For Terrace 1, use the four publisher AVIs `terrace1-c0.avi` through `terrace1-c3.avi` in a private folder as `camera_1.avi` through `camera_4.avi`. Run the same command with `--videos <folder>`, `--layout four_camera_test/terrace-layout.json`, `--labels four_camera_test/terrace-checkpoints.csv`, `--calibration four_camera_test/terrace-floor-homographies.json`, `--stop-frame 625`, and a fresh private output directory.

## Measurements

The CSV references contain manually marked points inside visible people at fixed source frames. Detection misses count marked points with no detector box. Track misses count points with no confirmed local box and can include startup delay. Ambiguity counts multiple boxes containing one point or two points claiming one box. Switches compare successive labeled assignments for the same person and camera. False splits count extra global IDs per labeled person and false merges count global IDs used by multiple labeled people. Pending rates use unambiguous tracked checkpoints as the denominator. Counts aggregate across the views within a run. The two room starts reuse frames, so they are reported separately.

CPU camera FPS counts total analyzed camera frames divided by measured CPU inference and association wall time on a two-vCPU Cloud budget. It excludes decode and encoding. Single-model runs reuse OSNet crops for DeepSORT and global matching. The MobileNetV2 comparison keeps those local tracks fixed and adds a lightweight global embedding pass. Exported replays play at 25 FPS with the latest sampled overlays. Inference did not sustain the source rate.

## Results

### Room, 0 s

| Mode | Labels | Detector misses | Local track misses | Ambiguous | Local switches | Global switches | False splits | False merges | Pending | CPU camera FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential baseline | 47 | 0 | 1 | 0 | 2 | 0 | 1 | 0 | 14 (30.4%) | 7.62 |
| Baseline, reverse camera order | 47 | 0 | 1 | 0 | 2 | 0 | 1 | 0 | 13 (28.3%) | 7.62 |
| Synchronized single crops | 47 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 22 (47.8%) | 7.62 |
| Clean tracklet crops | 47 | 0 | 1 | 0 | 2 | 0 | 1 | 1 | 9 (19.6%) | 7.61 |
| Tracklets with partial crops | 47 | 0 | 1 | 0 | 2 | 0 | 1 | 1 | 18 (39.1%) | 7.61 |
| MobileNetV2 global tracklets | 47 | 0 | 1 | 0 | 2 | 0 | 1 | 1 | 18 (39.1%) | 6.50 |
| Calibrated OSNet | 47 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 3 (6.5%) | 7.61 |
| Calibrated MobileNetV2 global | 47 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 3 (6.5%) | 6.51 |

Embedding-only throughput was 16.2 crops/s for OSNet and 52.3 crops/s for MobileNetV2.

### Room, 15 s

| Mode | Labels | Detector misses | Local track misses | Ambiguous | Local switches | Global switches | False splits | False merges | Pending | CPU camera FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential baseline | 38 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 8 (25.0%) | 5.79 |
| Baseline, reverse camera order | 38 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 7 (21.9%) | 5.80 |
| Synchronized single crops | 38 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 12 (37.5%) | 5.79 |
| Clean tracklet crops | 38 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 4 (12.5%) | 5.79 |
| Tracklets with partial crops | 38 | 0 | 6 | 0 | 0 | 0 | 1 | 1 | 16 (50.0%) | 5.78 |
| MobileNetV2 global tracklets | 38 | 0 | 6 | 0 | 0 | 0 | 1 | 1 | 16 (50.0%) | 4.76 |
| Calibrated OSNet | 38 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 1 (3.1%) | 5.79 |
| Calibrated MobileNetV2 global | 38 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 1 (3.1%) | 4.77 |

Embedding-only throughput was 17.2 crops/s for OSNet and 53.2 crops/s for MobileNetV2.

### Terrace 1, 0–25 s

| Mode | Labels | Detector misses | Local track misses | Ambiguous | Local switches | Global switches | False splits | False merges | Pending | CPU camera FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential baseline | 44 | 0 | 0 | 4 | 7 | 4 | 4 | 2 | 3 (7.5%) | 7.69 |
| Baseline, reverse camera order | 44 | 0 | 0 | 4 | 7 | 4 | 4 | 2 | 3 (7.5%) | 7.70 |
| Synchronized single crops | 44 | 0 | 0 | 4 | 7 | 4 | 3 | 1 | 6 (15.0%) | 7.70 |
| Clean tracklet crops | 44 | 0 | 0 | 4 | 7 | 2 | 1 | 1 | 3 (7.5%) | 7.69 |
| Tracklets with partial crops | 44 | 0 | 0 | 4 | 7 | 2 | 1 | 1 | 3 (7.5%) | 7.69 |
| MobileNetV2 global tracklets | 44 | 0 | 0 | 4 | 7 | 2 | 2 | 1 | 2 (5.0%) | 6.56 |
| Calibrated OSNet | 44 | 0 | 0 | 4 | 7 | 2 | 1 | 1 | 2 (5.0%) | 7.70 |
| Calibrated MobileNetV2 global | 44 | 0 | 0 | 4 | 7 | 2 | 1 | 1 | 2 (5.0%) | 6.55 |

Embedding-only throughput was 17.2 crops/s for OSNet and 54.8 crops/s for MobileNetV2.

### Source frame 549 in the room

| Start | Mode | Light trousers, cameras 1–4 | Dark clothes, cameras 1–4 |
| --- | --- | --- | --- |
| 0 s | baseline | G1 / G1 / G2 / L5? | G3 / G3 / G3 / L1? |
| 0 s | calibrated | G1 / G1 / G1 / G1 | G2 / G2 / G2 / G2 |
| 15 s | baseline | G2 / G2 / G2 / L3? | G1 / G1 / G1 / L1? |
| 15 s | calibrated | G1 / G1 / G1 / G1 | G2 / G2 / G2 / G2 |

### What changed and what still fails

At frame 549 the detector saw both people in all four room views. Camera 4's light-trouser track had 38 clipped observations and zero clean crops through that frame. Camera 3's new light-trouser track scored 0.867 against G1 at its initial global assignment, but the sequential baseline still had G1 reserved by an earlier local track in that camera. It created G2. Camera 4 also reused one local ID across both labeled people in the 0-second run. Appearance-only aggregation carried that wrong binding. The calibrated variant uses corroborating floor observations to correct it.

Reversing camera order changed the room baseline's pending counts from 14 to 13 and from 8 to 7. Both calibrated room runs produced identical assignment traces in forward and reverse camera order. The two-person output at frame 549 is consistent across views in both room starts. The 15-second start still has six local-track misses at its first labeled frame because DeepSORT requires confirmation. Global matching cannot assign a box before the local tracker emits it.

Terrace 1 is a transfer test rather than a training slice from the room. At frame 450, the original coat participant’s local IDs were reused for the brown-shirt participant in two views, and the calibrated method still reported the brown-shirt participant as the coat participant's ID in those views. The calibrated result has one false merge and one false split over the excerpt. At frame 549, both participants are distinct and consistent across all four views. The result does not establish frame-by-frame accuracy, person-disjoint generalization, or live-camera performance.

MobileNetV2 was roughly three times faster on the embedding microbenchmark, but adding it for global matching while OSNet still supplies DeepSORT reduced total pipeline throughput without improving the calibrated checkpoint results. YOLO11n had zero detector misses on these labeled points. The observed discrepancies are local tracking, ambiguous boxes, and global association, so a detector upgrade was excluded from this comparison.

## Independent follow-up on Passageway 1

Ran the unchanged tracker and association settings over all four EPFL Passageway 1 recordings. They share 2,500 frames at 25 FPS. The runner analyzed 834 synchronized sets from source frames 0 through 2,499. The 53 checkpoint points were projected from the publisher's identity annotations and visually reviewed against the corresponding source views. The camera homographies were converted to the stored pixel grid with a 2× coordinate transform, verified by projecting corresponding footpoints across cameras. [EPFL videos, calibration and ground truth](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/)

| Mode | Detector misses | Local track misses | Ambiguous | Local switches | Global switches | False splits | False merges | Pending | CPU camera FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential baseline | 0 | 0 | 2 | 4 | 0 | 6 | 2 | 32/51 | 5.20 |
| Synchronized single crops | 0 | 0 | 2 | 4 | 0 | 0 | 0 | 45/51 | 5.20 |
| Appearance tracklets with partial crops | 0 | 0 | 2 | 4 | 0 | 0 | 0 | 38/51 | 5.19 |
| Calibrated OSNet | 0 | 0 | 2 | 4 | 0 | 1 | 0 | 32/51 | 5.19 |

The calibrated approach reduced incorrect assignments without increasing the pending count. It assigned 19 of 51 unambiguous tracked checkpoints. The appearance-only modes avoided observed false merges and splits while leaving more matches pending. Camera-order reversal produced the same calibrated assignments.

Save the four publisher AVIs in a private folder as `camera_1.avi` through `camera_4.avi`. Use the room command with `--videos <folder>`, `--layout four_camera_test/passageway-layout.json`, `--calibration four_camera_test/passageway-floor-homographies.json`, and `--labels four_camera_test/passageway-checkpoints.csv`. Use a fresh private output folder and omit `--light-weights` and `--export` to reproduce this comparison.
