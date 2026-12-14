# Held-out four-camera replay and detector comparison

Baseline is `75190e3` on `codex/four-camera-room-benchmark`. The existing synchronized OSNet matcher is the baseline in this comparison. Every run uses one DeepSORT tracker per camera. The association test replays the exact same YOLO11n and DeepSORT observations. The detector test changes only the detector checkpoint and uses the existing matcher.

Terrace 2 is a separate four-camera recording from Terrace 1, Passageway 1 and the room. It shares the Terrace 1 camera layout. The four clips have 4,480 frames apiece at 25 FPS. The evaluation covers source frames 0–624, with 38 points manually labeled from the raw images across seven checkpoints and two clearly identifiable people. People whose identity could not be confirmed from the raw images, including background bystanders, are outside the labeled sample. The entire recording was excluded from tuning. Generalization to a new site, disjoint identities, the rest of this recording, and live streams remains unverified. [EPFL footage and camera calibration](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/)

## Results

| Set | Variant | Labels | Detection misses | Track misses | Ambig. | Local switches | Global switches | Merges | Splits | Pending | CPU FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Terrace 2 | YOLO11n, appearance | 38 | 0 | 0 | 4 | 1 | 0 | 0 | 0 | 2 (6%) | 4.72 |
| Terrace 2 | YOLO11n, current floor | 38 | 0 | 0 | 4 | 1 | 0 | 0 | 0 | 2 (6%) | 4.72 |
| Terrace 2 | YOLO11n, distant floor | 38 | 0 | 0 | 4 | 1 | 0 | 0 | 0 | 2 (6%) | 4.71 |
| Terrace 2 | YOLO26n, appearance | 38 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 (6%) | 4.79 |
| Terrace 2 | YOLO26n, current floor | 38 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 (6%) | 4.79 |
| Room, 0 s | YOLO11n, appearance | 47 | 0 | 1 | 0 | 2 | 0 | 1 | 1 | 18 (39%) | 7.61 |
| Room, 0 s | YOLO11n, current floor | 47 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 3 (7%) | 7.61 |
| Room, 0 s | YOLO11n, distant floor | 47 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 3 (7%) | 7.61 |
| Room, 0 s | YOLO26n, appearance | 47 | 0 | 0 | 0 | 3 | 1 | 1 | 1 | 5 (11%) | 6.74 |
| Room, 0 s | YOLO26n, current floor | 47 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 5 (11%) | 6.74 |
| Room, 15 s | YOLO11n, appearance | 38 | 0 | 6 | 0 | 0 | 0 | 1 | 1 | 16 (50%) | 5.78 |
| Room, 15 s | YOLO11n, current floor | 38 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 1 (3%) | 5.78 |
| Room, 15 s | YOLO11n, distant floor | 38 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 1 (3%) | 5.78 |
| Room, 15 s | YOLO26n, appearance | 38 | 0 | 6 | 0 | 1 | 0 | 0 | 0 | 1 (3%) | 5.61 |
| Room, 15 s | YOLO26n, current floor | 38 | 0 | 6 | 0 | 1 | 0 | 0 | 0 | 1 (3%) | 5.62 |
| Passageway 1 (tuning) | YOLO11n, appearance | 53 | 0 | 0 | 2 | 4 | 0 | 0 | 0 | 38 (75%) | 5.19 |
| Passageway 1 (tuning) | YOLO11n, current floor | 53 | 0 | 0 | 2 | 4 | 0 | 0 | 1 | 32 (63%) | 5.19 |
| Passageway 1 (tuning) | YOLO11n, distant floor | 53 | 0 | 0 | 2 | 4 | 0 | 0 | 0 | 13 (25%) | 5.18 |

Rates cover unambiguous tracked labels. A track miss includes a detection that DeepSORT has yet to confirm. Global switches compare successive labeled assignments for one person in one view. A split counts extra IDs for one person, and a merge counts an ID assigned to more than one labeled person. CPU FPS counts processed camera frames per second across all views at two CPU threads and a stride of three, excluding decode and export. FPS is indicative of this Cloud runtime and is based on one timed inference run per detector and start. The room starts share source frames. Count each separately.

At room frame 549, the calibrated YOLO11n runs produced `G1 / G1 / G1 / G1` for the person in light trousers and `G2 / G2 / G2 / G2` for the person in dark clothes from both starts, before and after the association change. The calibrated YOLO26n runs also matched both people in all views. The dark-clothes ID was G2 from 0 s and G3 from 15 s. The identities reset at each start.

At Terrace 2 frame 549, both YOLO11n calibrated runs scored G1 and G2 in the first three views and ambiguous in camera 4. YOLO26n scored G1 in all four views for walker A and G2 in all four for walker B.

## What still fails

On Passageway, most pending rows had boxes too small for a reliable appearance embedding. The calibrated baseline also rejected their footpoints. The first experiment accepted pairs of two small boxes and introduced one false merge. The stricter option requires a regular floor observation at one end, checks the small box for frame-edge clipping and overlap near the feet, and requires three consecutive matches within 0.25 m. Ambiguity and conflict checks remain active. A small-box match cannot overturn an existing binding. On Passageway this option reduced pending IDs from 32 to 13 and removed one split with zero observed false merges. To reproduce those two rows, use the Passageway command in [BENCHMARK.md](BENCHMARK.md) and repeat with `--distant-floor` and a different output directory. Reversing camera input order produced identical calibrated assignments on Passageway, Terrace 2 and both room starts. Those runs had zero simultaneous same-camera ID collisions.

On Terrace 2, the two pending labels came from the same walker at frame 375, before cross-view corroboration. With YOLO11n, overlapping boxes in camera 1 at frame 450 and camera 4 at frame 549 account for four ambiguous labels. YOLO26n resolved the camera 4 overlap at frame 549 and avoided the one local switch observed with YOLO11n. Both detectors still had ambiguity in camera 1 at frame 450. All 38 labeled points had a YOLO11n detection. In the room, YOLO11n detected the labeled people at frame 549 in all views. The calibrated pipeline handled the camera 4 identity after the local tracker reused a track and clipping made appearance unreliable. The 15-second start still had six checkpoints without a confirmed DeepSORT track.

## Recommendation

Keep YOLO11n as the shared default. YOLO26n reduced overlap ambiguity and local ID switches on Terrace 2. In the room it introduced one additional local ID switch at each start, and from 0 s it increased calibrated pending IDs from three to five while eliminating one track miss. Both detectors had zero checkpoint detection misses and zero calibrated false merges across the three comparisons. For calibrated layouts with small, distant boxes, `--distant-floor` is available as an opt-in. The held-out Terrace 2 sample and both room starts showed no checkpoint regression from this association change.

## Reproduce

Install the replay dependencies and obtain OSNet and YOLO11n as described in [BENCHMARK.md](BENCHMARK.md). YOLO26n uses SHA-256 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`. [YOLO26n checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt)

Run from the repository root using a Bash shell and the project environment. The comparison used Python 3.12, CPU PyTorch 2.15.0, Ultralytics 8.4.232 and DeepSORT 1.3.2. Keep media and model checkpoints in Git-ignored directories.

```sh
mkdir -p outputs/four-room/terrace2-data models
for camera in 0 1 2 3; do
  curl --fail --location --retry 3 \
    "https://documents.epfl.ch/groups/c/cv/cvlab-pom-video3/www/terrace2-c${camera}.avi" \
    --output "outputs/four-room/terrace2-data/camera_$((camera + 1)).avi"
done

curl --fail --location --retry 3 \
  https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt \
  --output models/yolo26n.pt

replay=(python tools/replay_room.py --osnet models/osnet-msmt17.pth --step 3 --threads 2)
terrace=(--videos outputs/four-room/terrace2-data --layout four_camera_test/terrace-layout.json
  --calibration four_camera_test/terrace-floor-homographies.json
  --labels four_camera_test/terrace2-checkpoints.csv --stop-frame 625)
"${replay[@]}" "${terrace[@]}" --detector models/yolo11n.pt --output outputs/four-room/terrace2-current
"${replay[@]}" "${terrace[@]}" --detector models/yolo11n.pt --distant-floor \
  --output outputs/four-room/terrace2-distant
"${replay[@]}" "${terrace[@]}" --detector models/yolo26n.pt --output outputs/four-room/terrace2-yolo26 --export

room=(--calibration four_camera_test/room-floor-homographies.json --labels four_camera_test/room-checkpoints.csv)
for start in 0 375; do
  "${replay[@]}" "${room[@]}" --start-frame "$start" --detector models/yolo11n.pt \
    --output "outputs/four-room/room-current-$start"
  "${replay[@]}" "${room[@]}" --start-frame "$start" --detector models/yolo11n.pt --distant-floor \
    --output "outputs/four-room/room-distant-$start"
  "${replay[@]}" "${room[@]}" --start-frame "$start" --detector models/yolo26n.pt \
    --output "outputs/four-room/room-yolo26-$start"
done
```

The Terrace 2 combined replay uses YOLO26n with the current calibrated matcher and is saved as `outputs/four-room/terrace2-yolo26/calibrated.mp4`. Compare `tracklets_partial` for appearance-only tracking and `calibrated` for the same run with floor calibration. Per-frame JSON files retain crop reasons, scores, and match decisions. Each `*-audit.json` records the global and local IDs scored at every labeled checkpoint.
