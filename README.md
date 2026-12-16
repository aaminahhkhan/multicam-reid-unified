# Unified Multi-Camera Person ReID

**One shared architecture for up to eight simultaneous camera sources:** video files, RTSP cameras, USB webcams, HTTP video streams and HTTP JPEG snapshots. All camera inputs pass through the same capture → batched YOLO person detection → independent ByteTrack per camera → shared OSNet ReID → central global identity association → SQLite event history pipeline.

> **Research baseline, not perfect recognition.** A global ID is a tracking hypothesis, not a person's verified name. Similar clothing, occlusions, lighting and camera geometry can cause mistakes. Real deployments require consent, data safeguards and benchmarking with labeled multi-camera video.

## Team

Final-year project by:

- **Amina Khan** ([`@aaminahhkhan`](https://github.com/aaminahhkhan)): cross-camera matching, person re-identification, testing and evaluation.
- **Atiqua Abrar**: person detection and tracking in each camera, live camera input and the user interface.

This repository holds the multi-camera tracking and re-identification part of the FYP.

**Long-term vision:** [`docs/VISION.md`](docs/VISION.md) (the "Smart Hallway": follow one person across cameras, trail, timeline, opt-in student details, alerts, and later a floor map).

**Result videos:** [`successful_videos/`](successful_videos/README.md) (room, walking and bus stop) and [`verified-replays/`](verified-replays/README.md) (three-camera CITIC replays). The team's shared FYP repository is [`Person-tracking-fyp`](https://github.com/aaminahhkhan/Person-tracking-fyp).

## What the demo must show

Run all configured camera views **together in one process and one grid**, whether the inputs are live cameras, recorded files, or a mix. Until live streams are available, replay recordings **as if they were live feeds**: start them together on a shared scene timeline, play at normal speed, and keep the other views running even when the subject is not visible in them. Playing or processing the videos one after another is not an acceptable demo. Testing with two cameras is enough to check the behavior first; testing eight together is a separate performance milestone.

| Scenario | Expected behavior |
| --- | --- |
| **Same room, overlapping views** | Two cameras see the same person from different angles at the same time. Each camera may assign its own local track ID, but both should show the same shared global ID for that person. |
| **Different rooms, non-overlapping views (primary ReID test)** | Camera A sees the person leave. The person is out of sight for a real travel gap, then appears in Camera B. Camera B starts a new local track, but the tracker should recover the same global ID. Do not draw the person in either view during the blind gap. |

Example: `Hall: G0007 → out of view in both feeds → Passageway: G0007`. A global ID links sightings within the run; it is not a name or proof of identity. Include a second consenting volunteer in a later test to check that the tracker does not give different people the same global ID. If a match is ambiguous, leaving it unassigned is better than a false match.

### Record and replay a two-camera trial

1. Place two fixed phones in different spots. Use adjacent rooms or a hall and passageway for the main handoff trial; use two angles in the same room for the overlap trial.
2. Start both recordings before the walk. You don't need to press Record at the same instant: create a shared marker both phones capture, such as a clap audible in both recordings. Keep both phones recording while the volunteer walks the route **once**, including the time they are out of view.
3. Line up both clips to the same marker before replay. For example, trim each clip to the marker and check that the starts are aligned. Do not use unrelated clips or separate takes of the walk. Keep footage local and record only consenting participants.
4. Configure both recordings as `kind: file` in the **same YAML** and launch the app once. Use a non-overlapping transition and a measured travel-time range for the hall-to-passageway test. For simultaneous same-room views, explicitly configure overlap in both directions.
5. Check and log when the person leaves Camera A, when they appear in Camera B, and their global ID in each view. Note missed detections, ID changes and false matches. Keep timing and accuracy results separate from eight-feed throughput.

For research footage, [CITIC-MTMC](https://github.com/GTEC-UDC/citic-mtmc-dataset) is a candidate for a handoff trial because it includes cameras in separate spaces. Use views from the **same capture** and verify their alignment and the chosen route before using them to score ReID.

**Verified so far:** the offline tests and local eight-file synthetic test verified concurrent capture and dispatch. The synthetic test uses model stand-ins. Real overlapping-view accuracy, real room-to-room matching, phone recording alignment, and throughput with eight real feeds have not been verified. The current file reader paces recordings independently at their native rate; the shared scene timeline is a test requirement, not a claim that the app automatically synchronizes phone footage. Use pre-aligned files for now.

## Improvements: accuracy safeguards and synchronized replay

The pipeline now has extra protection against false global IDs and inconsistent
recording timestamps:

- **Shared playback clock:** All recorded sources use one replay time zero, even when
  their video decoders start at slightly different moments. Frames from old footage
  are skipped when processing falls behind, to avoid displaying stale images.
- **Clip alignment:** For each `kind: file` source, set `trim_start_seconds` to
  remove the initial seconds recorded before the shared marker. Example: if camera
  B recorded 3.25 seconds before the marker and camera A begins at the marker,
  set camera B's `trim_start_seconds: 3.25`. This aligns scene time. By contrast,
  `offset_seconds` changes matching timestamps **without** aligning video frames.
- **Conservative matching:** Different thresholds for cross-camera and same-camera
  matches, ambiguity checks, and explicit overlap/travel-time constraints.
  The new `simultaneous_window_seconds` is separate from how long a lost local
  track is retained, so a real two-second room handoff isn't rejected by a
  three-second tracking grace period.
- **Appearance checks:** Multiple ReID feature samples must be consistent before
  a new global ID is assigned. Expired tentative tracks cannot reuse stale samples.
  Persistent feature disagreement suppresses an old global-ID label rather than
  confidently displaying it after a possible identity switch.
- **Uncertainty is intentional:** An unclear match may remain `pending` or
  `uncertain` rather than falsely claiming the same person was found.

Example of a synchronized two-camera recording with a measured travel gap:

```yaml
sources:
  - {id: hall, kind: file, uri: samples/hall.mp4, fps: 8, trim_start_seconds: 0}
  - {id: passage, kind: file, uri: samples/passage.mp4, fps: 8, trim_start_seconds: 3.25}
transitions:
  - {source: hall, destination: passage, min_seconds: 2, max_seconds: 30}
replay_start_delay_seconds: 1.0
min_consensus_similarity: 0.82
simultaneous_window_seconds: 0.75
track_conflict_threshold: 0.50
track_conflict_patience: 3
```

For *overlapping* views, configure both directed edges with `overlap: true` and
`min_seconds: 0`. **All matching thresholds are preliminary defaults; they are
not calibrated accuracy guarantees.** Only recorded files currently share a scene
replay clock; real feeds use their acquisition timestamps.

### Measure actual false merges and false splits

The project now includes an evaluation tool that compares the tracked global IDs
against a small hand-labeled CSV. Record an authorized two-camera test, run the
app with `save_events: true`, and label its local tracks by anonymous volunteer ID:

```csv
camera_id,local_id,person_id
hall,1,volunteer_A
passage,7,volunteer_A
hall,2,volunteer_B
```

Save it as `labels.csv`, then run:

```bash
python tools/evaluate_tracks.py --db outputs/events.db --labels labels.csv
```

The output reports cross-camera pairwise precision, recall, false merge pairs,
false split pairs, unlabeled global IDs and track-ID changes. This is a **tracklet
pairwise evaluation**, not frame-level IDF1 or HOTA. It is meaningful only if you
label the tracks correctly, include different people as negative examples, and
test on footage not used for threshold tuning.

**Test coverage:** 62 local offline tests, including real OpenCV recording replay,
a shared clock, simulated overlapping views, physically impossible encounters,
uncertain features, valid handoffs, identity drift and metric calculations.
The actual YOLO and ReID neural networks are still NOT exercised by this suite,
Real-video results from hand-labelled clips are in
[four_camera_test/NEW_SCENES.md](four_camera_test/NEW_SCENES.md) and
[four_camera_test/BENCHMARK.md](four_camera_test/BENCHMARK.md).

## Architecture

```text
8 mixed video/RTSP/webcam/HTTP/JPEG sources
                |
      independent capture threads
                |
       bounded latest-frame buffers
                |
   ONE batched YOLO detector (shared)
                |
    ByteTrack per source (local IDs)
                |
    clean person crops, BGR -> RGB
                |
     ONE OSNet extractor (shared)
                |
  central global matching / time / camera topology
                |
      global IDs / uncertain state
                |
      SQLite history + 2x4 video grid
```

### Key properties

- Run 1–8 sources together, including recordings and live cameras in **one execution**.
- Per-camera local tracking IDs are independent; cross-camera identities are assigned by one central matcher.
- Appearance evidence uses multiple samples, calibrated thresholds (defaults are **not** calibrated yet), uncertainty margins and an optional directed camera-transition graph.
- Impossible/ambiguous cross-camera matches can remain unassigned instead of being forced.
- No automatic irreversible merging of existing global identities.
- Every source has a latest-frame mailbox, so slow inference drops stale frames instead of accumulating unlimited latency.
- Each source reconnects independently. Recorded videos replay in approximate real-time.
- SQLite saves sightings with source IDs and timestamps. Raw video output is optional.
- Core simulation and eight-video file capture tests don't require a camera, GPU or trained AI model.

## Install

Use Python 3.10–3.13. Install a compatible PyTorch/CUDA build for your GPU if needed.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[test]"
```

## Models

The weights are not stored in Git (they are large and have their own licences).
Download them with:

```bash
python scripts/download_models.py                  # OSNet-AIN trained on MSMT17 (default)
python scripts/download_models.py --reid market1501
```

The script uses `gdown` for the Google Drive files and checks each file's SHA-256.
The MSMT17 and YOLO11n downloads were tested and their hashes match. The Market-1501
hash is from the file used in the tests; its Drive download was not tested end to end.

| File in `models/` | What it is | Source |
| --- | --- | --- |
| `yolo11n.pt` | YOLO11n person detector | [Ultralytics release](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) |
| `osnet_person_reid.pth` | OSNet-AIN x1.0 person-ReID model trained on **MSMT17** (default, 17.3 MB, SHA-256 `8a07e8da…`) or **Market-1501** (`--reid market1501`, 10.4 MB, SHA-256 `71534dc8…`) | [torchreid model zoo](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO) (Google Drive) |

Which results used which model:

- `verified-replays/` (CITIC): YOLO11n + OSNet-AIN **MSMT17** (hashes in each `manifest.json`).
- `successful_videos/bus-stop-2-cameras.mp4` and the MEVA tests: YOLO11n + OSNet-AIN **Market-1501**.
- `successful_videos/` room and walking: YOLO11n + OSNet-AIN Market-1501 (no manifest was saved for these runs).

The code stops with a clear error if the ReID file is missing, instead of claiming
person identification works without it. ImageNet-only OSNet weights are not enough.

See [Licences](#licences) for the terms of these models and libraries.

## Configure your eight sources

Edit `cameras.yaml` to set the paths or camera URLs. The default template expects `samples/camera1.mp4` through `samples/camera8.mp4` (these files are NOT included). See `cameras.mixed.example.yaml` for a mix of RTSP, HTTP video, JPEG snapshots, webcam and files.

Example:

```yaml
sources:
  - {id: entrance, kind: file, uri: samples/entrance.mp4, fps: 8}
  - {id: hall, kind: rtsp, uri: 'rtsp://192.168.1.12:554/stream', fps: 8}
  - {id: phone, kind: snapshot, uri: 'http://192.168.1.15:8080/shot.jpg', fps: 4}
  - {id: laptop, kind: webcam, uri: 0, fps: 8}
transitions:
  - {source: entrance, destination: hall, min_seconds: 2, max_seconds: 60}
  - {source: hall, destination: entrance, min_seconds: 2, max_seconds: 60}
```

Camera transitions are **directed**: declare both directions if needed. When a camera graph is provided, only configured direct transitions are eligible. Set `overlap: true` for overlapping fields of view. With no graph, simultaneous cross-camera appearances are conservatively blocked; this may split identities in overlapping views.

**Important timing note:** File replay follows the native video rate; the configured `fps` controls how often frames are sent for inference. Replay timestamps use each reader's start time, not the original capture timestamp. `offset_seconds` adjusts timestamps used for matching, not which video frames are shown together. Pre-align clips for live-style visual replay.

## Run

```bash
multicam-reid --config cameras.yaml --check
multicam-reid --config cameras.yaml
multicam-reid --config cameras.mixed.example.yaml --no-preview
python -m pytest -q
python tools/association_demo.py
```

The `--check` command validates config without opening any cameras or loading AI models. Edit the mixed example URLs **before** launching it. Press **q** in the OpenCV grid to quit. Use `--no-preview` on a headless server. Set `save_videos: true` in the YAML to save annotated output under `outputs/`; `outputs/events.db` contains the per-camera observation history.

### Replay recorded videos from a new place (no calibration)

```powershell
.\four_camera_test\run_cpu.cmd --videos D:\path\to\folder
```

The folder holds `camera_1.mp4`, `camera_2.mp4`, ... (two to eight views that start
at the same moment). Without `--calibration` the replay uses the **joint** matcher
(`src/multicam/joint_ids.py`), built for new scenes: one-to-one matching per camera
pair, evidence summed over time, an ID for everyone, safe merging, a "not there"
option for hidden people, and regrouping of people who come back. Results on
labelled clips are in [four_camera_test/NEW_SCENES.md](four_camera_test/NEW_SCENES.md).
`--matcher appearance` brings back the older one-by-one matcher. The live
`multicam-reid` command above still uses the older matcher.

### Processing configuration

- `detector_weights`: YOLO checkpoint, default `yolo11n.pt`.
- `detector_device`: `cpu` or NVIDIA GPU index string (e.g. `'0'`).
- `reid_checkpoint`: trained OSNet checkpoint path (mandatory).
- `reid_device`: `cpu` or `cuda`.
- `batch_size`: at most eight, sharing one YOLO model.
- `reid_every_n_frames`: sample person crops for ReID every N processed frames per camera.
- `cross_camera_threshold`, `ambiguity_margin`: **hypotheses** to tune with labeled multi-camera video, not measured accuracy.
- `transitions`: spatial/temporal eligibility for global matching.

## Tests

```bash
PYTHONPATH=src python -m pytest -q
```

The offline suite includes 62 tests: configuration, bounded queues, global-ID handoffs, impossible and overlapping transitions, ambiguity, appearance consistency, synchronized source replay, labeled-track evaluation, eight-source dispatch, and eight-video OpenCV capture.

**The actual YOLO/OSNet models are substituted with deterministic fakes in these tests.** Passing tests does not demonstrate real ReID accuracy or realtime eight-camera GPU throughput.

## Limitations before real deployment

1. Fine-tune the ReID model on licensed, consented data from the target site and evaluate it on labelled video.
2. Benchmark eight live streams on target CPU/GPU: throughput, latency, dropped frames, detection recall, IDF1, HOTA, identity switches and false merges.
3. Configure camera adjacency, overlap and travel times for the physical site. Improve synchronization for prerecorded footage from independent devices.
4. The matcher stores global identity galleries **in memory for one run only**; global IDs do not persist across restarts. The event log persists sightings, not identity templates.
5. Reconnects need robust source-epoch handling and more tests under packet loss.
6. Preview uses local OpenCV, not a web portal. There is no audio analysis, user authentication, manual identity correction or identity-to-person-name database link.
7. Review model/dependency licenses and obtain permission for real-world tracking. Never commit secret RTSP credentials or personal videos.

## Credit

The joint matcher's ideas of solving each camera's new people together, giving
every confirmed person an ID, merging only IDs never seen together, and correcting
swapped labels come from Atiqua Abrar's live tracker (`live_tracker.py` in
`Person-tracking-fyp`). They were re-implemented here.

## Licences

This project uses other people's work. Each part keeps its own licence:

| Part | Made by | Licence |
| --- | --- | --- |
| YOLO11 detector and the `ultralytics` package | [Ultralytics](https://github.com/ultralytics/ultralytics) | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE), or a paid [Ultralytics Enterprise licence](https://ultralytics.com/license) |
| ByteTrack tracker from the `supervision` package | [Roboflow](https://github.com/roboflow/supervision) | [MIT](https://github.com/roboflow/supervision/blob/develop/LICENSE.md) |
| `torchreid` library and the OSNet / OSNet-AIN model code | [Kaiyang Zhou, deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid) | [MIT](https://github.com/KaiyangZhou/deep-person-reid/blob/master/LICENSE) |
| OSNet-AIN weights (Market-1501 and MSMT17 versions) | [torchreid model zoo](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO) | Trained on the Market-1501 and MSMT17 datasets. Their terms have **not been checked yet**; such datasets are usually for non-commercial research only. |

What this means in practice:

- AGPL-3.0 means anyone who shares this project, or runs it as an online service,
  must also share its full source code under AGPL-3.0, unless they buy an
  Ultralytics Enterprise licence.
- This repository does not have its own licence file yet.
- Check the dataset terms before any use outside university research.
