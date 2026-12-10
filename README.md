# Unified Multi-Camera Person ReID

**One shared architecture for up to eight simultaneous camera sources:** video files, RTSP cameras, USB webcams, HTTP video streams and HTTP JPEG snapshots. All camera inputs pass through the same capture → batched YOLO person detection → independent ByteTrack per camera → shared OSNet ReID → central global identity association → SQLite event history pipeline.

> **Research baseline, not perfect recognition.** A global ID is a tracking hypothesis, not a person's verified name. Similar clothing, occlusions, lighting and camera geometry can cause mistakes. Real deployments require consent, data safeguards and benchmarking with labeled multi-camera video.

## FYP scope and repository boundaries

**Project owner:** Amina Khan ([`@aaminahhkhan`](https://github.com/aaminahhkhan)).

This private repository, `aaminahhkhan/multicam-reid-unified`, is Amina's separate workspace for implementing and testing the unified tracker. [`Person-tracking-fyp`](https://github.com/aaminahhkhan/Person-tracking-fyp) is the original FYP repository where Amina and her teammate work together. Keep work in the two repositories separate. For this workstream, make changes only in `multicam-reid-unified`. Treat the original repository as read-only if Amina asks for a comparison; do not edit it or push to it.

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

The app needs **an actual person-reidentification-trained** OSNet checkpoint at `models/osnet_person_reid.pth` (or set `reid_checkpoint` to its path). This is intentionally **not included**. ImageNet-only OSNet weights are not sufficient. YOLO may download detection weights on first use.

The code fails clearly if the ReID checkpoint is missing, rather than claiming person identification works without it. Obtain appropriately licensed pretrained weights or train the model on licensed/consented data.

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

The offline suite includes 14 tests: input configuration, bounded queues, global identity handoffs, impossible transitions, ambiguous similarities, eight-source dispatch and an eight-video OpenCV capture integration test.

**The actual YOLO/OSNet models are substituted with deterministic fakes in these tests.** Passing tests does not demonstrate real ReID accuracy or realtime eight-camera GPU throughput.

## Limitations before real deployment

1. Obtain a genuine person-ReID checkpoint; test model-loading compatibility and evaluate accuracy on labeled data.
2. Benchmark eight live streams on target CPU/GPU: throughput, latency, dropped frames, detection recall, IDF1, HOTA, identity switches and false merges.
3. Configure camera adjacency, overlap and travel times for the physical site. Improve synchronization for prerecorded footage from independent devices.
4. The matcher stores global identity galleries **in memory for one run only**; global IDs do not persist across restarts. The event log persists sightings, not identity templates.
5. Reconnects need robust source-epoch handling and more tests under packet loss.
6. Preview uses local OpenCV, not a web portal. There is no audio analysis, user authentication, manual identity correction or identity-to-person-name database link.
7. Review model/dependency licenses and obtain permission for real-world tracking. Never commit secret RTSP credentials or personal videos.

