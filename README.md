# Unified Multi-Camera Person ReID

**One shared architecture for up to eight simultaneous camera sources:** video files, RTSP cameras, USB webcams, HTTP video streams and HTTP JPEG snapshots. All camera inputs pass through the same capture → batched YOLO person detection → independent ByteTrack per camera → shared OSNet ReID → central global identity association → SQLite event history pipeline.

> **Research baseline, not perfect recognition.** A global ID is a tracking hypothesis, not a person's verified name. Similar clothing, occlusions, lighting and camera geometry can cause mistakes. Real deployments require consent, data safeguards and benchmarking with labeled multi-camera video.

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

**Important timing note:** File replay timestamps are based on replay start, not embedded capture timestamps. For valid cross-camera travel-time constraints, use synchronized recordings and correct `offset_seconds` values when necessary. Files recorded on different dates cannot be presumed to represent the same tracking session.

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
pair, evidence summed over time, an ID for everyone, and safe merging. Results on
four labelled clips are in [four_camera_test/NEW_SCENES.md](four_camera_test/NEW_SCENES.md).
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

## Repo relationship

This is a **separate clean implementation**. The original `aaminahhkhan/Person-tracking-fyp` was read for audit only and remains untouched.

Credit: the joint matcher's ideas of solving each camera's new people together,
giving every confirmed person an ID, merging only IDs never seen together, and
correcting swapped labels come from the team's live tracker in
`Person-tracking-fyp` (`live_tracker.py`). They were re-implemented here, not copied.
