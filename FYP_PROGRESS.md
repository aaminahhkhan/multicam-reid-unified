# FYP progress and handoff

## Workspace boundary
Current Capture 3 work is in the Codex Cloud checkout at `/workspace/multicam-reid-unified`, on `codex/three-camera-reid`, starting at `8502fcf38c57ca3331fae49107d15d1538f27d4f`. This session keeps edits and artifacts in Cloud. The Windows paths below document prior work.

## What the project must do
- Process synchronized camera feeds concurrently, paced by the original recording clock.
- Keep a global ID across overlapping views when both see the same person.
- Retain that ID when the person leaves one camera and later enters another.
- Keep distinct people separate. Report missed detections, split IDs and false merges separately.
- Use consented recordings and anonymous track IDs. Do not equate unrelated clips with a synchronized live-camera test.

## Demonstration and evidence
- Three recordings from CITIC-MTMC Capture 1: HallWide (Hall), HallSeg (Hall side), PF (Passageway). Source and calibration: https://github.com/GTEC-UDC/citic-mtmc-dataset ; videos: https://zenodo.org/records/17512043 (CC BY-NC-SA 4.0).
- Earlier two-camera run: a reference-confirmed volunteer carried G0001 from Hall (~50 s) to Passageway (~81 s). The reverse volunteer did not retain one ID. Global ID numbers are run-specific.
- Three-camera baseline: one Hall-side track was assigned at ~34.6 s, and Hall assigned it a second ID at ~40 s. Declaring the views as overlapping alone did not resolve the split: the cross-angle appearance score was about 0.50.
- Local candidate fix: associate close projected floor positions only for the calibrated Hall pair, requiring consecutive synchronized, mutually unambiguous observations. No blanket reduction in the appearance threshold, and no merging already-confirmed IDs. The prototype assumes approximately level floors and clear foot positions.
- Automated tests: 18 passed, including ambiguity, timing, existing-ID safeguards, and retaining handoff evidence from a calibrated second view.

## Browser checks
- First calibrated run: Hall and Hall side both showed G0001 at 40.4 s. Hall had no ID at the start of the overlap while its local track settled.
- That run split at the later handoff (Hall G0001, Passageway G0004 around 81 s). The gallery retained one Hall appearance sample and multiple opposite-angle Hall-side samples. The follow-up updates and compares the verified views separately. Final Chrome rerun: G0001 appeared in both Hall views at 40.2 s, in Hall at 50.0 s, and in Passageway at 81.2 s and 82.0 s. The different volunteer seen in Passageway at 68.0 s had G0002. Visually checked the saved overlap and Passageway frames in outputs/citic-handoff/calibrated-check-40.2.jpg and calibrated-check-80.8.jpg. These are results for this synchronized recording, not a general accuracy claim.

## Run and find the results
- Chrome on this laptop only: http://127.0.0.1:8769/ then Run live test. The test processes three existing recordings, not webcams, at up to five analyzed frames per second per feed.
- To restart the local server from PowerShell in the project folder:
    $env:PYTHONPATH="$PWD\src"
    $env:YOLO_CONFIG_DIR="$PWD\outputs\runtime-config"
    $env:MPLCONFIGDIR="$PWD\outputs\runtime-config\matplotlib"
    .\.venv\Scripts\python.exe -B -u .\outputs\citic-handoff\live_browser.py --three
- Supervisor video: outputs\FYP - Two-camera tracking demo.mp4. This is the earlier two-camera output, not proof of the newer three-camera fix.
- Main changes: src/multicam/overlap.py, src/multicam/runner.py, src/multicam/identities.py, tests/test_calibrated_overlap.py, and the ignored local demo script outputs/citic-handoff/live_browser.py.

## Before calling it ready
Run the full clip and verify screenshots or logs at the known overlap and handoff moments. Compare more than one volunteer and use another synchronized sequence with multiple people in the overlap to check false merges. Retest reverse handoffs and actual live cameras; eight-camera real-time throughput is not established.

## Three-camera handoff and acceptance

The current scope is Hall Camera 1 (HallWide), Hall Camera 2 (HallSeg), and Passageway (PF). The 2026-12-10 automated suite passed 18 tests. A completed dataset replay saved annotated video for all three cameras and a timeline spanning approximately 173 seconds. Comparing the saved replay with the CITIC labels found a false merge: different volunteers shared G0001 at 7.4 s and 40.2 s. Treat those timestamps as regression cases. Replay output and test-suite success do not establish live accuracy.

Chuchu, please own the physical-camera validation with three authorized, synchronized feeds and consenting volunteers. Record forward and reverse handoffs, two people crossing in the Hall overlap, exits and re-entry, and misses. Share the tested commit, feed labels, run duration, processing rate, and counts for missed detections, ID switches, split IDs, and false merges. Use anonymous IDs and keep stream credentials out of Git. The dataset work continues against CITIC, including the known false merge and a separate labeled sequence. Compare notes here before changing association logic.

For a readiness report, verify identities against labeled observations and report the denominator and errors for each scenario. Require zero observed false merges, ID switches, and missed expected handoffs in the agreed live acceptance scenarios. Report detection recall and any misses explicitly before signing off. Attach compact logs and reports to Git; store footage separately in approved cloud storage.

### Association change under replay test

The two Hall detections at 7.4 s are both volunteer 1. The two Hall detections at 40.2 s are both volunteer 2. The baseline incorrectly reused G0001 across those visits. The candidate change makes appearance-only matches wait for calibrated geometry while the paired view is active, and limits reuse across the Hall pair to eight seconds since the last sighting in either Hall view. Eight seconds is a provisional setting for CITIC Capture 1. Passageway transition windows are still 3–120 seconds.

Chuchu, please share your live-test status here. Can the three physical feeds be run together, and which crossing or handoff cases have you already observed? Please include any split, missed detection, or false merge with its camera and timestamp so it can become a regression case.

### Full replay result for 8ee6d38

The full CITIC Capture 1 replay processed 864 synchronized samples per camera through 172.6 s. The replay verified the frame count and decoded the first and last frames of each annotated MP4 before saving. All 20 automated tests passed.

| Time | Reference observation | Global IDs |
| --- | --- | --- |
| 7.4 s | Volunteer 1 in both Hall views | G0001 in both |
| 40.2 s | Volunteer 2 in both Hall views | G0002 in both |
| 50.0 s to 81.2 s | Volunteer 2 goes from Hall to Passageway | G0002 in both |
| 137.2 s | Volunteer 1 returns to the Hall overlap | G0006 in both, split from G0001 earlier |

The reported reuse of G0001 at 7.4 and 40.2 s is resolved in this replay. The return-path split remains open. These are labeled checkpoint observations. Full-clip identity metrics, additional sequences, and live three-camera validation are pending.

See reports/citic-three-camera-8ee6d38-checkpoints.csv for sampled tracker rows. The three annotated MP4s and complete timeline are on D: under outputs/citic-handoff/saved/CITIC-20261210-175611-o0ewbh11.

## Capture 3 Cloud replay

- Reconstructed the PF and PC checkpoint references from the project handoff. The replay reads the reference only after local tracking and global association complete. The publisher ground truth is stored alongside the recordings and stays outside the tracker.
- Downloaded only HallWide, HallSeg, PF, PC and `capture3_gt.mot.txt` from the [publisher ZIP](https://zenodo.org/records/17512043) using HTTP ranges. Checked the ZIP CRC for each file. Hall calibration matches the [publisher map files](https://github.com/GTEC-UDC/citic-mtmc-dataset/tree/7b2f3a6/map_config).
- Cloud source metadata shows 25 fps and a common zero start. Each replay uses 4,094 source frames and analyzes every second frame, giving 2,047 analyzed frames per camera at 12.5 fps. PC has an extra source frame at index 4,094, outside the shared span. Checkpoint ties use the earlier analyzed frame.
- Both runs use [Ultralytics YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) at input size 480 and upstream [OSNet-AIN x1.0 trained on MSMT17 with `combineall=True`](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO#msmt17-combinealltrue---market1501--dukemtmc-reid). The checkpoint SHA-256 is `8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f`. The original Windows checkpoint's hash is unavailable. Cloud uses Ultralytics 8.4.232, PyTorch 2.15.0+cpu, torchreid 0.2.5, OpenCV 4.14.0.94 and Supervision 0.30.9.
- The replay uses one ByteTrack instance per camera and reconciles complete local tracklets after inference. Consecutive, unambiguous Hall floor projections take priority. Appearance links require plausible travel times and group-wide conflict checks. Same-track box interpolation is limited to bracketed gaps of at most 0.80 s and marked in the timeline and overlays.
- From the Cloud checkout, run `.venv/bin/python tools/replay_citic_capture3.py PF` or `.venv/bin/python tools/replay_citic_capture3.py PC`. Keep these runs sequential to use one three-feed configuration at a time. The default data and weight directories are `outputs/capture3/data` and `outputs/capture3/weights`. Failed audits produce CSV and JSON diagnostics. Passing videos are staged temporarily and promoted only after FFmpeg decodes all three to the expected frame count.

The first PF audit assigned stable IDs at 23 checkpoints. The 65.00 s checkpoint fell on analyzed time 64.96 s inside local PF track 1's 64.56–65.36 s gap. Inspection of the source frames confirmed the same volunteer remained visible and followed the interpolated box through the gap. The Cloud replay therefore caps same-track interpolation at 0.80 s. The initial failed audit remains in `outputs/capture3/diagnostics/PF-initial`.

The first PC inference process crashed after reporting source frame 4,000, before writing an audit. Subsequent integrity checks found an unreadable OpenCV binary and invalid CRCs for the local PC and PF copies. The original versions and bytes were restored from upstream, including the trained OSNet checkpoint, which also failed its original SHA-256. The replay now saves intermediate tracker and calibration state for recovery and verifies source and model hashes around inference.

### PF result

PF passed 24 of 24 checkpoints with 23 detections and one interpolation. Volunteer 1 held G0001 and volunteer 2 held G0004 through the early Hall observations, passageway and Hall return at 144.96 s and 154.96 s, respectively. No checkpoint had a missing box, unassigned track, ambiguous match, ID split or false merge. FFmpeg decoded all 2,047 frames of each of HallWide.mp4, HallSeg.mp4 and PF.mp4. Encoded box overlays were checked at all 24 audit rows. The MP4s, audit, timeline, association decisions and manifest are in `outputs/capture3/passing/PF`.

### PC result

The completed full PC baseline found 26 of 27 boxes. Volunteer 2 missed at PC 38.00 s and split between G0004 in the early Hall and return-leg PC views and G0008 in the outbound PC and final Hall view. The offline refinement with `--refine-pc` used the same YOLO11n weights and 480 input size on the far corridor crop (1100, 0, 1536, 600). It incorporated supplemental boxes inside the published PC floor polygon and tracked the combined observations. The three synchronized recordings were read at the same frame indices, with Hall tracking evidence retained from the baseline. The refinement recovered the 38.00 s box as a real detection and found all 27 boxes.

| Volunteer | Hall start | PC outbound | PC return leg | Hall return |
| --- | --- | --- | --- | --- |
| 1 | G0001 | G0001 | G0001 at 126.00 and 132.00 s | G0001 at 144.96 s |
| 2 | G0004 | G0009 at 32.96, 38.00, 42.96 and 46.96 s | G0004 at 142.00 and 148.96 s | G0009 at 154.96 s |

The refined run had one volunteer with split IDs and zero missed boxes, unassigned tracks, ambiguous matches, checkpoint false merges or checkpoint interpolations. Source-frame inspection showed volunteer 2 in both HallWide and PC at sampled times between 28.96 and 30.16 s on the outbound leg and between 150.40 and 153.04 s on return. Matching the concurrent tracklets would violate the required nonoverlapping-camera model. The same frame grid and topology were retained. The refined audit and `topology-evidence.csv` are in `outputs/capture3/diagnostics/PC`. The baseline audit is in `outputs/capture3/diagnostics/PC-baseline`. PC failed identity acceptance, so only its diagnostics were retained.

All 27 automated tests passed in Cloud. The tracklet reconciliation and PC refinement run offline. The separate same-camera reacquisition change is covered by an automated regression. Physical three-camera synchronization, live handoffs, accuracy and throughput remain unverified.

### PF video follow-up

The PF pass applies to the 24 reference checkpoints. Full-video spot checks found a HallWide ID split outside those checkpoints near 150 s. The returning volunteer shown as G0001 in HallSeg appears with G0008 along the left edge of HallWide. The HallWide timeline contains G0008 from 150.08 through 154.96 s. Treat full-replay identity continuity as open.

### Clipped Hall views and repository replays

The offline replay now accepts a partially clipped Hall track when its floor projection agrees with a clear view over several observations and no competing track is close. It also rejects Hall tracks whose projected feet stay outside the calibrated visible floor. These changes address the return split and several reflected boxes. The expanded Capture 3 PF audit includes both Hall views at 150.40 s and 152.80 s. Capture 1 provides a separate synchronized recording for validation.

The repository keeps combined videos under `verified-replays/` alongside their audits and manifests. The GitHub replay workflow publishes a combined Capture 1 video only when the replay produces a passing export.
