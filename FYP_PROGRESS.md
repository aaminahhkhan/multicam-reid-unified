# FYP progress and handoff

## Workspace boundary
Work only on the private multicam-reid-unified checkout: D:\dev\multicam-reid-unified. Keep FYP changes in a dedicated branch of aaminahhkhan/multicam-reid-unified. The user authorized GitHub pushes on 2026-12-10.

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
