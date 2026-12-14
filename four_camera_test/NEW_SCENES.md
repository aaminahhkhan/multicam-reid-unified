# New scenes without floor calibration: joint matcher

Floor calibration (`--calibration`) works well, but it needs measured floor
matrices for every site. On a brand-new video there are none, so the replay had
to fall back to appearance only. That fallback created too many IDs on new
footage: 8 IDs for 3 people on the team's three-phone "walking" clip.

`src/multicam/joint_ids.py` adds a **joint** matcher for this case. It is now the
default when no calibration file is given.

## What it does

1. **One-to-one per camera pair.** Each pair of cameras is solved jointly
   (Hungarian method), so a person can only claim one partner in the other view.
2. **Evidence over time.** People in the same clothes differ only a little. The
   matcher adds up that small but steady difference over frames, and links two
   views only when the total clearly beats every rival link.
3. **Everyone gets an ID.** A track seen clearly for 6 sampled frames gets an ID
   even before another view confirms it. It is first compared with people who
   left that camera earlier (re-entry).
4. **Safe merging.** Two IDs are joined only with enough joint evidence, and
   never if both were seen in one camera at the same moment.
5. **Local tracker mistakes are undone.** If a camera's DeepSORT track jumps to
   another person, its new crops stop matching its own earlier crops and fit
   another ID better. After 3 such frames the track is unlinked and matched again.
   If two tracks in one camera claim one ID, the one that fits that ID's other
   views better keeps it.

Points 1, 3, 4 and 5 follow the live tracker in the team's Person-tracking project
(`live_tracker.py`: joint assignment, an ID for every confirmed person, "never
seen together" merging, and label correction). No code was copied; the ideas were
re-implemented with this project's safety checks.

## Results

Counts are over hand-labelled points (a point inside a person at a fixed frame).
"Pending" means the person has a box but no shared ID yet. A split is an extra ID
for one person; a wrong merge is one ID given to two different people. The
labels were made by eye; see the notes below.

| Clip (labels) | Method | Pending | ID switches | Splits | Wrong merges |
| --- | --- | ---: | ---: | ---: | ---: |
| Walking, 3 phones (59) | Old appearance matcher | 6 | 2 | 6 | 1 |
| | Synchronized appearance | 30 | 0 | 0 | 0 |
| | **Joint (new)** | **1** | 4 | 3 | **0** |
| | Teammate's tracker | 1 (+3 missed) | 4 | 3 | 2 |
| Room, 0 s (47) | Old appearance matcher | 9 | 0 | 1 | 1 |
| | Calibrated (needs floor matrices) | 3 | 0 | 0 | 0 |
| | **Joint (new, no calibration)** | **2** | 0 | **0** | **0** |
| | Teammate's tracker | 3 (+4 missed) | 1 | 1 | 1 |
| Room, 15 s (38) | Old appearance matcher | 4 | 0 | 0 | 0 |
| | Calibrated | 1 | 0 | 0 | 0 |
| | **Joint (new)** | **1** | 0 | 0 | 0 |
| EPFL Campus 4, held out (29) | Old appearance matcher | 6 | 2 | 2 | 0 |
| | Synchronized appearance | 8 | 1 | 1 | 0 |
| | **Joint (new)** | 6 | **0** | **0** | **0** |
| | Teammate's tracker | 1 | 2 | 2 | 2 |

On the walking clip the joint matcher's splits and switches are all early:
temporary IDs that were later merged. The man had one ID in all three cameras
from the start. From frame 420 (7 s into the 14 s clip) to the end, every person
carries one ID in all three cameras (man = G1, the two women = G2 and G3). On
Campus 4 the four people got four IDs, each the same in every camera it was
assigned in.

The joint settings were chosen on the walking clip and room 0 s. Room 15 s and
Campus 4 were not used for choosing them. Camera-order reversal gives identical
results on every clip.

## Honest limits

- Labels: walking (59 points) and Campus 4 (29 points) were labelled by eye for
  this test. The two women in the walking clip wear the same clothes; they were
  told apart by trouser shape and a bracelet. Room labels are the existing
  `room-checkpoints.csv`.
- The room clip has **two** people. The long-haired person in dark clothes is the
  same man with glasses (ponytail); an earlier note that called this a "woman" and
  a wrong merge was mistaken.
- Campus 4 here is a re-encoded copy whose three files end at different lengths
  (534 to 579 frames); only frames 0 to 530 were used.
- These runs used the Market-1501 OSNet checkpoint and YOLO11n on a 4-core CPU,
  not the MSMT17 checkpoint in BENCHMARK.md. Terrace and Passageway could not be
  re-run here because the EPFL download host was blocked.
- About 22% of Campus 4 points stay pending (small, far people). The matcher
  prefers waiting to guessing.
- Not tested: live cameras, very crowded scenes, people who leave and come back
  after a long time.

## Reproduce

```sh
python tools/replay_room.py --osnet models/osnet_person_reid.pth --detector models/yolo11n.pt \
  --videos <walking folder> --layout four_camera_test/walking-layout.json --step 4 \
  --labels four_camera_test/walking-checkpoints.csv --output outputs/new-scenes/walking

python tools/replay_room.py --osnet models/osnet_person_reid.pth --detector models/yolo11n.pt \
  --videos <campus4 folder> --layout four_camera_test/campus4-layout.json --step 3 \
  --stop-frame 530 --labels four_camera_test/campus4-checkpoints.csv --output outputs/new-scenes/campus4
```

The walking clip is `projects/walking/videos` in the Person-tracking project;
Campus 4 is `projects/campus4/videos` there. Read `report.json` and compare the
`joint` row with the others. To watch a new set of videos with the joint matcher:

```powershell
.\four_camera_test\run_cpu.cmd --videos D:\path\to\folder
```

The folder needs `camera_1.mp4`, `camera_2.mp4`, ... (two to eight views that
start at the same moment).
