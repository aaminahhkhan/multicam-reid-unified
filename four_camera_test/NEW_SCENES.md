# New scenes without floor calibration: joint matcher

Floor calibration (`--calibration`) works well, but it needs measured floor
matrices for every site. On a brand-new video there are none, so the replay had
to fall back to appearance only. That fallback created too many IDs on new
footage: 8 IDs for 3 people on a three-phone "walking" clip.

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

6. **"Not there" is an option.** A person is often hidden in the other view
   (behind a pillar, out of frame, missed by the detector). A link must beat a
   "not visible there" score (`absent`, 0.68), so two people who only look a bit
   alike are not linked just because neither has a rival.
7. **Regrouping.** A person who leaves and comes back, or whose local track
   restarts, may first get a second ID. Two IDs are joined again only when they
   were never seen in one camera at the same moment, their stored crops agree
   strongly (`regroup`, 0.83), and they look more alike than anyone known to be
   a different person.

## Results

Counts are over hand-labelled points (a point inside a person at a fixed frame).
A split is an extra ID for one person; a wrong merge is one ID given to two
different people. "Right ID" is the share of label points that show the
person's main ID. Labels were made by eye.

| Clip (labels) | Wrong merges | Splits | Right ID |
| --- | ---: | ---: | ---: |
| Walking, 3 phones (59) | 0 | 3 | 88% |
| Room, 0 s (47) | 0 | 0 | 94% |
| Room, 15 s (38) | 0 | 0 | 82% |
| EPFL Campus 4 (29) | 0 | 0 | 72% |
| MEVA bus stop, 2 cameras, 3 min (186) | 0 | 5 | 53% |
| Same, detector size 960 | 0 | 4 | 70% |

On the bus stop clip, rules 6 and 7 removed one wrong merge (a person hidden
behind a pillar had been linked to a different person) and three splits. The
detector at size 480 misses 47 of the 186 bus stop points; at 960 it misses 25.
The settings for rules 6 and 7 were chosen on this clip and checked on the others.

## Limits

- One labeller, by eye. The two women in the walking clip wear the same clothes;
  they were told apart by trouser shape and a bracelet.
- The room clip has two people.
- Campus 4 files end at different lengths; only frames 0 to 530 were used.
- Market-1501 OSNet and YOLO11n on a 4-core CPU (about 1 camera-frame per second).
- Crowded scenes still get too many IDs (unlabelled gym clips from MEVA).

## Reproduce

```sh
python tools/replay_room.py --osnet models/osnet_person_reid.pth --detector models/yolo11n.pt \
  --videos <walking folder> --layout four_camera_test/walking-layout.json --step 4 \
  --labels four_camera_test/walking-checkpoints.csv --output outputs/new-scenes/walking

python tools/replay_room.py --osnet models/osnet_person_reid.pth --detector models/yolo11n.pt \
  --videos <campus4 folder> --layout four_camera_test/campus4-layout.json --step 3 \
  --stop-frame 530 --labels four_camera_test/campus4-checkpoints.csv --output outputs/new-scenes/campus4
```

Add `--imgsz 960` for large security footage with small people. Read
`report.json` and look at the `joint` row. To watch a new set of videos:

```powershell
.\four_camera_test\run_cpu.cmd --videos D:\path\to\folder --detector-size 960
```

The folder needs `camera_1.mp4`, `camera_2.mp4`, ... (two to eight views that
start at the same moment).
