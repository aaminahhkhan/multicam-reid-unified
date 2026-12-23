# Four-camera CPU replay

Copy your synchronized recordings into `four_camera_test/videos` as `camera_1.mp4`, `camera_2.mp4`, `camera_3.mp4`, and `camera_4.mp4`. All four clips should start at the same recorded instant and use constant frame rates. You can swap in another set by replacing those four files.

From the repository root in PowerShell:

```powershell
.\four_camera_test\run_cpu.cmd
```

Press **Q** in the preview to finish early. The replay stops when the shortest recording ends. The four panels run left to right from camera 1 to camera 4. Each box shows one ID. `G` is a shared identity assigned from OSNet appearance. While that assignment is pending, `L` shows the camera-local DeepSORT ID. The test uses the confirmed four overlapping angles of one room.

Each run writes `combined.mp4` under `four_camera_test/outputs/<run>` and `diagnostics.json` under `four_camera_test/reports/<run>`. All four feeds advance on a shared timeline. The export plays at the original recorded pace. The live preview aims for that pace and slows together if CPU inference falls behind. The report gives sampled frame skew based on the clip rates and counts preview deadline misses.

Use `--max-seconds 5` for a short test or `--no-preview` to render without opening a window.

## Calibrated matching (recommended for the room clips)

Add `--calibration` with a floor homography file to use the synchronized, floor-calibrated matcher from the four-camera benchmark (`src/multicam/synchronized_ids.py`). It compares all four views together and links people by where their feet stand on the floor, using appearance only when no floor position is available. For the checked-in room clips:

```powershell
.\four_camera_test\run_cpu.cmd --calibration four_camera_test\room-floor-homographies.json
```

Use a calibration file only with the recordings it was measured for. Without `--calibration`, the replay uses the joint matcher for new scenes (see [NEW_SCENES.md](NEW_SCENES.md)); add `--matcher appearance` for the older appearance-only matcher. `diagnostics.json` records which matcher was used.

## Live IDs for the Focus Mode screen

`--events-db` writes the joint matcher's IDs to a new SQLite file **while the cameras run**. The recordings are treated as live cameras: all of them share one clock, they run at real speed, and when the computer is slower than the cameras it skips to the newest frame of every camera. No frame is read before its time, and no ID uses later frames. First install the extra packages once with `python -m pip install -e ".[four-camera]"`.

```powershell
.\four_camera_test\run_cpu.cmd --detector-size 480 --events-db outputs\events_live.db
```

Use `--detector-size 480` for these small clips: the detector is faster and the IDs are better. The install step also adds `onnxruntime`, which runs the same ReID network about twice as fast on a CPU; without it everything still works, only slower. Add `--live` instead of `--events-db` to run at real speed without saving IDs. An existing file is never overwritten.

What a viewer can read during the run:

| Table | Content |
| --- | --- |
| `observations` | One row per tracked box per processed moment. All cameras of one moment appear together. Saved rows are never changed. |
| `live_frames` | The newest picture of each camera as a JPEG, with the boxes found in exactly that picture. Replaced at every moment and emptied when the run ends. |
| `id_corrections` | One row each time an earlier ID turns out to be wrong. |
| `meta` | `replay_epoch` (wall time of video time 0), `live_time` (video time of the newest saved moment, also when nobody is in view), `live_state` (`running` or `ended`). |

Every time in the tables is `replay_epoch` + video time. To follow the run, remember the last `id` and ask for `id > last`.

`status` is `confirmed`, `pending` (no ID yet) or `uncertain`. An uncertain row can still have an ID: the box may have just moved to another person, so do not treat it as that person for blurring.

`id_corrections.kind` is `merged` (`old_global_id` is the same person as `new_global_id`) or `unlinked` (rows of that `camera_id` and `local_id` from `since` until `timestamp` should not have had `old_global_id`). A live system can only notice this afterwards, so a wrong ID can be shown for a short time before the correction.

The computer processes fewer moments when more people are in view (each person in each camera must be compared). The local trackers are told how many frames were skipped, so a walking person keeps the same track, and a track is not handed to an overlapping person who looks clearly different.

Real-speed results on the room clips at size 480, with the Focus Mode screen reading the file at the same time (12-thread laptop CPU, 47 hand-labelled points, two people, each label compared with the nearest processed moment):

| Version | Runs | Moments per second with both people in view | Wrong merges | Runs with a second ID for one person | Right ID, average (lowest to highest) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 8 | about 3 | 0 | 4 | 72% (62 to 89%) |
| Now | 4 | about 3.6 | 0 | 0 | 91% (89 to 94%) |

Live runs differ a little each time because the skipped frames differ. A faster computer skips fewer frames.

This does not carry over to every place. On two hallway recordings with cameras in different rooms (CITIC, 43 labelled points, simulated live speed), the matcher still made wrong merges: 7 over 12 runs, as many as before, and the right ID was shown on only about 37% of the points. The joint matcher assumes that the cameras see the same area.

## Other videos

Add `--videos <folder>` to replay two to eight recordings named `camera_1.mp4`, `camera_2.mp4`, ... from any folder.

## Optional ground truth

Put a CSV named `ground_truth.csv` under `four_camera_test/reports`. Its header is `camera_id,frame,person_id,x1,y1,x2,y2`. Use camera names such as `camera_1`, the zero-based source frame number shown on the overlay, and boxes in original source pixels. Use the same person label in every camera, with one row for each labeled person per frame.

Diagnostics count missed YOLO detections and missed confirmed tracks separately. The evaluator matches boxes one-to-one at 0.5 IoU, counts changes in the last matched local and global IDs per person and camera, and reports distinct labeled people assigned the same global ID. Counts cover the labeled frames processed in that run.
