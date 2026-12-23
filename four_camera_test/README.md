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

## Save the IDs for the Focus Mode screen

Add `--events-db` with a new file name to save the joint matcher's final IDs, then open that file in the UI. First install the extra packages once with `python -m pip install -e ".[four-camera]"`.


```powershell
.\four_camera_test\run_cpu.cmd --no-preview --events-db outputs\events_joint.db
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m multicam.ui --db outputs/events_joint.db --videos four_camera_test/videos
```

The file is written at the end of the run, so later ID merges also fix the earlier rows. Every tracked box in every frame is saved at its video time. An existing file is never overwritten.

Some boxes have no ID on purpose. `pending` means the track had no ID yet. `uncertain` means the local tracker jumped to another person and the matcher noticed it later, so the rows since the last clear view of the first person are left without an ID instead of showing a wrong one.

## Other videos

Add `--videos <folder>` to replay two to eight recordings named `camera_1.mp4`, `camera_2.mp4`, ... from any folder.

## Optional ground truth

Put a CSV named `ground_truth.csv` under `four_camera_test/reports`. Its header is `camera_id,frame,person_id,x1,y1,x2,y2`. Use camera names such as `camera_1`, the zero-based source frame number shown on the overlay, and boxes in original source pixels. Use the same person label in every camera, with one row for each labeled person per frame.

Diagnostics count missed YOLO detections and missed confirmed tracks separately. The evaluator matches boxes one-to-one at 0.5 IoU, counts changes in the last matched local and global IDs per person and camera, and reports distinct labeled people assigned the same global ID. Counts cover the labeled frames processed in that run.
