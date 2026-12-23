# Live Focus Mode — Handoff

Short contract for connecting the live multi-camera matcher to the Focus Mode UI (`python -m multicam.ui --db outputs/live.db`).

## SQLite Contract (WAL mode)

The UI opens the database read-only (`PRAGMA query_only=ON`) and polls incrementally. No startup cache, no saved video files, no future rows (`timestamp <= current_frame_timestamp`).

1. **`live_frames`** (newest frame per camera + exact matching boxes)
   ```sql
   CREATE TABLE live_frames (
     camera_id TEXT PRIMARY KEY,
     timestamp REAL NOT NULL,
     jpeg BLOB NOT NULL,
     boxes TEXT NOT NULL
   );
   ```
   - `boxes`: JSON list of `{"local_id": int, "global_id": int|null, "status": str, "confidence": float, "bbox": [x1, y1, x2, y2]}`
   - Rows older than `2.0 s` (or missing) show `NO SIGNAL` with no image.

2. **`observations`** (append-only history, same clock as `live_frames.timestamp`)
   ```sql
   CREATE TABLE observations (
     timestamp REAL NOT NULL,
     camera_id TEXT NOT NULL,
     local_id INTEGER NOT NULL,
     global_id INTEGER,
     status TEXT NOT NULL,
     confidence REAL NOT NULL,
     bbox TEXT NOT NULL
   );
   ```
   - Read incrementally using `rowid > last_seen_rowid` into a bounded ring buffer (`max_observations=2000`).

3. **`id_corrections`** (optional, matching `joint_events.py` on `joint-events-export`)
   ```sql
   CREATE TABLE id_corrections (
     id INTEGER PRIMARY KEY AUTOINCREMENT,
     timestamp REAL NOT NULL,
     kind TEXT NOT NULL,         -- 'merged' or 'unlinked'
     camera_id TEXT,
     local_id INTEGER,
     old_global_id INTEGER NOT NULL,
     new_global_id INTEGER,
     since REAL
   );
   ```
   - `merged`: maps `old_global_id` -> `new_global_id` (chained redirects flattened).
   - `unlinked`: clears `global_id` for `(camera_id, local_id)` between `since` and `timestamp` (forces blur).
   - Only corrections with `timestamp <= cutoff_time` are applied.

## Privacy & Blur Rules
- In focus mode, the **entire frame** is blurred on the server first.
- Only boxes matching the resolved `focus_id` with a confirmed status (`confirmed`, `matched`, `assigned`, `overlap_linked`) from that exact `live_frames` row are restored sharply.
- Pending, uncertain, unlinked, or missing targets return a fully blurred frame.

## Run
```powershell
# Quick real-detection test demo (test-only per-camera IDs)
python live_demo.py

# Production / matcher-backed live viewer
python -m multicam.ui --db outputs/live.db
```
