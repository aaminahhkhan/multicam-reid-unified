"""Write the joint matcher's IDs to SQLite while the cameras are running.

Every processed moment is saved in one transaction as soon as its IDs are known,
so a viewer can follow the file live. Only the present and the past are used, and
a saved row in `observations` is never edited or deleted.

`live_frames` holds only the newest picture of each camera, with the boxes found in
exactly that picture. It is replaced at every moment and emptied when the run ends.

IDs can still change later: two IDs may turn out to be one person, or a local
track may turn out to have jumped to somebody else. New rows then carry the new
ID, and the change itself is added to `id_corrections`:

* merged: `old_global_id` is the same person as `new_global_id`.
* unlinked: rows of (camera_id, local_id) from `since` on should not have carried
  `old_global_id`. It is not known who they show.

All times are `replay_epoch` (in `meta`) + video time. `live_time` in `meta` is the
video time of the newest saved moment, also when nobody is in view. `live_state` is
"running" or "ended".
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2

from .events import EventLog

UNLINKED = ("local_track_changed_person", "concurrent_local_conflict")


class JointEvents:
    def __init__(self, path: Path, epoch: float):
        """`epoch` is the wall time at which video time 0 is (or would have been) shown."""
        if Path(path).exists():
            raise ValueError(f"{path} already exists. Move it or choose another name.")
        self.path = Path(path)
        self.epoch = epoch
        self.newest = float("-inf")
        self.merged = set()  # IDs whose merge has been written
        self.links = {}      # track -> [ID, start of the link, first row since the last clear view]
        self.log = EventLog(str(self.path), min_interval_seconds=0)
        self.db = self.log.db
        self.db.execute("""
        CREATE TABLE id_corrections (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          timestamp REAL NOT NULL,
          kind TEXT NOT NULL,
          camera_id TEXT,
          local_id INTEGER,
          old_global_id INTEGER NOT NULL,
          new_global_id INTEGER,
          since REAL
        )""")
        self.db.execute("""
        CREATE TABLE live_frames (
          camera_id TEXT PRIMARY KEY,
          timestamp REAL NOT NULL,
          jpeg BLOB NOT NULL,
          boxes TEXT NOT NULL
        )""")
        self.log.set_meta("replay_epoch", f"{epoch:.6f}")
        self.log.set_meta("live_state", "running")

    def write(self, timestamp, seen, assigned, redirect, frames=None):
        """Save one moment of all cameras.

        `timestamp` is its video time, `seen` lists (camera, local tracks), `assigned` holds
        the matcher's result per (camera, track) and `redirect` its merged IDs so far.
        `frames` holds the picture of each camera in which those tracks were found.
        """
        if timestamp <= self.newest:
            raise ValueError("Moments must be written in time order")
        self.newest = timestamp
        now = self.epoch + timestamp
        rows, corrections = [], []
        boxes = {camera: [] for camera in frames or {}}
        for old in sorted(set(redirect) - self.merged):
            new = redirect[old]
            while new in redirect:
                new = redirect[new]
            corrections.append((now, "merged", None, None, old, new, None))
            self.merged.add(old)
        for camera, tracks in seen:
            for track in tracks:
                key = camera, track.local_id
                result = assigned[key]
                gid, status = result["global_id"], "confirmed"
                link = self.links.get(key)
                if result["reason"] in UNLINKED:
                    status = "uncertain"
                    if link is not None:
                        # In a conflict the whole link is in doubt, not only its last part.
                        since = (link[2] if result["reason"] == "local_track_changed_person"
                                 else link[1])
                        corrections.append((now, "unlinked", *key, link[0], None,
                                            now if since is None else since))
                        link = None
                elif gid is None:
                    status = "pending"
                elif result.get("doubted"):
                    status = "uncertain"  # the box may have just moved to another person
                if gid is None:
                    self.links.pop(key, None)
                else:
                    link = link or [gid, now, now]
                    link[0] = gid
                    if result.get("trusted"):
                        link[2] = None
                    elif link[2] is None:
                        link[2] = now
                    self.links[key] = link
                bbox, confidence = [float(v) for v in track.bbox], float(track.confidence)
                rows.append((now, *key, gid, status, confidence, json.dumps(bbox)))
                if camera in boxes:
                    boxes[camera].append({"local_id": track.local_id, "global_id": gid, "status": status,
                                          "confidence": confidence, "bbox": bbox})
        pictures = []
        for camera, frame in (frames or {}).items():
            ok, jpeg = cv2.imencode(".jpg", frame)
            if not ok:
                raise RuntimeError(f"Cannot encode the picture of {camera}")
            pictures.append((camera, now, jpeg.tobytes(), json.dumps(boxes[camera])))
        with self.db:  # one transaction: a reader sees all cameras of this moment or none
            self.db.executemany(
                "INSERT INTO observations(timestamp,camera_id,local_id,global_id,status,confidence,bbox)"
                " VALUES(?,?,?,?,?,?,?)", rows)
            self.db.executemany(
                "INSERT INTO id_corrections(timestamp,kind,camera_id,local_id,old_global_id,"
                "new_global_id,since) VALUES(?,?,?,?,?,?,?)", corrections)
            self.db.executemany(
                "INSERT OR REPLACE INTO live_frames(camera_id,timestamp,jpeg,boxes) VALUES(?,?,?,?)", pictures)
            self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('live_time', ?)",
                            (f"{timestamp:.6f}",))

    def close(self):
        try:
            with self.db:
                self.db.execute("DELETE FROM live_frames")
            self.log.set_meta("live_state", "ended")
        finally:
            self.log.close()
