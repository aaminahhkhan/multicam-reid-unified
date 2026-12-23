"""Save the joint matcher's final IDs in the SQLite format the Focus Mode UI reads.

IDs can still change while the replay runs: two IDs may be merged, and a local
track may turn out to have jumped to another person. So the rows are kept in
memory and written once at the end, with every correction applied.

No ID is ever guessed. When a track changed person, the exact moment is not
known, so its rows since the last clear view of the first person get no ID
("uncertain"). Rows from before a track had any ID stay "pending".
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .events import EventLog


class JointEvents:
    def __init__(self, path: Path, wall_start: float):
        if Path(path).exists():
            raise ValueError(f"{path} already exists. Move it or choose another name.")
        self.path = Path(path)
        self.wall_start = wall_start
        self.rows = []
        self.bound = defaultdict(list)  # track -> its rows under the current ID
        self.trusted = {}               # track -> how many of those rows are safe

    def observe(self, packet, tracks, assigned):
        """Add one camera frame. `assigned` holds the matcher's result per (camera, track)."""
        for track in tracks:
            key = packet.camera_id, track.local_id
            result = assigned[key]
            gid = result["global_id"]
            row = {"time": packet.timestamp, "key": key, "gid": gid, "bbox": track.bbox,
                   "confidence": track.confidence,
                   "status": "pending" if gid is None else "confirmed"}
            self.rows.append(row)
            if result["reason"] in ("local_track_changed_person", "concurrent_local_conflict"):
                # In a conflict the whole link is in doubt, so no row of it is safe.
                safe = (self.trusted.get(key, 0)
                        if result["reason"] == "local_track_changed_person" else 0)
                for old in self.bound[key][safe:] + [row]:
                    old.update(gid=None, status="uncertain")
            if gid is None:
                self.bound.pop(key, None)
                self.trusted.pop(key, None)
                continue
            self.bound[key].append(row)
            if result.get("trusted"):
                self.trusted[key] = len(self.bound[key])

    def write(self, resolve):
        """Write all rows. `resolve` maps an ID to the one it was finally merged into."""
        log = EventLog(str(self.path), min_interval_seconds=0)
        try:
            log.set_meta("replay_epoch", f"{self.wall_start:.6f}")
            for row in self.rows:
                gid = None if row["gid"] is None else resolve(row["gid"])
                log.record(self.wall_start + row["time"], *row["key"], gid, row["status"],
                           float(row["confidence"]), tuple(float(v) for v in row["bbox"]))
        finally:
            log.close()
