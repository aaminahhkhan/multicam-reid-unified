"""Privacy-minimal event trail: time, source, local/global IDs and boxes only."""
from __future__ import annotations

from pathlib import Path
import json
import sqlite3


class EventLog:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""
        CREATE TABLE IF NOT EXISTS observations (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          timestamp REAL NOT NULL,
          camera_id TEXT NOT NULL,
          local_id INTEGER NOT NULL,
          global_id INTEGER,
          status TEXT NOT NULL,
          confidence REAL NOT NULL,
          bbox TEXT NOT NULL
        )""")
        self.db.execute("CREATE INDEX IF NOT EXISTS ix_person_time ON observations(global_id, timestamp)")
        self.db.execute("CREATE INDEX IF NOT EXISTS ix_camera_time ON observations(camera_id, timestamp)")
        self.db.commit()
        self.last_emit: dict[tuple[str, int], tuple[int | None, float]] = {}

    def record(self, timestamp: float, camera_id: str, local_id: int,
               gid: int | None, status: str, confidence: float,
               bbox: tuple[float, ...]) -> None:
        key = (camera_id, local_id)
        previous = self.last_emit.get(key)
        if previous is not None and previous[0] == gid and timestamp - previous[1] < 2.0:
            return
        self.last_emit[key] = (gid, timestamp)
        self.db.execute(
            "INSERT INTO observations(timestamp,camera_id,local_id,global_id,status,confidence,bbox) VALUES(?,?,?,?,?,?,?)",
            (timestamp, camera_id, local_id, gid, status, confidence, json.dumps(bbox)),
        )
        self.db.commit()

    def close(self):
        self.db.close()
