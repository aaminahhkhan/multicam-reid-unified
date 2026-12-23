"""Data adapter for the Focus Mode UI.

Reads sightings from the existing SQLite `EventLog` (`observations` table)
and optional camera video files. Also includes a deterministic synthetic
hallway demo mode (`DemoFocusStore`) so the UI, blur, trails and camera jump
can be demonstrated and tested before real models or live feeds are attached.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import time
from typing import Callable, Protocol

import cv2
import numpy as np

from .focus_render import (
    ObservationRecord,
    SHAPE_SYMBOLS,
    compute_camera_history,
    compute_camera_transition,
    find_next_camera,
    foot_point,
    format_global_id,
    is_confirmed_status,
    plain_status_label,
    style_for_id,
)

FRAME_W = 640
FRAME_H = 360
DEFAULT_STALE_SECONDS = 2.0


@dataclass(frozen=True)
class LiveFramePacket:
    """One camera's newest frame and its exact matching boxes from `live_frames`."""
    camera_id: str
    timestamp: float
    age_seconds: float
    online: bool
    frame: np.ndarray | None
    observations: list[ObservationRecord]


def _parse_live_boxes(camera_id: str, timestamp: float, boxes_json: str | None) -> list[ObservationRecord]:
    if not boxes_json:
        return []
    try:
        raw_boxes = json.loads(boxes_json)
    except (TypeError, ValueError):
        return []
    if not isinstance(raw_boxes, list):
        return []
    parsed: list[ObservationRecord] = []
    for entry in raw_boxes:
        if not isinstance(entry, dict):
            continue
        bbox = entry.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        gid = entry.get("global_id")
        status = str(entry.get("status", "pending"))
        conf = entry.get("confidence")
        conf_val = float(conf) if conf is not None else (0.95 if is_confirmed_status(status) else 0.0)
        parsed.append(ObservationRecord(
            timestamp=float(timestamp),
            camera_id=str(camera_id),
            local_id=int(entry.get("local_id", 0)),
            global_id=int(gid) if gid is not None else None,
            bbox=tuple(float(v) for v in bbox[:4]),
            status=status,
            confidence=conf_val,
        ))
    return parsed


class LiveFocusStore:
    """Read-only live WAL SQLite reader for `live_frames` and `observations`.

    Never caches the database at startup and never reads future rows:
    every trail, identity summary, `came_from`, and history query enforces
    `timestamp <= cutoff_time`.
    """

    is_live = True

    def __init__(
        self,
        db_path: str | Path,
        *,
        stale_seconds: float = DEFAULT_STALE_SECONDS,
        now_fn: Callable[[], float] = time.time,
    ):
        self.db_path = Path(db_path)
        self.source_name = f"LIVE SQLite: {self.db_path.name}"
        self.stale_seconds = max(0.1, float(stale_seconds))
        self.now_fn = now_fn

    def _connect(self) -> sqlite3.Connection | None:
        if not self.db_path.is_file():
            return None
        conn = sqlite3.connect(str(self.db_path), timeout=2.0)
        try:
            conn.execute("PRAGMA query_only=ON")
        except sqlite3.Error:
            pass
        return conn

    def _fetch_live_rows(self) -> list[tuple[str, float, bytes | None, str | None]]:
        conn = self._connect()
        if conn is None:
            return []
        try:
            return conn.execute(
                "SELECT camera_id, timestamp, jpeg, boxes FROM live_frames ORDER BY camera_id ASC"
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()

    def _fetch_observations_up_to(
        self,
        cutoff_time: float,
        *,
        global_id: int | None = None,
        camera_id: str | None = None,
    ) -> list[ObservationRecord]:
        conn = self._connect()
        if conn is None:
            return []
        clauses = ["timestamp <= ?"]
        params: list[object] = [float(cutoff_time)]
        if global_id is not None:
            clauses.append("global_id = ?")
            params.append(int(global_id))
        if camera_id is not None:
            clauses.append("camera_id = ?")
            params.append(str(camera_id))
        sql = (
            "SELECT timestamp, camera_id, local_id, global_id, status, confidence, bbox "
            f"FROM observations WHERE {' AND '.join(clauses)} ORDER BY timestamp ASC"
        )
        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()

        records: list[ObservationRecord] = []
        for ts, cam, local_id, gid, status, conf, bbox_json in rows:
            try:
                box = tuple(float(v) for v in json.loads(bbox_json)[:4])
            except (TypeError, ValueError):
                continue
            records.append(ObservationRecord(
                timestamp=float(ts),
                camera_id=str(cam),
                local_id=int(local_id),
                global_id=int(gid) if gid is not None else None,
                bbox=box,
                status=str(status),
                confidence=float(conf),
            ))
        return records

    def list_cameras(self) -> list[str]:
        rows = self._fetch_live_rows()
        return [str(r[0]) for r in rows]

    def get_live_frame(self, camera_id: str) -> LiveFramePacket | None:
        conn = self._connect()
        if conn is None:
            return None
        try:
            row = conn.execute(
                "SELECT camera_id, timestamp, jpeg, boxes FROM live_frames WHERE camera_id = ?",
                (str(camera_id),),
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        finally:
            conn.close()

        if row is None:
            return None
        cam, ts, jpeg_bytes, boxes_json = row
        ts_val = float(ts)
        now = float(self.now_fn())
        age = max(0.0, now - ts_val)
        if age > self.stale_seconds or not jpeg_bytes:
            return LiveFramePacket(
                camera_id=str(cam),
                timestamp=ts_val,
                age_seconds=round(age, 2),
                online=False,
                frame=None,
                observations=[],
            )
        arr = np.frombuffer(bytes(jpeg_bytes), dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return LiveFramePacket(
                camera_id=str(cam),
                timestamp=ts_val,
                age_seconds=round(age, 2),
                online=False,
                frame=None,
                observations=[],
            )
        obs = _parse_live_boxes(str(cam), ts_val, boxes_json)
        return LiveFramePacket(
            camera_id=str(cam),
            timestamp=ts_val,
            age_seconds=round(age, 2),
            online=True,
            frame=frame,
            observations=obs,
        )

    def snapshot_state(self) -> dict:
        now = float(self.now_fn())
        rows = self._fetch_live_rows()
        cameras: list[dict] = []
        fresh_ts_by_cam: dict[str, float] = {}
        for cam, ts, _jpeg, boxes_json in rows:
            ts_val = float(ts)
            age = max(0.0, now - ts_val)
            online = age <= self.stale_seconds
            if online:
                fresh_ts_by_cam[str(cam)] = ts_val
            cameras.append({
                "camera_id": str(cam),
                "timestamp": ts_val,
                "age_seconds": round(age, 2),
                "online": online,
            })

        # Strictly cap identities to <= newest live frame timestamp (never future rows)
        identities: list[dict] = []
        if fresh_ts_by_cam:
            cutoff = max(fresh_ts_by_cam.values())
            obs = self._fetch_observations_up_to(cutoff)
            # Only include rows for each camera that are <= that camera's current frame time
            filtered = [
                r for r in obs
                if r.camera_id in fresh_ts_by_cam and r.timestamp <= fresh_ts_by_cam[r.camera_id]
            ]
            # Also include confirmed/pending IDs from currently fresh frames
            for cam, ts, _jpeg, boxes_json in rows:
                cam_s = str(cam)
                if cam_s in fresh_ts_by_cam:
                    filtered.extend(_parse_live_boxes(cam_s, float(ts), boxes_json))
            identities = _summary_for_ids(filtered)
        else:
            # No fresh cameras right now: still never read future rows past `now`
            obs = self._fetch_observations_up_to(now)
            identities = _summary_for_ids(obs)

        return {
            "source_name": self.source_name,
            "is_live": True,
            "stale_seconds": self.stale_seconds,
            "server_time": now,
            "cameras": cameras,
            "identities": identities,
        }

    def trail_for_camera(self, global_id: int, camera_id: str, cutoff_time: float) -> list[dict]:
        obs = self._fetch_observations_up_to(cutoff_time, global_id=global_id, camera_id=camera_id)
        return _build_trail_dict(obs, global_id, cutoff_time, None).get(camera_id, [])

    def trail_snapshot(self, focus_id: int, active_camera: str | None = None) -> dict:
        now = float(self.now_fn())
        rows = self._fetch_live_rows()
        fresh_ts_by_cam: dict[str, float] = {}
        visible_in: list[str] = []
        for cam, ts, _jpeg, boxes_json in rows:
            cam_s = str(cam)
            ts_val = float(ts)
            if max(0.0, now - ts_val) <= self.stale_seconds:
                fresh_ts_by_cam[cam_s] = ts_val
                boxes = _parse_live_boxes(cam_s, ts_val, boxes_json)
                if any(
                    o.global_id is not None
                    and int(o.global_id) == int(focus_id)
                    and is_confirmed_status(o.status)
                    for o in boxes
                ):
                    visible_in.append(cam_s)

        if not fresh_ts_by_cam:
            cutoff = now
            obs = self._fetch_observations_up_to(cutoff, global_id=focus_id)
        else:
            max_cutoff = max(fresh_ts_by_cam.values())
            raw_obs = self._fetch_observations_up_to(max_cutoff, global_id=focus_id)
            obs = [
                r for r in raw_obs
                if r.camera_id in fresh_ts_by_cam and r.timestamp <= fresh_ts_by_cam[r.camera_id]
                or (r.camera_id not in fresh_ts_by_cam and r.timestamp <= max_cutoff)
            ]
            cutoff = max_cutoff

        trails = _build_trail_dict(obs, focus_id, cutoff, None)
        current_cam = active_camera if active_camera in fresh_ts_by_cam else (visible_in[0] if visible_in else None)
        came_from = (
            compute_camera_transition(obs, focus_id, current_cam, fresh_ts_by_cam.get(current_cam, cutoff))
            if current_cam else None
        )
        history, last_seen = compute_camera_history(obs, focus_id, cutoff)
        style = style_for_id(focus_id)
        return {
            "focus_id": focus_id,
            "label": format_global_id(focus_id),
            "color_name": style.name,
            "hex_color": style.hex_color,
            "shape": style.shape,
            "shape_symbol": SHAPE_SYMBOLS.get(style.shape, "●"),
            "visible_in": visible_in,
            "trails": trails,
            "came_from": came_from,
            "camera_history": history,
            "last_seen": last_seen,
        }


class FocusDataStore(Protocol):
    source_name: str
    is_demo: bool

    def list_cameras(self) -> list[str]: ...
    def time_range(self) -> tuple[float, float]: ...
    def list_identities(self) -> list[dict]: ...
    def frame_at(self, camera_id: str, t: float) -> np.ndarray: ...
    def observations_at(self, camera_id: str, t: float, tolerance: float = 0.25) -> list[ObservationRecord]: ...
    def trail_for(self, global_id: int, t: float, window_seconds: float | None = None) -> dict[str, list[dict]]: ...
    def transitions_for(self, global_id: int, current_camera: str | None, t: float) -> dict: ...
    def all_observations(self) -> list[ObservationRecord]: ...
    def camera_video_path(self, camera_id: str) -> Path | None: ...
    def observations_series(self, camera_id: str) -> list[tuple[float, list[ObservationRecord]]]: ...


def _summary_for_ids(records: list[ObservationRecord]) -> list[dict]:
    by_id: dict[int, list[ObservationRecord]] = {}
    for rec in records:
        if rec.global_id is None:
            continue
        by_id.setdefault(int(rec.global_id), []).append(rec)
    items: list[dict] = []
    for gid in sorted(by_id):
        recs = by_id[gid]
        style = style_for_id(gid)
        cams = sorted({r.camera_id for r in recs})
        best = max(recs, key=lambda r: r.confidence)
        items.append({
            "global_id": gid,
            "label": format_global_id(gid),
            "color_name": style.name,
            "hex_color": style.hex_color,
            "shape": style.shape,
            "shape_symbol": SHAPE_SYMBOLS.get(style.shape, "●"),
            "cameras": cams,
            "sightings": len(recs),
            "first_seen": round(min(r.timestamp for r in recs), 2),
            "last_seen": round(max(r.timestamp for r in recs), 2),
            "status_label": plain_status_label(best.status, best.confidence),
            "confidence": round(float(best.confidence), 3),
        })
    return items


def _build_trail_dict(
    records: list[ObservationRecord],
    global_id: int,
    t: float,
    window_seconds: float | None = None,
) -> dict[str, list[dict]]:
    """Build per-camera foot-point trails up to `t`.

    When `window_seconds` is None (default), returns the full stored path so
    trails never disappear as time advances or after the person leaves a camera.
    """
    cutoff = (t - window_seconds) if window_seconds is not None else None
    trails: dict[str, list[dict]] = {}
    for rec in records:
        if rec.global_id is None or int(rec.global_id) != int(global_id):
            continue
        if rec.timestamp > t:
            continue
        if cutoff is not None and rec.timestamp < cutoff:
            continue
        fx, fy = foot_point(rec.bbox)
        trails.setdefault(rec.camera_id, []).append({
            "t": round(rec.timestamp, 3),
            "x": round(fx, 1),
            "y": round(fy, 1),
        })
    for cam in trails:
        trails[cam].sort(key=lambda p: p["t"])
    return trails


class SqliteFocusStore:
    """Reads recorded sightings from an `EventLog` SQLite DB and optional video files."""

    is_demo = False

    def __init__(self, db_path: str | Path, videos_dir: str | Path | None = None):
        self.db_path = Path(db_path)
        if not self.db_path.is_file():
            raise FileNotFoundError(f"Events database not found: {self.db_path}")
        self.source_name = f"SQLite: {self.db_path.name}"
        self.videos_dir = Path(videos_dir) if videos_dir else None
        self._video_paths: dict[str, Path] = {}
        self._records: list[ObservationRecord] = []
        self._by_camera: dict[str, list[ObservationRecord]] = {}
        self._cam_times: dict[str, list[float]] = {}
        self._load()

    def _load(self) -> None:
        replay_epoch: float | None = None
        conn = sqlite3.connect(str(self.db_path))
        try:
            rows = conn.execute(
                "SELECT timestamp, camera_id, local_id, global_id, status, confidence, bbox "
                "FROM observations ORDER BY timestamp ASC"
            ).fetchall()
            try:
                meta_row = conn.execute("SELECT value FROM meta WHERE key = 'replay_epoch'").fetchone()
                if meta_row is not None:
                    replay_epoch = float(meta_row[0])
            except sqlite3.OperationalError:
                replay_epoch = None
        finally:
            conn.close()

        for ts, cam, local_id, gid, status, conf, bbox_json in rows:
            box = tuple(float(v) for v in json.loads(bbox_json)[:4])
            rec = ObservationRecord(
                timestamp=float(ts),
                camera_id=str(cam),
                local_id=int(local_id),
                global_id=int(gid) if gid is not None else None,
                bbox=box,
                status=str(status),
                confidence=float(conf),
            )
            self._records.append(rec)
            self._by_camera.setdefault(rec.camera_id, []).append(rec)

        if self._records:
            t0 = self._records[0].timestamp
            # Prefer exact ReplayClock wall_start saved in meta table so detections
            # align to video frame 0 instead of shifting the first person back to 0.0 s.
            if replay_epoch is not None:
                offset = replay_epoch
            elif t0 > 1_000_000_000:
                offset = t0
            else:
                offset = 0.0
            if offset:
                self._records = [
                    ObservationRecord(max(0.0, r.timestamp - offset), r.camera_id, r.local_id, r.global_id, r.bbox, r.status, r.confidence)
                    for r in self._records
                ]
                self._by_camera = {}
                for r in self._records:
                    self._by_camera.setdefault(r.camera_id, []).append(r)

        for cam, recs in self._by_camera.items():
            recs.sort(key=lambda r: r.timestamp)
            self._cam_times[cam] = [r.timestamp for r in recs]

        if self.videos_dir and self.videos_dir.is_dir():
            for cam in self.list_cameras():
                for ext in (".mp4", ".avi", ".mov", ".mkv"):
                    cand = self.videos_dir / f"{cam}{ext}"
                    if cand.is_file():
                        self._video_paths[cam] = cand
                        break
                    cand2 = self.videos_dir / f"camera_{cam}{ext}"
                    if cand2.is_file():
                        self._video_paths[cam] = cand2
                        break

    def list_cameras(self) -> list[str]:
        return sorted(self._by_camera.keys())

    def time_range(self) -> tuple[float, float]:
        if not self._records:
            return (0.0, 0.0)
        return (0.0, round(self._records[-1].timestamp, 2))

    def list_identities(self) -> list[dict]:
        return _summary_for_ids(self._records)

    def camera_video_path(self, camera_id: str) -> Path | None:
        return self._video_paths.get(camera_id)

    def frame_at(self, camera_id: str, t: float) -> np.ndarray:
        vp = self._video_paths.get(camera_id)
        if vp is not None:
            cap = cv2.VideoCapture(str(vp))
            try:
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        return frame
            finally:
                cap.release()
        # Clean neutral background when no video file is attached
        canvas = np.full((FRAME_H, FRAME_W, 3), 34, dtype=np.uint8)
        cv2.putText(canvas, f"{camera_id} (no video attached)", (20, FRAME_H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 165, 175), 1, cv2.LINE_AA)
        return canvas

    def observations_at(self, camera_id: str, t: float, tolerance: float = 0.25) -> list[ObservationRecord]:
        recs = self._by_camera.get(camera_id, [])
        times = self._cam_times.get(camera_id, [])
        if not recs:
            return []
        lo = bisect.bisect_left(times, t - tolerance)
        hi = bisect.bisect_right(times, t + tolerance)
        # Keep the latest sighting per local_id within the tolerance window
        latest: dict[int, ObservationRecord] = {}
        for rec in recs[lo:hi]:
            prev = latest.get(rec.local_id)
            if prev is None or abs(rec.timestamp - t) <= abs(prev.timestamp - t):
                latest[rec.local_id] = rec
        return list(latest.values())

    def trail_for(self, global_id: int, t: float, window_seconds: float | None = None) -> dict[str, list[dict]]:
        return _build_trail_dict(self._records, global_id, t, window_seconds)

    def transitions_for(self, global_id: int, current_camera: str | None, t: float) -> dict:
        cams = self.list_cameras()
        cam = current_camera or (cams[0] if cams else "")
        history, last_seen = compute_camera_history(self._records, global_id, t)
        return {
            "came_from": compute_camera_transition(self._records, global_id, cam, t) if cam else None,
            "next_camera": find_next_camera(self._records, global_id, cam, t) if cam else None,
            "camera_history": history,
            "last_seen": last_seen,
        }

    def all_observations(self) -> list[ObservationRecord]:
        return list(self._records)

    def observations_series(self, camera_id: str) -> list[tuple[float, list[ObservationRecord]]]:
        grouped: dict[float, list[ObservationRecord]] = {}
        for rec in self._by_camera.get(camera_id, []):
            grouped.setdefault(round(rec.timestamp, 2), []).append(rec)
        return sorted(grouped.items(), key=lambda item: item[0])


class DemoFocusStore:
    """Deterministic 4-camera synthetic hallway demo for UI walkthroughs and testing."""

    is_demo = True
    source_name = "Synthetic Demo (4 Hallway Cameras)"

    def __init__(self, duration: float = 24.0, step: float = 0.5):
        self.duration = float(duration)
        self.step = float(step)
        self.cameras = ["camera_1", "camera_2", "camera_3", "camera_4"]
        self._records: list[ObservationRecord] = []
        self._by_camera: dict[str, list[ObservationRecord]] = {c: [] for c in self.cameras}
        self._build_demo_tracks()

    def _add(self, t: float, cam: str, local_id: int, gid: int, x: float, y: float, w: float = 54, h: float = 135,
             status: str = "confirmed", conf: float = 0.94) -> None:
        rec = ObservationRecord(
            timestamp=round(t, 2),
            camera_id=cam,
            local_id=local_id,
            global_id=gid,
            bbox=(round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)),
            status=status,
            confidence=conf,
        )
        self._records.append(rec)
        self._by_camera[cam].append(rec)

    def _build_demo_tracks(self) -> None:
        t = 0.0
        while t <= self.duration + 1e-6:
            # G0001 walks: camera_1 (0-6s) -> blind gap (6-8s) -> camera_2 (8-14s) -> camera_3 (15-24s)
            if 0.0 <= t <= 6.0:
                p = t / 6.0
                self._add(t, "camera_1", 1, 1, 60 + 420 * p, 145 + 12 * np.sin(p * 3.14), conf=0.95)
            elif 8.0 <= t <= 14.0:
                p = (t - 8.0) / 6.0
                self._add(t, "camera_2", 3, 1, 500 - 410 * p, 150, conf=0.91)
            elif 15.0 <= t <= 24.0:
                p = (t - 15.0) / 9.0
                self._add(t, "camera_3", 5, 1, 80 + 430 * p, 148, conf=0.88)

            # G0002 walks through camera_1 & camera_2 (bystander to verify blur)
            if 0.0 <= t <= 12.0:
                p = t / 12.0
                self._add(t, "camera_1", 2, 2, 520 - 380 * p, 158, conf=0.92)
            if 6.0 <= t <= 20.0:
                p = (t - 6.0) / 14.0
                self._add(t, "camera_2", 4, 2, 90 + 420 * p, 155, conf=0.72, status="uncertain")

            # G0003 walks in camera_3 and camera_4
            if 10.0 <= t <= 24.0:
                p = (t - 10.0) / 14.0
                self._add(t, "camera_3", 6, 3, 500 - 360 * p, 160, conf=0.93)
            if 0.0 <= t <= 18.0:
                p = t / 18.0
                self._add(t, "camera_4", 7, 3, 110 + 360 * p, 152, conf=0.90)

            t += self.step

    def list_cameras(self) -> list[str]:
        return list(self.cameras)

    def time_range(self) -> tuple[float, float]:
        return (0.0, self.duration)

    def list_identities(self) -> list[dict]:
        return _summary_for_ids(self._records)

    def camera_video_path(self, camera_id: str) -> Path | None:
        return None

    def frame_at(self, camera_id: str, t: float) -> np.ndarray:
        """Render a clean synthetic hallway backdrop with simple person silhouettes."""
        canvas = np.full((FRAME_H, FRAME_W, 3), (42, 46, 54), dtype=np.uint8)
        # Floor perspective lines
        cv2.rectangle(canvas, (0, 210), (FRAME_W, FRAME_H), (62, 66, 74), cv2.FILLED)
        cv2.line(canvas, (0, 210), (FRAME_W, 210), (95, 102, 114), 2)
        for gx in range(0, FRAME_W + 1, 80):
            cv2.line(canvas, (gx, 210), (gx, FRAME_H), (76, 82, 92), 1)
        # Doorway cue unique per camera
        door_x = 80 + (self.cameras.index(camera_id) * 120) % 420 if camera_id in self.cameras else 120
        cv2.rectangle(canvas, (door_x, 95), (door_x + 76, 210), (54, 58, 68), cv2.FILLED)
        cv2.rectangle(canvas, (door_x, 95), (door_x + 76, 210), (110, 118, 130), 2)

        # Draw each person as a clean silhouette inside their bbox so blur is unmistakably visible
        for obs in self.observations_at(camera_id, t):
            x1, y1, x2, y2 = (int(round(v)) for v in obs.bbox)
            cx = (x1 + x2) // 2
            style = style_for_id(obs.global_id)
            jacket_color = tuple(max(40, int(c * 0.78)) for c in style.bgr)
            # Head
            cv2.circle(canvas, (cx, y1 + 18), 14, (205, 185, 165), cv2.FILLED, cv2.LINE_AA)
            # Torso (jacket)
            cv2.rectangle(canvas, (x1 + 6, y1 + 36), (x2 - 6, y1 + 88), jacket_color, cv2.FILLED)
            # Legs
            cv2.rectangle(canvas, (x1 + 10, y1 + 88), (cx - 2, y2 - 4), (45, 50, 62), cv2.FILLED)
            cv2.rectangle(canvas, (cx + 2, y1 + 88), (x2 - 10, y2 - 4), (45, 50, 62), cv2.FILLED)
        return canvas

    def observations_at(self, camera_id: str, t: float, tolerance: float = 0.35) -> list[ObservationRecord]:
        recs = self._by_camera.get(camera_id, [])
        latest: dict[int, ObservationRecord] = {}
        for rec in recs:
            if abs(rec.timestamp - t) <= tolerance:
                prev = latest.get(rec.local_id)
                if prev is None or abs(rec.timestamp - t) < abs(prev.timestamp - t):
                    latest[rec.local_id] = rec
        return list(latest.values())

    def trail_for(self, global_id: int, t: float, window_seconds: float | None = None) -> dict[str, list[dict]]:
        return _build_trail_dict(self._records, global_id, t, window_seconds)

    def transitions_for(self, global_id: int, current_camera: str | None, t: float) -> dict:
        cam = current_camera or self.cameras[0]
        history, last_seen = compute_camera_history(self._records, global_id, t)
        return {
            "came_from": compute_camera_transition(self._records, global_id, cam, t),
            "next_camera": find_next_camera(self._records, global_id, cam, t),
            "camera_history": history,
            "last_seen": last_seen,
        }

    def all_observations(self) -> list[ObservationRecord]:
        return list(self._records)

    def observations_series(self, camera_id: str) -> list[tuple[float, list[ObservationRecord]]]:
        grouped: dict[float, list[ObservationRecord]] = {}
        for rec in self._by_camera.get(camera_id, []):
            grouped.setdefault(rec.timestamp, []).append(rec)
        return sorted(grouped.items(), key=lambda item: item[0])
