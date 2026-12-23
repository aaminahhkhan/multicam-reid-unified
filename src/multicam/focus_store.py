"""Live-only WAL SQLite reader for the Smart Hallway Focus Mode UI.

Reads:
- `live_frames(camera_id TEXT PRIMARY KEY, timestamp REAL, jpeg BLOB, boxes TEXT)`
- `observations(timestamp, camera_id, local_id, global_id, status, confidence, bbox)`
- optional `id_corrections(id, timestamp, kind, camera_id, local_id, old_global_id, new_global_id, since)`

Guarantees:
- Never uses future rows (`timestamp <= cutoff_time`).
- Incremental reads only (`rowid > last_seen_rowid` / `id > last_seen_corr_id`).
- Bounded in-memory observation & correction windows so long runs stay fast.
- Maps merged IDs and clears unlinked tracks strictly using corrections with
  `timestamp <= cutoff_time`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import time
from typing import Callable, Iterable

import cv2
import numpy as np

from .focus_render import (
    DEFAULT_MAX_HISTORY,
    DEFAULT_OVERLAP_GRACE_SECONDS,
    DEFAULT_RECENT_TRAIL_SECONDS,
    ObservationRecord,
    SHAPE_SYMBOLS,
    compute_camera_history,
    compute_camera_transition,
    foot_point,
    format_global_id,
    is_confirmed_status,
    plain_status_label,
    style_for_id,
)

DEFAULT_STALE_SECONDS = 2.0
DEFAULT_MAX_OBSERVATIONS = 2000
DEFAULT_MAX_CORRECTIONS = 1000


@dataclass(frozen=True)
class LiveFramePacket:
    """One camera's newest frame and its exact matching boxes from `live_frames`."""
    camera_id: str
    timestamp: float
    age_seconds: float
    online: bool
    frame: np.ndarray | None
    observations: list[ObservationRecord]
    boxes_valid: bool = True


@dataclass(frozen=True)
class IdCorrection:
    """One row from `id_corrections` (matching `joint_events.py` schema)."""
    id: int
    timestamp: float
    kind: str  # "merged" | "unlinked"
    camera_id: str | None
    local_id: int | None
    old_global_id: int
    new_global_id: int | None
    since: float | None


def _parse_live_boxes_checked(
    camera_id: str,
    timestamp: float,
    boxes_json: str | None,
) -> tuple[list[ObservationRecord], bool]:
    """Parse `boxes` JSON and report whether detection data was valid.

    An empty JSON list `"[]"` is valid (0 people detected).
    `None`, empty string, malformed JSON, non-list JSON, or invalid entries return
    `boxes_valid=False` so focus mode blurs the whole frame strongly.
    """
    if boxes_json is None or not str(boxes_json).strip():
        return [], False
    try:
        raw_boxes = json.loads(boxes_json)
    except (TypeError, ValueError):
        return [], False
    if not isinstance(raw_boxes, list):
        return [], False
    parsed: list[ObservationRecord] = []
    valid = True
    for entry in raw_boxes:
        if not isinstance(entry, dict):
            valid = False
            continue
        bbox = entry.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            valid = False
            continue
        try:
            coords = tuple(float(v) for v in bbox[:4])
        except (TypeError, ValueError):
            valid = False
            continue
        gid = entry.get("global_id")
        status = str(entry.get("status", "pending"))
        conf = entry.get("confidence")
        try:
            conf_val = float(conf) if conf is not None else (0.95 if is_confirmed_status(status) else 0.0)
        except (TypeError, ValueError):
            conf_val = 0.0
        parsed.append(ObservationRecord(
            timestamp=float(timestamp),
            camera_id=str(camera_id),
            local_id=int(entry.get("local_id", 0)),
            global_id=int(gid) if gid is not None else None,
            bbox=coords,
            status=status,
            confidence=conf_val,
        ))
    return parsed, valid


def _parse_live_boxes(camera_id: str, timestamp: float, boxes_json: str | None) -> list[ObservationRecord]:
    parsed, _ = _parse_live_boxes_checked(camera_id, timestamp, boxes_json)
    return parsed


def _build_correction_state(
    corrections: Iterable[IdCorrection],
    cutoff_time: float,
) -> tuple[dict[int, int], list[IdCorrection]]:
    """Build merged-ID redirect map and unlinked intervals up to `cutoff_time`."""
    raw_redirect: dict[int, int] = {}
    unlinked: list[IdCorrection] = []
    for corr in corrections:
        if corr.timestamp > cutoff_time:
            continue
        if corr.kind == "merged" and corr.new_global_id is not None:
            raw_redirect[int(corr.old_global_id)] = int(corr.new_global_id)
        elif corr.kind == "unlinked":
            unlinked.append(corr)

    # Flatten redirect chains safely with cycle protection.
    redirect: dict[int, int] = {}
    for old_id in raw_redirect:
        cur = old_id
        seen = {cur}
        while cur in raw_redirect and raw_redirect[cur] not in seen:
            cur = raw_redirect[cur]
            seen.add(cur)
        redirect[old_id] = cur
    return redirect, unlinked


def resolve_global_id(
    global_id: int | None,
    camera_id: str,
    local_id: int,
    timestamp: float,
    redirect: dict[int, int],
    unlinked: list[IdCorrection],
) -> int | None:
    """Resolve an observation's global_id using merges & unlinks known up to cutoff."""
    if global_id is None:
        return None
    gid = int(global_id)
    for u in unlinked:
        if u.camera_id != camera_id or u.local_id != local_id:
            continue
        if int(u.old_global_id) != gid:
            continue
        since = u.since if u.since is not None else float("-inf")
        if since <= timestamp <= u.timestamp:
            return None
    return redirect.get(gid, gid)


def _apply_corrections_to_obs(
    obs_list: Iterable[ObservationRecord],
    redirect: dict[int, int],
    unlinked: list[IdCorrection],
) -> list[ObservationRecord]:
    if not redirect and not unlinked:
        return list(obs_list)
    resolved: list[ObservationRecord] = []
    for obs in obs_list:
        new_gid = resolve_global_id(
            obs.global_id, obs.camera_id, obs.local_id, obs.timestamp, redirect, unlinked
        )
        if new_gid == obs.global_id:
            resolved.append(obs)
        else:
            # An unlinked box loses its global_id and MUST NOT stay confirmed.
            new_status = "uncertain" if new_gid is None else obs.status
            resolved.append(ObservationRecord(
                timestamp=obs.timestamp,
                camera_id=obs.camera_id,
                local_id=obs.local_id,
                global_id=new_gid,
                bbox=obs.bbox,
                status=new_status,
                confidence=obs.confidence,
            ))
    return resolved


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
    cutoff_time: float,
    window_seconds: float | None = DEFAULT_RECENT_TRAIL_SECONDS,
) -> dict[str, list[dict]]:
    cutoff_min = (cutoff_time - window_seconds) if window_seconds is not None else None
    trails: dict[str, list[dict]] = {}
    for rec in records:
        if rec.global_id is None or int(rec.global_id) != int(global_id):
            continue
        if rec.timestamp > cutoff_time:
            continue
        if cutoff_min is not None and rec.timestamp < cutoff_min:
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


class LiveFocusStore:
    """Read-only live WAL SQLite reader with incremental bounded buffering.

    Reads only NEW rows (`rowid > last_obs_rowid` / `id > last_corr_id`) into a
    bounded in-memory window, never caches stale startup snapshots, and strictly
    enforces `timestamp <= cutoff_time` on every observation and ID correction.
    """

    is_live = True

    def __init__(
        self,
        db_path: str | Path,
        *,
        stale_seconds: float = DEFAULT_STALE_SECONDS,
        max_observations: int = DEFAULT_MAX_OBSERVATIONS,
        max_corrections: int = DEFAULT_MAX_CORRECTIONS,
        overlap_grace_seconds: float = DEFAULT_OVERLAP_GRACE_SECONDS,
        now_fn: Callable[[], float] = time.time,
    ):
        self.db_path = Path(db_path)
        self.source_name = f"SQLite: {self.db_path.name}"
        self.stale_seconds = max(0.1, float(stale_seconds))
        self.max_observations = max(10, int(max_observations))
        self.max_corrections = max(10, int(max_corrections))
        self.overlap_grace_seconds = max(0.5, float(overlap_grace_seconds))
        self.now_fn = now_fn

        self._last_obs_rowid: int = 0
        self._last_corr_id: int = 0
        self._observations: deque[ObservationRecord] = deque(maxlen=self.max_observations)
        self._corrections: deque[IdCorrection] = deque(maxlen=self.max_corrections)
        self._has_id_corrections_table: bool | None = None

        # Telemetry for bounded-read verification
        self.last_obs_rows_read: int = 0
        self.last_corr_rows_read: int = 0

    @property
    def buffered_observations(self) -> int:
        return len(self._observations)

    def _connect(self) -> sqlite3.Connection | None:
        if not self.db_path.is_file():
            return None
        conn = sqlite3.connect(str(self.db_path), timeout=2.0)
        try:
            conn.execute("PRAGMA query_only=ON")
        except sqlite3.Error:
            pass
        return conn

    def _reset_buffers(self) -> None:
        self._last_obs_rowid = 0
        self._last_corr_id = 0
        self._observations.clear()
        self._corrections.clear()
        self._has_id_corrections_table = None

    def _sync_incremental(self, conn: sqlite3.Connection) -> None:
        """Read only rows added since the last poll into bounded memory."""
        self.last_obs_rows_read = 0
        self.last_corr_rows_read = 0

        # Detect DB truncation/recreation (e.g. demo restarted and cleared tables).
        try:
            max_rowid_row = conn.execute("SELECT MAX(rowid) FROM observations").fetchone()
            max_rowid = int(max_rowid_row[0]) if max_rowid_row and max_rowid_row[0] is not None else 0
            if max_rowid < self._last_obs_rowid:
                self._reset_buffers()

            obs_rows = conn.execute(
                "SELECT rowid, timestamp, camera_id, local_id, global_id, status, confidence, bbox "
                "FROM observations WHERE rowid > ? ORDER BY rowid ASC LIMIT ?",
                (self._last_obs_rowid, self.max_observations),
            ).fetchall()
            # If the backlog exceeds max_observations, jump forward to the newest window.
            if max_rowid - self._last_obs_rowid > self.max_observations:
                start_after = max_rowid - self.max_observations
                obs_rows = conn.execute(
                    "SELECT rowid, timestamp, camera_id, local_id, global_id, status, confidence, bbox "
                    "FROM observations WHERE rowid > ? ORDER BY rowid ASC",
                    (start_after,),
                ).fetchall()

            self.last_obs_rows_read = len(obs_rows)
            for rowid, ts, cam, local_id, gid, status, conf, bbox_json in obs_rows:
                self._last_obs_rowid = int(rowid)
                try:
                    box = tuple(float(v) for v in json.loads(bbox_json)[:4])
                except (TypeError, ValueError):
                    continue
                self._observations.append(ObservationRecord(
                    timestamp=float(ts),
                    camera_id=str(cam),
                    local_id=int(local_id),
                    global_id=int(gid) if gid is not None else None,
                    bbox=box,
                    status=str(status),
                    confidence=float(conf),
                ))
        except sqlite3.OperationalError:
            pass

        # Incrementally read `id_corrections` if the table exists.
        try:
            if self._has_id_corrections_table is None:
                tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='id_corrections'"
                ).fetchone()
                self._has_id_corrections_table = tbl is not None
            if self._has_id_corrections_table:
                max_cid_row = conn.execute("SELECT MAX(id) FROM id_corrections").fetchone()
                max_cid = int(max_cid_row[0]) if max_cid_row and max_cid_row[0] is not None else 0
                if max_cid < self._last_corr_id:
                    self._last_corr_id = 0
                    self._corrections.clear()
                corr_rows = conn.execute(
                    "SELECT id, timestamp, kind, camera_id, local_id, old_global_id, new_global_id, since "
                    "FROM id_corrections WHERE id > ? ORDER BY id ASC",
                    (self._last_corr_id,),
                ).fetchall()
                self.last_corr_rows_read = len(corr_rows)
                for cid, ts, kind, cam, local_id, old_gid, new_gid, since in corr_rows:
                    self._last_corr_id = int(cid)
                    self._corrections.append(IdCorrection(
                        id=int(cid),
                        timestamp=float(ts),
                        kind=str(kind),
                        camera_id=str(cam) if cam is not None else None,
                        local_id=int(local_id) if local_id is not None else None,
                        old_global_id=int(old_gid),
                        new_global_id=int(new_gid) if new_gid is not None else None,
                        since=float(since) if since is not None else None,
                    ))
        except sqlite3.OperationalError:
            self._has_id_corrections_table = False

    def _fetch_live_rows(self, conn: sqlite3.Connection) -> list[tuple[str, float, bytes | None, str | None]]:
        try:
            return conn.execute(
                "SELECT camera_id, timestamp, jpeg, boxes FROM live_frames ORDER BY camera_id ASC"
            ).fetchall()
        except sqlite3.OperationalError:
            return []

    def _resolve_canonical_id(self, focus_id: int, cutoff_time: float) -> int:
        redirect, _ = _build_correction_state(self._corrections, cutoff_time)
        return redirect.get(int(focus_id), int(focus_id))

    def _observations_up_to(
        self,
        cutoff_time: float,
        *,
        camera_id: str | None = None,
        global_id: int | None = None,
    ) -> list[ObservationRecord]:
        redirect, unlinked = _build_correction_state(self._corrections, cutoff_time)
        target = redirect.get(int(global_id), int(global_id)) if global_id is not None else None
        raw = [
            obs for obs in self._observations
            if obs.timestamp <= cutoff_time and (camera_id is None or obs.camera_id == camera_id)
        ]
        resolved = _apply_corrections_to_obs(raw, redirect, unlinked)
        if target is not None:
            return [o for o in resolved if o.global_id == target]
        return resolved

    def list_cameras(self) -> list[str]:
        conn = self._connect()
        if conn is None:
            return []
        try:
            return [str(r[0]) for r in self._fetch_live_rows(conn)]
        finally:
            conn.close()

    def get_live_frame(self, camera_id: str) -> LiveFramePacket | None:
        conn = self._connect()
        if conn is None:
            return None
        try:
            self._sync_incremental(conn)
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
        raw_obs, boxes_valid = _parse_live_boxes_checked(str(cam), ts_val, boxes_json)
        redirect, unlinked = _build_correction_state(self._corrections, ts_val)
        obs = _apply_corrections_to_obs(raw_obs, redirect, unlinked)
        return LiveFramePacket(
            camera_id=str(cam),
            timestamp=ts_val,
            age_seconds=round(age, 2),
            online=True,
            frame=frame,
            observations=obs,
            boxes_valid=boxes_valid,
        )

    def snapshot_state(self) -> dict:
        now = float(self.now_fn())
        conn = self._connect()
        rows: list[tuple[str, float, bytes | None, str | None]] = []
        if conn is not None:
            try:
                self._sync_incremental(conn)
                rows = self._fetch_live_rows(conn)
            finally:
                conn.close()

        cameras: list[dict] = []
        fresh_ts_by_cam: dict[str, float] = {}
        live_obs: list[ObservationRecord] = []
        for cam, ts, _jpeg, boxes_json in rows:
            cam_s = str(cam)
            ts_val = float(ts)
            age = max(0.0, now - ts_val)
            online = age <= self.stale_seconds
            if online:
                fresh_ts_by_cam[cam_s] = ts_val
                raw_boxes = _parse_live_boxes(cam_s, ts_val, boxes_json)
                redirect, unlinked = _build_correction_state(self._corrections, ts_val)
                live_obs.extend(_apply_corrections_to_obs(raw_boxes, redirect, unlinked))
            cameras.append({
                "camera_id": cam_s,
                "timestamp": ts_val,
                "age_seconds": round(age, 2),
                "online": online,
            })

        if fresh_ts_by_cam:
            cutoff = max(fresh_ts_by_cam.values())
            hist_obs = self._observations_up_to(cutoff)
            filtered = [
                r for r in hist_obs
                if r.camera_id in fresh_ts_by_cam and r.timestamp <= fresh_ts_by_cam[r.camera_id]
            ]
            filtered.extend(live_obs)
            identities = _summary_for_ids(filtered)
            # Tag each identity with canonical in-view count for the clean top bar
            in_view_ids = {
                r.global_id for r in live_obs
                if r.global_id is not None and is_confirmed_status(r.status)
            }
            for item in identities:
                item["in_view"] = item["global_id"] in in_view_ids
            redirect, _ = _build_correction_state(self._corrections, cutoff)
        else:
            cutoff = now
            identities = _summary_for_ids(self._observations_up_to(now))
            for item in identities:
                item["in_view"] = False
            redirect, _ = _build_correction_state(self._corrections, now)

        return {
            "source_name": self.source_name,
            "is_live": True,
            "stale_seconds": self.stale_seconds,
            "server_time": now,
            "cameras": cameras,
            "identities": identities,
            "redirects": {str(k): v for k, v in redirect.items()},
        }

    def trail_for_camera(
        self,
        global_id: int,
        camera_id: str,
        cutoff_time: float,
        window_seconds: float | None = DEFAULT_RECENT_TRAIL_SECONDS,
    ) -> list[dict]:
        obs = self._observations_up_to(cutoff_time, camera_id=camera_id, global_id=global_id)
        canonical = self._resolve_canonical_id(global_id, cutoff_time)
        return _build_trail_dict(obs, canonical, cutoff_time, window_seconds).get(camera_id, [])

    def trail_snapshot(
        self,
        focus_id: int,
        active_camera: str | None = None,
        *,
        full_trail: bool = False,
        max_history: int = DEFAULT_MAX_HISTORY,
    ) -> dict:
        now = float(self.now_fn())
        conn = self._connect()
        rows: list[tuple[str, float, bytes | None, str | None]] = []
        if conn is not None:
            try:
                self._sync_incremental(conn)
                rows = self._fetch_live_rows(conn)
            finally:
                conn.close()

        fresh_ts_by_cam: dict[str, float] = {}
        for cam, ts, _jpeg, _boxes_json in rows:
            ts_val = float(ts)
            if max(0.0, now - ts_val) <= self.stale_seconds:
                fresh_ts_by_cam[str(cam)] = ts_val

        max_cutoff = max(fresh_ts_by_cam.values()) if fresh_ts_by_cam else now
        canonical_id = self._resolve_canonical_id(focus_id, max_cutoff)

        visible_in: list[str] = []
        for cam, ts, _jpeg, boxes_json in rows:
            cam_s = str(cam)
            if cam_s not in fresh_ts_by_cam:
                continue
            ts_val = float(ts)
            redirect, unlinked = _build_correction_state(self._corrections, ts_val)
            boxes = _apply_corrections_to_obs(
                _parse_live_boxes(cam_s, ts_val, boxes_json), redirect, unlinked
            )
            cam_canonical = redirect.get(int(focus_id), int(focus_id))
            if any(
                o.global_id is not None
                and int(o.global_id) == cam_canonical
                and is_confirmed_status(o.status)
                for o in boxes
            ):
                visible_in.append(cam_s)

        raw_obs = self._observations_up_to(max_cutoff, global_id=canonical_id)
        if fresh_ts_by_cam:
            obs = [
                r for r in raw_obs
                if (r.camera_id in fresh_ts_by_cam and r.timestamp <= fresh_ts_by_cam[r.camera_id])
                or (r.camera_id not in fresh_ts_by_cam and r.timestamp <= max_cutoff)
            ]
        else:
            obs = raw_obs

        window = None if full_trail else DEFAULT_RECENT_TRAIL_SECONDS
        trails = _build_trail_dict(obs, canonical_id, max_cutoff, window)
        current_cam = active_camera if active_camera in fresh_ts_by_cam else (visible_in[0] if visible_in else None)
        came_from = (
            compute_camera_transition(
                obs,
                canonical_id,
                current_cam,
                fresh_ts_by_cam.get(current_cam, max_cutoff),
                overlap_grace_seconds=self.overlap_grace_seconds,
            )
            if current_cam else None
        )
        history, last_seen = compute_camera_history(
            obs,
            canonical_id,
            max_cutoff,
            gap_seconds=self.overlap_grace_seconds,
            max_entries=max_history,
        )
        style = style_for_id(canonical_id)
        return {
            "requested_id": int(focus_id),
            "focus_id": canonical_id,
            "label": format_global_id(canonical_id),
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
