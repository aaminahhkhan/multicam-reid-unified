"""Offline tests for the live-only Focus Mode API, ID corrections, bounded reads, and UI."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import cv2
from fastapi.testclient import TestClient
import numpy as np

from multicam.focus_store import LiveFocusStore
from multicam.ui import create_app


def _checker_jpeg(h: int = 240, w: int = 320) -> tuple[np.ndarray, bytes]:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            img[y:y + 8, x:x + 8] = (240, 60, 20) if ((x // 8) + (y // 8)) % 2 == 0 else (20, 220, 180)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    decoded = cv2.imdecode(np.frombuffer(buf.tobytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded, buf.tobytes()


def _create_live_db(db_path: Path, *, with_corrections: bool = True) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS live_frames (
            camera_id TEXT PRIMARY KEY,
            timestamp REAL NOT NULL,
            jpeg BLOB NOT NULL,
            boxes TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL NOT NULL,
            camera_id TEXT NOT NULL,
            local_id INTEGER NOT NULL,
            global_id INTEGER,
            status TEXT NOT NULL,
            confidence REAL NOT NULL,
            bbox TEXT NOT NULL
        )
    """)
    if with_corrections:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS id_corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                kind TEXT NOT NULL,
                camera_id TEXT,
                local_id INTEGER,
                old_global_id INTEGER NOT NULL,
                new_global_id INTEGER,
                since REAL
            )
        """)
    conn.commit()
    return conn


def _upsert_frame(conn: sqlite3.Connection, cam: str, ts: float, jpeg: bytes, boxes: list[dict]) -> None:
    conn.execute(
        "INSERT INTO live_frames(camera_id, timestamp, jpeg, boxes) VALUES(?,?,?,?) "
        "ON CONFLICT(camera_id) DO UPDATE SET "
        "timestamp=excluded.timestamp, jpeg=excluded.jpeg, boxes=excluded.boxes",
        (cam, ts, jpeg, json.dumps(boxes)),
    )
    conn.commit()


def _insert_obs(conn: sqlite3.Connection, ts: float, cam: str, local_id: int, gid: int | None,
                status: str, conf: float, bbox: list[float]) -> None:
    conn.execute(
        "INSERT INTO observations(timestamp, camera_id, local_id, global_id, status, confidence, bbox) "
        "VALUES(?,?,?,?,?,?,?)",
        (ts, cam, local_id, gid, status, conf, json.dumps(bbox)),
    )
    conn.commit()


def _insert_correction(conn: sqlite3.Connection, ts: float, kind: str, old_gid: int,
                       new_gid: int | None = None, cam: str | None = None,
                       local_id: int | None = None, since: float | None = None) -> None:
    conn.execute(
        "INSERT INTO id_corrections(timestamp, kind, camera_id, local_id, old_global_id, new_global_id, since) "
        "VALUES(?,?,?,?,?,?,?)",
        (ts, kind, cam, local_id, old_gid, new_gid, since),
    )
    conn.commit()


def test_ui_declutter_single_live_more_closed_and_readable_font(tmp_path: Path):
    db_path = tmp_path / "live.db"
    _create_live_db(db_path).close()
    client = TestClient(create_app(LiveFocusStore(db_path, now_fn=lambda: 100.0)))

    html = client.get("/").text
    assert html.count("LIVE") == 1
    assert "REPLAY" not in html
    assert "Show everyone" in html
    assert "id=\"more-panel\"" in html
    assert "hidden" in html
    assert "aria-expanded=\"false\"" in html
    assert "export-btn" not in html
    assert "time-scrubber" not in html
    assert "play-btn" not in html
    assert client.post("/api/export", json={"camera_id": "camera_1", "focus_id": 1}).status_code == 404

    css = client.get("/static/styles.css").text
    assert "font-size: 15px;" in css
    assert "font-size: 0.68rem" not in css
    assert "font-size: 0.7rem" not in css
    assert "font-size: 0.72rem" not in css


def test_app_js_updates_buttons_in_place_and_preserves_keyboard_focus():
    js_path = Path("src/multicam/ui/static/app.js")
    js = js_path.read_text(encoding="utf-8")
    # Keyed caches prevent rebuilding ID and bbox buttons on every poll
    assert "idButtons: new Map()" in js
    assert "bboxButtonsByCam: new Map()" in js
    assert "reconcileIdentityButtons()" in js
    assert "reconcileOverlayButtons(" in js
    # Active keyboard focus is explicitly protected from removal during updates
    assert "document.activeElement" in js
    assert "btn !== focusedEl" in js
    # No unconditional innerHTML wipe on identity list or overlays
    assert "el.identityList.innerHTML = \"\"" not in js
    assert "overlay.innerHTML = \"\"" not in js


def test_id_corrections_merge_and_unlink_respect_time(tmp_path: Path):
    db_path = tmp_path / "live_corr.db"
    conn = _create_live_db(db_path)
    raw, jpeg = _checker_jpeg()
    now = 100.0

    # G1 seen in camera_1 at t=90, G2 seen in camera_2 at t=95
    _insert_obs(conn, 90.0, "camera_1", 1, 1, "confirmed", 0.9, [20, 40, 80, 180])
    _insert_obs(conn, 95.0, "camera_2", 2, 2, "confirmed", 0.9, [40, 40, 100, 180])
    # Merge G2 -> G1 at t=98 (current time 100 -> active!)
    _insert_correction(conn, 98.0, "merged", old_gid=2, new_gid=1)
    # Future merge G3 -> G1 at t=120 MUST NOT apply at t=100!
    _insert_obs(conn, 96.0, "camera_3", 3, 3, "confirmed", 0.9, [60, 40, 120, 180])
    _insert_correction(conn, 120.0, "merged", old_gid=3, new_gid=1)
    # Unlink track (camera_4, local_id=4) from G1 between t=95 and t=100
    _insert_obs(conn, 99.0, "camera_4", 4, 1, "confirmed", 0.9, [80, 40, 140, 180])
    _insert_correction(conn, 100.0, "unlinked", old_gid=1, cam="camera_4", local_id=4, since=95.0)

    _upsert_frame(conn, "camera_2", now, jpeg, [
        {"local_id": 2, "global_id": 2, "status": "confirmed", "bbox": [40, 40, 100, 180]},
    ])
    _upsert_frame(conn, "camera_4", now, jpeg, [
        {"local_id": 4, "global_id": 1, "status": "confirmed", "bbox": [80, 40, 140, 180]},
    ])
    conn.close()

    client = TestClient(create_app(LiveFocusStore(db_path, now_fn=lambda: now)))
    state = client.get("/api/state").json()
    assert state["redirects"].get("2") == 1
    assert "3" not in state["redirects"]

    # Focusing old ID G2 resolves to canonical G1 and includes camera_1 + camera_2 trail.
    trail = client.get("/api/trail", params={"focus_id": 2, "full_trail": "true"}).json()
    assert trail["focus_id"] == 1
    assert "camera_1" in trail["trails"]
    assert "camera_2" in trail["trails"]
    assert "camera_3" not in trail["trails"]  # future merge ignored
    assert "camera_4" not in trail["trails"]  # unlinked track cleared

    # Unlinked track in camera_4 MUST be fully blurred in focus mode for G1.
    resp = client.get(
        "/api/frame",
        params={"camera_id": "camera_4", "focus_id": 1, "blur_method": "both", "show_trail": "false"},
    )
    img = cv2.imdecode(np.frombuffer(resp.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert float(np.mean(np.abs(img[70:150, 90:130].astype(float) - raw[70:150, 90:130].astype(float)))) > 30.0


def test_bounded_incremental_reads_over_long_run(tmp_path: Path):
    db_path = tmp_path / "live_bounded.db"
    conn = _create_live_db(db_path)
    _, jpeg = _checker_jpeg()
    store = LiveFocusStore(db_path, max_observations=50, now_fn=lambda: 1000.0)

    # Insert 120 initial rows -> buffer stays capped at 50
    for i in range(120):
        _insert_obs(conn, 900.0 + i * 0.5, "camera_1", 1, 1, "confirmed", 0.9, [20, 40, 80, 180])
    _upsert_frame(conn, "camera_1", 1000.0, jpeg, [
        {"local_id": 1, "global_id": 1, "status": "confirmed", "bbox": [20, 40, 80, 180]},
    ])
    store.snapshot_state()
    assert store.buffered_observations == 50

    # Add only 2 new rows -> next poll reads ONLY those 2 rows (not all 122!)
    _insert_obs(conn, 999.5, "camera_1", 1, 1, "confirmed", 0.9, [25, 40, 85, 180])
    _insert_obs(conn, 1000.0, "camera_1", 1, 1, "confirmed", 0.9, [30, 40, 90, 180])
    store.snapshot_state()
    assert store.last_obs_rows_read == 2
    assert store.buffered_observations == 50

    # No new rows -> next poll reads 0 rows
    store.snapshot_state()
    assert store.last_obs_rows_read == 0
    conn.close()


def test_no_future_rows_used(tmp_path: Path):
    db_path = tmp_path / "live_future.db"
    conn = _create_live_db(db_path)
    _, jpeg = _checker_jpeg()
    now = 1000.0
    _insert_obs(conn, now - 5.0, "camera_1", 1, 1, "confirmed", 0.92, [20, 30, 80, 170])
    _insert_obs(conn, now, "camera_2", 2, 1, "confirmed", 0.95, [40, 30, 100, 170])
    _insert_obs(conn, now + 10.0, "camera_3", 3, 1, "confirmed", 0.99, [60, 30, 120, 170])
    _insert_obs(conn, now + 10.0, "camera_3", 4, 99, "confirmed", 0.99, [160, 30, 220, 170])
    _upsert_frame(conn, "camera_2", now, jpeg, [
        {"local_id": 2, "global_id": 1, "status": "confirmed", "bbox": [40, 30, 100, 170]},
    ])
    conn.close()

    client = TestClient(create_app(LiveFocusStore(db_path, now_fn=lambda: now)))
    ids = {item["global_id"] for item in client.get("/api/state").json()["identities"]}
    assert 99 not in ids

    trail = client.get("/api/trail", params={"focus_id": 1, "camera_id": "camera_2", "full_trail": "true"}).json()
    assert "next_camera" not in trail
    assert "camera_3" not in trail["trails"]
    assert trail["came_from"]["from_camera"] == "camera_1"


def test_focus_mode_blurs_pending_strongly_and_invalid_boxes_whole_frame(tmp_path: Path):
    db_path = tmp_path / "live_blur.db"
    conn = _create_live_db(db_path)
    raw, jpeg = _checker_jpeg()
    now = 200.0

    # Pending selected target -> target is strongly blurred; background is lightly blurred/dimmed
    _upsert_frame(conn, "camera_1", now, jpeg, [
        {"local_id": 1, "global_id": 1, "status": "pending", "bbox": [40, 40, 120, 180]},
    ])
    client = TestClient(create_app(LiveFocusStore(db_path, now_fn=lambda: now)))
    resp_pending = client.get(
        "/api/frame",
        params={"camera_id": "camera_1", "focus_id": 1, "blur_method": "both", "show_trail": "false"},
    )
    img_pending = cv2.imdecode(np.frombuffer(resp_pending.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert float(np.std(img_pending[70:150, 60:100])) < 15.0
    assert float(np.mean(np.abs(img_pending[10:60, 220:290].astype(float) - raw[10:60, 220:290].astype(float)))) > 15.0

    # Confirmed target -> target box sharp, bystander strongly blurred
    _upsert_frame(conn, "camera_1", now, jpeg, [
        {"local_id": 1, "global_id": 1, "status": "confirmed", "bbox": [40, 40, 120, 180]},
        {"local_id": 2, "global_id": 2, "status": "confirmed", "bbox": [180, 40, 260, 180]},
    ])
    resp_conf = client.get(
        "/api/frame",
        params={"camera_id": "camera_1", "focus_id": 1, "blur_method": "both", "show_trail": "false"},
    )
    img_conf = cv2.imdecode(np.frombuffer(resp_conf.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert float(np.std(img_conf[70:150, 60:100])) > 50.0
    assert float(np.std(img_conf[70:150, 200:240])) < 15.0

    # Invalid/malformed detection JSON -> WHOLE frame strongly blurred
    conn.execute(
        "UPDATE live_frames SET boxes = ? WHERE camera_id = 'camera_1'",
        ("{not valid json",),
    )
    conn.commit()
    resp_bad = client.get(
        "/api/frame",
        params={"camera_id": "camera_1", "focus_id": 1, "blur_method": "both", "show_trail": "false"},
    )
    img_bad = cv2.imdecode(np.frombuffer(resp_bad.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert float(np.std(img_bad[70:150, 60:100])) < 15.0
    assert float(np.std(img_bad[10:60, 220:290])) < 15.0
    conn.close()


def test_stale_camera_shows_no_signal(tmp_path: Path):
    db_path = tmp_path / "live_stale.db"
    conn = _create_live_db(db_path)
    _, jpeg = _checker_jpeg()
    _upsert_frame(conn, "camera_1", 100.0, jpeg, [
        {"local_id": 1, "global_id": 1, "status": "confirmed", "bbox": [20, 40, 80, 180]},
    ])
    conn.close()

    client = TestClient(create_app(LiveFocusStore(db_path, stale_seconds=2.0, now_fn=lambda: 103.0)))
    assert client.get("/api/state").json()["cameras"][0]["online"] is False
    assert client.get("/api/detections", params={"camera_id": "camera_1"}).json()["online"] is False
    frame = client.get("/api/frame", params={"camera_id": "camera_1"})
    assert frame.status_code == 204
    assert frame.content == b""
