"""Offline tests for the live-only Focus Mode API and `LiveFocusStore`."""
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
    """High-contrast checkerboard JPEG so whole-frame blur is unambiguously detectable."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            img[y:y + 8, x:x + 8] = (240, 60, 20) if ((x // 8) + (y // 8)) % 2 == 0 else (20, 220, 180)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    decoded = cv2.imdecode(np.frombuffer(buf.tobytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded, buf.tobytes()


def _create_live_db(db_path: Path) -> sqlite3.Connection:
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


def test_live_ui_removes_replay_export_seek_and_next_camera(tmp_path: Path):
    db_path = tmp_path / "live.db"
    _create_live_db(db_path).close()
    client = TestClient(create_app(LiveFocusStore(db_path, now_fn=lambda: 100.0)))

    html = client.get("/").text
    assert "LIVE" in html
    assert "REPLAY" not in html
    assert "time-scrubber" not in html
    assert "play-btn" not in html
    assert "export-btn" not in html
    assert "next seen" not in html.lower()
    for element_id in (
        "camera-grid",
        "focus-status-pill",
        "live-clock",
        "clear-focus-btn",
        "selected-id-box",
        "meta-current-cam",
        "meta-last-seen",
        "meta-came-from",
        "camera-history-list",
    ):
        assert element_id in html

    # Export endpoint must no longer exist
    assert client.post("/api/export", json={"camera_id": "camera_1", "focus_id": 1}).status_code == 404


def test_no_future_rows_used(tmp_path: Path):
    db_path = tmp_path / "live_future.db"
    conn = _create_live_db(db_path)
    _, jpeg = _checker_jpeg()
    now = 1000.0
    # Past sighting in camera_1
    _insert_obs(conn, now - 5.0, "camera_1", 1, 1, "confirmed", 0.92, [20, 30, 80, 170])
    # Current sighting in camera_2
    _insert_obs(conn, now, "camera_2", 2, 1, "confirmed", 0.95, [40, 30, 100, 170])
    # FUTURE rows that MUST NEVER be used
    _insert_obs(conn, now + 10.0, "camera_3", 3, 1, "confirmed", 0.99, [60, 30, 120, 170])
    _insert_obs(conn, now + 10.0, "camera_3", 4, 99, "confirmed", 0.99, [160, 30, 220, 170])
    _upsert_frame(conn, "camera_2", now, jpeg, [
        {"local_id": 2, "global_id": 1, "status": "confirmed", "bbox": [40, 30, 100, 170]},
    ])
    conn.close()

    client = TestClient(create_app(LiveFocusStore(db_path, now_fn=lambda: now)))
    state = client.get("/api/state").json()
    ids = {item["global_id"] for item in state["identities"]}
    assert 99 not in ids

    trail = client.get("/api/trail", params={"focus_id": 1, "camera_id": "camera_2"}).json()
    assert "next_camera" not in trail
    assert "camera_3" not in trail["trails"]
    assert trail["came_from"]["from_camera"] == "camera_1"
    assert trail["last_seen"]["camera_id"] == "camera_2"
    assert all(entry["camera_id"] != "camera_3" for entry in trail["camera_history"])


def test_screen_updates_while_db_grows(tmp_path: Path):
    db_path = tmp_path / "live_grow.db"
    conn = _create_live_db(db_path)
    _, jpeg = _checker_jpeg()
    clock = {"now": 500.0}
    client = TestClient(create_app(LiveFocusStore(db_path, now_fn=lambda: clock["now"])))

    # Initially empty DB -> no cameras
    assert client.get("/api/state").json()["cameras"] == []
    assert client.get("/api/frame", params={"camera_id": "camera_1"}).status_code == 204

    # First frame arrives
    _insert_obs(conn, 500.0, "camera_1", 1, 1, "confirmed", 0.9, [20, 40, 80, 180])
    _upsert_frame(conn, "camera_1", 500.0, jpeg, [
        {"local_id": 1, "global_id": 1, "status": "confirmed", "bbox": [20, 40, 80, 180]},
    ])
    state1 = client.get("/api/state").json()
    assert len(state1["cameras"]) == 1
    assert state1["cameras"][0]["online"] is True
    assert client.get("/api/frame", params={"camera_id": "camera_1"}).status_code == 200

    # Second frame & new person arrive in the growing DB (no server restart!)
    clock["now"] = 500.5
    _insert_obs(conn, 500.5, "camera_1", 1, 1, "confirmed", 0.9, [40, 40, 100, 180])
    _upsert_frame(conn, "camera_1", 500.5, jpeg, [
        {"local_id": 1, "global_id": 1, "status": "confirmed", "bbox": [40, 40, 100, 180]},
        {"local_id": 2, "global_id": 2, "status": "confirmed", "bbox": [160, 40, 220, 180]},
    ])
    dets = client.get("/api/detections", params={"camera_id": "camera_1"}).json()
    assert dets["online"] is True
    assert len(dets["detections"]) == 2
    trail = client.get("/api/trail", params={"focus_id": 1}).json()
    assert len(trail["trails"]["camera_1"]) == 2
    conn.close()


def test_focus_mode_blurs_whole_frame_for_pending_uncertain_and_missing(tmp_path: Path):
    db_path = tmp_path / "live_blur.db"
    conn = _create_live_db(db_path)
    raw, jpeg = _checker_jpeg()
    now = 200.0

    # Case 1: pending target -> ENTIRE frame (including background and box) must be blurred
    _upsert_frame(conn, "camera_1", now, jpeg, [
        {"local_id": 1, "global_id": 1, "status": "pending", "bbox": [40, 40, 120, 180]},
    ])
    client = TestClient(create_app(LiveFocusStore(db_path, now_fn=lambda: now)))
    resp_pending = client.get(
        "/api/frame",
        params={"camera_id": "camera_1", "focus_id": 1, "blur_method": "both", "show_trail": "false"},
    )
    assert resp_pending.status_code == 200
    img_pending = cv2.imdecode(np.frombuffer(resp_pending.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    # Background pixel area far from box is blurred/desaturated
    bg_diff = float(np.mean(np.abs(img_pending[10:60, 220:290].astype(float) - raw[10:60, 220:290].astype(float))))
    box_diff = float(np.mean(np.abs(img_pending[70:150, 60:100].astype(float) - raw[70:150, 60:100].astype(float))))
    assert bg_diff > 20.0
    assert box_diff > 20.0

    # Case 2: confirmed target -> target box stays SHARP, background stays BLURRED
    _upsert_frame(conn, "camera_1", now, jpeg, [
        {"local_id": 1, "global_id": 1, "status": "confirmed", "bbox": [40, 40, 120, 180]},
        {"local_id": 2, "global_id": 2, "status": "confirmed", "bbox": [180, 40, 260, 180]},
    ])
    resp_conf = client.get(
        "/api/frame",
        params={"camera_id": "camera_1", "focus_id": 1, "blur_method": "both", "show_trail": "false"},
    )
    img_conf = cv2.imdecode(np.frombuffer(resp_conf.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    target_diff = float(np.mean(np.abs(img_conf[70:150, 60:100].astype(float) - raw[70:150, 60:100].astype(float))))
    bystander_diff = float(np.mean(np.abs(img_conf[70:150, 200:240].astype(float) - raw[70:150, 200:240].astype(float))))
    bg_diff_conf = float(np.mean(np.abs(img_conf[10:35, 10:150].astype(float) - raw[10:35, 10:150].astype(float))))
    # Confirmed target box stays sharp (high edge energy, low diff vs JPEG re-encode)
    # while both bystander and background are strongly blurred/desaturated.
    assert target_diff < 15.0
    assert bystander_diff > 40.0
    assert bg_diff_conf > 40.0
    assert float(np.std(img_conf[70:150, 60:100])) > 50.0
    assert float(np.std(img_conf[70:150, 200:240])) < 15.0

    # Case 3: missing target (only bystander present) -> ENTIRE frame blurred
    resp_missing = client.get(
        "/api/frame",
        params={"camera_id": "camera_1", "focus_id": 999, "blur_method": "both", "show_trail": "false"},
    )
    img_missing = cv2.imdecode(np.frombuffer(resp_missing.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    all_diff = float(np.mean(np.abs(img_missing.astype(float) - raw.astype(float))))
    assert all_diff > 20.0
    conn.close()


def test_stale_camera_shows_no_signal(tmp_path: Path):
    db_path = tmp_path / "live_stale.db"
    conn = _create_live_db(db_path)
    _, jpeg = _checker_jpeg()
    _upsert_frame(conn, "camera_1", 100.0, jpeg, [
        {"local_id": 1, "global_id": 1, "status": "confirmed", "bbox": [20, 40, 80, 180]},
    ])
    conn.close()

    # 3.0s later -> older than 2.0s stale limit -> NO SIGNAL and NO image
    client = TestClient(create_app(LiveFocusStore(db_path, stale_seconds=2.0, now_fn=lambda: 103.0)))
    state = client.get("/api/state").json()
    assert state["cameras"][0]["online"] is False

    dets = client.get("/api/detections", params={"camera_id": "camera_1"}).json()
    assert dets["online"] is False
    assert dets["detections"] == []

    frame = client.get("/api/frame", params={"camera_id": "camera_1"})
    assert frame.status_code == 204
    assert frame.content == b""

    # Absent camera also returns NO SIGNAL
    assert client.get("/api/frame", params={"camera_id": "camera_9"}).status_code == 204
