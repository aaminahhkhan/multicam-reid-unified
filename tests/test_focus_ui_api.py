"""Offline tests for the Focus Mode FastAPI backend and SQLite adapter."""
from pathlib import Path

from fastapi.testclient import TestClient

from multicam.events import EventLog
from multicam.focus_store import DemoFocusStore, SqliteFocusStore
from multicam.ui import create_app


def test_demo_ui_endpoints():
    client = TestClient(create_app(DemoFocusStore()))

    home = client.get("/")
    assert home.status_code == 200
    assert "Smart Hallway" in home.text

    state = client.get("/api/state").json()
    assert state["is_demo"] is True
    assert len(state["cameras"]) == 4
    assert len(state["identities"]) >= 3

    dets = client.get("/api/detections", params={"camera_id": "camera_1", "t": 2.0}).json()
    assert dets["camera_id"] == "camera_1"
    assert any(d["global_id"] == 1 for d in dets["detections"])

    frame = client.get(
        "/api/frame",
        params={"camera_id": "camera_1", "t": 2.0, "focus_id": 1, "blur_method": "both", "show_trail": "true"},
    )
    assert frame.status_code == 200
    assert frame.headers["content-type"] == "image/jpeg"
    assert len(frame.content) > 500

    trail = client.get("/api/trail", params={"focus_id": 1, "t": 10.0, "camera_id": "camera_2"}).json()
    assert trail["came_from"] is not None
    assert trail["came_from"]["from_camera"] == "camera_1"
    assert "camera_2" in trail["trails"]

    bad = client.get("/api/detections", params={"camera_id": "missing_cam", "t": 0.0})
    assert bad.status_code == 404


def test_sqlite_focus_store_reads_eventlog(tmp_path: Path):
    db_path = tmp_path / "events.db"
    log = EventLog(str(db_path))
    log.record(10.0, "hall", 1, 1, "confirmed", 0.92, (20, 30, 80, 170))
    log.record(10.0, "hall", 2, 2, "uncertain", 0.62, (150, 30, 210, 170))
    log.record(18.0, "passage", 5, 1, "confirmed", 0.89, (40, 30, 100, 170))
    log.close()

    store = SqliteFocusStore(db_path)
    assert store.list_cameras() == ["hall", "passage"]
    assert store.time_range() == (0.0, 18.0)

    client = TestClient(create_app(store))
    trail = client.get("/api/trail", params={"focus_id": 1, "t": 18.0, "camera_id": "passage"}).json()
    assert trail["came_from"]["from_camera"] == "hall"
    assert trail["came_from"]["seconds_ago"] == 8


def test_sqlite_focus_store_respects_replay_epoch(tmp_path: Path):
    db_path = tmp_path / "events_epoch.db"
    log = EventLog(str(db_path))
    epoch = 1_790_000_000.0
    log.set_meta("replay_epoch", f"{epoch:.6f}")
    # First person enters at t = 4.5s, NOT t = 0.0s
    log.record(epoch + 4.5, "camera_1", 1, 1, "confirmed", 0.9, (20, 30, 80, 170))
    log.close()

    store = SqliteFocusStore(db_path)
    assert store.observations_at("camera_1", 0.0) == []
    assert store.observations_at("camera_1", 4.0) == []
    assert len(store.observations_at("camera_1", 4.5)) == 1
    assert store.time_range() == (0.0, 4.5)


def test_persistent_trail_after_leaving_camera_and_past_20s(tmp_path: Path):
    db_path = tmp_path / "events_long.db"
    log = EventLog(str(db_path), min_interval_seconds=0.0)
    log.record(1.0, "camera_1", 1, 1, "confirmed", 0.9, (20, 30, 80, 170))
    log.record(2.0, "camera_1", 1, 1, "confirmed", 0.9, (40, 30, 100, 170))
    # Person leaves camera_1 and is seen in camera_2 much later (past 20s old window)
    log.record(30.0, "camera_2", 2, 1, "confirmed", 0.9, (60, 30, 120, 170))
    log.close()

    client = TestClient(create_app(SqliteFocusStore(db_path)))
    trail = client.get("/api/trail", params={"focus_id": 1, "t": 32.0, "camera_id": "camera_2"}).json()
    # Full path from camera_1 MUST still be present even 30s later after person left
    assert len(trail["trails"]["camera_1"]) == 2
    assert len(trail["trails"]["camera_2"]) == 1
    assert trail["last_seen"]["camera_id"] == "camera_2"
    assert len(trail["camera_history"]) == 2
    assert trail["camera_history"][0]["camera_id"] == "camera_1"
    assert trail["camera_history"][1]["camera_id"] == "camera_2"


def test_control_room_ui_elements_present():
    client = TestClient(create_app(DemoFocusStore()))
    html = client.get("/").text
    for element_id in (
        "camera-grid",
        "focus-status-pill",
        "live-clock",
        "clear-focus-btn",
        "selected-id-box",
        "meta-current-cam",
        "meta-last-seen",
        "camera-history-list",
    ):
        assert element_id in html
