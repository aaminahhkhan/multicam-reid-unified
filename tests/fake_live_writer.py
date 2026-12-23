"""TEST-ONLY FAKE WRITER — NOT FOR PRODUCTION OR EVALUATION.

Plays four video files (camera_1.mp4 .. camera_4.mp4) FORWARD ONLY at real speed
into the live SQLite WAL database (`live_frames` + `observations`) using synthetic
test IDs so the live Focus Mode UI can be tested before the matcher owner wires
the real pipeline writer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import time

import cv2


def _init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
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
    conn.execute("CREATE INDEX IF NOT EXISTS ix_person_time ON observations(global_id, timestamp)")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_camera_time ON observations(camera_id, timestamp)")
    conn.commit()
    return conn


def _synthetic_boxes(cam_idx: int, elapsed: float, w: int, h: int) -> list[dict]:
    """Generate deterministic forward-moving test boxes (no future knowledge)."""
    # G0001 moves smoothly across the frame; first 1.5s is `pending` to verify whole-frame blur.
    phase = (elapsed % 12.0) / 12.0
    x1 = int(w * (0.1 + 0.65 * phase))
    y1 = int(h * 0.25)
    bw = max(36, int(w * 0.14))
    bh = max(72, int(h * 0.55))
    status = "pending" if elapsed < 1.5 else "confirmed"
    boxes = [{
        "local_id": cam_idx + 1,
        "global_id": 1,
        "status": status,
        "bbox": [x1, y1, min(w - 1, x1 + bw), min(h - 1, y1 + bh)],
    }]
    # Second bystander (G0002) moves in the opposite direction (always confirmed).
    bx1 = int(w * (0.75 - 0.60 * phase))
    boxes.append({
        "local_id": cam_idx + 10,
        "global_id": 2,
        "status": "confirmed",
        "bbox": [max(0, bx1), y1 + 8, min(w - 1, max(0, bx1) + bw), min(h - 1, y1 + 8 + bh)],
    })
    return boxes


def run_fake_writer(
    db_path: Path,
    videos_dir: Path,
    *,
    fps: float = 8.0,
    max_seconds: float | None = None,
) -> None:
    cameras = [f"camera_{i}" for i in range(1, 5)]
    caps: dict[str, cv2.VideoCapture] = {}
    for cam in cameras:
        vp = videos_dir / f"{cam}.mp4"
        if not vp.is_file():
            raise FileNotFoundError(f"Video file not found: {vp}")
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {vp}")
        caps[cam] = cap

    conn = _init_db(db_path)
    start = time.monotonic()
    interval = 1.0 / max(1.0, fps)
    next_tick = start
    print(f"[TEST-ONLY FAKE WRITER] Streaming 4 cameras into {db_path} at {fps:.1f} fps (Ctrl+C to stop)")

    try:
        while True:
            now_mono = time.monotonic()
            elapsed = now_mono - start
            if max_seconds is not None and elapsed >= max_seconds:
                break
            now_wall = time.time()
            active = 0
            for idx, cam in enumerate(cameras):
                cap = caps[cam]
                ok, frame = cap.read()
                if not ok or frame is None:
                    # Forward only: when a test video reaches its end, stop writing that camera
                    # so the UI naturally demonstrates NO SIGNAL after 2 seconds.
                    continue
                active += 1
                h, w = frame.shape[:2]
                boxes = _synthetic_boxes(idx, elapsed, w, h)
                enc_ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not enc_ok:
                    continue
                boxes_json = json.dumps(boxes)
                conn.execute(
                    "INSERT INTO live_frames(camera_id, timestamp, jpeg, boxes) VALUES(?,?,?,?) "
                    "ON CONFLICT(camera_id) DO UPDATE SET "
                    "timestamp=excluded.timestamp, jpeg=excluded.jpeg, boxes=excluded.boxes",
                    (cam, now_wall, buf.tobytes(), boxes_json),
                )
                for b in boxes:
                    conn.execute(
                        "INSERT INTO observations(timestamp,camera_id,local_id,global_id,status,confidence,bbox) "
                        "VALUES(?,?,?,?,?,?,?)",
                        (
                            now_wall,
                            cam,
                            b["local_id"],
                            b["global_id"],
                            b["status"],
                            0.92 if b["status"] == "confirmed" else 0.45,
                            json.dumps(b["bbox"]),
                        ),
                    )
            conn.commit()
            if active == 0:
                print("[TEST-ONLY FAKE WRITER] All videos ended (forward-only).")
                break
            next_tick += interval
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
    except KeyboardInterrupt:
        print("\n[TEST-ONLY FAKE WRITER] Stopped.")
    finally:
        for cap in caps.values():
            cap.release()
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="TEST-ONLY fake live writer for Smart Hallway UI")
    parser.add_argument("--db", default="outputs/live.db", help="Target WAL SQLite DB path")
    parser.add_argument("--videos", default="four_camera_test/videos", help="Folder with camera_1..4.mp4")
    parser.add_argument("--fps", type=float, default=8.0, help="Target live publish FPS (default: 8.0)")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional duration limit")
    args = parser.parse_args()
    run_fake_writer(Path(args.db), Path(args.videos), fps=args.fps, max_seconds=args.max_seconds)


if __name__ == "__main__":
    main()
