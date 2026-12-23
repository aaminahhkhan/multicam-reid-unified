"""TEST ONLY: real person boxes, fake per-camera IDs, plus the Focus Mode UI.

Run from the project root:
    python live_demo.py
    python live_demo.py --videos D:\\path\\to\\folder
No cross-camera matching: each camera gets its own IDs.
"""
import argparse
import glob
import json
import os
import sqlite3
import subprocess
import sys
import time

import cv2
from ultralytics import YOLO

DB = "outputs/demo_live.db"
CAMERAS = ["camera_1", "camera_2", "camera_3", "camera_4"]


def main():
    parser = argparse.ArgumentParser(description="TEST-ONLY live Focus Mode demo")
    parser.add_argument(
        "--videos",
        default="four_camera_test/videos",
        help="Folder containing camera_1.mp4 to camera_4.mp4 (default: four_camera_test/videos)",
    )
    args = parser.parse_args()

    caps = [cv2.VideoCapture(os.path.join(args.videos, f"{c}.mp4")) for c in CAMERAS]
    if not all(c.isOpened() for c in caps):
        sys.exit(f"Videos not found in {args.videos}. Expected camera_1.mp4 to camera_4.mp4.")

    local = sorted(glob.glob("yolo*n.pt") + glob.glob("models/yolo*n.pt"))
    weights = local[0] if local else "yolov8n.pt"
    models = [YOLO(weights) for _ in CAMERAS]  # one tracker per camera

    os.makedirs("outputs", exist_ok=True)
    db = sqlite3.connect(DB)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS live_frames(camera_id TEXT PRIMARY KEY,"
               " timestamp REAL, jpeg BLOB, boxes TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS observations(timestamp REAL, camera_id TEXT,"
               " local_id INTEGER, global_id INTEGER, status TEXT, confidence REAL, bbox TEXT)")
    db.execute("DELETE FROM live_frames")
    db.execute("DELETE FROM observations")
    db.commit()

    env = dict(os.environ, PYTHONPATH="src")
    ui = subprocess.Popen([sys.executable, "-m", "multicam.ui", "--db", DB], env=env)
    print("Open the address printed by the UI (usually http://127.0.0.1:8765). Ctrl+C to stop.")

    fps = caps[0].get(cv2.CAP_PROP_FPS) or 25
    position = [0] * len(caps)
    start = time.time()
    try:
        while True:
            for i, (cap, model, name) in enumerate(zip(caps, models, CAMERAS)):
                target = int((time.time() - start) * fps)
                if target < position[i]:
                    continue
                while position[i] < target:  # skip old frames to stay at real speed
                    cap.grab()
                    position[i] += 1
                ok, frame = cap.read()
                position[i] += 1
                if not ok:
                    return
                stamp = time.time()
                result = model.track(frame, persist=True, classes=[0], conf=0.2,
                                     imgsz=416, tracker="bytetrack.yaml", verbose=False)[0]
                boxes = []
                if result.boxes.id is not None:
                    for xyxy, track, conf in zip(result.boxes.xyxy.tolist(),
                                                 result.boxes.id.int().tolist(),
                                                 result.boxes.conf.tolist()):
                        bbox = [int(v) for v in xyxy]
                        gid = (i + 1) * 1000 + track
                        boxes.append({"local_id": track, "global_id": gid,
                                      "status": "confirmed", "bbox": bbox})
                        db.execute("INSERT INTO observations VALUES (?,?,?,?,?,?,?)",
                                   (stamp, name, track, gid, "confirmed", conf, json.dumps(bbox)))
                jpeg = cv2.imencode(".jpg", frame)[1].tobytes()
                db.execute("INSERT OR REPLACE INTO live_frames VALUES (?,?,?,?)",
                           (name, stamp, jpeg, json.dumps(boxes)))
                db.commit()
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        print("Videos finished or stopped. Press Enter to close the UI.")
        try:
            input()
        except (KeyboardInterrupt, EOFError):
            pass
        ui.terminate()


if __name__ == "__main__":
    main()
