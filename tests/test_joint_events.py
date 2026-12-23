import json
import sqlite3
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from multicam import four_camera
from multicam.focus_store import LiveFocusStore
from multicam.inference import Detection, LocalObservation
from multicam.joint_events import JointEvents
from multicam.joint_ids import JointIDs
from multicam.live_clock import LiveClock, read_frame

START = 1_790_000_000.0
BOX = (20.0, 30.0, 80.0, 170.0)


def feed(events, frame, tracks, redirect=None):
    """`tracks` maps (camera, local ID) to (global ID, reason, trusted)."""
    seen, assigned = {}, {}
    for (camera, local), (gid, reason, trusted) in tracks.items():
        seen.setdefault(camera, []).append(LocalObservation(local, BOX, .9))
        assigned[camera, local] = {"global_id": gid, "reason": reason, "trusted": trusted}
    events.write(frame / 25, list(seen.items()), assigned, redirect or {})


def query(path, sql):
    db = sqlite3.connect(path)
    try:
        return db.execute(sql).fetchall()
    finally:
        db.close()


ROWS = "SELECT camera_id, local_id, global_id, status FROM observations ORDER BY id"
KNOWN = "existing_local_track"


def test_each_moment_is_readable_as_soon_as_it_is_written(tmp_path):
    path = tmp_path / "joint.db"
    events = JointEvents(path, START)
    for n, frame in enumerate(range(110, 120), 1):
        feed(events, frame, {("camera_1", 1): (1, KNOWN, True), ("camera_2", 4): (1, KNOWN, True)})
        rows = query(path, "SELECT timestamp, bbox FROM observations ORDER BY id")
        assert len(rows) == 2 * n
        assert rows[-1][0] - START == pytest.approx(frame / 25, abs=1e-5)
        assert json.loads(rows[-1][1]) == list(BOX)
        meta = dict(query(path, "SELECT key, value FROM meta"))
        assert float(meta["live_time"]) == pytest.approx(frame / 25)
        assert float(meta["replay_epoch"]) == START and meta["live_state"] == "running"
    store = LiveFocusStore(path, now_fn=lambda: START + 4.8)  # the UI reads it while it is being written
    assert [item["global_id"] for item in store.snapshot_state()["identities"]] == [1]
    assert store.trail_snapshot(1)["last_seen"]["timestamp"] == pytest.approx(START + 4.76, abs=.01)
    events.close()
    assert dict(query(path, "SELECT key, value FROM meta"))["live_state"] == "ended"


def test_live_time_moves_on_when_nobody_is_in_view(tmp_path):
    events = JointEvents(tmp_path / "joint.db", START)
    feed(events, 5, {})
    assert query(events.path, "SELECT value FROM meta WHERE key='live_time'") == [("0.200000",)]
    assert query(events.path, ROWS) == []
    with pytest.raises(ValueError):
        feed(events, 4, {})
    events.close()


def test_merge_is_added_and_old_rows_are_left_alone(tmp_path):
    events = JointEvents(tmp_path / "joint.db", START)
    feed(events, 0, {("camera_1", 1): (2, KNOWN, True), ("camera_2", 5): (3, KNOWN, True)})
    before = query(events.path, "SELECT * FROM observations")
    for frame in (25, 50):
        feed(events, frame, {("camera_1", 1): (2, KNOWN, True), ("camera_2", 5): (2, KNOWN, True)}, {3: 2})
    assert query(events.path, "SELECT * FROM observations ORDER BY id")[:2] == before
    assert [row[2] for row in query(events.path, ROWS)] == [2, 3, 2, 2, 2, 2]
    assert query(events.path, "SELECT timestamp, kind, old_global_id, new_global_id FROM id_corrections") == [
        (START + 1, "merged", 3, 2)]
    store = LiveFocusStore(events.path, now_fn=lambda: START + 2)
    assert store.trail_snapshot(3)["focus_id"] == 2  # the screen follows the joined ID
    events.close()


def test_changed_person_is_corrected_back_to_the_last_clear_view(tmp_path):
    events = JointEvents(tmp_path / "joint.db", START)
    key = "camera_4", 3
    feed(events, 0, {key: (None, "awaiting_cross_view_evidence", False)})
    feed(events, 25, {key: (1, KNOWN, True)})
    feed(events, 50, {key: (1, KNOWN, False)})  # the box jumps to someone else around here
    feed(events, 75, {key: (1, KNOWN, False)})
    feed(events, 100, {key: (None, "local_track_changed_person", False)})
    feed(events, 125, {key: (2, "matched_jointly", False)})
    assert [row[2:] for row in query(events.path, ROWS)] == [
        (None, "pending"), (1, "confirmed"), (1, "confirmed"), (1, "confirmed"),
        (None, "uncertain"), (2, "confirmed")]
    assert query(events.path, "SELECT timestamp, kind, camera_id, local_id, old_global_id, new_global_id, "
                              "since FROM id_corrections") == [
        (START + 4, "unlinked", "camera_4", 3, 1, None, START + 2)]
    events.close()


def test_conflict_doubts_the_whole_link_of_that_track_only(tmp_path):
    events = JointEvents(tmp_path / "joint.db", START)
    feed(events, 25, {("camera_1", 7): (1, KNOWN, True), ("camera_1", 8): (2, KNOWN, True)})
    feed(events, 50, {("camera_1", 7): (None, "concurrent_local_conflict", False),
                      ("camera_1", 8): (2, KNOWN, True)})
    assert query(events.path, "SELECT local_id, old_global_id, since FROM id_corrections") == [
        (7, 1, START + 1)]
    events.close()


def test_live_picture_carries_its_own_boxes_and_is_cleared_at_the_end(tmp_path):
    events = JointEvents(tmp_path / "joint.db", START)
    seen = [("camera_1", [LocalObservation(n, BOX, .9) for n in (1, 2, 3)]), ("camera_2", [])]
    assigned = {("camera_1", 1): {"global_id": 1, "reason": KNOWN, "trusted": True},
                ("camera_1", 2): {"global_id": 2, "reason": KNOWN, "trusted": False, "doubted": True},
                ("camera_1", 3): {"global_id": None, "reason": "awaiting_cross_view_evidence"}}
    for frame in (0, 25):
        pictures = {camera: np.full((240, 320, 3), frame * 4, np.uint8) for camera in ("camera_1", "camera_2")}
        events.write(frame / 25, seen, assigned, {}, pictures)
    rows = query(events.path, "SELECT camera_id, timestamp, jpeg, boxes FROM live_frames ORDER BY camera_id")
    assert [row[:2] for row in rows] == [("camera_1", START + 1), ("camera_2", START + 1)]  # newest only
    picture = cv2.imdecode(np.frombuffer(rows[0][2], np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape == (240, 320, 3) and abs(float(picture.mean()) - 100) < 2
    assert [(b["local_id"], b["global_id"], b["status"], b["bbox"]) for b in json.loads(rows[0][3])] == [
        (1, 1, "confirmed", list(BOX)), (2, 2, "uncertain", list(BOX)), (3, None, "pending", list(BOX))]
    assert json.loads(rows[1][3]) == []
    events.close()
    assert query(events.path, "SELECT * FROM live_frames") == []


def test_existing_file_is_never_overwritten(tmp_path):
    path = tmp_path / "joint.db"
    path.write_text("keep me")
    with pytest.raises(ValueError):
        JointEvents(path, START)
    assert path.read_text() == "keep me"


def jumping_track(path, frames):
    """Real matcher: camera 1's track 1 moves from person a to b while its crops are clipped."""
    a, b = np.eye(8, dtype=np.float32)[:2]
    matcher = JointIDs([("camera_1", "camera_2")])
    events = JointEvents(path, START)
    truth = []
    for frame in range(frames):
        person = "a" if frame < 25 else "b"
        clear = not 20 <= frame < 30
        shown = [("camera_1", 1, person, clear), ("camera_2", 5, "a", True), ("camera_2", 6, "b", True)]
        tracks = [{"camera": camera, "local_id": local, "bbox": list(BOX),
                   "crop": "usable" if ok else "clipped",
                   "osnet": (a if who == "a" else b) if ok else None}
                  for camera, local, who, ok in shown]
        assigned = {(r["camera"], r["local_id"]): r for r in matcher.assign(tracks, "osnet")}
        events.write(frame / 25, [("camera_1", [LocalObservation(1, BOX, .9)]),
                                  ("camera_2", [LocalObservation(n, BOX, .9) for n in (5, 6)])],
                     assigned, matcher.redirect)
        truth += [who for _, _, who, _ in shown]
    events.close()
    return truth


def test_no_id_mixes_two_people_once_corrections_are_applied(tmp_path):
    path = tmp_path / "joint.db"
    truth = jumping_track(path, 60)
    rows = query(path, "SELECT timestamp, camera_id, local_id, global_id, status FROM observations ORDER BY id")
    fixes = query(path, "SELECT timestamp, camera_id, local_id, since FROM id_corrections WHERE kind='unlinked'")
    assert len(fixes) == 1
    people = {}
    for (when, camera, local, gid, status), who in zip(rows, truth, strict=True):
        wrong = any((camera, local) == (c, n) and since <= when < fixed for fixed, c, n, since in fixes)
        if gid is not None and not wrong:
            people.setdefault(gid, set()).add(who)
        if gid is not None and camera == "camera_1" and 30 <= round((when - START) * 25) < 32:
            assert status == "uncertain"  # the doubt is already visible before the ID is dropped
    assert sorted(map(sorted, people.values())) == [["a"], ["b"]]
    assert rows[-3][3] == rows[-1][3]  # b is linked again


def test_rows_do_not_depend_on_what_happens_later(tmp_path):
    """A run stopped at frame 28 has exactly the rows a longer run had by then."""
    jumping_track(tmp_path / "short.db", 28)
    jumping_track(tmp_path / "long.db", 60)
    short = query(tmp_path / "short.db", "SELECT * FROM observations ORDER BY id")
    assert query(tmp_path / "long.db", "SELECT * FROM observations ORDER BY id")[:len(short)] == short


def test_clock_waits_for_the_present_and_skips_what_was_missed():
    now = [100.0]
    clock = LiveClock(25, now=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    assert clock.next_tick(0) == 0
    assert clock.next_tick(1) == 1 and now[0] >= 100.04  # waited, did not run ahead
    now[0] = 102.0
    assert clock.next_tick(2) == 50


def test_only_the_wanted_frame_is_decoded_and_nothing_after_it():
    grabbed, decoded = [], []

    class Capture:
        def grab(self):
            grabbed.append(len(grabbed))
            return len(grabbed) <= 10

        def retrieve(self):
            decoded.append(grabbed[-1])
            return True, "frame"

    capture = Capture()
    assert read_frame(capture, -1, 6) == "frame"
    assert decoded == [6] and grabbed[-1] == 6
    assert read_frame(capture, 6, 20) is None


def test_live_run_fills_the_database_while_it_runs(tmp_path, monkeypatch):
    """Whole replay with slow stand-in models: real clock, video files, matcher and SQLite."""
    videos = tmp_path / "videos"
    videos.mkdir()
    for camera in ("camera_1", "camera_2"):
        writer = cv2.VideoWriter(str(videos / f"{camera}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
        for frame in range(75):
            writer.write(np.full((240, 320, 3), frame * 3, dtype=np.uint8))  # brightness = frame number
        writer.release()
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "yolo11n.pt").write_bytes(b"")
    path = tmp_path / "live.db"
    shown = []

    class SlowModels:
        def __init__(self, config):
            pass

        def detect(self, frames):
            if path.exists():
                shown.append((time.time(), [round(float(f.mean()) / 3) for f in frames]))
                time.sleep(.12)  # three camera frames pass during each step
            return [[Detection((40, 40, 100, 190), .95)] for _ in frames]

        def embeddings(self, crops):
            return [np.eye(4, dtype=np.float32)[0] for _ in crops]

    class Track:
        track_id, time_since_update = 7, 0

        def is_confirmed(self):
            return True

        def get_det_supplementary(self):
            return 0

    class DeepSort:
        def __init__(self, **options):
            self.tracker = SimpleNamespace(tracks=[], _match=None)

        def update_tracks(self, raw, embeds, others):
            return [Track() for _ in others]

    monkeypatch.setattr(four_camera, "SharedModels", SlowModels)
    monkeypatch.setitem(sys.modules, "deep_sort_realtime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "deep_sort_realtime.deepsort_tracker", SimpleNamespace(DeepSort=DeepSort))

    failed = []

    def run():
        try:
            four_camera.replay(tmp_path, False, None, videos=videos, events_db=path)
        except BaseException as error:  # shown by the assert below
            failed.append(error)

    worker = threading.Thread(target=run)
    worker.start()
    sizes, pictures = [], {}
    while worker.is_alive():
        if path.exists():
            try:
                rows = query(path, "SELECT timestamp FROM observations")
                for when, jpeg, boxes in query(path, "SELECT timestamp, jpeg, boxes FROM live_frames"):
                    assert when <= time.time()
                    pictures[when] = jpeg, boxes
            except sqlite3.OperationalError:
                rows = []  # tables are being created
            sizes.append(len(rows))
            assert all(when <= time.time() for when, in rows)  # nothing from the future
        time.sleep(.05)
    worker.join()
    assert not failed
    assert len(set(sizes)) >= 5 and sizes == sorted(sizes)  # it grew during the run

    epoch = float(query(path, "SELECT value FROM meta WHERE key='replay_epoch'")[0][0])
    moments = [round((when - epoch) * 25) for when, in
               query(path, "SELECT DISTINCT timestamp FROM observations ORDER BY timestamp")]
    assert moments == [numbers[0] for _, numbers in shown[:len(moments)]]  # row time = frame shown
    assert len(pictures) >= 5
    for when, (jpeg, boxes) in pictures.items():  # each picture is the frame of its own time
        picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert abs(float(picture.mean()) / 3 - (when - epoch) * 25) < 1
        assert [box["bbox"] for box in json.loads(boxes)] == [[40, 40, 100, 190]]
    assert query(path, "SELECT * FROM live_frames") == []
    for wall, numbers in shown:
        assert numbers[0] == numbers[1]                 # both cameras at the same moment
        assert numbers[0] / 25 <= wall - epoch + .02    # never ahead of the clock
        assert wall - epoch - numbers[0] / 25 < .5      # and never far behind it
    assert len(moments) < 40                            # frames were skipped, not queued
