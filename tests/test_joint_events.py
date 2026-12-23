import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from multicam.focus_store import SqliteFocusStore
from multicam.inference import LocalObservation
from multicam.joint_events import JointEvents
from multicam.joint_ids import JointIDs

START = 1_790_000_000.0
BOX = (20.0, 30.0, 80.0, 170.0)


def feed(events, camera, frame, local_id, gid, reason="existing_local_track", trusted=False):
    packet = SimpleNamespace(camera_id=camera, timestamp=frame / 25)
    result = {"global_id": gid, "reason": reason, "trusted": trusted}
    events.observe(packet, [LocalObservation(local_id, BOX, .9)], {(camera, local_id): result})


def saved(path):
    db = sqlite3.connect(path)
    try:
        return db.execute("SELECT camera_id, local_id, global_id, status FROM observations "
                          "ORDER BY id").fetchall()
    finally:
        db.close()


def test_every_frame_is_saved_at_its_video_time(tmp_path):
    path = tmp_path / "joint.db"
    events = JointEvents(path, START)
    for frame in range(110, 120):
        feed(events, "camera_1", frame, 1, 1)
    events.write(lambda gid: gid)
    db = sqlite3.connect(path)
    times = [t for t, in db.execute("SELECT timestamp FROM observations ORDER BY id")]
    epoch, = db.execute("SELECT value FROM meta WHERE key='replay_epoch'").fetchone()
    box, = db.execute("SELECT bbox FROM observations LIMIT 1").fetchone()
    db.close()
    assert np.allclose(np.array(times) - float(epoch), np.arange(110, 120) / 25, atol=1e-5)
    assert json.loads(box) == list(BOX)

    store = SqliteFocusStore(path)
    assert store.observations_at("camera_1", 0.0) == []
    assert len(store.observations_at("camera_1", 4.4)) == 1


def test_merged_ids_are_rewritten_in_earlier_rows(tmp_path):
    events = JointEvents(tmp_path / "joint.db", START)
    feed(events, "camera_1", 0, 1, 2)
    feed(events, "camera_2", 0, 5, 3)
    events.write(lambda gid: {3: 2}.get(gid, gid))
    assert [row[2] for row in saved(events.path)] == [2, 2]


def test_changed_person_loses_the_id_back_to_the_last_clear_view(tmp_path):
    events = JointEvents(tmp_path / "joint.db", START)
    feed(events, "camera_4", 0, 3, None, "awaiting_cross_view_evidence")
    feed(events, "camera_4", 1, 3, 1, trusted=True)
    feed(events, "camera_4", 2, 3, 1)  # the box jumps to someone else around here
    feed(events, "camera_4", 3, 3, 1)
    feed(events, "camera_4", 4, 3, None, "local_track_changed_person")
    feed(events, "camera_4", 5, 3, 2, "matched_jointly")
    events.write(lambda gid: gid)
    assert [row[2:] for row in saved(events.path)] == [
        (None, "pending"), (1, "confirmed"), (None, "uncertain"), (None, "uncertain"),
        (None, "uncertain"), (2, "confirmed")]


def test_conflicting_track_loses_its_whole_link_only(tmp_path):
    events = JointEvents(tmp_path / "joint.db", START)
    feed(events, "camera_1", 0, 7, 1, trusted=True)
    feed(events, "camera_1", 0, 8, 2, trusted=True)
    feed(events, "camera_1", 1, 7, None, "concurrent_local_conflict")
    events.write(lambda gid: gid)
    assert [row[1:] for row in saved(events.path)] == [
        (7, None, "uncertain"), (8, 2, "confirmed"), (7, None, "uncertain")]


def test_existing_file_is_never_overwritten(tmp_path):
    path = tmp_path / "joint.db"
    path.write_text("keep me")
    with pytest.raises(ValueError):
        JointEvents(path, START)
    assert path.read_text() == "keep me"


def test_no_exported_row_mixes_two_people_when_a_local_track_jumps(tmp_path):
    """Real matcher: camera 1's track 1 moves from person a to b while its crops are clipped."""
    a, b = np.eye(8, dtype=np.float32)[:2]
    matcher = JointIDs([("camera_1", "camera_2")])
    events = JointEvents(tmp_path / "joint.db", START)
    truth = []
    for frame in range(60):
        person = "a" if frame < 25 else "b"
        clear = not 20 <= frame < 30
        shown = [("camera_1", 1, person, clear), ("camera_2", 5, "a", True), ("camera_2", 6, "b", True)]
        tracks = [{"camera": camera, "local_id": local, "bbox": list(BOX),
                   "crop": "usable" if ok else "clipped",
                   "osnet": (a if who == "a" else b) if ok else None}
                  for camera, local, who, ok in shown]
        assigned = {(r["camera"], r["local_id"]): r for r in matcher.assign(tracks, "osnet")}
        for camera, local, who, _ in shown:
            events.observe(SimpleNamespace(camera_id=camera, timestamp=frame / 25),
                           [LocalObservation(local, BOX, .9)], assigned)
            truth.append(who)
    events.write(matcher.resolve)
    people = {}
    for (_, _, gid, _), who in zip(saved(events.path), truth):
        if gid is not None:
            people.setdefault(gid, set()).add(who)
    assert sorted(map(sorted, people.values())) == [["a"], ["b"]]
    assert saved(events.path)[-3][2] == saved(events.path)[-1][2]  # b is linked again
