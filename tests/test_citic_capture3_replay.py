from pathlib import Path

import numpy as np


def test_sequential_hall_side_tracks_require_strong_same_view_similarity(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from replay_citic_capture3 import reconcile

    first, second = ("HallSide", 1), ("HallSide", 2)
    boxes = {first: {0: None, 10: None}, second: {20: None, 30: None}}
    similarity = .775
    features = {
        first: [np.array([1., 0.])] * 3,
        second: [np.array([similarity, np.sqrt(1 - similarity**2)])] * 3,
    }
    ids, decisions = reconcile(boxes, features, {})
    assert ids[first] != ids[second]
    assert decisions == []


def test_checkpoint_audit_uses_fixed_grid_and_rejects_shared_box(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from replay_citic_capture3 import audit
    from multicam.inference import LocalObservation

    reference = tmp_path / "checkpoints.csv"
    reference.write_text(
        "seconds,camera,volunteer,x,y\n"
        "65.00,Passage,1,15,15\n"
        "65.00,Passage,2,25,25\n"
    )
    earlier = LocalObservation(1, (10, 10, 30, 30), .9)
    later = LocalObservation(2, (20, 20, 30, 30), .9)
    rows = {
        (1624, "Passage"): [(earlier, 1, "detected")],
        (1626, "Passage"): [(later, 2, "detected")],
    }
    report, splits, merges, passed = audit(rows, reference)
    assert [(row["analyzed_seconds"], row["status"]) for row in report] == [
        ("64.96", "ambiguous"), ("64.96", "ambiguous"),
    ]
    assert not splits and not merges and not passed


def test_interpolation_requires_a_short_gap_within_one_local_track(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from replay_citic_capture3 import timeline
    from multicam.inference import LocalObservation

    camera = "Passage"
    boxes = {
        (camera, 1): {0: LocalObservation(1, (0, 0, 20, 40), .9),
                      20: LocalObservation(1, (10, 0, 30, 40), .9)},
        (camera, 2): {30: LocalObservation(2, (15, 0, 35, 40), .9),
                      52: LocalObservation(2, (30, 0, 50, 40), .9)},
    }
    rows = timeline(boxes, {(camera, 1): 1, (camera, 2): 1})
    track, gid, status = rows[10, camera][0]
    assert (track.local_id, track.bbox, gid, status) == (1, (5, 0, 25, 40), 1, "interpolated")
    assert (24, camera) not in rows
    assert (40, camera) not in rows


def test_nonoverlapping_cameras_block_transitive_merge_during_concurrent_tracks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from replay_citic_capture3 import reconcile

    departure, passage, arrival = ("Hall", 1), ("Passage", 1), ("Hall", 2)
    boxes = {
        departure: {0: None, 10: None},
        passage: {100: None, 200: None},
        arrival: {180: None, 230: None},
    }
    identical = [np.array([1., 0.])] * 3
    ids, _ = reconcile(boxes, dict.fromkeys(boxes, identical), {})
    assert ids[passage] != ids[arrival]


def test_clipped_hall_track_needs_repeated_unambiguous_floor_support(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import replay_citic_capture3 as replay
    from types import SimpleNamespace

    calibration = (np.diag([.01, .01, 1.]), 100, 100)
    monkeypatch.setattr(replay, "hall_calibration", lambda: (
        ("Hall", "HallSide"), SimpleNamespace(camera_a=calibration, camera_b=calibration)
    ))
    first, second, rival = ("Hall", 1), ("HallSide", 1), ("HallSide", 2)
    clipped = replay.LocalObservation(1, (0, 20, 20, 60), .9)
    clear = replay.LocalObservation(1, (3, 20, 19, 60), .9)
    similar = replay.LocalObservation(2, (3, 20, 21, 60), .9)
    boxes = {first: dict.fromkeys((0, 2, 4), clipped),
             second: dict.fromkeys((0, 2, 4), clear)}
    ids, _ = replay.reconcile(boxes, {}, {})
    assert ids[first] == ids[second]
    ids, _ = replay.reconcile({**boxes, rival: dict.fromkeys((0, 2, 4), similar)}, {}, {})
    assert ids[first] != ids[second]


def test_floor_guard_rejects_only_tracks_that_stay_outside(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import replay_citic_capture3 as replay
    from types import SimpleNamespace

    calibration = (np.diag([.01, .01, 1.]), 200, 200)
    monkeypatch.setattr(replay, "hall_calibration", lambda: (
        ("Hall", "HallSide"), SimpleNamespace(camera_a=calibration, camera_b=calibration)
    ))
    monkeypatch.setitem(replay.HALL_FOOTPRINTS, "HallSide", [(0, 0), (1, 0), (1, 1), (0, 1)])
    mirror, crossing = ("HallSide", 1), ("HallSide", 2)
    outside = replay.LocalObservation(1, (150, 0, 170, 50), .9)
    inside = replay.LocalObservation(2, (70, 0, 90, 50), .9)
    assert replay.reject_off_floor_tracks({
        mirror: dict.fromkeys((0, 2, 4), outside),
        crossing: {0: outside, 2: outside, 4: inside},
    }) == {mirror: (3, -.6)}
