import numpy as np

from multicam.synchronized_ids import SynchronizedIDs


def observation(camera, tid, sample=(1., 0.), x=50, crop="usable"):
    return {"camera": camera, "local_id": tid, "bbox": [x - 10, 0, x + 10, 100],
            "crop": crop, "osnet": sample}


def test_synchronized_ids_wait_and_do_not_depend_on_camera_order():
    tracks = [observation("1", 1), observation("2", 2),
              observation("1", 3, (0., 1.)), observation("2", 4, (0., 1.))]
    first, second = [SynchronizedIDs([("1", "2")]) for _ in range(2)]
    assert all(row["global_id"] is None for row in first.assign(tracks, "osnet"))
    second.assign(tracks[::-1], "osnet")
    matched = first.assign(tracks, "osnet")
    assert matched == second.assign(tracks[::-1], "osnet")
    ids = {row["local_id"]: row["global_id"] for row in matched}
    assert ids[1] == ids[2] and ids[3] == ids[4] and ids[1] != ids[3]


def test_ambiguous_similar_people_remain_pending():
    tracks = [observation("1", 1), observation("2", 2), observation("2", 3)]
    matcher = SynchronizedIDs([("1", "2")])
    for _ in range(3):
        rows = matcher.assign(tracks, "osnet")
        assert all(row["global_id"] is None for row in rows)
        assert any(edge["reason"] == "ambiguous" for row in rows for edge in row["candidates"])


def test_two_calibrated_peers_can_correct_reused_local_identity():
    calibration = {camera: np.diag([.01, .01, 1.]) for camera in ("1", "2", "3")}
    matcher = SynchronizedIDs([("1", "2"), ("1", "3"), ("2", "3")],
                              homographies=calibration, floor_radius=.35)
    fixed = [observation(c, tid, None, x) for c in ("2", "3")
             for tid, x in ((2, 70), (3, 270))]
    original = [*fixed, observation("1", 1, None, 70, "top_clipped")]
    matcher.assign(original, "osnet")
    initial = matcher.assign(original, "osnet")
    old = {row["local_id"]: row["global_id"] for row in initial if row["camera"] == "2"}
    assert old[2] != old[3]
    moved = [*fixed, observation("1", 1, None, 270, "top_clipped")]
    matcher.assign(moved, "osnet")
    corrected = matcher.assign(moved, "osnet")
    changed = next(row for row in corrected if row["camera"] == "1")
    assert changed["global_id"] == old[3]


def test_concurrent_local_id_collision_never_outputs_duplicate_global_id():
    matcher = SynchronizedIDs([("1", "2")])
    old = [observation("1", 1), observation("2", 2)]
    matcher.assign(old, "osnet")
    assert matcher.assign(old, "osnet")[0]["global_id"] is not None
    new = [observation("1", 3), old[1]]
    matcher.assign(new, "osnet")
    assert matcher.assign(new, "osnet")[0]["global_id"] is not None
    both = matcher.assign([*old, new[0]], "osnet")
    assert len({row["local_id"] for row in both if row["camera"] == "1"}) == 2
    assert all(row["global_id"] is None for row in both)


def test_distant_floor_requires_three_consecutive_observations():
    calibration = {camera: np.diag([.01, .01, 1.]) for camera in ("1", "2")}
    matcher = SynchronizedIDs([("1", "2")], homographies=calibration)
    small = {**observation("1", 1, None, 50, "too_small"), "distant_floor": True}
    other = observation("2", 2, None, 52)
    for _ in range(2):
        assert all(row["global_id"] is None for row in matcher.assign([small, other], "osnet"))
    matcher.assign([other], "osnet")
    for _ in range(2):
        assert all(row["global_id"] is None for row in matcher.assign([small, other], "osnet"))
    rows = matcher.assign([small, other], "osnet")
    assert rows[0]["global_id"] == rows[1]["global_id"] is not None
    assert rows[0]["reason"] == "matched_distant_floor"


def test_distant_floor_competes_with_regular_floor():
    calibration = {camera: np.diag([.01, .01, 1.]) for camera in ("1", "2")}
    matcher = SynchronizedIDs([("1", "2")], homographies=calibration)
    small = {**observation("2", 2, None, 51, "too_small"), "distant_floor": True}
    tracks = [observation("1", 1, None, 50), small, observation("2", 3, None, 56)]
    for _ in range(4):
        rows = matcher.assign(tracks, "osnet")
        assert all(row["global_id"] is None for row in rows)
    assert {edge["reason"] for edge in rows[0]["candidates"]} == {"ambiguous"}


def test_two_small_observations_do_not_create_an_id_from_floor_position():
    calibration = {camera: np.diag([.01, .01, 1.]) for camera in ("1", "2")}
    matcher = SynchronizedIDs([("1", "2")], homographies=calibration)
    small = [{**observation(camera, 1, None, 50, "too_small"), "distant_floor": True}
             for camera in calibration]
    for _ in range(4):
        assert all(row["global_id"] is None for row in matcher.assign(small, "osnet"))
