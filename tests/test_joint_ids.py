from itertools import permutations

import numpy as np

from multicam.joint_ids import JointIDs


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def look(person, camera, noise=0.0, seed=0):
    """Two people who look alike (same clothes): only a small, steady difference."""
    base = np.ones(8, dtype=np.float32)
    base[person] += 0.6           # small personal detail
    base[4 + camera] += 0.8       # camera light shifts everyone the same way
    rng = np.random.default_rng(seed)
    return unit(base + noise * rng.standard_normal(8))


def track(camera, local_id, vector, crop="usable"):
    return {"camera": camera, "local_id": local_id, "bbox": [0, 0, 10, 30],
            "crop": crop, "osnet": vector}


def run(frames, cameras=("1", "2"), **kwargs):
    matcher = JointIDs(permutations(cameras, 2), **kwargs)
    result = []
    for tracks in frames:
        result = {(row["camera"], row["local_id"]): row for row in matcher.assign(tracks, "osnet")}
    return matcher, result


def test_look_alike_people_are_linked_one_to_one_across_views():
    frames = [[track("1", 1, look(0, 0, .05, f)), track("1", 2, look(1, 0, .05, f + 100)),
               track("2", 7, look(0, 1, .05, f + 200)), track("2", 9, look(1, 1, .05, f + 300))]
              for f in range(30)]
    _, result = run(frames)
    assert result["1", 1]["global_id"] == result["2", 7]["global_id"] is not None
    assert result["1", 2]["global_id"] == result["2", 9]["global_id"] is not None
    assert result["1", 1]["global_id"] != result["1", 2]["global_id"]


def test_person_seen_by_one_camera_still_gets_an_id():
    frames = [[track("1", 3, look(0, 0, .02, f))] for f in range(8)]
    _, result = run(frames)
    assert result["1", 3]["global_id"] == 1
    assert result["1", 3]["reason"] == "existing_local_track"


def test_people_seen_together_in_one_camera_are_never_merged():
    # Same clothes, same camera: very similar vectors, but both are on screen at once.
    frames = [[track("1", 1, look(0, 0, .01, f)), track("1", 2, look(0, 0, .01, f + 50))]
              for f in range(40)]
    matcher, result = run(frames)
    assert result["1", 1]["global_id"] != result["1", 2]["global_id"]
    assert (1, 2) in matcher.together
    assert not matcher.redirect


def test_local_tracker_handing_a_box_to_another_person_is_undone():
    a, b = unit(np.eye(8)[0] + .2), unit(np.eye(8)[1] + .2)
    frames = [[track("1", 1, a), track("2", 5, a), track("2", 6, b)] for _ in range(20)]
    # Camera 1's local tracker now follows person b with the same local ID.
    frames += [[track("1", 1, b), track("2", 5, a), track("2", 6, b)] for _ in range(20)]
    _, result = run(frames)
    assert result["1", 1]["global_id"] == result["2", 6]["global_id"]
    assert result["2", 5]["global_id"] != result["2", 6]["global_id"]


def test_clipped_crops_do_not_create_an_id_on_their_own():
    frames = [[track("1", 4, None, crop="clipped")] for _ in range(20)]
    _, result = run(frames)
    assert result["1", 4]["global_id"] is None


def blend(first, second, weight):
    """A vector with a chosen cosine similarity to `first` (second is orthogonal)."""
    return unit(weight * first + np.sqrt(1 - weight ** 2) * second)


def test_person_hidden_in_one_view_is_not_linked_to_a_different_person():
    # Person A is only visible in camera 1 (hidden behind a pillar in camera 2), and
    # person B is only visible in camera 2. They look somewhat alike (0.65), and
    # neither has anyone else to compete with. They must stay two IDs.
    a, other = np.eye(8)[0], np.eye(8)[1]
    b = blend(a, other, .65)
    frames = [[track("1", 1, a), track("2", 4, b)] for _ in range(60)]
    matcher, result = run(frames)
    assert result["1", 1]["global_id"] is not None
    assert result["2", 4]["global_id"] is not None
    assert result["1", 1]["global_id"] != result["2", 4]["global_id"]
    assert not matcher.redirect


def test_clear_match_with_no_rival_is_still_linked():
    a = np.eye(8)[0]
    b = blend(a, np.eye(8)[1], .9)
    frames = [[track("1", 1, a), track("2", 4, b)] for _ in range(20)]
    _, result = run(frames)
    assert result["1", 1]["global_id"] == result["2", 4]["global_id"] is not None


def test_person_who_leaves_and_returns_gets_the_old_id_back():
    a, b = np.eye(8)[0], np.eye(8)[1]
    # Person a and person b are seen together, then a leaves camera 1. When a comes
    # back the local tracker gives a fresh local ID. The first crops after the
    # return look different (turned away, in shadow), so a new ID is made at first.
    first = [[track("1", 1, a), track("1", 2, b)] for _ in range(20)]
    away = [[track("1", 2, b)] for _ in range(10)]
    returned = [[track("1", 3, blend(a, np.eye(8)[2], .75 if n < 8 else .92)), track("1", 2, b)]
                for n in range(40)]
    matcher, result = run(first + away + returned)
    assert matcher.resolve(result["1", 3]["global_id"]) == matcher.resolve(1)
    assert result["1", 3]["global_id"] != result["1", 2]["global_id"]


def test_ids_seen_together_are_never_regrouped():
    # Twins: almost the same look, always on screen together in camera 1.
    a = np.eye(8)[0]
    twin = blend(a, np.eye(8)[1], .97)
    frames = [[track("1", 1, a), track("1", 2, twin)] for _ in range(40)]
    matcher, result = run(frames)
    assert result["1", 1]["global_id"] != result["1", 2]["global_id"]
    assert not matcher.redirect
