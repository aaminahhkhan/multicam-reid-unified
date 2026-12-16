from dataclasses import replace
import numpy as np

from multicam.config import Settings, Source, Transition
from multicam.identities import GlobalAssociator


A = np.array([1.0, 0.0, 0.0], dtype=np.float32)
B = np.array([0.0, 1.0, 0.0], dtype=np.float32)


def cfg(**kwargs):
    return replace(Settings(sources=(Source('a', 'file', 'a.mp4'), Source('b', 'file', 'b.mp4')),
                            min_confirm_samples=3), **kwargs)


def sample(matcher, cam, tid, v, t):
    result = None
    for _ in range(3):
        result = matcher.observe(cam, tid, v, t)
    return result


def test_same_person_cross_camera_keeps_global_id():
    m = GlobalAssociator(cfg(transitions=(Transition('a', 'b', 2, 40),)))
    x = sample(m, 'a', 11, A, 100)
    assert x.is_new and x.global_id == 1
    y = sample(m, 'b', 99, A, 110)
    assert not y.is_new and y.global_id == 1
    assert m.snapshot()[1].keys() == {'a', 'b'}


def test_physically_impossible_transition_cannot_reuse_id():
    m = GlobalAssociator(cfg(transitions=(Transition('a', 'b', 20, 40),)))
    assert sample(m, 'a', 1, A, 100).global_id == 1
    assert sample(m, 'b', 2, A, 105).global_id == 2


def test_same_camera_simultaneous_tracks_never_share_gid():
    m = GlobalAssociator(cfg())
    assert sample(m, 'a', 11, A, 100).global_id == 1
    assert sample(m, 'a', 12, A, 100).global_id == 2


def test_ambiguous_high_score_not_force_matched():
    m = GlobalAssociator(cfg(cross_camera_threshold=0.68, ambiguity_margin=0.08))
    sample(m, 'a', 1, A, 100)
    sample(m, 'a', 2, B, 100)  # same-camera conflict prevents accidental merge
    q = np.array([0.72, 0.70, 0.0], dtype=np.float32)
    res = sample(m, 'b', 3, q, 105)
    assert res.global_id is None
    assert res.status == 'uncertain'


def test_bad_embedding_does_not_contaminate_gallery():
    m = GlobalAssociator(cfg(template_update_min_similarity=0.9))
    sample(m, 'a', 1, A, 100)
    n = len(m.identities[1].templates)
    m.observe('a', 1, B, 110)
    assert len(m.identities[1].templates) == n


def test_untrained_track_stays_pending():
    m = GlobalAssociator(cfg())
    assert m.observe('a', 1, None, 100).status == 'pending'
    assert m.observe('a', 1, A, 100).global_id is None
    assert m.observe('a', 1, A, 100).global_id is None
    assert m.observe('a', 1, A, 100).global_id == 1


def test_return_threshold_is_directional_and_requires_travel_time():
    matcher = GlobalAssociator(cfg(transitions=(
        Transition("a", "b", 30, 120, appearance_threshold=0.61),
        Transition("b", "a", 30, 120),
    )))
    incoming = np.array([0.62, np.sqrt(1 - 0.62 ** 2), 0.0])
    departed = sample(matcher, "a", 1, A, 10)
    recent = sample(matcher, "a", 2, incoming, 30)

    assert sample(matcher, "b", 3, incoming, 50).global_id == departed.global_id
    assert recent.global_id != departed.global_id

    reverse = GlobalAssociator(matcher.cfg)
    departed_reverse = sample(reverse, "b", 1, A, 10)
    assert sample(reverse, "a", 2, incoming, 50).global_id != departed_reverse.global_id


def test_local_track_reacquisition_uses_latest_sighting_after_travel_window():
    matcher = GlobalAssociator(cfg(transitions=(Transition("a", "b", 3, 20),)))
    departed = sample(matcher, "a", 1, A, 0)
    assert sample(matcher, "b", 1, A, 10).global_id == departed.global_id
    matcher.observe("b", 1, A, 26)
    assert sample(matcher, "b", 2, A, 30).global_id == departed.global_id
def test_explicit_overlapping_cameras_share_one_global_id():
    m = GlobalAssociator(cfg(transitions=(Transition('a', 'b', 0, 30, overlap=True),
                                          Transition('b', 'a', 0, 30, overlap=True))))
    assert sample(m, 'a', 5, A, 100).global_id == 1
    follow = sample(m, 'b', 7, A, 100)
    assert follow.global_id == 1  # one person simultaneously observed from two angles
    assert not follow.is_new


def test_simultaneous_nonoverlapping_cameras_do_not_share_identity():
    # Even min_seconds=0 doesn't mean simultaneous visibility is physically possible.
    m = GlobalAssociator(cfg(transitions=(Transition('a', 'b', 0, 20, overlap=False),)))
    assert sample(m, 'a', 1, A, 100).global_id == 1
    assert sample(m, 'b', 1, A, 100).global_id == 2


def test_unknown_camera_topology_conservatively_rejects_simultaneous_match():
    m = GlobalAssociator(cfg())
    assert sample(m, 'a', 1, A, 100).global_id == 1
    assert sample(m, 'b', 1, A, 101).global_id == 2


def test_unstable_appearance_does_not_create_or_match_an_id():
    m = GlobalAssociator(cfg(min_consensus_similarity=0.85))
    m.observe('a', 3, A, 100)
    m.observe('a', 3, B, 100)
    result = m.observe('a', 3, A, 100)
    assert result.status == 'uncertain'
    assert result.global_id is None
    assert not m.identities


def test_cancelled_embeddings_are_uncertain_not_a_crash():
    m = GlobalAssociator(cfg(min_confirm_samples=2))
    assert m.observe('a', 3, A, 100).status == 'pending'
    result = m.observe('a', 3, -A, 100)
    assert result.status == 'uncertain'
    assert not m.identities


def test_pending_track_appearance_expires_after_long_gap():
    m = GlobalAssociator(cfg())
    m.observe('a', 3, B, 100)
    m.observe('a', 3, B, 100)
    # A completely different person appears later using the same local ID.
    assert m.observe('a', 3, A, 120).status == 'pending'
    assert m.observe('a', 3, A, 120).status == 'pending'
    assert m.observe('a', 3, A, 120).global_id == 1
    np.testing.assert_allclose(m.identities[1].templates[0].vector, A)


def test_gallery_update_rejects_appearance_drift_from_known_track():
    m = GlobalAssociator(cfg(template_update_min_similarity=0.9))
    sample(m, 'a', 3, A, 100)
    m.observe('a', 3, B, 102)
    assert len(m.identities[1].templates) == 1
    np.testing.assert_allclose(m.identities[1].templates[0].vector, A)


def test_valid_quick_handoff_not_blocked_by_old_track_ttl():
    m = GlobalAssociator(cfg(transitions=(Transition('a', 'b', 1, 20),),
                             active_track_ttl_seconds=3.0,
                             simultaneous_window_seconds=0.75))
    assert sample(m, 'a', 1, A, 100).global_id == 1
    # Still inside local track TTL, but outside the simultaneous sighting window.
    assert sample(m, 'b', 1, A, 102).global_id == 1


def test_consistent_feature_conflict_suppresses_stale_global_label():
    m = GlobalAssociator(cfg(track_conflict_threshold=0.6,
                             track_conflict_patience=3))
    assert sample(m, 'a', 8, A, 100).global_id == 1
    assert m.observe('a', 8, B, 101).global_id == 1
    assert m.observe('a', 8, B, 102).global_id == 1
    last = m.observe('a', 8, B, 103)
    assert last.status == 'uncertain'
    assert last.global_id is None
    assert ('a', 8) not in m.track_to_gid
    np.testing.assert_allclose(m.identities[1].templates[0].vector, A)
