from types import SimpleNamespace as S

import numpy as np

from multicam.config import Settings, Source, Transition
from multicam.identities import GlobalAssociator
from multicam.overlap import CalibratedOverlap


def setup():
    cfg = Settings(sources=(Source('a','file','a.mp4'),Source('b','file','b.mp4')),
                   transitions=(Transition('a','b',overlap=True),Transition('b','a',overlap=True)),
                   min_confirm_samples=1)
    m = GlobalAssociator(cfg)
    m.observe('a', 1, np.array([1.,0.]), 1.)
    cal = (np.eye(3)*1., 100, 100)
    return m, CalibratedOverlap(cal,cal)


def p(camera,t,*tracks):
    return S(camera_id=camera,timestamp=t,frame=np.zeros((100,100,3))), [
        S(local_id=i,bbox=(x-2,50,x+2,75),confidence=.95) for i,x in tracks]


def test_spatial_link_requires_two_aligned_frames_and_can_seed_new_view():
    m, linker = setup()
    for t in (1.,1.2):
        linker.update([p('a',t,(1,25)),p('b',t,(9,25))],('a','b'),{('b',9):np.array([0.,1.])},m)
        assert m.track_to_gid.get(('b',9)) == (None if t==1. else 1)
    assert {v.camera_id for v in m.identities[1].templates} == {'a','b'}


def test_nearby_competitor_or_timestamp_skew_leaves_new_track_unassigned():
    m, linker = setup()
    for t in (1.,1.2):
        linker.update([p('a',t,(1,25)),p('b',t,(9,25),(10,25.2))],('a','b'),{},m)
    for t in (1.4,1.6):
        linker.update([p('a',t,(1,25)),p('b',t+.15,(9,25))],('a','b'),{},m)
    assert set(m.track_to_gid) == {('a',1)}


def test_existing_different_ids_are_not_merged_by_floor_match():
    m, linker = setup()
    assert m.observe('b',9,np.array([0.,1.]),1.).global_id == 2
    for t in (1.,1.2):
        linker.update([p('a',t,(1,25)),p('b',t,(9,25))],('a','b'),{},m)
    assert m.track_to_gid == {('a',1):1,('b',9):2}


def test_distinct_view_can_build_its_own_handoff_evidence_after_confirmation():
    cfg = Settings(sources=tuple(Source(c,'file',c+'.mp4') for c in ('a','b','c')),
                   transitions=(Transition('a','b',overlap=True),Transition('b','a',overlap=True),
                                Transition('b','c',3,40)),min_confirm_samples=1)
    m = GlobalAssociator(cfg)
    front, side = np.array([1.,0.,0.]), np.array([0.,1.,0.])
    m.observe('a',1,front,1.)
    m.link_overlap(('a',1),('b',9),1.2,{('b',9): side})
    m.observe('b',9,np.array([0.,.92,.39]),2.)
    assert len([t for t in m.identities[1].templates if t.camera_id=='b']) == 2
    assert m.observe('c',3,side,10.).global_id == 1


def test_calibrated_pair_requires_geometry_for_active_cross_view_match():
    existing, linker = setup()
    matcher = GlobalAssociator(existing.cfg, calibrated_pair=("a", "b"))
    embedding = np.array([1.0, 0.0])
    first = matcher.observe("a", 1, embedding, 1.0)
    assert matcher.observe("b", 9, embedding, 1.0).status == "uncertain"

    for time in (1.0, 1.2):
        linker.update(
            [p("a", time, (1, 25)), p("b", time, (9, 25))],
            ("a", "b"), {}, matcher,
        )
    assert matcher.observe("b", 9, embedding, 1.2).global_id == first.global_id


def test_calibrated_pair_expires_stale_appearance_but_keeps_recent_same_view():
    cfg = Settings(
        sources=(Source("a", "file", "a.mp4"), Source("b", "file", "b.mp4")),
        transitions=(Transition("a", "b", max_seconds=8, overlap=True),
                     Transition("b", "a", max_seconds=8, overlap=True)),
        min_confirm_samples=1,
    )
    matcher = GlobalAssociator(cfg, calibrated_pair=("a", "b"))
    embedding = np.array([1.0, 0.0])
    first = matcher.observe("a", 1, embedding, 1.0)
    matcher.link_overlap(("a", 1), ("b", 2), 1.0, {})
    matcher.observe("a", 1, embedding, 6.0)

    assert matcher.observe("a", 3, embedding, 10.0).global_id == first.global_id
    assert matcher.observe("b", 4, embedding, 19.0).global_id != first.global_id
