import sys
from types import SimpleNamespace

import numpy as np
import pytest

from multicam.inference import faster_on_cpu
from multicam.live_tracking import refuse_jumps, skip_frames

A, B = np.eye(4, dtype=np.float32)[:2]


def tracker():
    module = pytest.importorskip("deep_sort_realtime.deepsort_tracker")
    return module.DeepSort(embedder=None, max_age=25)


def update(sort, *people):
    """`people` are (left edge, look). Returns {track ID: left edge} of what was seen now."""
    raw = [([x, 50, 40, 120], .9, "person") for x, _ in people]
    tracks = sort.update_tracks(raw, embeds=[look for _, look in people], others=list(range(len(people))))
    return {t.track_id: people[t.get_det_supplementary()][0] for t in tracks
            if t.is_confirmed() and not t.time_since_update}


def test_walking_person_keeps_the_track_over_a_long_skip():
    def last_ids(aware):
        sort = tracker()
        for frame in range(0, 40, 2):  # walks 6 pixels per frame
            if aware and frame:
                skip_frames(sort, 1)
            first = update(sort, (frame * 6, A))
        if aware:
            skip_frames(sort, 11)
        return first, update(sort, (50 * 6, A))
    first, after = last_ids(aware=True)
    assert len(first) == 1 and list(after) == list(first)
    first, after = last_ids(aware=False)
    assert not after  # what happened before: the track was lost


def test_track_does_not_jump_to_a_person_who_looks_different():
    def after_swap(guarded):
        sort = tracker()
        if guarded:
            refuse_jumps(sort)
        for _ in range(6):
            first = update(sort, (100, A))
        return list(first), [list(update(sort, (104, B))) for _ in range(4)]
    first, later = after_swap(guarded=True)
    assert all(ids != first for ids in later) and later[-1]  # B gets a track of its own
    first, later = after_swap(guarded=False)
    assert later[0] == first  # what happened before


def test_same_person_is_not_refused():
    sort = tracker()
    refuse_jumps(sort)
    look = (A + .5 * B) / np.linalg.norm(A + .5 * B)  # distance to A about 0.11
    for _ in range(6):
        first = update(sort, (100, A))
    assert update(sort, (104, look)).keys() == first.keys()


def test_missing_speedup_package_keeps_the_original_model(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert faster_on_cpu(SimpleNamespace()) is None


def test_faster_model_gives_the_same_output():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
                                torch.nn.Flatten()).eval()
    fast = faster_on_cpu(model, (32, 16))
    batch = torch.rand(5, 3, 32, 16)
    with torch.no_grad():
        assert torch.allclose(fast(batch), model(batch), atol=1e-5)
