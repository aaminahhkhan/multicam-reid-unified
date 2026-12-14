import json
from itertools import permutations

import numpy as np
import pytest

from multicam.config import Settings, Source, Transition
from multicam.four_camera import CAMERAS, CalibratedReplay, load_homographies
from multicam.inference import Detection
from multicam.sources import Packet


class FakeModels:
    """Different appearance in every view, so only the floor can link them."""

    def detect(self, frames):
        return [[Detection((40, 40, 100, 190), 0.95)] for _ in frames]

    def embeddings(self, crops):
        return [np.eye(4, dtype=np.float32)[i % 4] for i in range(len(crops))]


class FakeTrack:
    def __init__(self, index):
        self.index = index

    track_id = 7
    time_since_update = 0

    def is_confirmed(self):
        return True

    def get_det_supplementary(self):
        return self.index


class FakeDeepSort:
    def update_tracks(self, raw, embeds, others):
        assert len(raw) == len(embeds) == len(others)
        return [FakeTrack(index) for index in others]


def settings():
    return Settings(
        sources=tuple(Source(camera, "file", f"{camera}.mp4", 25) for camera in CAMERAS),
        transitions=tuple(Transition(a, b, overlap=True) for a, b in permutations(CAMERAS, 2)),
        preview_tile_width=160, preview=False, save_events=False,
    )


def test_calibrated_replay_links_views_by_floor_position():
    floor = {camera: np.eye(3) for camera in CAMERAS}
    runner = CalibratedReplay(settings(), floor, models=FakeModels(),
                              tracker_factory=lambda fps: FakeDeepSort())
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    for frame in range(3):
        results = runner.process_batch(
            [Packet(camera, image, frame / 25, frame, 25) for camera in CAMERAS])
    labels = {packet.camera_id: labels[7] for packet, _, _, labels in results}
    assert labels == {camera: "G0001" for camera in CAMERAS}
    assert runner.global_ids_created == 1
    assert set(runner.frames_for_preview) == set(CAMERAS)


def test_load_homographies_accepts_camera_numbers(tmp_path):
    path = tmp_path / "floor.json"
    path.write_text(json.dumps({"1": np.eye(3).tolist(), "camera_2": np.eye(3).tolist()}))
    assert sorted(load_homographies(path)) == ["camera_1", "camera_2"]

    path.write_text(json.dumps({"9": np.eye(3).tolist()}))
    with pytest.raises(ValueError):
        load_homographies(path)
