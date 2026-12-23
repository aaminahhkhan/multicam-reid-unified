import json
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from multicam.config import Settings, Source, Transition
from multicam.four_camera import CAMERAS, CalibratedReplay, JointReplay, find_videos, load_homographies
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
    def __init__(self):
        self.tracker = SimpleNamespace(tracks=[], _match=None)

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


class SameLookModels(FakeModels):
    """One person who looks the same in every view."""

    def embeddings(self, crops):
        return [np.eye(4, dtype=np.float32)[0] for _ in crops]


def test_joint_replay_works_with_three_cameras():
    cameras = ("camera_1", "camera_2", "camera_3")
    config = Settings(
        sources=tuple(Source(camera, "file", f"{camera}.mp4", 25) for camera in cameras),
        transitions=tuple(Transition(a, b, overlap=True) for a, b in permutations(cameras, 2)),
        preview_tile_width=160, preview=False, save_events=False,
    )
    runner = JointReplay(config, models=SameLookModels(), tracker_factory=lambda fps: FakeDeepSort())
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    for frame in range(8):
        results = runner.process_batch(
            [Packet(camera, image, frame / 25, frame, 25) for camera in cameras])
    labels = {packet.camera_id: labels[7] for packet, _, _, labels in results}
    assert len(set(labels.values())) == 1 and labels["camera_1"].startswith("G")
    assert runner.global_ids_created == 1


def test_find_videos_reads_numbered_cameras(tmp_path):
    for name in ("camera_1.mp4", "camera_2.avi", "camera_3.mp4", "camera_5.mp4", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    assert [path.name for path in find_videos(tmp_path)] == ["camera_1.mp4", "camera_2.avi", "camera_3.mp4"]
