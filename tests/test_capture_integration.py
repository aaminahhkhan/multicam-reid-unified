"""End-to-end capture/dispatch/association smoke test with eight actual video files.

Real frames are read by OpenCV on eight concurrent threads; only the AI
models are replaced with a deterministic stand-in. This is NOT an accuracy test.
"""
from dataclasses import replace

import cv2
import numpy as np

from multicam.config import Settings, Source
from multicam.runner import Runner
from multicam.inference import Detection, LocalObservation


class FakeDetectorAndReID:
    def detect(self, frames):
        return [[Detection((15, 15, 75, 108), .95)] for _ in frames]

    def embeddings(self, crops):
        return [np.array([1, 0, 0], dtype=np.float32) for _ in crops]


class FakeLocalTracker:
    def update(self, det):
        return [LocalObservation(1, (15, 15, 75, 108), .95) for _ in det]


def test_eight_concurrent_video_file_captures(tmp_path):
    sources = []
    for i in range(8):
        path = tmp_path / f"cam{i}.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (96, 128))
        assert writer.isOpened()
        for j in range(7):
            frame = np.full((128, 96, 3), 30 + i * 10 + j, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        sources.append(Source(f"cam{i}", "file", str(path), fps=6))

    cfg = replace(Settings(sources=tuple(sources)), preview=False, save_events=False,
                  save_videos=False, reid_every_n_frames=1, min_confirm_samples=2)
    runner = Runner(cfg, models=FakeDetectorAndReID(), tracker_factory=lambda fps: FakeLocalTracker())
    runner.run()
    assert set(runner.frame_counts) == {src.id for src in sources}
    assert all(runner.frame_counts[s.id] >= 1 for s in sources)
    assert len(runner.frames_for_preview) == 8
