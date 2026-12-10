from dataclasses import replace
import numpy as np
from multicam.config import Settings, Source, Transition
from multicam.inference import Detection, LocalObservation
from multicam.runner import Runner, preview_grid
from multicam.sources import Packet


class FakeModels:
    def detect(self, frames):
        return [[Detection((20, 20, 90, 180), 0.99)] for _ in frames]

    def embeddings(self, crops):
        return [np.array([1.0, 0.0], dtype=np.float32) for _ in crops]


class FakeTracker:
    def update(self, detections):
        return [LocalObservation(1, (20, 20, 90, 180), .99) for _ in detections]


def test_eight_camera_pipeline_with_fake_models_no_hardware():
    sources = tuple(Source(f'cam{i}', 'file', f'{i}.mp4') for i in range(8))
    cfg = replace(Settings(sources=sources), reid_every_n_frames=1,
                  min_confirm_samples=2, preview=False, save_events=False)
    runner = Runner(cfg, models=FakeModels(), tracker_factory=lambda fps: FakeTracker())
    image = np.zeros((200, 120, 3), dtype=np.uint8)
    for n in range(3):
        runner.process_batch([Packet(f'cam{i}', image, 100 + 2 * i + n, n, 8)
                              for i in range(8)])
    assert len(runner.frames_for_preview) == 8
    assert all(runner.frame_counts[f'cam{i}'] == 3 for i in range(8))
    assert len(runner.associator.identities) >= 1
    assert preview_grid(runner.frames_for_preview, [s.id for s in sources], 160).shape == (180, 640, 3)
