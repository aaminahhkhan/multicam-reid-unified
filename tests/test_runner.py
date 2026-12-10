from dataclasses import replace
import numpy as np
from multicam.config import Settings, Source, Transition
from multicam.inference import Detection, LocalObservation
from multicam.overlap import CalibratedOverlap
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


def test_first_confirmation_in_batch_reuses_id_for_calibrated_peer():
    class OppositeViews(FakeModels):
        def embeddings(self, crops):
            return [np.array([1., 0.]), np.array([0., 1.])]

    cameras = ("hall", "side")
    cfg = Settings(
        sources=tuple(Source(camera, "file", f"{camera}.mp4") for camera in cameras),
        transitions=(Transition("hall", "side", overlap=True),
                     Transition("side", "hall", overlap=True)),
        reid_every_n_frames=1, min_confirm_samples=2, preview=False, save_events=False,
    )
    calibration = (np.eye(3), 120, 200)
    runner = Runner(cfg, models=OppositeViews(), tracker_factory=lambda _: FakeTracker(),
                    overlap=(cameras, CalibratedOverlap(calibration, calibration)))
    image = np.zeros((200, 120, 3), dtype=np.uint8)
    for n in range(2):
        runner.process_batch([Packet(camera, image, n / 5, n, 5) for camera in cameras])

    assert runner.associator.track_to_gid == {("hall", 1): 1, ("side", 1): 1}
