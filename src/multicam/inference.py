"""Shared batched YOLO + OSNet; ByteTrack remains isolated per input source."""
from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import logging

import cv2
import numpy as np

from .config import Settings

LOG = logging.getLogger(__name__)


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]
    confidence: float


@dataclass
class LocalObservation:
    local_id: int
    bbox: tuple[float, float, float, float]
    confidence: float


def faster_on_cpu(model, size=(256, 128)):
    """Run the same network through onnxruntime, about twice as fast on a CPU.

    Returns None when onnxruntime or onnx is not installed, or when its output is not
    the same as the original model's. The caller then keeps the original model.
    """
    import torch
    try:
        import onnx  # noqa: F401  (needed by the export below)
        import onnxruntime
        sample = torch.rand(2, 3, *size)
        exported = io.BytesIO()
        torch.onnx.export(model, sample, exported, input_names=["crops"], output_names=["features"],
                          dynamic_axes={"crops": {0: "n"}, "features": {0: "n"}}, dynamo=False)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = torch.get_num_threads()
        # Idle threads must not keep the cores busy while the detector runs.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = onnxruntime.InferenceSession(exported.getvalue(), options,
                                               providers=["CPUExecutionProvider"])

        def run(batch):
            return torch.from_numpy(session.run(None, {"crops": batch.numpy()})[0])

        probe = torch.rand(3, 3, *size)
        with torch.no_grad():
            if not torch.allclose(run(probe), model(probe), atol=1e-3):
                raise RuntimeError("outputs differ")
        return run
    except Exception as exc:
        LOG.warning("Running ReID without the onnxruntime speedup (%s)", exc)
        return None


class SharedModels:
    def __init__(self, settings: Settings):
        # Load the heavy models ONCE, never one copy per camera.
        from ultralytics import YOLO
        from torchreid.reid.utils import FeatureExtractor

        ckpt = Path(settings.reid_checkpoint)
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"Person-ReID checkpoint missing: {ckpt}. "
                "Supply a trained person-ReID checkpoint; ImageNet-only weights are not suitable."
            )
        self.yolo = YOLO(settings.detector_weights)
        self.reid = FeatureExtractor(
            model_name=settings.reid_architecture,
            model_path=str(ckpt),
            device=settings.reid_device,
            verbose=False,
        )
        if settings.reid_device == "cpu":
            self.reid.model = faster_on_cpu(self.reid.model) or self.reid.model
        self.cfg = settings

    def detect(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        if not frames:
            return []
        predictions = self.yolo.predict(
            source=frames, imgsz=self.cfg.detector_imgsz,
            classes=[0], conf=self.cfg.detection_conf,
            device=self.cfg.detector_device, verbose=False,
        )
        detections = []
        for result in predictions:
            batch = []
            if result.boxes is not None:
                for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                    batch.append(Detection(tuple(float(x) for x in box), float(score)))
            detections.append(batch)
        return detections

    def embeddings(self, crops_bgr: list[np.ndarray]) -> list[np.ndarray]:
        if not crops_bgr:
            return []
        # torchreid's PIL pipeline treats arrays as RGB. OpenCV frames are BGR.
        crops_rgb = [cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) for crop in crops_bgr]
        tensor = self.reid(crops_rgb)
        features = tensor.detach().cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(features, axis=1, keepdims=True)
        return [feature / max(float(length[0]), 1e-8) for feature, length in zip(features, norm)]


class CameraTracker:
    """A single ByteTrack instance per camera; never share ByteTrack IDs between cameras."""
    def __init__(self, frame_rate: int):
        import supervision as sv
        self.sv = sv
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.30,
            lost_track_buffer=45,
            minimum_matching_threshold=0.80,
            frame_rate=max(1, int(frame_rate)),
            minimum_consecutive_frames=2,
        )

    def update(self, detections: list[Detection]) -> list[LocalObservation]:
        n = len(detections)
        boxes = np.array([d.bbox for d in detections], dtype=np.float32).reshape(n, 4)
        conf = np.array([d.confidence for d in detections], dtype=np.float32)
        det = self.sv.Detections(
            xyxy=boxes,
            confidence=conf,
            class_id=np.zeros(n, dtype=int),
        )
        result = self.tracker.update_with_detections(det)
        if result.tracker_id is None:
            return []
        return [
            LocalObservation(int(tid), tuple(float(a) for a in bbox), float(c))
            for bbox, tid, c in zip(result.xyxy, result.tracker_id, result.confidence)
            if tid is not None and int(tid) >= 0
        ]


def usable_crop(frame: np.ndarray, current: LocalObservation, peers: list[LocalObservation],
                min_height: int, min_width: int) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = current.bbox
    x1, x2 = max(0, min(w, int(x1))), max(0, min(w, int(x2)))
    y1, y2 = max(0, min(h, int(y1))), max(0, min(h, int(y2)))
    if x2 - x1 < min_width or y2 - y1 < min_height:
        return None
    # Avoid learning appearance from highly occluded or clipped person crops.
    if x1 <= 0 or y1 <= 0 or x2 >= w or y2 >= h:
        return None
    area = (x2 - x1) * (y2 - y1)
    for other in peers:
        if other.local_id == current.local_id:
            continue
        a, b, c, d = other.bbox
        overlap = max(0.0, min(x2, c) - max(x1, a)) * max(0.0, min(y2, d) - max(y1, b))
        if overlap / max(area, 1.0) > 0.25:
            return None
    return frame[y1:y2, x1:x2].copy()


def reason_for_crop(image, box, peer_boxes, settings):
    """Label a box as usable, top_clipped, clipped, occluded or too_small for ReID."""
    height, width = image.shape[:2]
    x, y, right, bottom = box.bbox
    if right - x < settings.reid_min_crop_width or bottom - y < settings.reid_min_crop_height:
        return "too_small"
    if x < 1 or right >= width - 1 or bottom >= height - 1:
        return "clipped"
    if y < 1:
        # The full-body gallery stays clean. Side/bottom truncation and overlapping
        # partial boxes are excluded from the separate top-clipped observations.
        bounded = LocalObservation(box.local_id, (x, 1., right, bottom), box.confidence)
        if bottom >= 72 and usable_crop(image, bounded, peer_boxes,
                                        settings.reid_min_crop_height,
                                        settings.reid_min_crop_width) is not None:
            return "top_clipped"
        return "clipped"
    if usable_crop(image, box, peer_boxes, settings.reid_min_crop_height,
                   settings.reid_min_crop_width) is None:
        return "occluded"
    return "usable"
