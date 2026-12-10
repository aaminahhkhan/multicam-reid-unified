"""Use a second YOLO view of PC's far corridor to recover small detections."""
from collections import defaultdict
import json

import cv2
import numpy as np
import torch

from multicam.config import Settings
from multicam.inference import CameraTracker, Detection, SharedModels, usable_crop

PC_CROP = (1100, 0, 1536, 600)


def floor_polygon(calibration):
    with calibration.open() as stream:
        node = json.load(stream)
    camera = node["calibration"]
    projection = np.asarray(camera["intr_mtx"]) @ np.asarray(camera["R_t_mat"])[:, [0, 1, 3]]
    vertices = np.c_[node["visibility_polygon"], np.ones(len(node["visibility_polygon"]))]
    pixels = vertices @ projection.T
    return (pixels[:, :2] / pixels[:, 2, None]).astype(np.float32)


def overlap_fraction(first, second):
    x, y, r, b = first
    u, v, s, t = second
    intersection = max(0., min(r, s) - max(x, u)) * max(0., min(b, t) - max(y, v))
    union = (r - x) * (b - y) + (s - u) * (t - v) - intersection
    return intersection / union if union else 0.


def refine_passage(frames, baseline, detector, checkpoint, calibration, analyzed_fps):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    settings = Settings(sources=(), detector_imgsz=480, detector_weights=str(detector),
                        reid_checkpoint=str(checkpoint))
    models = SharedModels(settings)
    tracker = CameraTracker(round(analyzed_fps))
    polygon = floor_polygon(calibration)
    x, y, r, b = PC_CROP
    primary = defaultdict(list)
    for (camera, _), track in baseline.items():
        if camera == "Passage":
            for index, observation in track.items():
                primary[index].append(Detection(observation.bbox, observation.confidence))
    boxes, features = defaultdict(dict), defaultdict(list)
    for sample, (index, images) in enumerate(frames):
        frame = images["Passage"]
        crop = frame[y:b, x:r]
        supplemental = []
        for detected in models.detect([crop])[0]:
            left, top, right, bottom = detected.bbox
            if (detected.confidence < .30 or left <= 2 or right >= r - x - 2
                    or bottom >= b - y - 2):
                continue
            foot = (x + (left + right) / 2, y + bottom)
            if cv2.pointPolygonTest(polygon, foot, True) < -20:
                continue
            supplemental.append(Detection((left + x, top + y, right + x, bottom + y),
                                          detected.confidence))
        detections = [*supplemental, *(d for d in primary[index]
                      if all(overlap_fraction(d.bbox, s.bbox) < .45 for s in supplemental))]
        tracks = tracker.update(detections)
        crops, keys = [], []
        for track in tracks:
            key = ("Passage", track.local_id)
            boxes[key][index] = track
            if sample % settings.reid_every_n_frames:
                continue
            person = usable_crop(frame, track, tracks, settings.reid_min_crop_height,
                                 settings.reid_min_crop_width)
            if person is not None:
                crops.append(person)
                keys.append(key)
        for key, embedding in zip(keys, models.embeddings(crops), strict=True):
            features[key].append(embedding)
        if index % 500 == 0:
            print(f"PC far-passage refinement at source frame {index}", flush=True)
    return dict(boxes), dict(features)
