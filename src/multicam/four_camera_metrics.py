"""Frame-level checks against optional, manually labeled person boxes."""
from collections import Counter, defaultdict
import csv
from itertools import combinations
import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def box_matches(truth, predictions):
    if not truth or not predictions:
        return []
    expected = np.asarray([box for _, box in truth])[:, None, :]
    predicted = np.asarray([item.bbox for item in predictions])[None, :, :]
    intersection = np.maximum(
        0, np.minimum(expected[..., 2:], predicted[..., 2:])
        - np.maximum(expected[..., :2], predicted[..., :2]),
    ).prod(axis=-1)
    union = ((expected[..., 2:] - expected[..., :2]).prod(axis=-1)
             + (predicted[..., 2:] - predicted[..., :2]).prod(axis=-1) - intersection)
    iou = intersection / union
    # Maximize the number of valid matches before maximizing their total IoU.
    valid = iou >= 0.5
    weights = np.where(valid, 1 + iou / (1 + min(iou.shape)), 0)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return [(truth[row][0], predictions[col]) for row, col in zip(rows, cols) if valid[row, col]]


class GroundTruth:
    def __init__(self, path, cameras):
        self.frames = defaultdict(list)
        self.counts = Counter(labeled_frames=0, labeled_boxes=0, missed_detections=0,
                              missed_tracks=0, local_id_switches=0, global_id_switches=0)
        self.last_ids = {}, {}
        self.global_people = defaultdict(set)
        self.available = path.is_file()
        if not self.available:
            return
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = ("camera_id", "frame", "person_id", "x1", "y1", "x2", "y2")
            if not set(columns).issubset(reader.fieldnames or []):
                raise ValueError(f"Ground truth must contain {', '.join(columns)}")
            for row in reader:
                camera, frame, person = row["camera_id"], int(row["frame"]), row["person_id"].strip()
                x1, y1, x2, y2 = box = tuple(float(row[name]) for name in columns[3:])
                if (camera not in cameras or frame < 0 or not person
                        or not all(math.isfinite(x) for x in box) or not (0 <= x1 < x2 and 0 <= y1 < y2)):
                    raise ValueError(f"Invalid ground-truth annotation on line {reader.line_num}")
                people = self.frames[camera, frame]
                if any(existing == person for existing, _ in people):
                    raise ValueError(f"Duplicate ground-truth person on line {reader.line_num}")
                people.append((person, box))

    def observe(self, packet, detections, tracks, labels):
        camera = packet.camera_id
        truth = self.frames.get((camera, packet.sequence))
        if truth is None:
            return
        matched_tracks = box_matches(truth, tracks)
        self.counts.update(labeled_frames=1, labeled_boxes=len(truth),
                           missed_detections=len(truth) - len(box_matches(truth, detections)),
                           missed_tracks=len(truth) - len(matched_tracks))
        for person, track in matched_tracks:
            label = labels[track.local_id]
            key = camera, person
            self._record_id(self.last_ids[0], key, track.local_id, "local_id_switches")
            if label.startswith("G"):
                self._record_id(self.last_ids[1], key, label, "global_id_switches")
                self.global_people[label].add(person)

    def _record_id(self, previous, key, identity, metric):
        if key in previous and previous[key] != identity:
            self.counts[metric] += 1
        previous[key] = identity

    def summary(self):
        if not self.available or not self.counts["labeled_frames"]:
            status = "no_labeled_frames_processed" if self.available else "ground_truth_not_supplied"
            return {"status": status}
        conflicts = {label: sorted(people) for label, people in self.global_people.items() if len(people) > 1}
        return {
            "status": "scored",
            **self.counts,
            "false_merge_pairs": len({pair for people in conflicts.values() for pair in combinations(people, 2)}),
            "global_ids_shared_by_distinct_people": conflicts,
        }
