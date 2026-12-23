"""Make a DeepSORT tracker suitable for live video, where frames are skipped."""
from __future__ import annotations

import numpy as np

# DeepSORT's own appearance step already refuses distances above 0.2. Its second step
# looks at box overlap only, so there a somewhat larger difference is still allowed.
LOOKS_DIFFERENT = .25
RECENT = 12


def skip_frames(deepsort, count: int) -> None:
    """Move the predicted boxes on by `count` frames that were never processed.

    DeepSORT predicts one frame ahead per update. Without this, a walking person is
    expected too close to the last box and the track breaks when frames are skipped.
    """
    tracker = deepsort.tracker
    for track in tracker.tracks:
        for _ in range(count):
            track.mean, track.covariance = tracker.kf.predict(track.mean, track.covariance)


def refuse_jumps(deepsort, limit: float = LOOKS_DIFFERENT) -> None:
    """Do not give a track to an overlapping person who looks clearly different.

    When two people cross, box overlap alone can move a track from one to the other.
    Such a match is undone: the person gets a new track and the old one waits.
    """
    tracker = deepsort.tracker
    match = tracker._match

    def checked(detections):
        matches, lost_tracks, new_detections = match(detections)
        kept, lost_tracks, new_detections = [], list(lost_tracks), list(new_detections)
        for row, column in matches:
            seen = tracker.metric.samples.get(tracker.tracks[row].track_id)
            if seen and 1 - float(np.max(np.stack(seen[-RECENT:]) @ detections[column].feature)) > limit:
                lost_tracks.append(row)
                new_detections.append(column)
            else:
                kept.append((row, column))
        return kept, lost_tracks, new_detections

    tracker._match = checked
