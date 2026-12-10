"""Associate simultaneous tracks using calibrated floor positions, not just appearance."""
from __future__ import annotations

import numpy as np


class CalibratedOverlap:
    def __init__(self, camera_a, camera_b, *, radius=0.75, margin=0.35, max_skew=0.10):
        self.camera_a, self.camera_b = camera_a, camera_b
        self.radius, self.margin, self.max_skew = radius, margin, max_skew
        self.previous = {}
        self.last_time = None

    @staticmethod
    def _points(packet, tracks, calibration):
        matrix, ref_w, ref_h = calibration
        height, width = packet.frame.shape[:2]
        positions = {}
        for track in tracks:
            x, y, r, b = track.bbox
            if track.confidence < .45 or b >= height - 2 or x <= 1 or r >= width - 1:
                continue
            ground = matrix @ np.array([(x+r)*.5*ref_w/width, b*ref_h/height, 1.0])
            if np.isfinite(ground).all() and abs(ground[2]) > 1e-8:
                positions[track.local_id] = ground[:2] / ground[2]
        return positions

    def update(self, observed, pair, embeddings, matcher):
        """Link known IDs and return the validated peers for new confirmations."""
        a, b = pair
        frames = {p.camera_id: (p, tracks) for p, tracks in observed}
        if a not in frames or b not in frames:
            return {}
        pa, ta = frames[a]
        pb, tb = frames[b]
        now = max(pa.timestamp, pb.timestamp)
        prior = self.last_time
        self.last_time = now
        if abs(pa.timestamp - pb.timestamp) > self.max_skew:
            self.previous = {}
            return {}
        aa = self._points(pa, ta, self.camera_a)
        bb = self._points(pb, tb, self.camera_b)
        ds = {(i,j): float(np.linalg.norm(x-y)) for i,x in aa.items() for j,y in bb.items()}
        matches = {}
        peers = {}
        for (i,j), d in ds.items():
            if d > self.radius or any(other < d+self.margin for (ii,jj),other in ds.items()
                                     if (i==ii or j==jj) and (i,j)!=(ii,jj)):
                continue
            old = self.previous.get((i,j),0) if prior is not None and 0 < now-prior <= .5 else 0
            matches[i,j] = old + 1
            if old:
                first, second = (a, i), (b, j)
                matcher.link_overlap(first, second, now, embeddings)
                peers[first] = (second, now)
                peers[second] = (first, now)
        self.previous = matches
        return peers
